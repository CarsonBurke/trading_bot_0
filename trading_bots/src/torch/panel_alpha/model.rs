//! Pure-Rust (`tch-rs`) Cross-Sectional Multi-Scale Market Panel Transformer (`MarketPanelNet`).
//!
//! Architecture:
//!   - Input stem: per-stock MLP + GICS sector embedding + Macro FiLM gating + causal multi-scale
//!     depthwise Conv1D (kernels 3 & 7)
//!   - Temporal Causal Transformer blocks: RoPE, QK-Norm, Value Residual from layer 0, SwiGLU FFN,
//!     learnable residual scales, Flash/AOTriton SDPA
//!   - Multi-scale temporal readout (last step + 5d mean + 21d mean)
//!   - Factor-Induced + Full Peer Cross-Sectional Attention blocks:
//!       * Cross-sectional contrast residual (explicit deviation from masked panel mean)
//!       * M learnable latent factor queries extracting hidden contemporaneous market/sector/style
//!         factors F_t [B, M, D] via cross-attention over active stocks
//!       * Full stock-to-[peers, factors] cross-sectional self-attention (Flash/AOTriton SDPA)
//!   - Multi-task distributional & decision-aligned heads:
//!       * Multi-horizon Student-t (mu_z, log_sigma, nu) with beta-NLL correction
//!       * Auxiliary forward realized range vol (QLIKE) & MFE/MAE excursion heads
//!       * Direct portfolio alpha head optimized jointly with Cross-Sectional IC, ListNet tail
//!         ranking, and differentiable dollar-neutral Sharpe surrogate.

use serde::{Deserialize, Serialize};
use tch::{nn, Device, Kind, Tensor};

use super::dataset::N_HORIZONS;
use crate::torch::model::rope::RotaryEmbedding;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum PanelArch {
    /// Axial Temporal + full Peer Cross-Sectional Transformer.
    Panel,
    /// Pure single-ticker temporal Transformer (no cross-sectional interaction).
    SingleTicker,
    /// Temporal Transformer + O(N) scale-invariant Market/Sector/Latent-Factor residual (zero N-shift).
    FactorPanel,
    /// Multi-scale exponentially dilated causal TCN (receptive field 127d) + O(N) FactorPanel.
    MultiScaleTcn,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PanelModelConfig {
    pub f_stock: i64,
    pub f_macro: i64,
    pub n_sectors: i64,
    pub seq_len: i64,
    pub d_model: i64,
    pub n_heads: i64,
    pub n_temporal_layers: usize,
    pub n_cross_layers: usize,
    pub n_latent_factors: i64,
    pub ffn_hidden: i64,
    pub dropout: f64,
    pub arch: PanelArch,
    pub use_macro_film: bool,
}

fn rms_norm(x: &Tensor) -> Tensor {
    let last = *x.size().last().expect("non-empty tensor");
    x.internal_fused_rms_norm([last], None::<&Tensor>, Some(fused_kernels::NORM_EPS))
        .0
}

fn causal_dw_conv(ht: &Tensor, w: &Tensor, k: i64) -> Tensor {
    // ht: [BN, L, D], w: [K, 1, 1, D] -> zero unfold / zero atomicAdd scatter in backward!
    let l = ht.size()[1];
    let kind = ht.kind();
    let wk = w.to_kind(kind);
    let mut acc = ht * wk.select(0, 0);
    let padded = ht.constant_pad_nd([0, 0, k - 1, 0]);
    for j in 1..k {
        acc = acc + padded.narrow(1, k - 1 - j, l) * wk.select(0, j);
    }
    acc
}

fn linear_bf16(x: &Tensor, l: &nn::Linear) -> Tensor {
    let kind = x.kind();
    let w = l.ws.to_kind(kind);
    let b = l.bs.as_ref().map(|b| b.to_kind(kind));
    x.linear(&w, b.as_ref())
}

fn linear_no_bias(path: nn::Path, inp: i64, out: i64) -> nn::Linear {
    nn::linear(
        path,
        inp,
        out,
        nn::LinearConfig {
            bias: false,
            ..Default::default()
        },
    )
}

fn linear_zero(path: nn::Path, inp: i64, out: i64, bias: bool) -> nn::Linear {
    nn::linear(
        path,
        inp,
        out,
        nn::LinearConfig {
            ws_init: nn::Init::Const(0.0),
            bs_init: bias.then_some(nn::Init::Const(0.0)),
            bias,
        },
    )
}

/// Fused ReLU^2 FFN using `fused_kernels::relu_square` (1-pass HIP/CUDA kernel, 480+ GB/s on R9700).
struct FusedFfn {
    up: nn::Linear,
    down: nn::Linear,
    dropout: f64,
}

impl FusedFfn {
    fn new(path: nn::Path, d_model: i64, hidden: i64, dropout: f64) -> Self {
        Self {
            up: linear_no_bias(&path / "up", d_model, hidden),
            down: linear_no_bias(&path / "down", hidden, d_model),
            dropout,
        }
    }

    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let h = linear_bf16(x, &self.up);
        let act = fused_kernels::relu_square(&h);
        linear_bf16(&act.dropout(self.dropout, train), &self.down)
    }
}

struct TemporalBlock {
    n_heads: i64,
    head_dim: i64,
    qkv: nn::Linear,
    proj: nn::Linear,
    ffn: FusedFfn,
    resid_attn: Tensor,
    resid_ffn: Tensor,
    val_lambda: Option<Tensor>,
    dropout: f64,
}

impl TemporalBlock {
    fn new(path: nn::Path, cfg: &PanelModelConfig, has_val_res: bool) -> Self {
        Self {
            n_heads: cfg.n_heads,
            head_dim: cfg.d_model / cfg.n_heads,
            qkv: linear_no_bias(&path / "qkv", cfg.d_model, 3 * cfg.d_model),
            proj: linear_no_bias(&path / "proj", cfg.d_model, cfg.d_model),
            ffn: FusedFfn::new(&path / "ffn", cfg.d_model, cfg.ffn_hidden, cfg.dropout),
            resid_attn: path.var("resid_attn", &[1], nn::Init::Const(1.0)),
            resid_ffn: path.var("resid_ffn", &[1], nn::Init::Const(1.0)),
            val_lambda: has_val_res.then(|| path.var("val_lambda", &[1], nn::Init::Const(0.0))),
            dropout: cfg.dropout,
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        v0: Option<&Tensor>,
        train: bool,
    ) -> (Tensor, Tensor) {
        let sz = x.size();
        let (b, l, d) = (sz[0], sz[1], sz[2]);
        let h = rms_norm(x);
        let qkv = linear_bf16(&h, &self.qkv);
        let parts = qkv.split_with_sizes([2 * d, d], -1);
        // Single fused HIP/CUDA kernel for per-head QK-RMSNorm + packed RoPE!
        let qk = fused_kernels::qk_norm_rope(&parts[0], cos, sin, self.n_heads).unbind(2);
        let q = qk[0].transpose(1, 2);
        let k = qk[1].transpose(1, 2);
        let v_proj = parts[1].reshape([b, l, self.n_heads, self.head_dim]);
        let v_raw = match (v0, &self.val_lambda) {
            (Some(v0), Some(lam)) => {
                let g = lam.sigmoid().to_kind(x.kind());
                &v_proj * (1.0 - &g) + v0 * &g
            }
            _ => v_proj,
        };
        let v = v_raw.transpose(1, 2);
        let drop_p = if train { self.dropout } else { 0.0 };
        let attn = Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, drop_p, true, None, false)
            .transpose(1, 2)
            .contiguous()
            .reshape([b, l, d]);
        let x1 = x * self.resid_attn.to_kind(x.kind()) + linear_bf16(&attn, &self.proj).dropout(self.dropout, train);
        let x2 = &x1 * self.resid_ffn.to_kind(x.kind()) + self.ffn.forward(&rms_norm(&x1), train).dropout(self.dropout, train);
        (x2, v_raw)
    }
}

struct CrossSectionalBlock {
    n_heads: i64,
    head_dim: i64,
    n_factors: i64,
    factor_queries: Tensor,
    fq_proj: nn::Linear,
    fkv_proj: nn::Linear,
    factor_out: nn::Linear,
    q_proj: nn::Linear,
    kv_proj: nn::Linear,
    o_proj: nn::Linear,
    contrast_gate: nn::Linear,
    ffn: FusedFfn,
    dropout: f64,
}

impl CrossSectionalBlock {
    fn new(path: nn::Path, cfg: &PanelModelConfig) -> Self {
        let d = cfg.d_model;
        Self {
            n_heads: cfg.n_heads,
            head_dim: d / cfg.n_heads,
            n_factors: cfg.n_latent_factors,
            factor_queries: path.var(
                "factor_queries",
                &[1, cfg.n_latent_factors, d],
                nn::Init::Randn {
                    mean: 0.0,
                    stdev: (d as f64).powf(-0.5),
                },
            ),
            fq_proj: linear_no_bias(&path / "fq", d, d),
            fkv_proj: linear_no_bias(&path / "fkv", d, 2 * d),
            factor_out: linear_no_bias(&path / "fout", d, d),
            q_proj: linear_no_bias(&path / "q", d, d),
            kv_proj: linear_no_bias(&path / "kv", d, 2 * d),
            o_proj: linear_no_bias(&path / "o", d, d),
            contrast_gate: linear_no_bias(&path / "contrast", 2 * d, d),
            ffn: FusedFfn::new(&path / "ffn", d, cfg.ffn_hidden, cfg.dropout),
            dropout: cfg.dropout,
        }
    }

    fn forward(&self, x: &Tensor, stock_mask: &Tensor, train: bool) -> Tensor {
        // x: [B, N, D], stock_mask: [B, N] bool
        let sz = x.size();
        let (b, n, d) = (sz[0], sz[1], sz[2]);
        let kind = x.kind();
        let m_f = stock_mask.unsqueeze(-1).to_kind(kind);
        let denom = m_f.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0).to_kind(kind);

        // Explicit cross-sectional mean contrast residual
        let h0 = rms_norm(x);
        let cs_mean = (&h0 * &m_f).sum_dim_intlist([1i64].as_slice(), true, Kind::Float).to_kind(kind) / denom;
        let contrast = Tensor::cat(&[&h0 - &cs_mean, cs_mean.expand_as(&h0)], -1);
        let x = x + linear_bf16(&contrast, &self.contrast_gate).dropout(self.dropout, train);

        // Step 1: Extract M latent contemporaneous market/sector/style factors via cross-attention
        let h = rms_norm(&x);
        let fq = linear_bf16(&self.factor_queries.to_kind(kind).expand([b, self.n_factors, d], false), &self.fq_proj)
            .reshape([b, self.n_factors, self.n_heads, self.head_dim]);
        let fkv = linear_bf16(&h, &self.fkv_proj)
            .reshape([b, n, 2, self.n_heads, self.head_dim])
            .unbind(2);
        let fq = rms_norm(&fq).transpose(1, 2);
        let fk = rms_norm(&fkv[0]).transpose(1, 2);
        let fv = fkv[1].transpose(1, 2);
        let attn_mask_n = stock_mask.unsqueeze(1).unsqueeze(2); // [B, 1, 1, N]
        // Use explicit additive bias mask (0 for keep, -1e4 for masked) so Flash/MemEff SDPA works uniformly
        let mask_bias_n = Tensor::zeros([b, 1, 1, n], (kind, x.device()))
            .masked_fill(&attn_mask_n.logical_not(), -1e4);
        let factors = Tensor::scaled_dot_product_attention(&fq, &fk, &fv, Some(&mask_bias_n), 0.0, false, None, false)
            .transpose(1, 2)
            .contiguous()
            .reshape([b, self.n_factors, d]);
        let factors = linear_bf16(&factors, &self.factor_out);

        // Step 2: Every stock attends jointly over [peers, latent factors]
        let kv_src = Tensor::cat(&[&h, &rms_norm(&factors)], 1); // [B, N+M, D]
        let q = rms_norm(&linear_bf16(&h, &self.q_proj).reshape([b, n, self.n_heads, self.head_dim])).transpose(1, 2);
        let kv = linear_bf16(&kv_src, &self.kv_proj)
            .reshape([b, n + self.n_factors, 2, self.n_heads, self.head_dim])
            .unbind(2);
        let k = rms_norm(&kv[0]).transpose(1, 2);
        let v = kv[1].transpose(1, 2);
        let fac_mask = Tensor::ones([b, self.n_factors], (Kind::Bool, x.device()));
        let full_mask = Tensor::cat(&[stock_mask, &fac_mask], 1).unsqueeze(1).unsqueeze(2);
        let mask_bias_full = Tensor::zeros([b, 1, 1, n + self.n_factors], (kind, x.device()))
            .masked_fill(&full_mask.logical_not(), -1e4);
        let drop_p = if train { self.dropout } else { 0.0 };
        let peer_out = Tensor::scaled_dot_product_attention(&q, &k, &v, Some(&mask_bias_full), drop_p, false, None, false)
            .transpose(1, 2)
            .contiguous()
            .reshape([b, n, d]);
        let x = x + linear_bf16(&peer_out, &self.o_proj).dropout(self.dropout, train);
        let x = &x + self.ffn.forward(&rms_norm(&x), train).dropout(self.dropout, train);
        x * m_f
    }
}

fn causal_dilated_dw_conv(ht: &Tensor, w: &Tensor, k: i64, dilation: i64) -> Tensor {
    // ht: [BN, L, D], w: [K, 1, 1, D] -> zero MIOpen / zero unfold scatter!
    let l = ht.size()[1];
    let kind = ht.kind();
    let wk = w.to_kind(kind);
    let pad = (k - 1) * dilation;
    let mut acc = ht * wk.select(0, 0);
    let padded = ht.constant_pad_nd([0, 0, pad, 0]);
    for j in 1..k {
        let start = pad - j * dilation;
        acc = acc + padded.narrow(1, start, l) * wk.select(0, j);
    }
    acc
}

/// Exponentially dilated causal TCN block (zero quadratic attention, 127d receptive field across 6 layers).
struct DilatedTcnBlock {
    dilation: i64,
    dw_w: Tensor,
    pw_up: nn::Linear,
    pw_down: nn::Linear,
    res_scale: Tensor,
    dropout: f64,
}

impl DilatedTcnBlock {
    fn new(path: nn::Path, cfg: &PanelModelConfig, dilation: i64) -> Self {
        let d = cfg.d_model;
        Self {
            dilation,
            dw_w: path.var(
                "dw_w",
                &[3, 1, 1, d],
                nn::Init::Randn {
                    mean: 0.0,
                    stdev: (3.0f64).powf(-0.5),
                },
            ),
            pw_up: linear_no_bias(&path / "pw_up", d, cfg.ffn_hidden),
            pw_down: linear_zero(&path / "pw_down", cfg.ffn_hidden, d, false),
            res_scale: path.var("res_scale", &[1], nn::Init::Const(1.0)),
            dropout: cfg.dropout,
        }
    }

    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let h = rms_norm(x);
        let c = causal_dilated_dw_conv(&h, &self.dw_w, 3, self.dilation);
        let up = linear_bf16(&rms_norm(&c), &self.pw_up);
        let act = fused_kernels::relu_square(&up).dropout(self.dropout, train);
        x * self.res_scale.to_kind(x.kind()) + linear_bf16(&act, &self.pw_down).dropout(self.dropout, train)
    }
}

/// Scale-invariant O(N) Cross-Sectional Factor & Sector-Relative Residual block.
///
/// 100% invariant to cross-section size N (train N=256 vs val N=1460) — no N×N softmax entropy
/// collapse, zero stock-pair memorization, and zero-initialized residual gates so training starts
/// bit-identical to SingleTicker and only opens where real contemporaneous factor structure helps.
struct FactorCrossBlock {
    n_sectors: i64,
    fac_gate: nn::Linear,
    fac_val: nn::Linear,
    mix: nn::Linear,
    ffn: FusedFfn,
    ffn_gate: Tensor,
    dropout: f64,
}

impl FactorCrossBlock {
    fn new(path: nn::Path, cfg: &PanelModelConfig) -> Self {
        let d = cfg.d_model;
        let m = cfg.n_latent_factors.max(4);
        Self {
            n_sectors: cfg.n_sectors,
            fac_gate: linear_no_bias(&path / "fac_gate", d, m),
            fac_val: linear_no_bias(&path / "fac_val", d, d),
            mix: linear_zero(&path / "mix", 3 * d, d, false),
            ffn: FusedFfn::new(&path / "ffn", d, cfg.ffn_hidden, cfg.dropout),
            ffn_gate: path.var("ffn_gate", &[1], nn::Init::Const(0.0)),
            dropout: cfg.dropout,
        }
    }

    fn forward(&self, x: &Tensor, sector_ids: &Tensor, stock_mask: &Tensor, train: bool) -> Tensor {
        // x: [B, N, D], sector_ids: [B, N], stock_mask: [B, N] bool
        let kind = x.kind();
        let m_f = stock_mask.unsqueeze(-1).to_kind(kind); // [B, N, 1]
        let cnt = m_f
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1.0);

        let h = rms_norm(x);
        let hf = h.to_kind(Kind::Float) * m_f.to_kind(Kind::Float);
        let mu_m = hf.sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let diff_m = (&hf - &mu_m) * m_f.to_kind(Kind::Float);
        let var_m = diff_m.square().sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let z_mkt = (diff_m * (var_m + 1e-4).rsqrt()).clamp(-5.0, 5.0).to_kind(kind);

        // Sector-relative neural embedding residual via pure-GPU one-hot GEMM
        let onehot = sector_ids
            .clamp(0, self.n_sectors - 1)
            .one_hot(self.n_sectors)
            .to_kind(kind)
            * &m_f; // [B, N, S]
        let sec_sum = onehot.transpose(1, 2).bmm(&h); // [B, S, D]
        let sec_cnt = onehot
            .sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
            .clamp_min(1.0)
            .unsqueeze(-1)
            .to_kind(kind); // [B, S, 1]
        let sec_mean = sec_sum / sec_cnt; // [B, S, D]
        let rel_sec = (&h - onehot.bmm(&sec_mean)) * &m_f;

        // Scale-invariant gated latent factor pooling (exact 1/N mean normalization)
        let g = linear_bf16(&h, &self.fac_gate).sigmoid() * &m_f; // [B, N, M]
        let g_sum = g
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1.0)
            .to_kind(kind);
        let g_norm = &g / g_sum; // sums to 1 over N regardless of N!
        let v = linear_bf16(&h, &self.fac_val) * &m_f; // [B, N, D]
        let factors = g_norm.transpose(1, 2).bmm(&v); // [B, M, D]
        let fac_ctx = (g.bmm(&factors) / (self.fac_gate.ws.size()[0] as f64).sqrt()) * &m_f;

        let combined = Tensor::cat(&[z_mkt, rel_sec, fac_ctx], -1);
        let x1 = x + linear_bf16(&combined, &self.mix).dropout(self.dropout, train);
        let x2 = &x1 + self.ffn.forward(&rms_norm(&x1), train).dropout(self.dropout, train) * self.ffn_gate.tanh().to_kind(kind);
        x2 * m_f
    }
}

pub struct PanelOutput {
    pub mu_z: Tensor,        // [B, N, H] f32
    pub log_sigma: Tensor,   // [B, N, H] f32
    pub nu: Tensor,          // [B, N, H] f32
    pub pred_log_rv: Tensor, // [B, N, H] f32
    pub pred_mfe: Tensor,    // [B, N, H] f32
    pub pred_mae: Tensor,    // [B, N, H] f32
    pub alpha: Tensor,       // [B, N] f32
}

pub struct MarketPanelNet {
    pub cfg: PanelModelConfig,
    stock_in1: nn::Linear,
    stock_in2: nn::Linear,
    sector_emb: nn::Embedding,
    macro_in1: Option<nn::Linear>,
    macro_in2: Option<nn::Linear>,
    /// Fast causal depthwise conv weights [1, 1, D, K] (avoids slow MIOpen grouped Conv1D).
    conv3_w: Tensor,
    conv7_w: Tensor,
    conv_mix: nn::Linear,
    temporal_blocks: Vec<TemporalBlock>,
    tcn_blocks: Vec<DilatedTcnBlock>,
    pool_proj: nn::Linear,
    cross_blocks: Vec<CrossSectionalBlock>,
    factor_blocks: Vec<FactorCrossBlock>,
    dist_h: nn::Linear,
    dist_o: nn::Linear,
    aux_h: nn::Linear,
    aux_o: nn::Linear,
    alpha_h: nn::Linear,
    alpha_o: nn::Linear,
    rope_cos: Tensor,
    rope_sin: Tensor,
}

impl MarketPanelNet {
    pub fn new(path: &nn::Path, cfg: &PanelModelConfig, device: Device) -> Self {
        let d = cfg.d_model;
        let head_dim = d / cfg.n_heads;
        let rope = RotaryEmbedding::new(cfg.seq_len, head_dim, head_dim, device);
        let (rope_cos, rope_sin) = rope.cached_rotation(
            &Tensor::arange(cfg.seq_len, (Kind::Int64, device)),
            Kind::BFloat16,
        );

        let (macro_in1, macro_in2) = if cfg.use_macro_film {
            (
                Some(nn::linear(path / "macro_in1", cfg.f_macro, d, Default::default())),
                Some(linear_zero(path / "macro_in2", d, 2 * d, true)),
            )
        } else {
            (None, None)
        };

        let conv3_w = path.var(
            "conv3_w",
            &[3, 1, 1, d],
            nn::Init::Randn {
                mean: 0.0,
                stdev: (3.0f64).powf(-0.5),
            },
        );
        let conv7_w = path.var(
            "conv7_w",
            &[7, 1, 1, d],
            nn::Init::Randn {
                mean: 0.0,
                stdev: (7.0f64).powf(-0.5),
            },
        );

        let temporal_blocks = if cfg.arch == PanelArch::MultiScaleTcn {
            Vec::new()
        } else {
            (0..cfg.n_temporal_layers)
                .map(|i| TemporalBlock::new(path / format!("temporal_blocks_{i}"), cfg, i > 0))
                .collect()
        };
        let tcn_blocks = if cfg.arch == PanelArch::MultiScaleTcn {
            let n_tcn = cfg.n_temporal_layers.max(6);
            (0..n_tcn)
                .map(|i| {
                    let dil = 1i64 << (i.min(5)); // 1, 2, 4, 8, 16, 32 -> 127-day causal receptive field
                    DilatedTcnBlock::new(path / format!("temporal_blocks_{i}"), cfg, dil)
                })
                .collect()
        } else {
            Vec::new()
        };
        let cross_blocks = if cfg.arch == PanelArch::Panel {
            (0..cfg.n_cross_layers)
                .map(|i| CrossSectionalBlock::new(path / format!("cross_blocks_{i}"), cfg))
                .collect()
        } else {
            Vec::new()
        };
        let factor_blocks = if matches!(cfg.arch, PanelArch::FactorPanel | PanelArch::MultiScaleTcn) {
            (0..cfg.n_cross_layers)
                .map(|i| FactorCrossBlock::new(path / format!("cross_blocks_{i}"), cfg))
                .collect()
        } else {
            Vec::new()
        };

        let nh = N_HORIZONS as i64;
        Self {
            cfg: cfg.clone(),
            stock_in1: nn::linear(path / "stock_in1", cfg.f_stock, d, Default::default()),
            stock_in2: nn::linear(path / "stock_in2", d, d, Default::default()),
            sector_emb: nn::embedding(path / "sector_emb", cfg.n_sectors, d, Default::default()),
            macro_in1,
            macro_in2,
            conv3_w,
            conv7_w,
            conv_mix: linear_zero(path / "conv_mix", 2 * d, d, false),
            temporal_blocks,
            tcn_blocks,
            pool_proj: linear_no_bias(path / "pool_proj", 3 * d, d),
            cross_blocks,
            factor_blocks,
            dist_h: nn::linear(path / "dist_h", d, d, Default::default()),
            dist_o: linear_zero(path / "dist_o", d, 3 * nh, true),
            aux_h: nn::linear(path / "aux_h", d, d / 2, Default::default()),
            aux_o: linear_zero(path / "aux_o", d / 2, 3 * nh, true),
            alpha_h: nn::linear(path / "alpha_h", d + 3 * nh, d / 2, Default::default()),
            alpha_o: linear_zero(path / "alpha_o", d / 2, 1, true),
            rope_cos,
            rope_sin,
        }
    }

    pub fn forward(
        &self,
        x_stock: &Tensor,    // [B, N, L, F_stock] bf16
        x_macro: &Tensor,    // [B, L, F_macro] bf16
        sector_ids: &Tensor, // [B, N] i64
        stock_mask: &Tensor, // [B, N] bool
        train: bool,
    ) -> PanelOutput {
        let sz = x_stock.size();
        let (b, n, l) = (sz[0], sz[1], sz[2]);
        let d = self.cfg.d_model;
        let kind = x_stock.kind();

        let sec = self.sector_emb.ws.to_kind(kind).index_select(0, &sector_ids.reshape([-1])).reshape([b, n, 1, d]);
        let mut h = linear_bf16(&linear_bf16(x_stock, &self.stock_in1).silu(), &self.stock_in2) + sec;

        if let (Some(m1), Some(m2)) = (&self.macro_in1, &self.macro_in2) {
            let film = linear_bf16(&linear_bf16(x_macro, m1).silu(), m2).chunk(2, -1);
            let gamma = (film[0].tanh() * 0.5 + 1.0).unsqueeze(1);
            let beta = film[1].unsqueeze(1);
            h = h * gamma + beta;
        }

        // Flatten [B*N, L, D] for causal temporal trunk
        let mut ht = h.reshape([b * n, l, d]);
        // Fast causal left-padded depthwise multi-scale conv (zero MIOpen / zero unfold scatter)
        let c3 = causal_dw_conv(&ht, &self.conv3_w, 3);
        let c7 = causal_dw_conv(&ht, &self.conv7_w, 7);
        ht = rms_norm(&(&ht + linear_bf16(&Tensor::cat(&[c3, c7], -1), &self.conv_mix)));

        if !self.temporal_blocks.is_empty() {
            let cos = self.rope_cos.narrow(0, 0, l);
            let sin = self.rope_sin.narrow(0, 0, l);
            let mut v0: Option<Tensor> = None;
            for (idx, blk) in self.temporal_blocks.iter().enumerate() {
                let (next, v_out) = blk.forward(&ht, &cos, &sin, v0.as_ref(), train);
                if idx == 0 {
                    v0 = Some(v_out);
                }
                ht = next;
            }
        } else {
            for blk in &self.tcn_blocks {
                ht = blk.forward(&ht, train);
            }
        }

        // Multi-scale strictly causal temporal pooling at decision date t (index l-1)
        let last_s = ht.select(1, l - 1);
        let w5 = l.min(5);
        let w21 = l.min(21);
        let mean_5 = ht.narrow(1, l - w5, w5).mean_dim([1i64].as_slice(), false, kind);
        let mean_21 = ht.narrow(1, l - w21, w21).mean_dim([1i64].as_slice(), false, kind);
        let mut state = linear_bf16(&Tensor::cat(&[last_s, mean_5, mean_21], -1), &self.pool_proj)
            .reshape([b, n, d])
            * stock_mask.unsqueeze(-1).to_kind(kind);

        for cblk in &self.cross_blocks {
            state = cblk.forward(&state, stock_mask, train);
        }
        for fblk in &self.factor_blocks {
            state = fblk.forward(&state, sector_ids, stock_mask, train);
        }
        let state_f = rms_norm(&state).to_kind(Kind::Float);

        // Heads in FP32 for exact Student-t / QLIKE / ranking stability
        let nh = N_HORIZONS as i64;
        let dist_h = state_f
            .linear(&self.dist_h.ws, self.dist_h.bs.as_ref())
            .silu()
            .dropout(self.cfg.dropout, train);
        let dist_raw = dist_h
            .linear(&self.dist_o.ws, self.dist_o.bs.as_ref())
            .reshape([b, n, nh, 3]);
        let mu_z = dist_raw.select(-1, 0);
        let log_sigma = (dist_raw.select(-1, 1) / 2.5).tanh() * 2.5;
        let nu = (dist_raw.select(-1, 2) - 1.0).sigmoid() * 30.0 + 2.5;

        let aux_h = state_f.linear(&self.aux_h.ws, self.aux_h.bs.as_ref()).silu();
        let aux_raw = aux_h
            .linear(&self.aux_o.ws, self.aux_o.bs.as_ref())
            .reshape([b, n, nh, 3]);
        let pred_log_rv = (aux_raw.select(-1, 0) / 2.5).tanh() * 2.5;
        let pred_mfe = (aux_raw.select(-1, 1) + 0.5).softplus();
        let pred_mae = -(aux_raw.select(-1, 2) + 0.5).softplus();

        let alpha_in = Tensor::cat(
            &[
                &state_f,
                &mu_z.detach(),
                &log_sigma.detach(),
                &pred_log_rv.detach(),
            ],
            -1,
        );
        let alpha_h = alpha_in
            .linear(&self.alpha_h.ws, self.alpha_h.bs.as_ref())
            .silu()
            .dropout(self.cfg.dropout, train);
        let alpha = alpha_h
            .linear(&self.alpha_o.ws, self.alpha_o.bs.as_ref())
            .squeeze_dim(-1);

        PanelOutput {
            mu_z,
            log_sigma,
            nu,
            pred_log_rv,
            pred_mfe,
            pred_mae,
            alpha,
        }
    }
}

/// Beta-corrected Student-t NLL (fat-tail robust + avoids sigma-inflation mean starvation).
pub fn student_t_nll(
    y: &Tensor,
    mu: &Tensor,
    log_sigma: &Tensor,
    nu: &Tensor,
    mask: &Tensor,
    beta_nll: f64,
) -> Tensor {
    let inv_s = (-log_sigma).exp();
    let z = (y - mu) * inv_s;
    let half_nu = nu * 0.5;
    let half_nu1 = (nu + 1.0) * 0.5;
    let mut nll = log_sigma
        + nu.log() * 0.5
        + half_nu.lgamma()
        - half_nu1.lgamma()
        + &half_nu1 * (z.square() / nu).log1p();
    if beta_nll > 0.0 {
        let weight = (log_sigma.detach() * (2.0 * beta_nll)).exp().clamp(0.25, 4.0);
        nll = nll * weight;
    }
    let m = mask.to_kind(Kind::Float);
    (nll * &m).sum(Kind::Float) / m.sum(Kind::Float).clamp_min(1.0)
}

/// Negative masked cross-sectional Pearson correlation along stock dim 1.
pub fn cross_sectional_ic_loss(pred: &Tensor, target: &Tensor, mask: &Tensor) -> Tensor {
    let m = mask.to_kind(Kind::Float);
    let cnt = m.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
    let p_mean = (pred * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
    let y_mean = (target * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
    let pc = (pred - p_mean) * &m;
    let yc = (target - y_mean) * &m;
    let cov = (&pc * &yc).sum_dim_intlist([1i64].as_slice(), false, Kind::Float);
    let p_norm = pc.square().sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let y_norm = yc.square().sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let ic = cov / (p_norm * y_norm);
    let valid_cs = m.sum_dim_intlist([1i64].as_slice(), false, Kind::Float).ge(16.0).to_kind(Kind::Float);
    -(ic * &valid_cs).sum(Kind::Float) / valid_cs.sum(Kind::Float).clamp_min(1.0)
}

/// Intra-sector cross-sectional IC loss (`[B, N, ...]`): subtracts each stock's contemporaneous
/// GICS sector mean from BOTH prediction and target before computing Pearson correlation.
/// Directly aligns trunk gradients with sector-neutral live trading!
pub fn within_sector_ic_loss(
    pred: &Tensor,       // [B, N, H] or [B, N]
    target: &Tensor,     // same shape
    sector_ids: &Tensor, // [B, N] i64
    mask: &Tensor,       // same shape bool
    n_sectors: i64,
) -> Tensor {
    let is_3d = pred.dim() == 3;
    let p = if is_3d { pred.shallow_clone() } else { pred.unsqueeze(-1) };
    let y = if is_3d { target.shallow_clone() } else { target.unsqueeze(-1) };
    let m = (if is_3d { mask.shallow_clone() } else { mask.unsqueeze(-1) }).to_kind(Kind::Float);
    let onehot = sector_ids
        .clamp(0, n_sectors - 1)
        .one_hot(n_sectors)
        .to_kind(Kind::Float); // [B, N, S]
    let oh_t = onehot.transpose(1, 2); // [B, S, N]
    let sec_cnt = oh_t.bmm(&m).clamp_min(1.0); // [B, S, H]
    let p_sec_mean = oh_t.bmm(&(&p * &m)) / &sec_cnt; // [B, S, H]
    let y_sec_mean = oh_t.bmm(&(&y * &m)) / &sec_cnt; // [B, S, H]
    let p_rel = (&p - onehot.bmm(&p_sec_mean)) * &m;
    let y_rel = (&y - onehot.bmm(&y_sec_mean)) * &m;
    let cov = (&p_rel * &y_rel).sum_dim_intlist([1i64].as_slice(), false, Kind::Float);
    let p_norm = p_rel.square().sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let y_norm = y_rel.square().sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let ic = cov / (p_norm * y_norm);
    let valid_cs = m.sum_dim_intlist([1i64].as_slice(), false, Kind::Float).ge(16.0).to_kind(Kind::Float);
    -(ic * &valid_cs).sum(Kind::Float) / valid_cs.sum(Kind::Float).clamp_min(1.0)
}

/// Symmetric top-and-bottom ListNet tail ranking loss along stock dim 1 (`[B, N]`).
pub fn listnet_tail_loss(pred: &Tensor, target: &Tensor, mask: &Tensor, temp: f64) -> Tensor {
    let not_m = mask.logical_not();
    let p_pos = pred.masked_fill(&not_m, -1e4);
    let y_pos = (target / temp).masked_fill(&not_m, -1e4);
    let l_long = -(y_pos.softmax(1, Kind::Float) * p_pos.log_softmax(1, Kind::Float))
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float);

    let p_neg = (-pred).masked_fill(&not_m, -1e4);
    let y_neg = (-target / temp).masked_fill(&not_m, -1e4);
    let l_short = -(y_neg.softmax(1, Kind::Float) * p_neg.log_softmax(1, Kind::Float))
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float);

    let valid_cs = mask
        .to_kind(Kind::Float)
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
        .ge(16.0)
        .to_kind(Kind::Float);
    ((l_long + l_short) * 0.5 * &valid_cs).sum(Kind::Float) / valid_cs.sum(Kind::Float).clamp_min(1.0)
}

/// Strictly proper QLIKE volatility loss on variance ratio `exp(2*(true - pred))`.
pub fn qlike_vol_loss(pred_log_rv: &Tensor, true_log_rv: &Tensor, mask: &Tensor) -> Tensor {
    let diff = (true_log_rv - pred_log_rv).clamp(-4.0, 4.0);
    let qlike = (&diff * 2.0).exp() - &diff * 2.0 - 1.0;
    let m = mask.to_kind(Kind::Float);
    (qlike * &m).sum(Kind::Float) / m.sum(Kind::Float).clamp_min(1.0)
}

/// Differentiable dollar-neutral capped portfolio Sharpe + expected return surrogate.
pub fn differentiable_portfolio_loss(alpha: &Tensor, y_blend: &Tensor, mask: &Tensor) -> Tensor {
    let m = mask.to_kind(Kind::Float);
    let cnt = m.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
    let a_c = (alpha - (alpha * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt) * &m;
    let w_raw = a_c.tanh() * &m;
    let w_c = (&w_raw - (&w_raw * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt) * &m;
    let gross = w_c
        .abs()
        .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
        .clamp_min(1e-4);
    let w = w_c / gross;
    let port_ret = (w * y_blend).sum_dim_intlist([1i64].as_slice(), false, Kind::Float); // [B]
    let mean_r = port_ret.mean(Kind::Float);
    let std_r = (port_ret.var(false) + 1e-6).sqrt();
    -(&mean_r / std_r) - &mean_r * 2.0
}

/// End-to-end turnover-aware cost-net portfolio loss over consecutive-day blocks `[K * block_len, N]`.
///
/// Explicitly differentiates through day-to-day position changes `|w_{t+1} - w_t|` and penalizes
/// churn on BOTH the direct portfolio alpha weights and medium-horizon `mu_z` forecasts (`h=5,10,20`).
pub fn differentiable_turnover_loss(
    alpha: &Tensor,   // [K*M, N]
    mu_z: &Tensor,    // [K*M, N, H]
    y_blend: &Tensor, // [K*M, N]
    mask: &Tensor,    // [K*M, N] bool
    block_len: i64,
    cost_rate_z: f64, // effective cost penalty in z-return units (e.g. 0.08..0.20)
) -> (Tensor, Tensor) {
    let sz = alpha.size();
    let (b, n) = (sz[0], sz[1]);
    let k = b / block_len;
    let m = mask.to_kind(Kind::Float);
    let cnt = m.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
    let a_c = (alpha - (alpha * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt) * &m;
    let w_raw = a_c.tanh() * &m;
    let w_c = (&w_raw - (&w_raw * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt) * &m;
    let gross = w_c
        .abs()
        .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
        .clamp_min(1e-4);
    let w = w_c / gross; // [K*M, N], gross = 1.0

    // Compute smooth realized turnover across consecutive days within each block
    let w_blk = w.reshape([k, block_len, n]);
    let dw = w_blk.narrow(1, 1, block_len - 1) - w_blk.narrow(1, 0, block_len - 1);
    let m_blk = m.reshape([k, block_len, n]);
    let m_pair = m_blk.narrow(1, 1, block_len - 1) * m_blk.narrow(1, 0, block_len - 1);
    let turnover = ((dw.square() + 1e-8).sqrt() * &m_pair)
        .sum_dim_intlist([-1i64].as_slice(), false, Kind::Float); // [K, M-1]

    let ret_blk = (&w * y_blend)
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
        .reshape([k, block_len]);
    // Ex-ante per-day risk normalization (unit-vol z-returns => ex-ante std = ||w_t||_2):
    // eliminates high variance of small-batch Sharpe std estimation!
    let ex_ante_std = (w.square().sum_dim_intlist([1i64].as_slice(), false, Kind::Float) + 1e-6)
        .sqrt()
        .reshape([k, block_len]);
    let net_ret = ret_blk.narrow(1, 1, block_len - 1) - &turnover * cost_rate_z;
    let net_ir = net_ret / ex_ante_std.narrow(1, 1, block_len - 1);
    let net_port_loss = -net_ir.mean(Kind::Float) * 4.0;

    // Soft persistence regularizer on medium/long-horizon forecasts (h=5, 10, 20 -> indices 2,3,4)
    let mu_blk = mu_z.narrow(-1, 2, 3).reshape([k, block_len, n, 3]);
    let dmu = mu_blk.narrow(1, 1, block_len - 1) - mu_blk.narrow(1, 0, block_len - 1);
    let smooth_loss = (dmu.square() * m_pair.unsqueeze(-1)).sum(Kind::Float)
        / (m_pair.sum(Kind::Float).clamp_min(1.0) * 3.0);

    (net_port_loss, smooth_loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(arch: PanelArch) -> PanelModelConfig {
        PanelModelConfig {
            f_stock: 16,
            f_macro: 8,
            n_sectors: 4,
            seq_len: 16,
            d_model: 32,
            n_heads: 4,
            n_temporal_layers: 2,
            n_cross_layers: 1,
            n_latent_factors: 4,
            ffn_hidden: 64,
            dropout: 0.0,
            arch,
            use_macro_film: true,
        }
    }

    #[test]
    fn dilated_causal_conv_is_strictly_causal() {
        let dev = Device::Cpu;
        let x1 = Tensor::randn([2, 16, 8], (Kind::Float, dev));
        // Perturb the very last timestep t=15; all outputs at t < 15 must be bit-identical
        let x2 = Tensor::cat(&[x1.narrow(1, 0, 15), x1.narrow(1, 15, 1) + 100.0], 1);
        let w = Tensor::randn([3, 1, 1, 8], (Kind::Float, dev));
        for dil in [1i64, 2, 4, 8] {
            let y1 = causal_dilated_dw_conv(&x1, &w, 3, dil);
            let y2 = causal_dilated_dw_conv(&x2, &w, 3, dil);
            let max_past_diff = (y1.narrow(1, 0, 15) - y2.narrow(1, 0, 15))
                .abs()
                .max()
                .double_value(&[]);
            assert!(
                max_past_diff < 1e-6,
                "future leak detected in dilated conv (dil={dil}): diff={max_past_diff}"
            );
        }
    }

    #[test]
    fn factor_panel_and_tcn_forward_cpu_finite_and_masked() {
        let dev = Device::Cpu;
        for arch in [PanelArch::FactorPanel, PanelArch::MultiScaleTcn] {
            let cfg = test_cfg(arch);
            let vs = nn::VarStore::new(dev);
            let model = MarketPanelNet::new(&vs.root(), &cfg, dev);
            let x_s = Tensor::randn([2, 20, 16, 16], (Kind::Float, dev));
            let x_m = Tensor::randn([2, 16, 8], (Kind::Float, dev));
            let sec = Tensor::randint(4, [2, 20], (Kind::Int64, dev));
            let mask = Tensor::ones([2, 20], (Kind::Bool, dev));
            let out = model.forward(&x_s, &x_m, &sec, &mask, false);
            assert_eq!(out.mu_z.size(), vec![2, 20, N_HORIZONS as i64]);
            assert_eq!(out.alpha.size(), vec![2, 20]);
            assert!(bool::try_from(out.mu_z.isfinite().all()).unwrap());
            assert!(bool::try_from(out.alpha.isfinite().all()).unwrap());
        }
    }

    #[test]
    fn turnover_loss_penalizes_position_churn() {
        let dev = Device::Cpu;
        let a_static = Tensor::randn([2, 32], (Kind::Float, dev))
            .unsqueeze(1)
            .expand([2, 2, 32], false)
            .reshape([4, 32]);
        let a_flip = Tensor::cat(
            &[
                a_static.narrow(0, 0, 1),
                -&a_static.narrow(0, 0, 1),
                a_static.narrow(0, 2, 1),
                -&a_static.narrow(0, 2, 1),
            ],
            0,
        );
        let mu = Tensor::zeros([4, 32, N_HORIZONS as i64], (Kind::Float, dev));
        let y = Tensor::zeros([4, 32], (Kind::Float, dev));
        let mask = Tensor::ones([4, 32], (Kind::Bool, dev));
        let (loss_static, _) = differentiable_turnover_loss(&a_static, &mu, &y, &mask, 2, 0.15);
        let (loss_flip, _) = differentiable_turnover_loss(&a_flip, &mu, &y, &mask, 2, 0.15);
        assert!(
            loss_flip.double_value(&[]) > loss_static.double_value(&[]),
            "flipping portfolio must incur higher turnover loss"
        );
    }

    #[test]
    fn within_sector_ic_is_invariant_to_sector_level_shifts() {
        let dev = Device::Cpu;
        let pred = Tensor::randn([2, 40, 3], (Kind::Float, dev));
        let target = Tensor::randn([2, 40, 3], (Kind::Float, dev));
        let sector_ids = Tensor::arange(40, (Kind::Int64, dev))
            .remainder(4)
            .unsqueeze(0)
            .expand([2, 40], false);
        let mask = Tensor::ones([2, 40, 3], (Kind::Bool, dev));
        let sector_bias = Tensor::from_slice(&[10.0f32, -25.0, 5.0, 42.0]);
        let shift = sector_bias
            .index_select(0, &sector_ids.reshape([-1]))
            .reshape([2, 40, 1]);
        let l1 = within_sector_ic_loss(&pred, &target, &sector_ids, &mask, 4).double_value(&[]);
        let l2 = within_sector_ic_loss(&(&pred + &shift), &target, &sector_ids, &mask, 4)
            .double_value(&[]);
        assert!(
            (l1 - l2).abs() < 1e-5,
            "within_sector_ic must be invariant to sector shifts: l1={l1}, l2={l2}"
        );
    }
}
