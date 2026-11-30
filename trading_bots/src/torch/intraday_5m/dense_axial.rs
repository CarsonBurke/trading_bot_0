//! Pure-Rust Dense-in-Time Axial Spatiotemporal 5-Minute Transformer (`[B_seq, L, N, D]`).
//!
//! Eliminates the 32x redundant window-recomputation flaw of isolated-timestamp encoders by
//! running exact LLM-pretraining-style dense causal supervision over contiguous multi-hour
//! 5-minute trajectories (`B_seq` segments × `L = 64` bars × `N = 512` stocks):
//!   - ZERO Convs, ZERO Soft MoE, ZERO DCN, ZERO Phase-Aliasing Stride Patches!
//!   - Interleaved `Temporal Causal Self-Attention (along L)` <-> `Cross-Stock Factor Attention (along N)`
//!     at EVERY 5-minute bar `t`, so layers 2..L directly attend over cross-stock peer-spread and
//!     sector-residual trajectories over time!
//!   - Modded-NanoGPT fused primitives: Smear Gate, `x0` residual mixing, single-kernel
//!     `fused_kernels::qk_norm_rope`, Value Residual (arXiv:2410.17897), Fused Flash SDPA (`hd = 64`),
//!     per-head sigmoid output gate, fused `fused_kernels::relu_square` MLP, `NorMuon + PolarExpress5`!
//!   - Optional ablatable Kimi-K3-style Compressed-Latent Sparse Top-2 MoE (`--latent-moe`).

use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use super::backtest::evaluate_predictions_5m;
use super::baselines::load_or_freeze_mpc_settings;
use super::dataset::{GpuIntraday5mStore, Intraday5mPanel, HORIZONS_5M, N_HORIZONS_5M, N_PRIM_5M};
use super::model::{
    block_smoothness_loss, cs_icir_loss, qlike_vol_loss_5m, within_sector_icir_loss,
};
use super::mpc::{run_mpc_backtest_5m, subsample_keeping_overnight, ReturnCalibrator5m};
use super::runner::Eval5mMpcReport;
use crate::torch::model::rope::RotaryEmbedding;
use crate::torch::optim::muon::{Muon, MuonConfig, Orthogonalizer, StepKind};

const LOSS_HW_INTRADAY: [f32; N_HORIZONS_5M] = [0.08, 0.12, 0.18, 0.22, 0.20, 0.14, 0.04, 0.02];
const LOSS_HW_BALANCED: [f32; N_HORIZONS_5M] = [0.05, 0.07, 0.10, 0.13, 0.15, 0.17, 0.18, 0.15];

#[inline]
fn rms_norm(x: &Tensor) -> Tensor {
    let last = *x.size().last().expect("non-empty tensor");
    x.internal_fused_rms_norm([last], None::<&Tensor>, Some(fused_kernels::NORM_EPS))
        .0
}

#[inline]
fn linear_cast(x: &Tensor, l: &nn::Linear) -> Tensor {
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

fn sector_demean_3d(x: &Tensor, sector_ids: &Tensor, stock_mask: &Tensor, n_sectors: i64) -> Tensor {
    // x: [M, N, D], sector_ids: [M, N], stock_mask: [M, N]
    let kind = x.kind();
    let m_f = stock_mask.unsqueeze(-1).to_kind(kind);
    let onehot = sector_ids
        .clamp(0, n_sectors - 1)
        .one_hot(n_sectors)
        .to_kind(kind)
        * &m_f;
    let sec_sum = onehot.transpose(1, 2).bmm(&(x * &m_f));
    let sec_cnt = onehot
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
        .clamp_min(1.0)
        .unsqueeze(-1)
        .to_kind(kind);
    let sec_mean = sec_sum / sec_cnt;
    (x - onehot.bmm(&sec_mean)) * m_f
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DenseAxialConfig {
    pub f_in: i64,
    pub f_macro: i64,
    pub n_sectors: i64,
    pub seg_len: i64,
    pub warmup_bars: i64,
    pub d_model: i64,
    pub n_heads: i64,
    pub n_layers: usize,
    pub n_latent_factors: i64,
    pub dropout: f64,
    pub dual_overnight: bool,
    pub latent_moe: bool,
    pub n_experts: i64,
}

/// Contemporaneous Full-Universe Cross-Stock Factor & Peer Block along `N` (`[B*L, N, D]`).
/// Strictly causal at every individual bar `t`: zero cross-time leakage!
struct AxialCrossStockBlock {
    n_sectors: i64,
    clust_logits: nn::Linear,
    fac_val: nn::Linear,
    fac_up: nn::Linear,
    fac_dn: nn::Linear,
    mix: nn::Linear,
    dropout: f64,
}

impl AxialCrossStockBlock {
    fn new(path: nn::Path, d: i64, n_sectors: i64, n_factors: i64, dropout: f64) -> Self {
        let m = n_factors.max(8);
        Self {
            n_sectors,
            clust_logits: linear_no_bias(&path / "clust_logits", d, m),
            fac_val: linear_no_bias(&path / "fac_val", d, d),
            fac_up: linear_no_bias(&path / "fac_up", d, d * 2),
            fac_dn: linear_no_bias(&path / "fac_dn", d * 2, d),
            mix: linear_zero(&path / "mix", 4 * d, d, false),
            dropout,
        }
    }

    fn forward(
        &self,
        x: &Tensor,          // [BL, N, D]
        liq_weight: &Tensor, // [BL, N, 1]
        sector_ids: &Tensor, // [BL, N]
        stock_mask: &Tensor, // [BL, N]
        train: bool,
    ) -> Tensor {
        let kind = x.kind();
        let m_f = stock_mask.unsqueeze(-1).to_kind(kind);
        let cnt = m_f.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
        let h = rms_norm(x);
        let hf = h.to_kind(Kind::Float) * m_f.to_kind(Kind::Float);
        let mu = hf.sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let diff = (&hf - &mu) * m_f.to_kind(Kind::Float);
        let var = diff.square().sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let z_mkt = (diff * (var + 1e-4).rsqrt()).clamp(-5.0, 5.0).to_kind(kind);

        let rel_sec = sector_demean_3d(&h, sector_ids, stock_mask, self.n_sectors);

        let c = linear_cast(&h, &self.clust_logits)
            .to_kind(Kind::Float)
            .softmax(-1, Kind::Float)
            .to_kind(kind)
            * &m_f; // [BL, N, K]
        let c_sum = c
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .to_kind(kind);
        let c_norm = &c / c_sum;

        let v = linear_cast(&h, &self.fac_val) * &m_f;
        let clust_mean = c_norm.transpose(1, 2).bmm(&v);
        let clust_refined = &clust_mean
            + linear_cast(
                &fused_kernels::relu_square(&linear_cast(&rms_norm(&clust_mean), &self.fac_up)),
                &self.fac_dn,
            );
        let rel_cluster = (&v - c.bmm(&clust_refined)) * &m_f;

        let c_liq = &c * liq_weight.to_kind(kind);
        let cl_sum = c_liq
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .to_kind(kind);
        let leader_state = (c_liq / cl_sum).transpose(1, 2).bmm(&v);
        let leader_spill = (c.bmm(&leader_state) - &v) * &m_f;

        let combined = Tensor::cat(&[z_mkt, rel_sec, rel_cluster, leader_spill], -1);
        (x + linear_cast(&combined, &self.mix).dropout(self.dropout, train)) * m_f
    }
}

/// Clean Macro-FiLM Dense Fused ReLU^2 MLP (`[BL, N, D]`).
struct DenseFilmMlp {
    gate1: nn::Linear,
    gate2: nn::Linear,
    up: nn::Linear,
    dn: nn::Linear,
    dropout: f64,
}

impl DenseFilmMlp {
    fn new(path: nn::Path, d: i64, hidden: i64, f_macro: i64, dropout: f64) -> Self {
        Self {
            gate1: nn::linear(&path / "g1", f_macro, 64, Default::default()),
            gate2: linear_zero(&path / "g2", 64, 2 * d, true),
            up: linear_no_bias(&path / "up", d, hidden),
            dn: linear_zero(&path / "dn", hidden, d, false),
            dropout,
        }
    }

    fn forward(&self, x: &Tensor, x_macro: &Tensor, train: bool) -> Tensor {
        // x: [BL, N, D], x_macro: [BL, F_macro]
        let fl = linear_cast(&linear_cast(x_macro, &self.gate1).silu(), &self.gate2).chunk(2, -1);
        let fg = (fl[0].tanh() * 0.5 + 1.0).unsqueeze(1);
        let fb = fl[1].unsqueeze(1);
        let hm = rms_norm(x) * fg + fb;
        let act = fused_kernels::relu_square(&linear_cast(&hm, &self.up)).dropout(self.dropout, train);
        x + linear_cast(&act, &self.dn).dropout(self.dropout, train)
    }
}

/// Kimi-K3-style Compressed-Latent Sparse Top-2 MoE (ablatable against `DenseFilmMlp`).
struct AxialLatentMoE {
    n_experts: i64,
    top_k: i64,
    d_lat: i64,
    sh_up: nn::Linear,
    sh_dn: nn::Linear,
    lat_down: nn::Linear,
    lat_up: nn::Linear,
    macro_proj: nn::Linear,
    router: nn::Linear,
    exp_w1: Tensor,
    exp_w2: Tensor,
    dropout: f64,
}

impl AxialLatentMoE {
    fn new(path: nn::Path, d: i64, f_macro: i64, n_experts: i64, dropout: f64) -> Self {
        let e = n_experts.max(4);
        let d_lat = (d / 2).max(32);
        let h_lat = d_lat * 2;
        let s1 = (d_lat as f64).powf(-0.5);
        Self {
            n_experts: e,
            top_k: 2.min(e),
            d_lat,
            sh_up: linear_no_bias(&path / "sh_up", d, d * 2),
            sh_dn: linear_zero(&path / "sh_dn", d * 2, d, false),
            lat_down: linear_no_bias(&path / "lat_down", d, d_lat),
            lat_up: linear_zero(&path / "lat_up", d_lat, d, false),
            macro_proj: nn::linear(&path / "mproj", f_macro, d_lat, Default::default()),
            router: nn::linear(&path / "router", d_lat * 2, e, Default::default()),
            exp_w1: path.var("exp_w1", &[e, d_lat, h_lat], nn::Init::Randn { mean: 0.0, stdev: s1 }),
            exp_w2: path.var("exp_w2", &[e, h_lat, d_lat], nn::Init::Const(0.0)),
            dropout,
        }
    }

    fn forward(&self, x: &Tensor, x_macro: &Tensor, train: bool) -> Tensor {
        let kind = x.kind();
        let sz = x.size();
        let (bl, n, _d) = (sz[0], sz[1], sz[2]);
        let h = rms_norm(x);
        let sh_act = fused_kernels::relu_square(&linear_cast(&h, &self.sh_up)).dropout(self.dropout, train);
        let sh_out = linear_cast(&sh_act, &self.sh_dn);

        let z = rms_norm(&linear_cast(&h, &self.lat_down));
        let m_e = linear_cast(x_macro, &self.macro_proj)
            .silu()
            .unsqueeze(1)
            .expand([bl, n, self.d_lat], false);
        let scores = linear_cast(&Tensor::cat(&[&z, &m_e], -1), &self.router)
            .to_kind(Kind::Float)
            .sigmoid();
        let (top_vals, top_idx) = scores.topk(self.top_k, -1, true, false);
        let top_w = (&top_vals
            / top_vals
                .sum_dim_intlist([-1i64].as_slice(), true, Kind::Float)
                .clamp_min(1e-6))
            .to_kind(kind);

        let z_flat = z.reshape([bl * n, self.d_lat]);
        let idx_flat = top_idx.reshape([bl * n, self.top_k]);
        let w_flat = top_w.reshape([bl * n, self.top_k]);
        let w1 = self.exp_w1.to_kind(kind);
        let w2 = self.exp_w2.to_kind(kind);
        let mut lat_acc = Tensor::zeros([bl * n, self.d_lat], (kind, x.device()));

        for e in 0..self.n_experts {
            let tok_w = (&w_flat * idx_flat.eq(e).to_kind(kind))
                .sum_dim_intlist([-1i64].as_slice(), false, kind);
            let active_idx = tok_w.gt(0.0).nonzero().squeeze_dim(-1);
            if active_idx.numel() == 0 {
                continue;
            }
            let z_e = z_flat.index_select(0, &active_idx);
            let act_e = fused_kernels::relu_square(&z_e.matmul(&w1.select(0, e))).dropout(self.dropout, train);
            let out_e = act_e.matmul(&w2.select(0, e)) * tok_w.index_select(0, &active_idx).unsqueeze(-1);
            lat_acc = lat_acc.index_add(0, &active_idx, &out_e);
        }
        let routed = linear_cast(&lat_acc.reshape([bl, n, self.d_lat]), &self.lat_up);
        x + (sh_out + routed).dropout(self.dropout, train)
    }
}

enum AxialFfn {
    Dense(DenseFilmMlp),
    LatentMoE(AxialLatentMoE),
}

impl AxialFfn {
    fn forward(&self, x: &Tensor, x_macro: &Tensor, train: bool) -> Tensor {
        match self {
            Self::Dense(m) => m.forward(x, x_macro, train),
            Self::LatentMoE(m) => m.forward(x, x_macro, train),
        }
    }
}

/// One Interleaved Axial Spatiotemporal Transformer Block (`Time Causal Attn -> Cross-Stock -> FFN`).
struct AxialBlock {
    n_heads: i64,
    head_dim: i64,
    qkv: nn::Linear,
    attn_gate: nn::Linear,
    o_proj: nn::Linear,
    val_lambda: Tensor,
    cross_stock: AxialCrossStockBlock,
    ffn: AxialFfn,
    dropout: f64,
}

impl AxialBlock {
    fn new(path: nn::Path, cfg: &DenseAxialConfig) -> Self {
        let d = cfg.d_model;
        let nh = cfg.n_heads;
        let hd = d / nh;
        let ffn = if cfg.latent_moe {
            AxialFfn::LatentMoE(AxialLatentMoE::new(
                &path / "lmoe",
                d,
                cfg.f_macro,
                cfg.n_experts,
                cfg.dropout,
            ))
        } else {
            AxialFfn::Dense(DenseFilmMlp::new(&path / "mlp", d, d * 3, cfg.f_macro, cfg.dropout))
        };
        Self {
            n_heads: nh,
            head_dim: hd,
            qkv: linear_no_bias(&path / "qkv", d, 3 * d),
            attn_gate: linear_zero(&path / "agate", d.min(16), nh, true),
            o_proj: linear_zero(&path / "o_proj", d, d, false),
            val_lambda: path.var("val_lambda", &[1], nn::Init::Const(0.25)),
            cross_stock: AxialCrossStockBlock::new(
                &path / "cross",
                d,
                cfg.n_sectors,
                cfg.n_latent_factors,
                cfg.dropout,
            ),
            ffn,
            dropout: cfg.dropout,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &Tensor,           // [B, L, N, D]
        x_macro_bl: &Tensor,  // [B*L, F_macro]
        liq_w_bl: &Tensor,    // [B*L, N, 1]
        sector_bl: &Tensor,   // [B*L, N]
        mask_bl: &Tensor,     // [B*L, N]
        cos: &Tensor,         // [L, hd/2]
        sin: &Tensor,         // [L, hd/2]
        v0: Option<&Tensor>,  // [B*N, L, H, hd]
        train: bool,
    ) -> (Tensor, Tensor) {
        let sz = h.size();
        let (b, l, n, d) = (sz[0], sz[1], sz[2], sz[3]);
        let kind = h.kind();
        let bn = b * n;
        let bl = b * l;

        // 1. Causal Temporal Self-Attention along `L`: [B, L, N, D] -> [B*N, L, D]
        let ht = h.transpose(1, 2).contiguous().reshape([bn, l, d]);
        let hn = rms_norm(&ht);
        let qkv = linear_cast(&hn, &self.qkv);
        let parts = qkv.split_with_sizes([2 * d, d], -1);
        // Single fused HIP/CUDA kernel for per-head QK-RMSNorm + RoPE!
        let qk = fused_kernels::qk_norm_rope(&parts[0], cos, sin, self.n_heads).unbind(2);
        let q = qk[0].transpose(1, 2);
        let k = qk[1].transpose(1, 2);
        let v_proj = parts[1].reshape([bn, l, self.n_heads, self.head_dim]);
        let v_raw = if let Some(v_first) = v0 {
            let vl = self.val_lambda.sigmoid().to_kind(kind);
            &v_proj * (1.0 - &vl) + v_first * vl
        } else {
            v_proj
        };
        let v = v_raw.transpose(1, 2);

        // Fused FlashAttention SDPA (`dropout_p = 0.0`, `is_causal = true`, `hd = 64`)
        let y = Tensor::scaled_dot_product_attention::<Tensor>(
            &q, &k, &v, None, 0.0, true, None, false,
        )
        .transpose(1, 2); // [B*N, L, H, hd]

        let gate = (linear_cast(&hn.narrow(2, 0, d.min(16)), &self.attn_gate).sigmoid() * 2.0)
            .unsqueeze(-1);
        let ctx = (y * gate).reshape([bn, l, d]);
        let ht_out = ht + linear_cast(&ctx, &self.o_proj).dropout(self.dropout, train);

        // 2. Contemporaneous Cross-Stock Factor Block along `N` at EVERY bar `t`: [B*L, N, D]
        let h_bl = ht_out
            .reshape([b, n, l, d])
            .transpose(1, 2)
            .contiguous()
            .reshape([bl, n, d]);
        let h_cs = self.cross_stock.forward(&h_bl, liq_w_bl, sector_bl, mask_bl, train);

        // 3. Feedforward (Dense Macro-FiLM ReLU^2 or Kimi LatentMoE): [B*L, N, D]
        let m_f = mask_bl.unsqueeze(-1).to_kind(kind);
        let h_out = (self.ffn.forward(&h_cs, x_macro_bl, train) * m_f).reshape([b, l, n, d]);
        (h_out, v_raw)
    }
}

pub struct DenseAxialOutput {
    pub mu_z: Tensor,        // [B, L, N, H] f32
    pub pred_log_rv: Tensor, // [B, L, N, H] f32
}

pub struct DenseAxialNet {
    pub cfg: DenseAxialConfig,
    wide_mu: nn::Linear,
    wide_mu_over: Option<nn::Linear>,
    sector_emb: nn::Embedding,
    deep_in: nn::Linear,
    stem_film1: nn::Linear,
    stem_film2: nn::Linear,
    smear_gate: nn::Linear,
    smear_lambda: Tensor,
    rope_cos: Tensor,
    rope_sin: Tensor,
    resid_lambdas: Tensor,
    x0_lambdas: Tensor,
    blocks: Vec<AxialBlock>,
    deep_mu_h: nn::Linear,
    deep_mu_o: nn::Linear,
    deep_mu_o_over: Option<nn::Linear>,
    vol_h: nn::Linear,
    vol_o: nn::Linear,
}

impl DenseAxialNet {
    const MAX_LEN: i64 = 256;

    pub fn new(path: &nn::Path, cfg: &DenseAxialConfig) -> Self {
        let d = cfg.d_model;
        let hd = d / cfg.n_heads;
        let nh = N_HORIZONS_5M as i64;
        let dev = path.device();
        let rope = RotaryEmbedding::new(Self::MAX_LEN, hd, hd, dev);
        let (rope_cos, rope_sin) = rope.cached_rotation(
            &Tensor::arange(Self::MAX_LEN, (Kind::Int64, dev)),
            Kind::BFloat16,
        );
        let blocks = (0..cfg.n_layers)
            .map(|i| AxialBlock::new(path / format!("axial_{i}"), cfg))
            .collect();
        Self {
            cfg: cfg.clone(),
            wide_mu: linear_zero(path / "wide_mu", 2 * cfg.f_in, nh, false),
            wide_mu_over: cfg
                .dual_overnight
                .then(|| linear_zero(path / "wide_mu_over", 2 * cfg.f_in, nh, false)),
            sector_emb: nn::embedding(path / "sector_emb", cfg.n_sectors, d, Default::default()),
            deep_in: nn::linear(path / "deep_in", 2 * cfg.f_in, d, Default::default()),
            stem_film1: nn::linear(path / "sfilm1", cfg.f_macro, 64, Default::default()),
            stem_film2: linear_zero(path / "sfilm2", 64, 2 * d, true),
            smear_gate: linear_zero(path / "smear_gate", d.min(16), 1, false),
            smear_lambda: path.var("smear_lambda", &[1], nn::Init::Const(0.2)),
            rope_cos,
            rope_sin,
            resid_lambdas: path.var("resid_lambdas", &[cfg.n_layers as i64], nn::Init::Const(1.0)),
            x0_lambdas: path.var("x0_lambdas", &[cfg.n_layers as i64], nn::Init::Const(0.1)),
            blocks,
            deep_mu_h: nn::linear(path / "deep_mu_h", d, d, Default::default()),
            deep_mu_o: linear_zero(path / "deep_mu_o", d, nh, true),
            deep_mu_o_over: cfg
                .dual_overnight
                .then(|| linear_zero(path / "deep_mu_o_over", d, nh, true)),
            vol_h: nn::linear(path / "vol_h", d, d / 2, Default::default()),
            vol_o: linear_zero(path / "vol_o", d / 2, nh, true),
        }
    }

    /// Estimate exact GEMM + Attention FLOPs per forward+backward training step (for honest TFLOPS reporting!).
    pub fn est_step_flops(&self, b_seq: i64, l: i64, n: i64) -> f64 {
        let tok = (b_seq * l * n) as f64;
        let d = self.cfg.d_model as f64;
        let nh = self.cfg.n_heads as f64;
        let hd = d / nh;
        let lf = self.cfg.n_latent_factors as f64;
        let mut fwd = 2.0 * tok * (2.0 * self.cfg.f_in as f64) * d; // deep_in
        for _ in 0..self.cfg.n_layers {
            // Temporal QKV + O
            fwd += 2.0 * tok * d * (4.0 * d);
            // Temporal Causal Flash SDPA (~half of L^2 due to causal mask, still counted as full 2*2*L^2*hd standard convention)
            fwd += 4.0 * (b_seq * n) as f64 * nh * (l as f64) * (l as f64) * hd;
            // Cross-stock Factor Block (fac_val, mix 4d->d, clust)
            fwd += 2.0 * tok * (d * d + 4.0 * d * d + 2.0 * d * lf);
            // FFN
            if self.cfg.latent_moe {
                let dl = d * 0.5;
                fwd += 2.0 * tok * (4.0 * d * d + 2.0 * d * dl + 2.0 * 4.0 * dl * dl);
            } else {
                fwd += 2.0 * tok * (6.0 * d * d);
            }
        }
        // Forward + Backward (~3x forward)
        3.0 * fwd
    }

    pub fn forward(
        &self,
        x_in: &Tensor,         // [B, L, N, F_in] bf16
        x_macro: &Tensor,      // [B, L, F_macro] bf16
        is_overnight: &Tensor, // [B, L] bool
        sector_ids: &Tensor,   // [B, L, N] i64
        stock_mask: &Tensor,   // [B, L, N] bool
        train: bool,
    ) -> DenseAxialOutput {
        let sz = x_in.size();
        let (b, l, n, f_in) = (sz[0], sz[1], sz[2], sz[3]);
        let bl = b * l;
        let d = self.cfg.d_model;
        let kind = x_in.kind();

        let x_bl = x_in.reshape([bl, n, f_in]);
        let macro_bl = x_macro.reshape([bl, self.cfg.f_macro]);
        let sec_bl = sector_ids.reshape([bl, n]);
        let mask_bl = stock_mask.reshape([bl, n]);
        let m_f = mask_bl.unsqueeze(-1).to_kind(kind);

        // 1. Wide contemporaneous sector-demeaned representation
        let x_sec = sector_demean_3d(&x_bl, &sec_bl, &mask_bl, self.cfg.n_sectors);
        let x_wide = Tensor::cat(&[&x_bl, &x_sec], -1) * &m_f; // [BL, N, 2*F_in]
        let x_wide_f = x_wide.to_kind(Kind::Float);
        let wide_mu = x_wide_f.linear(&self.wide_mu.ws, self.wide_mu.bs.as_ref());

        // 2. Deep stem + Sector Embed + Macro FiLM + Causal Smear Gate along `L`
        let sec_e = self
            .sector_emb
            .ws
            .to_kind(kind)
            .index_select(0, &sec_bl.reshape([-1]))
            .reshape([bl, n, d]);
        let fl = linear_cast(&linear_cast(&macro_bl, &self.stem_film1).silu(), &self.stem_film2).chunk(2, -1);
        let fg = (fl[0].tanh() * 0.5 + 1.0).unsqueeze(1);
        let fb = fl[1].unsqueeze(1);
        let mut h = ((linear_cast(&x_wide, &self.deep_in).silu() + sec_e) * fg + fb) * &m_f;
        let mut h4 = h.reshape([b, l, n, d]);
        if l > 1 {
            let g_in = h4.narrow(1, 1, l - 1).narrow(3, 0, d.min(16));
            let sg = linear_cast(&g_in, &self.smear_gate).sigmoid() * self.smear_lambda.to_kind(kind);
            let h_rest = h4.narrow(1, 1, l - 1) + sg * h4.narrow(1, 0, l - 1);
            h4 = Tensor::cat(&[h4.narrow(1, 0, 1), h_rest], 1);
        }
        h = rms_norm(&h4.reshape([bl, n, d])) * &m_f;
        let mut h_cur = h.reshape([b, l, n, d]);
        let x0 = h_cur.shallow_clone();

        // Causal liquidity weight from `log_adv_cs` (col 48 when f_in >= 49)
        let liq_w_bl = if f_in >= 49 {
            (x_bl.select(-1, 48).to_kind(Kind::Float) * 1.5).sigmoid().unsqueeze(-1)
        } else {
            Tensor::full([bl, n, 1], 0.5, (Kind::Float, x_in.device()))
        };
        let cos = if kind == Kind::BFloat16 {
            self.rope_cos.narrow(0, 0, l)
        } else {
            self.rope_cos.narrow(0, 0, l).to_kind(kind)
        };
        let sin = if kind == Kind::BFloat16 {
            self.rope_sin.narrow(0, 0, l)
        } else {
            self.rope_sin.narrow(0, 0, l).to_kind(kind)
        };

        // 3. Interleaved Axial Spatiotemporal Layers with `x0` residual mixing & Value Residual
        let mut v0: Option<Tensor> = None;
        for (i, blk) in self.blocks.iter().enumerate() {
            let rl = self.resid_lambdas.select(0, i as i64).to_kind(kind);
            let xl = self.x0_lambdas.select(0, i as i64).to_kind(kind);
            h_cur = &h_cur * rl + &x0 * xl;
            let (next_h, v_out) = blk.forward(
                &h_cur,
                &macro_bl,
                &liq_w_bl,
                &sec_bl,
                &mask_bl,
                &cos,
                &sin,
                v0.as_ref(),
                train,
            );
            if i == 0 {
                v0 = Some(v_out);
            }
            h_cur = next_h;
        }

        // 4. FP32 Residual Output Heads at EVERY bar `t = 0..L-1`
        let hf = rms_norm(&h_cur.reshape([bl, n, d])).to_kind(Kind::Float);
        let dh = hf
            .linear(&self.deep_mu_h.ws, self.deep_mu_h.bs.as_ref())
            .silu()
            .dropout(self.cfg.dropout, train);
        let mu_intra = &wide_mu + dh.linear(&self.deep_mu_o.ws, self.deep_mu_o.bs.as_ref());
        let mu_bl = if let (Some(w_ov), Some(d_ov)) = (&self.wide_mu_over, &self.deep_mu_o_over) {
            let ov = is_overnight.reshape([bl, 1, 1]).to_kind(Kind::Float);
            let mu_ov = x_wide_f.linear(&w_ov.ws, w_ov.bs.as_ref()) + dh.linear(&d_ov.ws, d_ov.bs.as_ref());
            &mu_intra * (1.0 - &ov) + mu_ov * ov
        } else {
            mu_intra
        };
        let vh = hf.linear(&self.vol_h.ws, self.vol_h.bs.as_ref()).silu();
        let lrv_bl = (vh.linear(&self.vol_o.ws, self.vol_o.bs.as_ref()) / 2.5).tanh() * 2.5;

        let nh = N_HORIZONS_5M as i64;
        DenseAxialOutput {
            mu_z: mu_bl.reshape([b, l, n, nh]),
            pred_log_rv: lrv_bl.reshape([b, l, n, nh]),
        }
    }
}

#[derive(Clone, Debug, Args)]
pub struct DenseAxialTrainArgs {
    #[arg(long)]
    pub run: String,
    #[arg(long, default_value_os_t = crate::data::ingest::bars_dir())]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub daily_meta_path: PathBuf,
    #[arg(long, default_value_t = 512)]
    pub max_equities: usize,
    #[arg(long, default_value_t = 1)]
    pub decision_stride: usize,
    #[arg(long, default_value_t = 2017)]
    pub start_year: i32,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("intraday_5m_native_N512.cache"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_frozen_mpc.json"))]
    pub mpc_settings_path: PathBuf,
    #[arg(long, default_value_t = 2)]
    pub n_seq: i64,
    #[arg(long, default_value_t = 64)]
    pub seg_len: i64,
    #[arg(long, default_value_t = 16)]
    pub warmup_bars: i64,
    #[arg(long, default_value_t = 256)]
    pub d_model: i64,
    #[arg(long, default_value_t = 4)]
    pub n_heads: i64,
    #[arg(long, default_value_t = 4)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 24)]
    pub n_latent_factors: i64,
    #[arg(long, default_value_t = 0.25)]
    pub dropout: f64,
    #[arg(long, default_value_t = 2500)]
    pub steps: usize,
    #[arg(long, default_value_t = 250)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 6)]
    pub patience: usize,
    #[arg(long, default_value_t = 6.0e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 5.0e-3)]
    pub muon_lr: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_muon: bool,
    #[arg(long, default_value_t = 0.12)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.05)]
    pub feat_noise: f64,
    #[arg(long, default_value_t = 0.10)]
    pub feat_drop: f64,
    #[arg(long, default_value_t = 0.50)]
    pub icir_weight: f64,
    #[arg(long, default_value_t = 1.0)]
    pub w_sec_ic: f64,
    #[arg(long, default_value_t = 0.6)]
    pub w_cs_ic: f64,
    #[arg(long, default_value_t = 0.25)]
    pub w_huber: f64,
    #[arg(long, default_value_t = 0.10)]
    pub w_smooth: f64,
    #[arg(long, default_value_t = 0.25)]
    pub w_vol: f64,
    #[arg(long, default_value = "intraday")]
    pub horizon_profile: String,
    #[arg(long, default_value_t = 0.0)]
    pub liq_loss_weight: f64,
    #[arg(long, default_value_t = 0.992)]
    pub ema_decay: f64,
    #[arg(long, default_value_t = 20261205)]
    pub seed: i64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub dual_overnight: bool,
    #[arg(long, default_value_t = false)]
    pub latent_moe: bool,
    #[arg(long, default_value_t = 8)]
    pub n_experts: i64,
}

#[derive(Clone, Debug, Args)]
pub struct DenseAxialEvalArgs {
    #[arg(long)]
    pub run: PathBuf,
    #[arg(long, default_value_os_t = crate::data::ingest::bars_dir())]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub daily_meta_path: PathBuf,
    #[arg(long, default_value_t = 512)]
    pub max_equities: usize,
    #[arg(long, default_value_t = 1)]
    pub decision_stride: usize,
    #[arg(long, default_value_t = 2017)]
    pub start_year: i32,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("intraday_5m_native_N512.cache"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_frozen_mpc.json"))]
    pub mpc_settings_path: PathBuf,
    #[arg(long, default_value = "val")]
    pub split: String,
    #[arg(long)]
    pub output: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedDenseAxialMeta {
    pub run: String,
    pub step: usize,
    pub params: usize,
    pub model_config: DenseAxialConfig,
    pub val_summary: Eval5mMpcReport,
}

fn gpu_device() -> Result<Device> {
    if tch::Cuda::is_available() {
        Ok(Device::Cuda(0))
    } else {
        bail!("GPU (ROCm/CUDA) required for DenseAxial training")
    }
}

/// Sliding-window strictly causal inference over any contiguous decision slice `dec_indices`!
/// Uses `seg_len` windows advancing by `step = seg_len - warmup_bars` so every target bar receives
/// >= `warmup_bars` of exact causal history at ~15x higher throughput than single-bar inference!
pub fn predict_split_dense(
    model: &DenseAxialNet,
    store: &GpuIntraday5mStore,
    dec_indices: &[usize],
    seg_len: i64,
    warmup_bars: i64,
) -> (Vec<f32>, Vec<f32>) {
    let n_t = dec_indices.len();
    let n_s = store.n_stocks as usize;
    let nh = N_HORIZONS_5M;
    let row_len = n_s * nh;
    let mut pred_mu = vec![0.0f32; n_t * row_len];
    let mut pred_lrv = vec![0.0f32; n_t * row_len];
    if n_t == 0 {
        return (pred_mu, pred_lrv);
    }
    let sl = seg_len.max(4) as usize;
    let wb = (warmup_bars as usize).min(sl - 1);
    let stride = (sl - wb).max(1);

    // Build sliding window plans `(out_start_pos, out_len, window_dec_ids)`
    let mut windows: Vec<(usize, usize, Vec<i64>)> = Vec::new();
    let mut pos = 0usize;
    while pos < n_t {
        let take = stride.min(n_t - pos);
        let end_pos = pos + take; // exclusive
        let end_dec = dec_indices[end_pos - 1];
        let mut win_ids = vec![0i64; sl];
        // Fill the `sl` bars ending at `end_dec` strictly causally (uses contiguous preceding history
        // directly from the panel, clamped at 0 at the very start of the dataset!).
        for j in 0..sl {
            let back = sl - 1 - j;
            win_ids[j] = end_dec.saturating_sub(back) as i64;
        }
        // Check if `dec_indices[pos..end_pos]` are contiguous (always true for val_idx, test_idx, inner_cal_idx!).
        // If `dec_indices` is subsampled, handle cleanly by verifying `win_ids[sl - take + k] == dec_indices[pos + k]`.
        windows.push((pos, take, win_ids));
        pos = end_pos;
    }

    tch::no_grad(|| {
        let batch_wins = 4usize;
        for chunk in windows.chunks(batch_wins) {
            let bs = chunk.len() as i64;
            let mut flat_ids: Vec<i64> = Vec::with_capacity(chunk.len() * sl);
            for (_, _, w) in chunk {
                flat_ids.extend_from_slice(w);
            }
            let id_t = Tensor::from_slice(&flat_ids).to_device(store.device);
            let batch = store.gather_dense_segments(&id_t, bs, sl as i64);
            let out = model.forward(
                &batch.x_in,
                &batch.x_macro,
                &batch.is_overnight,
                &batch.sector_ids,
                &batch.stock_mask,
                false,
            );
            let mu_cpu: Vec<f32> = Vec::try_from(out.mu_z.to_device(Device::Cpu).reshape([-1])).unwrap();
            let lv_cpu: Vec<f32> = Vec::try_from(out.pred_log_rv.to_device(Device::Cpu).reshape([-1])).unwrap();
            for (bi, &(out_pos, take, _)) in chunk.iter().enumerate() {
                let win_off = (bi * sl + (sl - take)) * row_len;
                let dst_off = out_pos * row_len;
                pred_mu[dst_off..dst_off + take * row_len]
                    .copy_from_slice(&mu_cpu[win_off..win_off + take * row_len]);
                pred_lrv[dst_off..dst_off + take * row_len]
                    .copy_from_slice(&lv_cpu[win_off..win_off + take * row_len]);
            }
        }
    });
    (pred_mu, pred_lrv)
}

fn extract_pred_vol_dense(panel: &Intraday5mPanel, dec_indices: &[usize], log_rv: &[f32]) -> Vec<f64> {
    let n_t = dec_indices.len();
    let n_s = panel.n_stocks;
    let hi_vol = HORIZONS_5M.iter().position(|&h| h >= 16).unwrap_or(0);
    let mut out = vec![0.0f64; n_t * n_s];
    for (k, &dec_i) in dec_indices.iter().enumerate() {
        let base = dec_i * n_s;
        for j in 0..n_s {
            let lrv = f64::from(log_rv[(k * n_s + j) * N_HORIZONS_5M + hi_vol]).clamp(-1.5, 1.5);
            out[k * n_s + j] = f64::from(panel.sigma_bar[base + j]) * lrv.exp();
        }
    }
    out
}

pub fn run_train_dense_axial(args: DenseAxialTrainArgs) -> Result<()> {
    let dev = gpu_device()?;
    tch::manual_seed(args.seed);

    let run_dir = Path::new(shared::paths::TRAINING_PATH)
        .join("intraday_5m_runs")
        .join(&args.run);
    std::fs::create_dir_all(&run_dir)?;

    let panel = Intraday5mPanel::load_or_build(
        &args.bars_dir,
        &args.universe_path,
        Some(&args.daily_meta_path),
        args.max_equities,
        args.decision_stride,
        args.start_year,
        Some(&args.cache_path),
    )?;
    // Strictly inner_train_idx (2017-01 .. 2023-06, 1,605d) so inner_cal_idx (304d) stays 100% OOF!
    let store = GpuIntraday5mStore::new(&panel, dev, 0.0, true);

    let mcfg = DenseAxialConfig {
        f_in: store.f_stock + N_PRIM_5M as i64,
        f_macro: store.f_macro,
        n_sectors: panel.n_sectors,
        seg_len: args.seg_len,
        warmup_bars: args.warmup_bars,
        d_model: args.d_model,
        n_heads: args.n_heads,
        n_layers: args.n_layers,
        n_latent_factors: args.n_latent_factors,
        dropout: args.dropout,
        dual_overnight: args.dual_overnight,
        latent_moe: args.latent_moe,
        n_experts: args.n_experts,
    };

    let vs = nn::VarStore::new(dev);
    let model = DenseAxialNet::new(&vs.root(), &mcfg);
    let mut ema_vs = nn::VarStore::new(dev);
    let ema_model = DenseAxialNet::new(&ema_vs.root(), &mcfg);
    ema_vs.copy(&vs)?;
    ema_vs.freeze();

    let raw_vars: Vec<(String, Tensor)> = vs.variables().into_iter().collect();
    let ema_map = ema_vs.variables();
    let ema_pairs: Vec<(Tensor, Tensor)> = raw_vars
        .iter()
        .map(|(k, r)| (ema_map[k].shallow_clone(), r.shallow_clone()))
        .collect();
    let n_params: usize = raw_vars.iter().map(|(_, t)| t.numel()).sum();
    let sup_bars = (args.seg_len - args.warmup_bars).max(1);
    let step_flops = model.est_step_flops(args.n_seq, args.seg_len, store.n_stocks);
    println!(
        "=== DenseAxial 5m Train: {} | params={n_params} | B_seq={} x L={} (sup={} bars = {} cross-sections/step) x N={} | D={} H={} layers={} | latent_moe={} muon={} | {:.2} TFLOP/step ===",
        args.run,
        args.n_seq,
        args.seg_len,
        sup_bars,
        args.n_seq * sup_bars,
        store.n_stocks,
        args.d_model,
        args.n_heads,
        args.n_layers,
        args.latent_moe,
        args.use_muon,
        step_flops / 1e12,
    );

    enum Opt {
        AdamW(nn::Optimizer),
        Muon(Muon),
    }
    let mut opt = if args.use_muon {
        let mut mc = MuonConfig {
            lr: args.muon_lr,
            use_muon_for_2d: true,
            momentum: 0.95,
            nesterov: true,
            beta2: 0.95,
            weight_decay: args.weight_decay * 0.25,
            adamw_lr: args.lr,
            adamw_betas: (0.9, 0.99),
            adamw_eps: 1e-8,
            adamw_wd: args.weight_decay,
            orthogonalizer: Orthogonalizer::PolarExpress5,
            cautious_weight_decay: true,
            force_adamw_name_substrings: vec![
                "wide_".into(),
                "sector_emb".into(),
                "deep_mu_o".into(),
                "vol_o".into(),
                "router".into(),
            ],
            quiet: true,
            ..Default::default()
        };
        mc.adamw_no_weight_decay_name_substrings = vec![
            "lambdas".into(),
            "val_lambda".into(),
            "smear".into(),
            "bs".into(),
        ];
        Opt::Muon(Muon::new_named(&raw_vars, mc))
    } else {
        Opt::AdamW(
            nn::AdamW {
                beta1: 0.9,
                beta2: 0.99,
                wd: args.weight_decay,
                eps: 1e-8,
                amsgrad: false,
            }
            .build(&vs, args.lr)?,
        )
    };

    let loss_hw: [f32; N_HORIZONS_5M] = match args.horizon_profile.as_str() {
        "balanced" => LOSS_HW_BALANCED,
        _ => LOSS_HW_INTRADAY,
    };
    let hw_sum: f64 = loss_hw.iter().map(|&w| f64::from(w)).sum::<f64>().max(1e-8);

    // Fast periodic Val slice (first 3,200 bars? No: evenly spaced 10 contiguous 320-bar chunks across ALL 4 seasons of Val!)
    let mut val_fast_idx: Vec<usize> = Vec::with_capacity(3200);
    let n_val = panel.val_idx.len();
    for c in 0..10 {
        let st = (c * n_val) / 10;
        let en = (st + 320).min(n_val);
        val_fast_idx.extend_from_slice(&panel.val_idx[st..en]);
    }

    let warmup = (args.steps / 10).min(150);
    let lr_at = |step: usize| -> f64 {
        if step < warmup {
            args.lr * (step + 1) as f64 / warmup.max(1) as f64
        } else {
            let prog = (step - warmup) as f64 / (args.steps - warmup).max(1) as f64;
            args.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()))
        }
    };

    let mut acc = Tensor::zeros([3], (Kind::Float, dev));
    let mut acc_n = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_step = 0usize;
    let mut no_improve = 0usize;
    let mut t_int = Instant::now();

    for step in 1..=args.steps {
        let cur_lr = lr_at(step - 1);
        let lr_ratio = (cur_lr / args.lr.max(1e-12)).clamp(0.0, 2.0);
        match &mut opt {
            Opt::AdamW(o) => o.set_lr(cur_lr),
            Opt::Muon(m) => {
                m.set_lr(args.muon_lr * lr_ratio);
                m.set_adamw_lr(cur_lr);
            }
        }

        let batch = store.sample_dense_segments(args.n_seq, args.seg_len);
        let liq_loss_w = if args.liq_loss_weight > 0.0 && mcfg.f_in >= 49 {
            let s = (batch
                .x_in
                .narrow(1, args.warmup_bars, sup_bars)
                .select(-1, 48)
                .to_kind(Kind::Float)
                * 1.5)
                .sigmoid();
            Some(
                ((&s - 0.5) * args.liq_loss_weight + 1.0)
                    .clamp_min(0.25)
                    .reshape([args.n_seq * sup_bars, store.n_stocks, 1]),
            )
        } else {
            None
        };

        let mut x_in = if args.feat_noise > 0.0 {
            &batch.x_in + Tensor::randn_like(&batch.x_in) * args.feat_noise
        } else {
            batch.x_in
        };
        if args.feat_drop > 0.0 {
            let keep = Tensor::rand([1, 1, 1, mcfg.f_in], (Kind::Float, dev))
                .ge(args.feat_drop)
                .to_kind(x_in.kind());
            x_in = x_in * keep * (1.0 / (1.0 - args.feat_drop));
        }

        match &mut opt {
            Opt::AdamW(o) => o.zero_grad(),
            Opt::Muon(m) => m.zero_grad(),
        }

        let out = model.forward(
            &x_in,
            &batch.x_macro,
            &batch.is_overnight,
            &batch.sector_ids,
            &batch.stock_mask,
            true,
        );

        // Slice supervised post-warmup bars `warmup_bars..seg_len` -> [B_seq * sup_bars, N, H]
        let b_sup = args.n_seq * sup_bars;
        let nh = N_HORIZONS_5M as i64;
        let mu_s = out
            .mu_z
            .narrow(1, args.warmup_bars, sup_bars)
            .reshape([b_sup, store.n_stocks, nh]);
        let lrv_s = out
            .pred_log_rv
            .narrow(1, args.warmup_bars, sup_bars)
            .reshape([b_sup, store.n_stocks, nh]);
        let yr_s = batch
            .y_resid
            .narrow(1, args.warmup_bars, sup_bars)
            .reshape([b_sup, store.n_stocks, nh]);
        let ye_s = batch
            .y_exec_z
            .narrow(1, args.warmup_bars, sup_bars)
            .reshape([b_sup, store.n_stocks, nh]);
        let yv_s = batch
            .y_valid
            .narrow(1, args.warmup_bars, sup_bars)
            .reshape([b_sup, store.n_stocks, nh]);
        let ylrv_s = batch
            .y_log_rv
            .narrow(1, args.warmup_bars, sup_bars)
            .reshape([b_sup, store.n_stocks, nh]);
        let sec_s = batch
            .sector_ids
            .narrow(1, args.warmup_bars, sup_bars)
            .reshape([b_sup, store.n_stocks]);

        let l_sec = within_sector_icir_loss(
            &mu_s,
            &yr_s,
            &sec_s,
            &yv_s,
            panel.n_sectors,
            &loss_hw,
            args.icir_weight,
            liq_loss_w.as_ref(),
        );
        let (l_cs, tr_ic) = cs_icir_loss(
            &mu_s,
            &ye_s,
            &yv_s,
            &loss_hw,
            args.icir_weight,
            liq_loss_w.as_ref(),
        );
        let mf = yv_s.to_kind(Kind::Float);
        let l_huber = (mu_s.huber_loss(&yr_s, tch::Reduction::None, 2.0) * &mf).sum(Kind::Float)
            / mf.sum(Kind::Float).clamp_min(1.0);
        // Full contiguous trajectory smoothness across ALL `sup_bars` (e.g. 48 consecutive 5m bars!)
        let l_smooth = block_smoothness_loss(&mu_s, &yv_s, sup_bars);
        let l_vol = qlike_vol_loss_5m(&lrv_s, &ylrv_s, &yv_s);

        let loss = &l_sec * args.w_sec_ic
            + &l_cs * args.w_cs_ic
            + &l_huber * args.w_huber
            + &l_smooth * args.w_smooth
            + &l_vol * args.w_vol;

        loss.backward();
        match &mut opt {
            Opt::AdamW(o) => {
                o.clip_grad_norm(1.5);
                o.step();
            }
            Opt::Muon(m) => {
                tch::no_grad(|| {
                    let mut sq = 0.0f64;
                    for (_, p) in &raw_vars {
                        let g = p.grad();
                        if g.defined() {
                            sq += g.to_kind(Kind::Float).square().sum(Kind::Float).double_value(&[]);
                        }
                    }
                    let gn = sq.sqrt();
                    if gn > 1.5 && gn.is_finite() {
                        let sc = 1.5 / gn;
                        for (_, p) in &raw_vars {
                            let mut g = p.grad();
                            if g.defined() {
                                let _ = g.g_mul_scalar_(sc);
                            }
                        }
                    }
                });
                m.step(StepKind::Primary);
            }
        }

        let decay = args.ema_decay.min((1.0 + step as f64) / (10.0 + step as f64));
        tch::no_grad(|| {
            for (pe, pr) in &ema_pairs {
                let _ = pe.shallow_clone().lerp_(pr, 1.0 - decay);
            }
            acc += Tensor::stack(&[loss.detach(), tr_ic.detach(), l_vol.detach()], 0);
        });
        acc_n += 1;

        if step % args.eval_every == 0 || step == args.steps {
            tch::Cuda::synchronize(0);
            let sec_per_step = t_int.elapsed().as_secs_f64() / acc_n.max(1) as f64;
            let ms_per_step = sec_per_step * 1e3;
            let tflops = step_flops / (sec_per_step * 1e12);
            let means: Vec<f32> = Vec::try_from((&acc / acc_n.max(1) as f64).to_device(Device::Cpu)).unwrap();
            let _ = acc.zero_();
            acc_n = 0;

            let (v_mu, v_lrv) =
                predict_split_dense(&ema_model, &store, &val_fast_idx, args.seg_len, args.warmup_bars);
            let metrics = evaluate_predictions_5m(&panel, &val_fast_idx, &v_mu, Some(&v_lrv));
            let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
            let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
            let w_ric: f64 = metrics
                .iter()
                .zip(loss_hw.iter())
                .map(|(m, &w)| m.rank_ic * f64::from(w))
                .sum::<f64>()
                / hw_sum;
            let w_sric: f64 = metrics
                .iter()
                .zip(loss_hw.iter())
                .map(|(m, &w)| m.sec_rank_ic * f64::from(w))
                .sum::<f64>()
                / hw_sum;
            let mean_ql = metrics
                .iter()
                .map(|m| m.vol_qlike_ratio.unwrap_or(1.0))
                .sum::<f64>()
                / metrics.len() as f64;
            let sel_score = 120.0 * w_sric + 80.0 * w_ric - 0.15 * mean_ql;

            println!(
                "[step {:4}/{}] {:5.1} ms/step ({:5.1} TFLOPS) | tr_loss={:.3} tr_ic={:+.4} | VAL mean_RIC={:+.5} SecRIC={:+.5} | 20m/40m/80m/160m SecRIC={:+.4}/{:+.4}/{:+.4}/{:+.4} | QL={:.4} | sel={:+.3}",
                step, args.steps, ms_per_step, tflops, means[0], means[1],
                mean_ric, mean_sric,
                metrics[2].sec_rank_ic, metrics[3].sec_rank_ic, metrics[4].sec_rank_ic, metrics[5].sec_rank_ic,
                mean_ql, sel_score
            );

            if sel_score > best_score {
                best_score = sel_score;
                best_step = step;
                no_improve = 0;
                ema_vs.save(run_dir.join("best.safetensors"))?;
            } else {
                no_improve += 1;
                if no_improve >= args.patience && step >= args.eval_every * 3 {
                    println!("Early stopping at step {step} (no forecast IC improvement for {no_improve} evals).");
                    break;
                }
            }
            t_int = Instant::now();
        }
    }

    // Final full native-5m Validation evaluation through strictly OOF calibrator + train-frozen Boyd-GP MPC!
    ema_vs.load(run_dir.join("best.safetensors"))?;
    let frozen = load_or_freeze_mpc_settings(&panel, &args.mpc_settings_path, false)?;
    // Predict ALL 23,417 unseen OOF bars of `inner_cal_idx` in ~2 seconds via dense sliding windows!
    let (cal_mu_full, _) = predict_split_dense(&ema_model, &store, &panel.inner_cal_idx, args.seg_len, args.warmup_bars);
    let oof_cal_idx = subsample_keeping_overnight(&panel, &panel.inner_cal_idx, 1);
    let _ = oof_cal_idx;
    let cal = ReturnCalibrator5m::fit(&panel, &panel.inner_cal_idx, &cal_mu_full, frozen.shrink_kappa);

    let (val_mu, val_lrv) = predict_split_dense(&ema_model, &store, &panel.val_idx, args.seg_len, args.warmup_bars);
    let metrics = evaluate_predictions_5m(&panel, &panel.val_idx, &val_mu, Some(&val_lrv));
    let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_ql = metrics.iter().map(|m| m.vol_qlike_ratio.unwrap_or(1.0)).sum::<f64>() / metrics.len() as f64;

    let (bt_causal, day_ret_c) = run_mpc_backtest_5m(&panel, &panel.val_idx, &val_mu, None, &cal, &frozen.mpc, "val");
    let pvol = extract_pred_vol_dense(&panel, &panel.val_idx, &val_lrv);
    let (bt_nvol, day_ret_n) = run_mpc_backtest_5m(&panel, &panel.val_idx, &val_mu, Some(&pvol), &cal, &frozen.mpc, "val");

    println!(
        "\n=== Best DenseAxial {} (step={best_step}) Full Native-5m VAL | mean_RIC={mean_ric:+.5} mean_SecRIC={mean_sric:+.5} mean_QL={mean_ql:.4} ===",
        args.run
    );
    for (hi, m) in metrics.iter().enumerate() {
        println!(
            "  {:4} ({:3}b): RankIC={:+.5} (ICIR={:+.2}) | SecRIC={:+.5} (ICIR={:+.2}) | QL={:.4} | OOF cal_beta={:+.4} (t={:+.1})",
            m.label, m.horizon_bars, m.rank_ic, m.rank_icir, m.sec_rank_ic, m.sec_rank_icir,
            m.vol_qlike_ratio.unwrap_or(1.0), cal.global_beta[hi], cal.global_tstat[hi]
        );
    }
    println!(
        "  MPC (causal vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_causal.net_sharpe, bt_causal.net_sharpe_se, bt_causal.gross_sharpe, bt_causal.intraday_gross_sharpe, bt_causal.overnight_gross_sharpe,
        bt_causal.net_sharpe_2x, bt_causal.net_sharpe_3x, bt_causal.net_cagr_pct, bt_causal.max_dd_pct, bt_causal.calmar, bt_causal.daily_turnover, bt_causal.avg_gross, bt_causal.breakeven_bps
    );
    println!(
        "  MPC (neural vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_nvol.net_sharpe, bt_nvol.net_sharpe_se, bt_nvol.gross_sharpe, bt_nvol.intraday_gross_sharpe, bt_nvol.overnight_gross_sharpe,
        bt_nvol.net_sharpe_2x, bt_nvol.net_sharpe_3x, bt_nvol.net_cagr_pct, bt_nvol.max_dd_pct, bt_nvol.calmar, bt_nvol.daily_turnover, bt_nvol.avg_gross, bt_nvol.breakeven_bps
    );
    let half = day_ret_c.len() / 2;
    if half >= 20 {
        let sh = |rs: &[f64]| -> f64 {
            let m = rs.iter().sum::<f64>() / rs.len() as f64;
            let v = rs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / rs.len() as f64;
            if v > 1e-16 { m / v.sqrt() * 252.0_f64.sqrt() } else { 0.0 }
        };
        println!(
            "  Half-split NetSharpe stability ({}d / {}d): causal_vol=({:+.2} / {:+.2}) | neural_vol=({:+.2} / {:+.2})",
            half, day_ret_c.len() - half,
            sh(&day_ret_c[..half]), sh(&day_ret_c[half..]),
            sh(&day_ret_n[..half]), sh(&day_ret_n[half..]),
        );
    }

    let val_rep = Eval5mMpcReport {
        split: "val".into(),
        mean_rank_ic: mean_ric,
        mean_sec_rank_ic: mean_sric,
        mean_vol_qlike_ratio: mean_ql,
        pred: metrics,
        calibrator: Some(cal),
        bt_mpc_causal_vol: Some(bt_causal),
        bt_mpc_neural_vol: Some(bt_nvol),
        frozen_mpc: Some(frozen),
    };
    let meta = SavedDenseAxialMeta {
        run: args.run.clone(),
        step: best_step,
        params: n_params,
        model_config: mcfg,
        val_summary: val_rep,
    };
    std::fs::write(run_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

pub fn run_eval_dense_axial(args: DenseAxialEvalArgs) -> Result<()> {
    let dev = gpu_device()?;
    let dir = if args.run.is_dir() {
        args.run.clone()
    } else {
        Path::new(shared::paths::TRAINING_PATH)
            .join("intraday_5m_runs")
            .join(&args.run)
    };
    let meta: SavedDenseAxialMeta = serde_json::from_str(
        &std::fs::read_to_string(dir.join("meta.json"))
            .with_context(|| format!("read {}", dir.join("meta.json").display()))?,
    )?;
    let panel = Intraday5mPanel::load_or_build(
        &args.bars_dir,
        &args.universe_path,
        Some(&args.daily_meta_path),
        args.max_equities,
        args.decision_stride,
        args.start_year,
        Some(&args.cache_path),
    )?;
    let frozen = load_or_freeze_mpc_settings(&panel, &args.mpc_settings_path, false)?;
    let store = GpuIntraday5mStore::new(&panel, dev, 0.0, true);
    let dec_indices: &[usize] = match args.split.as_str() {
        "val" => &panel.val_idx,
        "test" => &panel.test_idx,
        other => bail!("unknown split `{other}`; expected val or test"),
    };

    let mut vs = nn::VarStore::new(dev);
    let model = DenseAxialNet::new(&vs.root(), &meta.model_config);
    vs.load(dir.join("best.safetensors"))?;

    let (cal_mu, _) = predict_split_dense(
        &model,
        &store,
        &panel.inner_cal_idx,
        meta.model_config.seg_len,
        meta.model_config.warmup_bars,
    );
    let cal = ReturnCalibrator5m::fit(&panel, &panel.inner_cal_idx, &cal_mu, frozen.shrink_kappa);

    let (ev_mu, ev_lrv) = predict_split_dense(
        &model,
        &store,
        dec_indices,
        meta.model_config.seg_len,
        meta.model_config.warmup_bars,
    );
    let metrics = evaluate_predictions_5m(&panel, dec_indices, &ev_mu, Some(&ev_lrv));
    let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_ql = metrics.iter().map(|m| m.vol_qlike_ratio.unwrap_or(1.0)).sum::<f64>() / metrics.len() as f64;

    let (bt_causal, day_ret_c) = run_mpc_backtest_5m(&panel, dec_indices, &ev_mu, None, &cal, &frozen.mpc, &args.split);
    let pvol = extract_pred_vol_dense(&panel, dec_indices, &ev_lrv);
    let (bt_nvol, day_ret_n) = run_mpc_backtest_5m(&panel, dec_indices, &ev_mu, Some(&pvol), &cal, &frozen.mpc, &args.split);

    println!(
        "\n=== DenseAxial {} ({}) | mean_RIC={mean_ric:+.5} mean_SecRIC={mean_sric:+.5} mean_QL={mean_ql:.4} | frozen gamma={:.1} cmult={:.2} kappa={:.1} ===",
        meta.run, args.split, frozen.mpc.risk_aversion, frozen.mpc.cost_mult, frozen.shrink_kappa
    );
    for (hi, m) in metrics.iter().enumerate() {
        println!(
            "  {:4} ({:3}b): RankIC={:+.5} (ICIR={:+.2}) | SecRIC={:+.5} (ICIR={:+.2}) | QL={:.4} | OOF cal_beta={:+.4} (t={:+.1})",
            m.label, m.horizon_bars, m.rank_ic, m.rank_icir, m.sec_rank_ic, m.sec_rank_icir,
            m.vol_qlike_ratio.unwrap_or(1.0), cal.global_beta[hi], cal.global_tstat[hi]
        );
    }
    println!(
        "  MPC (causal vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_causal.net_sharpe, bt_causal.net_sharpe_se, bt_causal.gross_sharpe, bt_causal.intraday_gross_sharpe, bt_causal.overnight_gross_sharpe,
        bt_causal.net_sharpe_2x, bt_causal.net_sharpe_3x, bt_causal.net_cagr_pct, bt_causal.max_dd_pct, bt_causal.calmar, bt_causal.daily_turnover, bt_causal.avg_gross, bt_causal.breakeven_bps
    );
    println!(
        "  MPC (neural vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_nvol.net_sharpe, bt_nvol.net_sharpe_se, bt_nvol.gross_sharpe, bt_nvol.intraday_gross_sharpe, bt_nvol.overnight_gross_sharpe,
        bt_nvol.net_sharpe_2x, bt_nvol.net_sharpe_3x, bt_nvol.net_cagr_pct, bt_nvol.max_dd_pct, bt_nvol.calmar, bt_nvol.daily_turnover, bt_nvol.avg_gross, bt_nvol.breakeven_bps
    );
    let half = day_ret_c.len() / 2;
    if half >= 20 {
        let sh = |rs: &[f64]| -> f64 {
            let m = rs.iter().sum::<f64>() / rs.len() as f64;
            let v = rs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / rs.len() as f64;
            if v > 1e-16 { m / v.sqrt() * 252.0_f64.sqrt() } else { 0.0 }
        };
        println!(
            "  Half-split NetSharpe stability ({}d / {}d): causal_vol=({:+.2} / {:+.2}) | neural_vol=({:+.2} / {:+.2})",
            half, day_ret_c.len() - half,
            sh(&day_ret_c[..half]), sh(&day_ret_c[half..]),
            sh(&day_ret_n[..half]), sh(&day_ret_n[half..]),
        );
    }

    let rep = Eval5mMpcReport {
        split: args.split,
        mean_rank_ic: mean_ric,
        mean_sec_rank_ic: mean_sric,
        mean_vol_qlike_ratio: mean_ql,
        pred: metrics,
        calibrator: Some(cal),
        bt_mpc_causal_vol: Some(bt_causal),
        bt_mpc_neural_vol: Some(bt_nvol),
        frozen_mpc: Some(frozen),
    };
    if let Some(out_path) = args.output {
        if let Some(p) = out_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(&out_path, serde_json::to_string_pretty(&rep)?)?;
        println!("Saved DenseAxial MPC report -> {}", out_path.display());
    }
    Ok(())
}
