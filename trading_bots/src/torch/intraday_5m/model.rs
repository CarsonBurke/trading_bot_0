//! Pure-Rust (`tch-rs`) Full-Universe 5-Minute Cross-Sectional Intraday Alpha Architectures.
//!
//! Three genuinely distinct model families designed specifically to beat linear `CS-Ridge` and
//! `ToD-Ridge` on BOTH cross-sectional Rank-IC / ICIR AND cost-aware net returns:
//!   1. `CrossFactorMoE`: Wide-and-Deep L2-anchored linear skip + compact 5m bar-path conv +
//!      low-rank DCN-v2 multiplicative feature-cross network + 8-expert Time-of-Day/Macro MoE +
//!      full-universe (`N = ALL stocks`) scale-invariant induced factor & sector attention.
//!   2. `NeuralObliviousTrees`: Differentiable Oblivious Decision Tree Ensemble (NODE / Soft-CatBoost)
//!      on GPU (T=160 trees × depth 5 = 32 leaves/tree) + ToD/Macro tree weighting + full-N factor residual.
//!   3. `IntradayPathTcn`: 5-layer exponentially dilated causal 5m TCN (L=48 bars = 4 hours,
//!      zero MIOpen / zero SDPA bottleneck) + ToD/Macro FiLM + Wide Skip + full-N factor residual.

use serde::{Deserialize, Serialize};
use tch::{nn, Kind, Tensor};

use super::dataset::{N_HORIZONS_5M, N_PRIM_5M};
use crate::torch::model::rope::RotaryEmbedding;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Intraday5mArch {
    CrossFactorMoe,
    NeuralTrees,
    PathTcn,
    /// Zero-MoE dual-resolution multi-day Patched 5m Transformer + fine 5m conv +
    /// interleaved multi-layer Macro-FiLM Dense FFN & Full-Universe Cross-Stock Factor Attention.
    AxialPatch,
    /// Zero-MoE, Zero-DCN, 100% Shift-Invariant Multi-Day Dilated Causal Conv (`dil = 1..32`,
    /// receptive field = 127 bars = 1.65 trading days, smooth multi-scale EMA pooling — zero phase
    /// aliasing!) + Interleaved Macro-FiLM Dense FFN & Full-Universe Cross-Stock Factor Blocks.
    AxialConv,
    /// Pure Modded-NanoGPT-style Native-5m Transformer (ZERO Convs, ZERO Soft MoE, ZERO Patches):
    /// Per-5m-bar Causal Transformer (Smear Gate, QK-Norm, Half-Truncated RoPE, Value Residual,
    /// Gated XSA, Per-Head Output Gate, x0 Residual Mixing, ReLU^2 MLP) + Interleaved Full-Universe
    /// Cross-Stock Factor Blocks + Dense Macro-FiLM ReLU^2 (or ablatable Kimi-style Latent MoE).
    NanoTransformer,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Intraday5mModelConfig {
    pub f_stock: i64,
    pub f_macro: i64,
    pub n_sectors: i64,
    pub seq_len: i64,
    pub d_model: i64,
    pub n_cross_layers: usize,
    #[serde(default = "default_n_dcn_layers")]
    pub n_dcn_layers: usize,
    pub n_experts: i64,
    pub n_latent_factors: i64,
    pub n_trees: i64,
    pub tree_depth: usize,
    pub dropout: f64,
    pub arch: Intraday5mArch,
    /// Dedicated overnight-regime wide anchor & output heads for the closing slot (`15:30 -> 09:35`).
    #[serde(default)]
    pub dual_overnight: bool,
    /// Optional Kimi-style Latent MoE (shared expert + sparse Top-2 routed experts in `d/2` latent space)
    /// for `NanoTransformer` (default `false` = pure dense Macro-FiLM ReLU^2 MLP).
    #[serde(default)]
    pub latent_moe: bool,
}

fn default_n_dcn_layers() -> usize {
    3
}

fn rms_norm(x: &Tensor) -> Tensor {
    let last = *x.size().last().expect("non-empty tensor");
    x.internal_fused_rms_norm([last], None::<&Tensor>, Some(fused_kernels::NORM_EPS))
        .0
}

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

/// Zero-MIOpen causal dilated depthwise Conv1D via shift-add (fast on both R9700 HIP and 5090 CUDA).
fn causal_dilated_dw_conv(ht: &Tensor, w: &Tensor, k: i64, dilation: i64) -> Tensor {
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

/// Compute exact contemporaneous GICS sector-demeaned representation `[B, N, D]` via pure-GPU GEMM.
fn sector_demean(x: &Tensor, sector_ids: &Tensor, stock_mask: &Tensor, n_sectors: i64) -> Tensor {
    let kind = x.kind();
    let m_f = stock_mask.unsqueeze(-1).to_kind(kind); // [B, N, 1]
    let onehot = sector_ids
        .clamp(0, n_sectors - 1)
        .one_hot(n_sectors)
        .to_kind(kind)
        * &m_f; // [B, N, S]
    let sec_sum = onehot.transpose(1, 2).bmm(&(x * &m_f)); // [B, S, D]
    let sec_cnt = onehot
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
        .clamp_min(1.0)
        .unsqueeze(-1)
        .to_kind(kind); // [B, S, 1]
    let sec_mean = sec_sum / sec_cnt;
    (x - onehot.bmm(&sec_mean)) * m_f
}

/// Compact multi-scale 5-minute bar-path encoder (`[B, N, L, 8] -> [B, N, d_path]`).
struct BarPathEncoder {
    in_proj: nn::Linear,
    dw_weights: Vec<(Tensor, i64)>,
    pw_ups: Vec<nn::Linear>,
    pw_downs: Vec<nn::Linear>,
    out_proj: nn::Linear,
    dropout: f64,
}

impl BarPathEncoder {
    fn new(path: nn::Path, d_path: i64, n_layers: usize, dropout: f64) -> Self {
        let mut dw_weights = Vec::with_capacity(n_layers);
        let mut pw_ups = Vec::with_capacity(n_layers);
        let mut pw_downs = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let dil = 1i64 << i.min(5); // 1, 2, 4, 8, 16, 32 -> up to 127-bar (1.65d) shift-invariant RF!
            dw_weights.push((
                path.var(
                    &format!("dw_{i}"),
                    &[3, 1, 1, d_path],
                    nn::Init::Randn {
                        mean: 0.0,
                        stdev: (3.0f64).powf(-0.5),
                    },
                ),
                dil,
            ));
            pw_ups.push(linear_no_bias(&path / format!("up_{i}"), d_path, d_path * 2));
            pw_downs.push(linear_zero(&path / format!("dn_{i}"), d_path * 2, d_path, false));
        }
        Self {
            in_proj: nn::linear(&path / "in_proj", N_PRIM_5M as i64, d_path, Default::default()),
            dw_weights,
            pw_ups,
            pw_downs,
            out_proj: linear_no_bias(&path / "out_proj", d_path * 3, d_path),
            dropout,
        }
    }

    fn forward_ema_pool(&self, x_seq: &Tensor, film_gamma: Option<&Tensor>, film_beta: Option<&Tensor>, train: bool) -> Tensor {
        // 100% shift-invariant multi-scale EMA pooling (last, EMA halflife=6, EMA halflife=32) — zero box-edge jitter!
        let sz = x_seq.size();
        let (b, n, l) = (sz[0], sz[1], sz[2]);
        let kind = x_seq.kind();
        let dev = x_seq.device();
        let mut h = linear_cast(&x_seq.reshape([b * n, l, sz[3]]), &self.in_proj);
        if let (Some(g), Some(bt)) = (film_gamma, film_beta) {
            let d = h.size()[2];
            let ge = g.expand([b, n, d], false).reshape([b * n, 1, d]);
            let be = bt.expand([b, n, d], false).reshape([b * n, 1, d]);
            h = h * ge + be;
        }
        for i in 0..self.dw_weights.len() {
            let hn = rms_norm(&h);
            let c = causal_dilated_dw_conv(&hn, &self.dw_weights[i].0, 3, self.dw_weights[i].1);
            let up = linear_cast(&rms_norm(&c), &self.pw_ups[i]);
            let act = fused_kernels::relu_square(&up).dropout(self.dropout, train);
            h = h + linear_cast(&act, &self.pw_downs[i]).dropout(self.dropout, train);
        }
        let last = h.select(1, l - 1);
        let age = Tensor::arange(l, (Kind::Float, dev)).flip([0]); // [l-1, ..., 1, 0]
        let ema_pool = |hl: f64| -> Tensor {
            let w = (&age * (-std::f64::consts::LN_2 / hl)).exp();
            let w = (&w / w.sum(Kind::Float).clamp_min(1e-8))
                .reshape([1, l, 1])
                .to_kind(kind);
            (&h * w).sum_dim_intlist([1i64].as_slice(), false, kind)
        };
        let e6 = ema_pool(6.0);
        let e32 = ema_pool(32.0);
        linear_cast(&Tensor::cat(&[last, e6, e32], -1), &self.out_proj).reshape([b, n, -1])
    }

    fn forward(&self, x_seq: &Tensor, film_gamma: Option<&Tensor>, film_beta: Option<&Tensor>, train: bool) -> Tensor {
        // x_seq: [B, N, L, P] bf16
        let sz = x_seq.size();
        let (b, n, l) = (sz[0], sz[1], sz[2]);
        let kind = x_seq.kind();
        let mut h = linear_cast(&x_seq.reshape([b * n, l, sz[3]]), &self.in_proj);
        if let (Some(g), Some(bt)) = (film_gamma, film_beta) {
            // g, bt: [B, 1, D] -> expand over N -> [B*N, 1, D]
            let d = h.size()[2];
            let ge = g.expand([b, n, d], false).reshape([b * n, 1, d]);
            let be = bt.expand([b, n, d], false).reshape([b * n, 1, d]);
            h = h * ge + be;
        }
        for i in 0..self.dw_weights.len() {
            let hn = rms_norm(&h);
            let c = causal_dilated_dw_conv(&hn, &self.dw_weights[i].0, 3, self.dw_weights[i].1);
            let up = linear_cast(&rms_norm(&c), &self.pw_ups[i]);
            let act = fused_kernels::relu_square(&up).dropout(self.dropout, train);
            h = h + linear_cast(&act, &self.pw_downs[i]).dropout(self.dropout, train);
        }
        let last = h.select(1, l - 1);
        let w6 = l.min(6);
        let m6 = h.narrow(1, l - w6, w6).mean_dim([1i64].as_slice(), false, kind);
        let mall = h.mean_dim([1i64].as_slice(), false, kind);
        let pooled = linear_cast(&Tensor::cat(&[last, m6, mall], -1), &self.out_proj);
        pooled.reshape([b, n, -1])
    }
}

/// Modded-NanoGPT-Aligned Fused Per-5m-Bar Causal Temporal Transformer (ZERO Convs, ZERO Stride Patches):
///   - Gated 1-step forward token smear (`x_t + smear * x_{t-1}`)
///   - Learnable per-layer `resid_lambda * x + x0_lambda * x0` residual mixing
///   - SINGLE-KERNEL fused `fused_kernels::qk_norm_rope` (per-head QK-RMSNorm + RoPE, zero copies!)
///   - Value Residual (`v = (1 - lam) * v_l + lam * v_0`, arXiv:2410.17897)
///   - Fused Flash SDPA (`scaled_dot_product_attention(..., is_causal=true)` with `hd >= 32`)
///   - Per-head sigmoid output gate (`y *= 2 * sigmoid(gate(h))`) in BF16
///   - Zero-init `W_o` & fused `fused_kernels::relu_square` MLP down-projection
struct CausalBarTransformer {
    n_heads: i64,
    d_t: i64,
    in_proj: nn::Linear,
    smear_gate: nn::Linear,
    smear_lambda: Tensor,
    film1: nn::Linear,
    film2: nn::Linear,
    rope_cos: Tensor,      // [MAX_LEN, hd / 2] bf16 precomputed once!
    rope_sin: Tensor,      // [MAX_LEN, hd / 2] bf16 precomputed once!
    resid_lambdas: Tensor, // [n_layers]
    x0_lambdas: Tensor,    // [n_layers]
    val_lambdas: Tensor,   // [n_layers]
    qkv: Vec<nn::Linear>,
    attn_gate: Vec<nn::Linear>,
    o_proj: Vec<nn::Linear>,
    ff_up: Vec<nn::Linear>,
    ff_dn: Vec<nn::Linear>,
    dropout: f64,
}

impl CausalBarTransformer {
    const MAX_LEN: i64 = 256;

    fn new(path: nn::Path, d_t: i64, f_macro: i64, n_layers: usize, dropout: f64) -> Self {
        // `hd = 32` (2 heads for d_t=64, 4 heads for d_t=128) hits both `fused_kernels::qk_norm_rope`
        // AND fused FlashAttention SDPA (AOTriton on ROCm, FA2/4 on CUDA)!
        let n_heads = (d_t / 32).max(1);
        let hd = d_t / n_heads;
        let dev = path.device();
        let rope = RotaryEmbedding::new(Self::MAX_LEN, hd, hd, dev);
        let (rope_cos, rope_sin) = rope.cached_rotation(
            &Tensor::arange(Self::MAX_LEN, (Kind::Int64, dev)),
            Kind::BFloat16,
        );
        let mut qkv = Vec::with_capacity(n_layers);
        let mut attn_gate = Vec::with_capacity(n_layers);
        let mut o_proj = Vec::with_capacity(n_layers);
        let mut ff_up = Vec::with_capacity(n_layers);
        let mut ff_dn = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            qkv.push(linear_no_bias(&path / format!("qkv_{i}"), d_t, 3 * d_t));
            attn_gate.push(linear_zero(&path / format!("agate_{i}"), d_t.min(16), n_heads, true));
            o_proj.push(linear_zero(&path / format!("o_{i}"), d_t, d_t, false));
            ff_up.push(linear_no_bias(&path / format!("up_{i}"), d_t, 3 * d_t));
            ff_dn.push(linear_zero(&path / format!("dn_{i}"), 3 * d_t, d_t, false));
        }
        Self {
            n_heads,
            d_t,
            in_proj: nn::linear(&path / "in_proj", N_PRIM_5M as i64, d_t, Default::default()),
            smear_gate: linear_zero(&path / "smear_gate", d_t.min(12), 1, false),
            smear_lambda: path.var("smear_lambda", &[1], nn::Init::Const(0.2)),
            film1: nn::linear(&path / "film1", f_macro, 64, Default::default()),
            film2: linear_zero(&path / "film2", 64, 2 * d_t, true),
            rope_cos,
            rope_sin,
            resid_lambdas: path.var("resid_lambdas", &[n_layers as i64], nn::Init::Const(1.0)),
            x0_lambdas: path.var("x0_lambdas", &[n_layers as i64], nn::Init::Const(0.1)),
            val_lambdas: path.var("val_lambdas", &[n_layers as i64], nn::Init::Const(0.25)),
            qkv,
            attn_gate,
            o_proj,
            ff_up,
            ff_dn,
            dropout,
        }
    }

    fn forward(&self, x_seq: &Tensor, x_macro: &Tensor, train: bool) -> Tensor {
        // x_seq: [B, N, L, P]
        let sz = x_seq.size();
        let (b, n, l, p) = (sz[0], sz[1], sz[2], sz[3]);
        let l_use = l.min(Self::MAX_LEN);
        let x_in = if l > l_use {
            x_seq.narrow(2, l - l_use, l_use)
        } else {
            x_seq.shallow_clone()
        };
        let kind = x_in.kind();
        let bn = b * n;

        let mut h = linear_cast(&x_in.reshape([bn, l_use, p]), &self.in_proj);
        // Smear gate (modded-nanogpt): blend previous bar cleanly into current bar
        if l_use > 1 {
            let g_in = h.narrow(1, 1, l_use - 1).narrow(2, 0, self.d_t.min(12));
            let sg = linear_cast(&g_in, &self.smear_gate).sigmoid()
                * self.smear_lambda.to_kind(kind);
            let h_rest = h.narrow(1, 1, l_use - 1) + sg * h.narrow(1, 0, l_use - 1);
            h = Tensor::cat(&[h.narrow(1, 0, 1), h_rest], 1);
        }
        // Macro FiLM modulation + normed x0 anchor
        let fl = linear_cast(&linear_cast(x_macro, &self.film1).silu(), &self.film2).chunk(2, -1);
        let fg = (fl[0].tanh() * 0.5 + 1.0)
            .unsqueeze(1)
            .expand([b, n, self.d_t], false)
            .reshape([bn, 1, self.d_t]);
        let fb = fl[1]
            .unsqueeze(1)
            .expand([b, n, self.d_t], false)
            .reshape([bn, 1, self.d_t]);
        h = rms_norm(&(h * fg + fb));
        let x0 = h.shallow_clone();

        let hd = self.d_t / self.n_heads;
        let cos = if kind == Kind::BFloat16 {
            self.rope_cos.narrow(0, 0, l_use)
        } else {
            self.rope_cos.narrow(0, 0, l_use).to_kind(kind)
        };
        let sin = if kind == Kind::BFloat16 {
            self.rope_sin.narrow(0, 0, l_use)
        } else {
            self.rope_sin.narrow(0, 0, l_use).to_kind(kind)
        };

        let mut v0: Option<Tensor> = None;

        for i in 0..self.qkv.len() {
            let rl = self.resid_lambdas.select(0, i as i64).to_kind(kind);
            let xl = self.x0_lambdas.select(0, i as i64).to_kind(kind);
            h = &h * rl + &x0 * xl;

            let hn = rms_norm(&h);
            let qkv = linear_cast(&hn, &self.qkv[i]);
            let parts = qkv.split_with_sizes([2 * self.d_t, self.d_t], -1);
            // SINGLE fused HIP/CUDA kernel for per-head QK-RMSNorm + RoPE (ZERO intermediate copies!)
            let qk = fused_kernels::qk_norm_rope(&parts[0], &cos, &sin, self.n_heads).unbind(2);
            let q = qk[0].transpose(1, 2);
            let k = qk[1].transpose(1, 2);
            let v_proj = parts[1].reshape([bn, l_use, self.n_heads, hd]);
            let v_raw = if let Some(ref v_first) = v0 {
                let vl = self.val_lambdas.select(0, i as i64).sigmoid().to_kind(kind);
                &v_proj * (1.0 - &vl) + v_first * vl
            } else {
                v0 = Some(v_proj.shallow_clone());
                v_proj
            };
            let v = v_raw.transpose(1, 2);

            // Fused Flash SDPA with dropout_p = 0.0 (hits fastest AOTriton Flash / FA2-4 kernel!)
            let y = Tensor::scaled_dot_product_attention::<Tensor>(
                &q, &k, &v, None, 0.0, true, None, false,
            )
            .transpose(1, 2); // [B*N, L, H, hd]

            // Per-head sigmoid output gate directly in BF16
            let gate = (linear_cast(&hn.narrow(2, 0, self.d_t.min(16)), &self.attn_gate[i]).sigmoid() * 2.0)
                .unsqueeze(-1); // [B*N, L, H, 1]
            let ctx = (y * gate).reshape([bn, l_use, self.d_t]);
            h = h + linear_cast(&ctx, &self.o_proj[i]).dropout(self.dropout, train);

            // Fused ReLU^2 MLP sublayer
            let ff_in = rms_norm(&h);
            let act = fused_kernels::relu_square(&linear_cast(&ff_in, &self.ff_up[i])).dropout(self.dropout, train);
            h = h + linear_cast(&act, &self.ff_dn[i]).dropout(self.dropout, train);
        }

        // Clean causal final-bar readout (100% shift-invariant, zero edge-drop pooling artifacts!)
        h.select(1, l_use - 1).reshape([b, n, self.d_t])
    }
}

/// Kimi-K3-style Compressed-Latent Sparse Top-K MoE (ablatable against Dense Macro-FiLM ReLU^2):
///   - Always-active Shared Dense ReLU^2 Expert (universal intraday structure)
///   - Compressed latent bottleneck `d_lat = d / 2` (4x cheaper expert matmuls!)
///   - Sparse Top-2 (out of E=8) sigmoid-gated routed experts conditioned on `[rms_norm(x), macro_emb]`
///   - Auxiliary-loss-free load-balancing router bias (updated smoothly without polluting gradients)
struct LatentMoE {
    n_experts: i64,
    top_k: i64,
    d_lat: i64,
    // Always-active shared expert
    sh_up: nn::Linear,
    sh_dn: nn::Linear,
    // Compressed latent projections
    lat_down: nn::Linear,
    lat_up: nn::Linear,
    // Macro conditioning + per-token-stock router
    macro_proj: nn::Linear,
    router: nn::Linear,
    // Routed experts in compressed latent space `[E, d_lat, h_lat]` and `[E, h_lat, d_lat]`
    exp_w1: Tensor,
    exp_w2: Tensor,
    dropout: f64,
}

impl LatentMoE {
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
            macro_proj: nn::linear(&path / "macro_proj", f_macro, d_lat, Default::default()),
            router: nn::linear(&path / "router", d_lat * 2, e, Default::default()),
            exp_w1: path.var("exp_w1", &[e, d_lat, h_lat], nn::Init::Randn { mean: 0.0, stdev: s1 }),
            exp_w2: path.var("exp_w2", &[e, h_lat, d_lat], nn::Init::Const(0.0)),
            dropout,
        }
    }

    fn forward(&self, x: &Tensor, x_macro: &Tensor, train: bool) -> Tensor {
        // x: [B, N, D], x_macro: [B, F_macro]
        let kind = x.kind();
        let sz = x.size();
        let (b, n, _d) = (sz[0], sz[1], sz[2]);
        let h = rms_norm(x);

        // 1. Always-active shared dense ReLU^2 expert
        let sh_act = fused_kernels::relu_square(&linear_cast(&h, &self.sh_up)).dropout(self.dropout, train);
        let sh_out = linear_cast(&sh_act, &self.sh_dn);

        // 2. Project to compressed latent space `z [B*N, d_lat]` + per-stock-macro sparse Top-K routing
        let z = rms_norm(&linear_cast(&h, &self.lat_down)); // [B, N, d_lat]
        let m_e = linear_cast(x_macro, &self.macro_proj)
            .silu()
            .unsqueeze(1)
            .expand([b, n, self.d_lat], false);
        let r_logits = linear_cast(&Tensor::cat(&[&z, &m_e], -1), &self.router).to_kind(Kind::Float); // [B, N, E]
        let scores = r_logits.sigmoid(); // Kimi/DeepSeek sigmoid affinity (better than softmax competition!)
        let (top_vals, top_idx) = scores.topk(self.top_k, -1, true, false); // [B, N, K]
        let top_w = (&top_vals / top_vals.sum_dim_intlist([-1i64].as_slice(), true, Kind::Float).clamp_min(1e-6))
            .to_kind(kind); // [B, N, K]

        // Sparse Top-K dispatch in compressed latent space (pure GPU gather/scatter, zero dense E-loop over full D!)
        let z_flat = z.reshape([b * n, self.d_lat]); // [M, d_lat]
        let idx_flat = top_idx.reshape([b * n, self.top_k]); // [M, K]
        let w_flat = top_w.reshape([b * n, self.top_k]);     // [M, K]
        let w1 = self.exp_w1.to_kind(kind);
        let w2 = self.exp_w2.to_kind(kind);
        let mut lat_acc = Tensor::zeros([b * n, self.d_lat], (kind, x.device()));

        for e in 0..self.n_experts {
            // Find exact mask of tokens that selected expert `e` in their Top-K slots
            let sel_mask = idx_flat.eq(e); // [M, K] bool
            let tok_w = (&w_flat * sel_mask.to_kind(kind)).sum_dim_intlist([-1i64].as_slice(), false, kind); // [M]
            let active_idx = tok_w.gt(0.0).nonzero().squeeze_dim(-1); // [M_e]
            if active_idx.numel() == 0 {
                continue;
            }
            let z_e = z_flat.index_select(0, &active_idx); // [M_e, d_lat]
            let we1 = w1.select(0, e); // [d_lat, h_lat]
            let we2 = w2.select(0, e); // [h_lat, d_lat]
            let act_e = fused_kernels::relu_square(&z_e.matmul(&we1)).dropout(self.dropout, train);
            let out_e = act_e.matmul(&we2) * tok_w.index_select(0, &active_idx).unsqueeze(-1);
            lat_acc = lat_acc.index_add(0, &active_idx, &out_e);
        }

        let routed_out = linear_cast(&lat_acc.reshape([b, n, self.d_lat]), &self.lat_up);
        x + (sh_out + routed_out).dropout(self.dropout, train)
    }
}

/// Multi-Day Causal Patched 5-Minute Transformer Encoder (`patch_size = 6` bars = 30 min).
/// Allows attending over 2–5 full trading days (`L = 156..390` 5m bars -> `26..65` tokens)
/// in < 2 ms via pure GEMM causal multi-head self-attention (zero SDPA/MIOpen dependency).
struct MultiDayPatchEncoder {
    patch_size: i64,
    n_heads: i64,
    d_t: i64,
    in_proj: nn::Linear,
    pos_emb: Tensor, // [1, max_patches, d_t]
    film1: nn::Linear,
    film2: nn::Linear,
    qkv: Vec<nn::Linear>,
    o_proj: Vec<nn::Linear>,
    ff_up: Vec<nn::Linear>,
    ff_dn: Vec<nn::Linear>,
    out_proj: nn::Linear,
    dropout: f64,
}

impl MultiDayPatchEncoder {
    const MAX_PATCHES: i64 = 72;

    fn new(path: nn::Path, d_t: i64, f_macro: i64, n_layers: usize, dropout: f64) -> Self {
        let patch_size = 6i64;
        let n_heads = 4i64;
        let mut qkv = Vec::with_capacity(n_layers);
        let mut o_proj = Vec::with_capacity(n_layers);
        let mut ff_up = Vec::with_capacity(n_layers);
        let mut ff_dn = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            qkv.push(linear_no_bias(&path / format!("qkv_{i}"), d_t, 3 * d_t));
            o_proj.push(linear_zero(&path / format!("o_{i}"), d_t, d_t, false));
            ff_up.push(linear_no_bias(&path / format!("up_{i}"), d_t, 2 * d_t));
            ff_dn.push(linear_zero(&path / format!("dn_{i}"), 2 * d_t, d_t, false));
        }
        Self {
            patch_size,
            n_heads,
            d_t,
            in_proj: nn::linear(&path / "in_proj", patch_size * N_PRIM_5M as i64, d_t, Default::default()),
            pos_emb: path.var(
                "pos_emb",
                &[1, Self::MAX_PATCHES, d_t],
                nn::Init::Randn { mean: 0.0, stdev: 0.02 },
            ),
            film1: nn::linear(&path / "film1", f_macro, 64, Default::default()),
            film2: linear_zero(&path / "film2", 64, 2 * d_t, true),
            qkv,
            o_proj,
            ff_up,
            ff_dn,
            out_proj: linear_no_bias(&path / "out_proj", 3 * d_t, d_t),
            dropout,
        }
    }

    fn forward(&self, x_seq: &Tensor, x_macro: &Tensor, train: bool) -> Tensor {
        // x_seq: [B, N, L, P]
        let sz = x_seq.size();
        let (b, n, l, p) = (sz[0], sz[1], sz[2], sz[3]);
        let kind = x_seq.kind();
        let dev = x_seq.device();
        let ps = self.patch_size;
        let n_p = (l / ps).clamp(1, Self::MAX_PATCHES);
        let use_l = n_p * ps;
        let x_trim = if l >= use_l {
            x_seq.narrow(2, l - use_l, use_l)
        } else {
            x_seq.constant_pad_nd([0, 0, use_l - l, 0])
        };
        let patches = x_trim.reshape([b * n, n_p, ps * p]);
        let pos = self
            .pos_emb
            .narrow(1, Self::MAX_PATCHES - n_p, n_p)
            .to_kind(kind);
        let mut h = linear_cast(&patches, &self.in_proj) + pos;

        // Macro FiLM modulation across all patches
        let fl = linear_cast(&linear_cast(x_macro, &self.film1).silu(), &self.film2).chunk(2, -1);
        let fg = (fl[0].tanh() * 0.5 + 1.0)
            .unsqueeze(1)
            .expand([b, n, self.d_t], false)
            .reshape([b * n, 1, self.d_t]);
        let fb = fl[1]
            .unsqueeze(1)
            .expand([b, n, self.d_t], false)
            .reshape([b * n, 1, self.d_t]);
        h = h * fg + fb;

        let hd = self.d_t / self.n_heads;
        let scale = (hd as f64).powf(-0.5);
        // Causal mask: [1, n_p, n_p] where upper triangle is -1e4
        let ar = Tensor::arange(n_p, (Kind::Int64, dev));
        let future = ar.unsqueeze(0).gt_tensor(&ar.unsqueeze(1)); // [n_p, n_p]
        let mask_bias = future.to_kind(Kind::Float).unsqueeze(0) * (-1.0e4);
        let bn_h = b * n * self.n_heads;
        // Chunk 3D BMM into <= 8192 slices so ROCm gfx1201 Tensile never hits >32k batch-stride faults!
        let bmm_chunk = 8192i64;

        for i in 0..self.qkv.len() {
            let hn = rms_norm(&h);
            let qkv = linear_cast(&hn, &self.qkv[i])
                .reshape([b * n, n_p, 3, self.n_heads, hd])
                .permute([2, 0, 3, 1, 4]); // [3, B*N, H, T, hd]
            let q = qkv.select(0, 0).contiguous().reshape([bn_h, n_p, hd]);
            let k = qkv.select(0, 1).contiguous().reshape([bn_h, n_p, hd]);
            let v = qkv.select(0, 2).contiguous().reshape([bn_h, n_p, hd]);

            let mut ctx_chunks: Vec<Tensor> = Vec::with_capacity(((bn_h + bmm_chunk - 1) / bmm_chunk) as usize);
            let mut off = 0i64;
            while off < bn_h {
                let len = bmm_chunk.min(bn_h - off);
                let qc = q.narrow(0, off, len);
                let kc = k.narrow(0, off, len);
                let vc = v.narrow(0, off, len);
                let scores = qc.bmm(&kc.transpose(1, 2)).to_kind(Kind::Float) * scale + &mask_bias;
                let attn = scores.softmax(-1, Kind::Float).to_kind(kind).dropout(self.dropout, train);
                ctx_chunks.push(attn.bmm(&vc));
                off += len;
            }
            let ctx = Tensor::cat(&ctx_chunks, 0)
                .reshape([b * n, self.n_heads, n_p, hd])
                .transpose(1, 2)
                .contiguous()
                .reshape([b * n, n_p, self.d_t]);
            h = h + linear_cast(&ctx, &self.o_proj[i]).dropout(self.dropout, train);

            let ff_in = rms_norm(&h);
            let act = fused_kernels::relu_square(&linear_cast(&ff_in, &self.ff_up[i])).dropout(self.dropout, train);
            h = h + linear_cast(&act, &self.ff_dn[i]).dropout(self.dropout, train);
        }

        let last = h.select(1, n_p - 1);
        let w_day = n_p.min(13); // ~1 trading day of 30m patches
        let m_day = h.narrow(1, n_p - w_day, w_day).mean_dim([1i64].as_slice(), false, kind);
        let m_all = h.mean_dim([1i64].as_slice(), false, kind);
        linear_cast(&Tensor::cat(&[last, m_day, m_all], -1), &self.out_proj).reshape([b, n, self.d_t])
    }
}

/// Low-rank DCN-v2 Multiplicative Feature-Cross Layer: `z_{l+1} = z_0 * (U (V z_l) + b) + z_l`.
struct DcnCrossLayer {
    v: nn::Linear,
    u: nn::Linear,
    dropout: f64,
}

impl DcnCrossLayer {
    fn new(path: nn::Path, d: i64, rank: i64, dropout: f64) -> Self {
        Self {
            v: linear_no_bias(&path / "v", d, rank),
            u: linear_zero(&path / "u", rank, d, true),
            dropout,
        }
    }

    fn forward(&self, z0: &Tensor, z: &Tensor, train: bool) -> Tensor {
        let mid = linear_cast(&rms_norm(z), &self.v).silu().dropout(self.dropout, train);
        // Smoothly bound z0 so extreme 5-sigma intraday spikes never explode multiplicative crosses
        let z0_b = (z0 / 3.0).tanh() * 3.0;
        let delta = z0_b * linear_cast(&mid, &self.u);
        z + delta.dropout(self.dropout, train)
    }
}

/// Macro-conditioned dense FFN (`n_experts == 1`: single FiLM-modulated ReLU² FFN, zero MoE routing!)
/// OR multi-expert MacroRegimeMoE (`n_experts >= 2`: soft macro-routed mixture of `E` experts).
struct MacroRegimeMoE {
    n_experts: i64,
    gate1: nn::Linear,
    gate2: nn::Linear,
    expert_w1: Tensor, // [E, D, H]
    expert_w2: Tensor, // [E, H, D]
    dropout: f64,
}

impl MacroRegimeMoE {
    fn new(path: nn::Path, d: i64, hidden: i64, f_macro: i64, n_experts: i64, dropout: f64) -> Self {
        let s1 = (d as f64).powf(-0.5);
        // When `n_experts == 1`, use FiLM modulation (`2*D` gamma/beta) on a single dense FFN!
        let gate_out = if n_experts == 1 { 2 * d } else { n_experts };
        Self {
            n_experts,
            gate1: nn::linear(&path / "gate1", f_macro, 64, Default::default()),
            gate2: linear_zero(&path / "gate2", 64, gate_out, true),
            expert_w1: path.var(
                "expert_w1",
                &[n_experts, d, hidden],
                nn::Init::Randn { mean: 0.0, stdev: s1 },
            ),
            expert_w2: path.var(
                "expert_w2",
                &[n_experts, hidden, d],
                nn::Init::Const(0.0),
            ),
            dropout,
        }
    }

    fn forward(&self, x: &Tensor, x_macro: &Tensor, train: bool) -> Tensor {
        // x: [B, N, D], x_macro: [B, F_macro]
        let kind = x.kind();
        let sz = x.size();
        let (b, n, d) = (sz[0], sz[1], sz[2]);
        let h = rms_norm(x); // [B, N, D]
        if self.n_experts == 1 {
            // Pure dense FiLM-conditioned FFN (exact matched single-expert ablation, ZERO MoE routing!)
            let fl = linear_cast(&linear_cast(x_macro, &self.gate1).silu(), &self.gate2).chunk(2, -1);
            let fg = (fl[0].tanh() * 0.5 + 1.0).unsqueeze(1); // [B, 1, D]
            let fb = fl[1].unsqueeze(1);                     // [B, 1, D]
            let hm = h * fg + fb;
            let we1 = self.expert_w1.to_kind(kind).select(0, 0);
            let we2 = self.expert_w2.to_kind(kind).select(0, 0);
            let act = fused_kernels::relu_square(&hm.matmul(&we1)).dropout(self.dropout, train);
            return x + act.matmul(&we2).dropout(self.dropout, train);
        }
        let g_logits = linear_cast(&linear_cast(x_macro, &self.gate1).silu(), &self.gate2); // [B, E]
        let g = g_logits.softmax(-1, Kind::Float).to_kind(kind); // [B, E]
        let w1 = self.expert_w1.to_kind(kind);
        let w2 = self.expert_w2.to_kind(kind);
        let mut acc = Tensor::zeros([b, n, d], (kind, x.device()));
        for e in 0..self.n_experts {
            let we1 = w1.select(0, e); // [D, H]
            let we2 = w2.select(0, e); // [H, D]
            let up = h.matmul(&we1);
            let act = fused_kernels::relu_square(&up).dropout(self.dropout, train);
            let out_e = act.matmul(&we2);
            let ge = g.select(1, e).unsqueeze(1).unsqueeze(2); // [B, 1, 1]
            acc = acc + out_e * ge;
        }
        x + acc.dropout(self.dropout, train)
    }
}

/// Full-Universe (`N = ALL stocks`) Scale-Invariant Stat-Arb Cluster Residual,
/// Liquidity-Weighted Leader Spillover, Market Z-Score, and GICS Sector Contrast Block.
struct FullFactorBlock {
    n_sectors: i64,
    n_factors: i64,
    clust_logits: nn::Linear,
    fac_val: nn::Linear,
    fac_ffn_up: nn::Linear,
    fac_ffn_dn: nn::Linear,
    mix: nn::Linear,
    dropout: f64,
}

impl FullFactorBlock {
    fn new(path: nn::Path, d: i64, n_sectors: i64, n_factors: i64, dropout: f64) -> Self {
        let m = n_factors.max(8);
        Self {
            n_sectors,
            n_factors: m,
            clust_logits: linear_no_bias(&path / "clust_logits", d, m),
            fac_val: linear_no_bias(&path / "fac_val", d, d),
            fac_ffn_up: linear_no_bias(&path / "fac_up", d, d * 2),
            fac_ffn_dn: linear_no_bias(&path / "fac_dn", d * 2, d),
            mix: linear_zero(&path / "mix", 4 * d, d, false),
            dropout,
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        liq_weight: &Tensor, // [B, N, 1] positive causal liquidity weight (sigmoid(log_adv_cs))
        sector_ids: &Tensor,
        stock_mask: &Tensor,
        train: bool,
    ) -> Tensor {
        let kind = x.kind();
        let m_f = stock_mask.unsqueeze(-1).to_kind(kind); // [B, N, 1]
        let cnt = m_f.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
        let h = rms_norm(x);
        let hf = h.to_kind(Kind::Float) * m_f.to_kind(Kind::Float);
        let mu = hf.sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let diff = (&hf - &mu) * m_f.to_kind(Kind::Float);
        let var = diff.square().sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let z_mkt = (diff * (var + 1e-4).rsqrt()).clamp(-5.0, 5.0).to_kind(kind);

        let rel_sec = sector_demean(&h, sector_ids, stock_mask, self.n_sectors);

        // Learned Dynamic Peer-Cluster Assignment (`K = n_factors` competing soft clusters per stock!)
        let c = linear_cast(&h, &self.clust_logits)
            .to_kind(Kind::Float)
            .softmax(-1, Kind::Float)
            .to_kind(kind)
            * &m_f; // [B, N, K]
        let c_sum = c
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .to_kind(kind);
        let c_norm = &c / c_sum; // exact 1/N-invariant cluster mean weights

        let v = linear_cast(&h, &self.fac_val) * &m_f; // [B, N, D]
        // 1. Exact learned-cluster stat-arb residual: `v_i - sum_k C_{ik} * cluster_mean_k`
        let clust_mean = c_norm.transpose(1, 2).bmm(&v); // [B, K, D]
        let clust_refined = &clust_mean
            + linear_cast(
                &fused_kernels::relu_square(&linear_cast(&rms_norm(&clust_mean), &self.fac_ffn_up)),
                &self.fac_ffn_dn,
            );
        let rel_cluster = (&v - c.bmm(&clust_refined)) * &m_f;

        // 2. Exact liquidity-weighted cluster-leader spillover: `sum_k C_{ik} * leader_k - v_i`
        let c_liq = &c * liq_weight.to_kind(kind);
        let cl_sum = c_liq
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .to_kind(kind);
        let c_liq_norm = c_liq / cl_sum;
        let leader_state = c_liq_norm.transpose(1, 2).bmm(&v); // [B, K, D]
        let leader_spill = (c.bmm(&leader_state) - &v) * &m_f;

        let combined = Tensor::cat(&[z_mkt, rel_sec, rel_cluster, leader_spill], -1);
        let _ = self.n_factors;
        (x + linear_cast(&combined, &self.mix).dropout(self.dropout, train)) * m_f
    }
}

/// Pure-Rust GPU Differentiable Oblivious Decision Tree Layer (NODE / Soft-CatBoost).
struct ObliviousTreeEnsemble {
    n_trees: i64,
    depth: usize,
    /// Feature selection logits per `(tree, depth, feat)` -> `[T * D, F_in]`
    feat_logits: Tensor,
    /// Learned thresholds `[T, D]`
    thresholds: Tensor,
    /// Learned log-temperatures `[T, D]`
    log_temps: Tensor,
    /// Leaf response table `[T, 2^D, D_out]`
    leaf_vals: Tensor,
    /// Macro/ToD tree gating `x_macro -> [B, T]`
    macro_tree_g1: nn::Linear,
    macro_tree_g2: nn::Linear,
}

impl ObliviousTreeEnsemble {
    fn new(path: nn::Path, f_in: i64, f_macro: i64, n_trees: i64, depth: usize, d_out: i64) -> Self {
        let n_leaves = 1i64 << depth;
        Self {
            n_trees,
            depth,
            feat_logits: path.var(
                "feat_logits",
                &[n_trees * depth as i64, f_in],
                nn::Init::Randn { mean: 0.0, stdev: 0.5 },
            ),
            thresholds: path.var(
                "thresholds",
                &[1, 1, n_trees, depth as i64],
                nn::Init::Randn { mean: 0.0, stdev: 0.6 },
            ),
            log_temps: path.var(
                "log_temps",
                &[1, 1, n_trees, depth as i64],
                nn::Init::Const(-0.3),
            ),
            leaf_vals: path.var(
                "leaf_vals",
                &[n_trees, n_leaves, d_out],
                nn::Init::Const(0.0),
            ),
            macro_tree_g1: nn::linear(&path / "tg1", f_macro, 64, Default::default()),
            macro_tree_g2: linear_zero(&path / "tg2", 64, n_trees, true),
        }
    }

    fn forward(&self, x_in: &Tensor, x_macro: &Tensor) -> Tensor {
        // x_in: [B, N, F_in] f32/bf16 -> run tree selection in BF16 GEMM, leaf probs in FP32 for crispness!
        let sz = x_in.size();
        let (b, n, f_in) = (sz[0], sz[1], sz[2]);
        let td = self.n_trees * self.depth as i64;
        // Sharp temperature-scaled sparse feature selection per split node
        let feat_w = (self.feat_logits.to_kind(Kind::Float) * 2.5)
            .softmax(-1, Kind::Float)
            .to_kind(x_in.kind()); // [T*D, F_in]
        // Single GEMM across all B*N stocks and all T*D splits!
        let splits = x_in
            .reshape([b * n, f_in])
            .matmul(&feat_w.tr())
            .reshape([b, n, self.n_trees, self.depth as i64])
            .to_kind(Kind::Float);
        let temp = self.log_temps.clamp(-2.5, 1.5).exp();
        let p_right = ((splits - &self.thresholds) / temp).sigmoid(); // [B, N, T, D]
        let p_left = -&p_right + 1.0;

        // Outer product along depth `0..D` -> exact leaf probabilities `[B, N, T, 2^D]`
        let mut probs = Tensor::ones([b, n, self.n_trees, 1], (Kind::Float, x_in.device()));
        for d in 0..self.depth {
            let pr = p_right.select(-1, d as i64).unsqueeze(-1); // [B, N, T, 1]
            let pl = p_left.select(-1, d as i64).unsqueeze(-1);
            probs = Tensor::cat(&[&probs * &pl, &probs * &pr], -1);
        }
        // Macro/ToD dynamic per-tree weights centered at 1.0: `1 + tanh(g)`
        let tg = (linear_cast(&linear_cast(x_macro, &self.macro_tree_g1).silu(), &self.macro_tree_g2)
            .to_kind(Kind::Float)
            .tanh()
            + 1.0)
            / (self.n_trees as f64).sqrt(); // [B, T]
        let weighted_probs = probs * tg.unsqueeze(1).unsqueeze(-1); // [B, N, T, 2^D]
        // Contract `(T, 2^D)` with `leaf_vals [T, 2^D, D_out]` via single fast GEMM!
        let n_leaves = 1i64 << self.depth;
        let d_out = self.leaf_vals.size()[2];
        let _ = td;
        weighted_probs
            .reshape([b * n, self.n_trees * n_leaves])
            .matmul(&self.leaf_vals.reshape([self.n_trees * n_leaves, d_out]))
            .reshape([b, n, d_out])
    }
}

pub struct Intraday5mOutput {
    pub mu_z: Tensor,        // [B, N, H] f32
    pub pred_log_rv: Tensor, // [B, N, H] f32
    pub alpha: Tensor,       // [B, N] f32
}

pub struct Intraday5mNet {
    pub cfg: Intraday5mModelConfig,
    /// Direct L2-anchored wide linear skip from `[x_t, sec_rel(x_t)] -> mu_z`
    wide_mu: nn::Linear,
    /// Direct wide linear skip -> `alpha`
    wide_alpha: nn::Linear,
    /// Sector embedding
    sector_emb: nn::Embedding,
    /// Optional 5-minute bar-path encoder
    path_enc: Option<BarPathEncoder>,
    path_film1: Option<nn::Linear>,
    path_film2: Option<nn::Linear>,
    /// Optional multi-day 30m patched transformer encoder (for `AxialPatch`)
    patch_enc: Option<MultiDayPatchEncoder>,
    /// Modded-NanoGPT per-5m-bar Causal Temporal Transformer (for `NanoTransformer`, ZERO convs!)
    bar_tf: Option<CausalBarTransformer>,
    /// Input projection into deep trunk
    deep_in: nn::Linear,
    /// DCN-v2 multiplicative feature-cross stack (for `CrossFactorMoe`)
    dcn_layers: Vec<DcnCrossLayer>,
    /// Macro/ToD Regime Mixture-of-Experts (for `CrossFactorMoe`)
    moe: Option<MacroRegimeMoE>,
    /// Interleaved Macro-FiLM Dense FFNs (1 per factor block for `AxialPatch`/`AxialConv`/`NanoTransformer`)
    axial_ffns: Vec<MacroRegimeMoE>,
    /// Optional Kimi-K3-style Compressed-Latent Sparse Top-K MoE blocks (for `NanoTransformer --latent-moe`)
    latent_moes: Vec<LatentMoE>,
    /// Per-layer `x0` residual mixing lambdas for `NanoTransformer` cross-stock trunk
    cs_resid_lambdas: Option<Tensor>,
    cs_x0_lambdas: Option<Tensor>,
    /// Differentiable Oblivious Decision Tree Ensemble (for `NeuralTrees`)
    trees: Option<ObliviousTreeEnsemble>,
    /// Full-universe induced factor & sector contrast blocks (shared across all 3 families!)
    factor_blocks: Vec<FullFactorBlock>,
    /// Zero-init deep residual heads (guarantees clean warm-start over wide anchor!)
    deep_mu_h: nn::Linear,
    deep_mu_o: nn::Linear,
    deep_alpha_h: nn::Linear,
    deep_alpha_o: nn::Linear,
    /// Optional dedicated overnight-regime wide & deep output heads (active on closing slot `15:30 -> 09:35`)
    wide_mu_over: Option<nn::Linear>,
    wide_alpha_over: Option<nn::Linear>,
    deep_mu_o_over: Option<nn::Linear>,
    deep_alpha_o_over: Option<nn::Linear>,
    vol_h: nn::Linear,
    vol_o: nn::Linear,
}

impl Intraday5mNet {
    pub fn new(path: &nn::Path, cfg: &Intraday5mModelConfig) -> Self {
        let fs = cfg.f_stock;
        let d = cfg.d_model;
        let nh = N_HORIZONS_5M as i64;
        let d_path = match cfg.arch {
            Intraday5mArch::PathTcn => d,
            Intraday5mArch::AxialConv => (d / 2).max(48),
            Intraday5mArch::NanoTransformer => (d / 2).max(64),
            _ => (d / 4).max(32),
        };
        let n_path_layers = match cfg.arch {
            Intraday5mArch::PathTcn => 5, // receptive field = 63 five-min bars (5+ hours!)
            Intraday5mArch::CrossFactorMoe => 3, // receptive field = 15 bars (~1.25h) + pooling over 24 bars (2h)
            Intraday5mArch::NeuralTrees => 2, // lightweight 5m path summary fed to trees
            Intraday5mArch::AxialPatch => 3, // fine 5m microstructure branch (most recent 16 bars)
            Intraday5mArch::AxialConv => 6, // dil = 1,2,4,8,16,32 -> 127-bar (1.65d) shift-invariant RF!
            Intraday5mArch::NanoTransformer => 0, // ZERO convs! Uses pure `CausalBarTransformer`!
        };
        let path_enc = if cfg.seq_len > 1 && n_path_layers > 0 {
            Some(BarPathEncoder::new(path / "path_enc", d_path, n_path_layers, cfg.dropout))
        } else {
            None
        };
        let (path_film1, path_film2) = if path_enc.is_some() {
            (
                Some(nn::linear(path / "pfilm1", cfg.f_macro, 64, Default::default())),
                Some(linear_zero(path / "pfilm2", 64, 2 * d_path, true)),
            )
        } else {
            (None, None)
        };
        let d_patch = (d / 2).max(32);
        let patch_enc = if cfg.arch == Intraday5mArch::AxialPatch && cfg.seq_len >= 6 {
            Some(MultiDayPatchEncoder::new(path / "patch_enc", d_patch, cfg.f_macro, 2, cfg.dropout))
        } else {
            None
        };
        let bar_tf = if cfg.arch == Intraday5mArch::NanoTransformer && cfg.seq_len > 1 {
            Some(CausalBarTransformer::new(path / "bar_tf", d_path, cfg.f_macro, 3, cfg.dropout))
        } else {
            None
        };

        let in_dim = 2 * fs
            + if path_enc.is_some() || bar_tf.is_some() { d_path } else { 0 }
            + if patch_enc.is_some() { d_patch } else { 0 };
        let dcn_layers = if cfg.arch == Intraday5mArch::CrossFactorMoe {
            (0..cfg.n_dcn_layers)
                .map(|i| DcnCrossLayer::new(path / format!("dcn_{i}"), d, (d / 4).max(32), cfg.dropout))
                .collect()
        } else {
            Vec::new()
        };
        let moe = if cfg.arch == Intraday5mArch::CrossFactorMoe && cfg.n_experts > 0 {
            let hidden = if cfg.n_experts == 1 { d * 4 } else { d * 2 };
            Some(MacroRegimeMoE::new(
                path / "moe",
                d,
                hidden,
                cfg.f_macro,
                cfg.n_experts,
                cfg.dropout,
            ))
        } else {
            None
        };
        let use_dense_axial = matches!(cfg.arch, Intraday5mArch::AxialPatch | Intraday5mArch::AxialConv)
            || (cfg.arch == Intraday5mArch::NanoTransformer && !cfg.latent_moe);
        let axial_ffns = if use_dense_axial {
            (0..cfg.n_cross_layers.max(1))
                .map(|i| {
                    MacroRegimeMoE::new(
                        path / format!("axial_ffn_{i}"),
                        d,
                        d * 3,
                        cfg.f_macro,
                        1, // Pure dense FiLM FFN, ZERO MoE!
                        cfg.dropout,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let latent_moes = if cfg.arch == Intraday5mArch::NanoTransformer && cfg.latent_moe {
            (0..cfg.n_cross_layers.max(1))
                .map(|i| {
                    LatentMoE::new(
                        path / format!("latent_moe_{i}"),
                        d,
                        cfg.f_macro,
                        cfg.n_experts.max(8),
                        cfg.dropout,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let (cs_resid_lambdas, cs_x0_lambdas) = if cfg.arch == Intraday5mArch::NanoTransformer {
            let nl = cfg.n_cross_layers.max(1) as i64;
            (
                Some(path.var("cs_resid_lambdas", &[nl], nn::Init::Const(1.0))),
                Some(path.var("cs_x0_lambdas", &[nl], nn::Init::Const(0.1))),
            )
        } else {
            (None, None)
        };
        let trees = if cfg.arch == Intraday5mArch::NeuralTrees {
            Some(ObliviousTreeEnsemble::new(
                path / "trees",
                in_dim,
                cfg.f_macro,
                cfg.n_trees.max(64),
                cfg.tree_depth.clamp(3, 6),
                d,
            ))
        } else {
            None
        };
        let factor_blocks = (0..cfg.n_cross_layers)
            .map(|i| {
                FullFactorBlock::new(
                    path / format!("factor_{i}"),
                    d,
                    cfg.n_sectors,
                    cfg.n_latent_factors,
                    cfg.dropout,
                )
            })
            .collect();

        Self {
            cfg: cfg.clone(),
            wide_mu: linear_zero(path / "wide_mu", 2 * fs, nh, false),
            wide_alpha: linear_zero(path / "wide_alpha", 2 * fs, 1, false),
            sector_emb: nn::embedding(path / "sector_emb", cfg.n_sectors, d, Default::default()),
            path_enc,
            path_film1,
            path_film2,
            patch_enc,
            bar_tf,
            deep_in: nn::linear(path / "deep_in", in_dim, d, Default::default()),
            dcn_layers,
            moe,
            axial_ffns,
            latent_moes,
            cs_resid_lambdas,
            cs_x0_lambdas,
            trees,
            factor_blocks,
            deep_mu_h: nn::linear(path / "deep_mu_h", d, d, Default::default()),
            deep_mu_o: linear_zero(path / "deep_mu_o", d, nh, true),
            deep_alpha_h: nn::linear(path / "deep_alpha_h", d + nh, d / 2, Default::default()),
            deep_alpha_o: linear_zero(path / "deep_alpha_o", d / 2, 1, true),
            wide_mu_over: cfg
                .dual_overnight
                .then(|| linear_zero(path / "wide_mu_over", 2 * fs, nh, false)),
            wide_alpha_over: cfg
                .dual_overnight
                .then(|| linear_zero(path / "wide_alpha_over", 2 * fs, 1, false)),
            deep_mu_o_over: cfg
                .dual_overnight
                .then(|| linear_zero(path / "deep_mu_o_over", d, nh, true)),
            deep_alpha_o_over: cfg
                .dual_overnight
                .then(|| linear_zero(path / "deep_alpha_o_over", d / 2, 1, true)),
            vol_h: nn::linear(path / "vol_h", d, d / 2, Default::default()),
            vol_o: linear_zero(path / "vol_o", d / 2, nh, true),
        }
    }

    pub fn forward(
        &self,
        x_stock: &Tensor,      // [B, N, F_stock] bf16
        x_seq: &Tensor,        // [B, N, L, P] bf16
        x_macro: &Tensor,      // [B, F_macro] bf16
        is_overnight: &Tensor, // [B] bool
        sector_ids: &Tensor,   // [B, N] i64
        stock_mask: &Tensor,   // [B, N] bool
        train: bool,
    ) -> Intraday5mOutput {
        let kind = x_stock.kind();
        let sz = x_stock.size();
        let (b, n) = (sz[0], sz[1]);
        let m_f = stock_mask.unsqueeze(-1).to_kind(kind);

        // 1. Wide representation: `[x_t, exact_sector_demeaned(x_t)]`
        let x_sec = sector_demean(x_stock, sector_ids, stock_mask, self.cfg.n_sectors);
        let x_wide = Tensor::cat(&[x_stock, &x_sec], -1) * &m_f; // [B, N, 2*F]
        let x_wide_f = x_wide.to_kind(Kind::Float);
        let wide_mu = x_wide_f.linear(&self.wide_mu.ws, self.wide_mu.bs.as_ref());
        let wide_alpha = x_wide_f.linear(&self.wide_alpha.ws, self.wide_alpha.bs.as_ref()).squeeze_dim(-1);

        // 2. Temporal 5-minute sequence branch (`CausalBarTransformer` for `NanoTransformer`, ZERO convs!)
        let x_all = if let Some(ref btf) = self.bar_tf {
            let t_emb = btf.forward(x_seq, x_macro, train) * &m_f;
            Tensor::cat(&[&x_wide, &t_emb], -1)
        } else if let Some(ref penc) = self.path_enc {
            let (fg, fb) = if let (Some(f1), Some(f2)) = (&self.path_film1, &self.path_film2) {
                let fl = linear_cast(&linear_cast(x_macro, f1).silu(), f2).chunk(2, -1);
                (
                    Some((fl[0].tanh() * 0.5 + 1.0).unsqueeze(1)),
                    Some(fl[1].unsqueeze(1)),
                )
            } else {
                (None, None)
            };
            // For `AxialPatch`, feed the most recent 16 fine 5m bars to `BarPathEncoder` while
            // feeding the full multi-day `x_seq` (e.g. L=156 bars = 2 days!) to `MultiDayPatchEncoder`!
            let x_fine = if self.patch_enc.is_some() && x_seq.size()[2] > 16 {
                let l = x_seq.size()[2];
                x_seq.narrow(2, l - 16, 16)
            } else {
                x_seq.shallow_clone()
            };
            let p_emb = if self.cfg.arch == Intraday5mArch::AxialConv {
                penc.forward_ema_pool(&x_fine, fg.as_ref(), fb.as_ref(), train) * &m_f
            } else {
                penc.forward(&x_fine, fg.as_ref(), fb.as_ref(), train) * &m_f
            };
            if let Some(ref mpe) = self.patch_enc {
                let m_emb = mpe.forward(x_seq, x_macro, train) * &m_f;
                Tensor::cat(&[&x_wide, &p_emb, &m_emb], -1)
            } else {
                Tensor::cat(&[&x_wide, &p_emb], -1)
            }
        } else {
            x_wide.shallow_clone()
        };

        let sec_e = self
            .sector_emb
            .ws
            .to_kind(kind)
            .index_select(0, &sector_ids.reshape([-1]))
            .reshape([b, n, self.cfg.d_model]);

        // 3. Family-specific nonlinear deep trunk
        let mut h = match self.cfg.arch {
            Intraday5mArch::CrossFactorMoe => {
                let z0 = linear_cast(&x_all, &self.deep_in).silu() + &sec_e;
                let mut z = z0.shallow_clone();
                for dcn in &self.dcn_layers {
                    z = dcn.forward(&z0, &z, train);
                }
                if let Some(ref moe) = self.moe {
                    z = moe.forward(&z, x_macro, train);
                }
                z * &m_f
            }
            Intraday5mArch::NeuralTrees => {
                let base = linear_cast(&x_all, &self.deep_in).silu() + &sec_e;
                let tree_out = self
                    .trees
                    .as_ref()
                    .expect("trees present")
                    .forward(&x_all, x_macro)
                    .to_kind(kind);
                (base + tree_out.dropout(self.cfg.dropout, train)) * &m_f
            }
            Intraday5mArch::PathTcn
            | Intraday5mArch::AxialPatch
            | Intraday5mArch::AxialConv
            | Intraday5mArch::NanoTransformer => {
                (linear_cast(&x_all, &self.deep_in).silu() + &sec_e) * &m_f
            }
        };

        // 4. Full-Universe Scale-Invariant Stat-Arb Cluster Residual & Leader Spillover Blocks
        // Causal liquidity weight from `log_adv_cs` (col 48 when f_stock >= 49, else uniform 0.5)
        let liq_w = if self.cfg.f_stock >= 49 {
            (x_stock.select(-1, 48).to_kind(Kind::Float) * 1.5).sigmoid().unsqueeze(-1)
        } else {
            Tensor::full([b, n, 1], 0.5, (Kind::Float, x_stock.device()))
        };
        if self.cfg.arch == Intraday5mArch::NanoTransformer {
            // Modded-NanoGPT-style interleaved Cross-Stock Transformer with `x0` residual mixing!
            let x0_cs = rms_norm(&h) * &m_f;
            let n_layers = self
                .factor_blocks
                .len()
                .max(self.axial_ffns.len())
                .max(self.latent_moes.len());
            for i in 0..n_layers {
                if let (Some(rl), Some(xl)) = (&self.cs_resid_lambdas, &self.cs_x0_lambdas) {
                    h = (&h * rl.select(0, i as i64).to_kind(kind)
                        + &x0_cs * xl.select(0, i as i64).to_kind(kind))
                        * &m_f;
                }
                if let Some(fblk) = self.factor_blocks.get(i) {
                    h = fblk.forward(&h, &liq_w, sector_ids, stock_mask, train);
                }
                if let Some(lmoe) = self.latent_moes.get(i) {
                    h = lmoe.forward(&h, x_macro, train) * &m_f;
                } else if let Some(ffn) = self.axial_ffns.get(i) {
                    h = ffn.forward(&h, x_macro, train) * &m_f;
                }
            }
        } else if matches!(self.cfg.arch, Intraday5mArch::AxialPatch | Intraday5mArch::AxialConv) {
            // Interleaved Macro-FiLM Dense FFN <-> Full-Universe Cross-Stock Factor Block (ZERO MoE!)
            let n_layers = self.axial_ffns.len().max(self.factor_blocks.len());
            for i in 0..n_layers {
                if let Some(ffn) = self.axial_ffns.get(i) {
                    h = ffn.forward(&h, x_macro, train) * &m_f;
                }
                if let Some(fblk) = self.factor_blocks.get(i) {
                    h = fblk.forward(&h, &liq_w, sector_ids, stock_mask, train);
                }
            }
        } else {
            for fblk in &self.factor_blocks {
                h = fblk.forward(&h, &liq_w, sector_ids, stock_mask, train);
            }
        }

        // 5. FP32 Residual Output Heads (Wide Anchor + Deep Nonlinear Residual, with optional Dual Overnight Regime!)
        let hf = rms_norm(&h).to_kind(Kind::Float);
        let dh = hf
            .linear(&self.deep_mu_h.ws, self.deep_mu_h.bs.as_ref())
            .silu()
            .dropout(self.cfg.dropout, train);
        let deep_mu_in = dh.linear(&self.deep_mu_o.ws, self.deep_mu_o.bs.as_ref());
        let mu_intra = &wide_mu + &deep_mu_in;
        let mu_z = if let (Some(w_ov), Some(d_ov)) = (&self.wide_mu_over, &self.deep_mu_o_over) {
            let ov = is_overnight.to_kind(Kind::Float).reshape([b, 1, 1]);
            let mu_ov = x_wide_f.linear(&w_ov.ws, w_ov.bs.as_ref()) + dh.linear(&d_ov.ws, d_ov.bs.as_ref());
            &mu_intra * (1.0 - &ov) + mu_ov * ov
        } else {
            mu_intra
        };

        let a_in = Tensor::cat(&[&hf, &mu_z.detach()], -1);
        let ah = a_in
            .linear(&self.deep_alpha_h.ws, self.deep_alpha_h.bs.as_ref())
            .silu()
            .dropout(self.cfg.dropout, train);
        let al_intra = &wide_alpha
            + ah.linear(&self.deep_alpha_o.ws, self.deep_alpha_o.bs.as_ref())
                .squeeze_dim(-1);
        let alpha = if let (Some(wa_ov), Some(da_ov)) = (&self.wide_alpha_over, &self.deep_alpha_o_over) {
            let ov = is_overnight.to_kind(Kind::Float).reshape([b, 1]);
            let al_ov = x_wide_f.linear(&wa_ov.ws, wa_ov.bs.as_ref()).squeeze_dim(-1)
                + ah.linear(&da_ov.ws, da_ov.bs.as_ref()).squeeze_dim(-1);
            &al_intra * (1.0 - &ov) + al_ov * ov
        } else {
            al_intra
        };

        let vh = hf.linear(&self.vol_h.ws, self.vol_h.bs.as_ref()).silu();
        let pred_log_rv = (vh.linear(&self.vol_o.ws, self.vol_o.bs.as_ref()) / 2.5).tanh() * 2.5;

        Intraday5mOutput {
            mu_z,
            pred_log_rv,
            alpha,
        }
    }
}

/// Horizon-weighted differentiable Cross-Sectional IC + ICIR loss (`[B, N, H]`):
/// directly maximizes BOTH mean cross-sectional IC AND cross-timestamp consistency (ICIR)!
/// When `stock_weights` (`[B, N, 1]`, positive causal liquidity weights) is provided, computes exact
/// weighted Pearson correlation so capacity focuses on low-spread liquid names!
pub fn cs_icir_loss(
    pred: &Tensor,                 // [B, N, H]
    target: &Tensor,               // [B, N, H]
    mask: &Tensor,                 // [B, N, H] bool
    horizon_weights: &[f32; N_HORIZONS_5M],
    icir_weight: f64,
    stock_weights: Option<&Tensor>, // [B, N, 1] positive f32
) -> (Tensor, Tensor) {
    let m_bool = mask.to_kind(Kind::Float);
    let m = match stock_weights {
        Some(w) => &m_bool * w,
        None => m_bool.shallow_clone(),
    };
    let cnt = m.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
    let p_mean = (pred * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
    let y_mean = (target * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
    let pc = (pred - p_mean) * &m_bool;
    let yc = (target - y_mean) * &m_bool;
    let cov = (&pc * &yc * &m).sum_dim_intlist([1i64].as_slice(), false, Kind::Float); // [B, H]
    let pn = (pc.square() * &m).sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let yn = (yc.square() * &m).sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let ic = cov / (pn * yn); // [B, H]
    let valid_b = m_bool.sum_dim_intlist([1i64].as_slice(), false, Kind::Float).ge(20.0).to_kind(Kind::Float);
    let v_cnt = valid_b.sum_dim_intlist([0i64].as_slice(), false, Kind::Float).clamp_min(1.0); // [H]
    let mean_ic = (&ic * &valid_b).sum_dim_intlist([0i64].as_slice(), false, Kind::Float) / &v_cnt; // [H]
    let var_ic = ((&ic - mean_ic.unsqueeze(0)).square() * &valid_b)
        .sum_dim_intlist([0i64].as_slice(), false, Kind::Float)
        / &v_cnt;
    let icir = &mean_ic / (var_ic.clamp_min(1e-8).sqrt() + 0.05);
    let hw = Tensor::from_slice(horizon_weights).to_device(pred.device());
    let hw = &hw / hw.sum(Kind::Float).clamp_min(1e-8);
    let obj = ((&mean_ic + &icir * icir_weight) * &hw).sum(Kind::Float);
    (-obj, (&mean_ic * &hw).sum(Kind::Float))
}

/// Within-sector demeaned IC + ICIR loss (`[B, N, H]`): exact alignment with sector-neutral trading!
pub fn within_sector_icir_loss(
    pred: &Tensor,
    target: &Tensor,
    sector_ids: &Tensor,
    mask: &Tensor,
    n_sectors: i64,
    horizon_weights: &[f32; N_HORIZONS_5M],
    icir_weight: f64,
    stock_weights: Option<&Tensor>,
) -> Tensor {
    let m_bool = mask.to_kind(Kind::Float);
    let m = match stock_weights {
        Some(w) => &m_bool * w,
        None => m_bool.shallow_clone(),
    };
    let onehot = sector_ids
        .clamp(0, n_sectors - 1)
        .one_hot(n_sectors)
        .to_kind(Kind::Float); // [B, N, S]
    let oh_t = onehot.transpose(1, 2); // [B, S, N]
    let sc = oh_t.bmm(&m).clamp_min(1.0); // [B, S, H]
    let p_sm = oh_t.bmm(&(pred * &m)) / &sc;
    let y_sm = oh_t.bmm(&(target * &m)) / &sc;
    let p_rel = (pred - onehot.bmm(&p_sm)) * &m_bool;
    let y_rel = (target - onehot.bmm(&y_sm)) * &m_bool;
    let (loss, _) = cs_icir_loss(&p_rel, &y_rel, mask, horizon_weights, icir_weight, stock_weights);
    loss
}

/// Smooth turnover penalty across consecutive decision blocks (`[n_blocks * bl, N, ...]`).
pub fn block_smoothness_loss(pred: &Tensor, mask: &Tensor, block_len: i64) -> Tensor {
    if block_len < 2 {
        return Tensor::zeros([], (Kind::Float, pred.device()));
    }
    let sz = pred.size();
    let b = sz[0];
    if b < block_len || b % block_len != 0 {
        return Tensor::zeros([], (Kind::Float, pred.device()));
    }
    let nb = b / block_len;
    let n = sz[1];
    let p3 = if pred.dim() == 3 {
        let h = sz[2];
        // Cross-sectionally normalize per (b, h) so smoothness doesn't just shrink prediction scale to 0!
        let m = mask.to_kind(Kind::Float);
        let cnt = m.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
        let mu = (pred * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let pc = (pred - mu) * &m;
        let sd = (pc.square().sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt + 1e-6).sqrt();
        (pc / sd).reshape([nb, block_len, n, h])
    } else {
        let m = mask.to_kind(Kind::Float);
        let cnt = m.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0);
        let mu = (pred * &m).sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt;
        let pc = (pred - mu) * &m;
        let sd = (pc.square().sum_dim_intlist([1i64].as_slice(), true, Kind::Float) / &cnt + 1e-6).sqrt();
        (pc / sd).reshape([nb, block_len, n, 1])
    };
    let m4 = if mask.dim() == 3 {
        mask.to_kind(Kind::Float).reshape([nb, block_len, n, sz[2]])
    } else {
        mask.to_kind(Kind::Float).reshape([nb, block_len, n, 1])
    };
    let diff = p3.narrow(1, 1, block_len - 1) - p3.narrow(1, 0, block_len - 1);
    let both = m4.narrow(1, 1, block_len - 1) * m4.narrow(1, 0, block_len - 1);
    (diff.square() * &both).sum(Kind::Float) / both.sum(Kind::Float).clamp_min(1.0)
}

/// Exact QLIKE volatility forecasting loss on `pred_log_rv` vs `target_log_rv`.
pub fn qlike_vol_loss_5m(pred_log_rv: &Tensor, target_log_rv: &Tensor, mask: &Tensor) -> Tensor {
    let diff = (target_log_rv - pred_log_rv).clamp(-3.0, 3.0);
    let ratio = (diff * 2.0).exp();
    let ql = &ratio - ratio.log() - 1.0;
    let m = mask.to_kind(Kind::Float);
    (ql * &m).sum(Kind::Float) / m.sum(Kind::Float).clamp_min(1.0)
}
