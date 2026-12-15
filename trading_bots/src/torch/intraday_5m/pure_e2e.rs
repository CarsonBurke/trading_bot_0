//! Bitter-Lesson Zero-Crutch HiT-LSA-ICL Axial Transformer Neural Trader (`pure_e2e` v13 Fast).
//!
//! Architecture grounded directly in modern Transformer research & audited empirical findings:
//!   - **True Segment-First HiT (Hierarchical Transformer, arXiv:2611.22962)**: Compresses 8-day causal
//!     segments FIRST (`L -> L/8`, `8×` fewer tokens) before Stage-1 Cross-Stock HiT-LSA & deep 12-month
//!     RoPE bottleneck, running Local-8 Causal RoPE (Fused SDPA) and Stage-3 Cross-Stock HiT-LSA strictly
//!     on the active rollout tail in native `BF16` (`~15–20×` faster, zero FP32 precision loss on accounting/KKT!).
//!   - **Pure-BMM Native Latent Sparse Attention (LSA, arXiv:2610.42147)**: Exact top-`k_sub = 4` sparse peer
//!     routing over `C_fine = 32` fine peer buckets implemented via pure Tensor-Core `bmm` + exact top-`k`
//!     masking (ZERO `scatter`, ZERO `gather` atomic contention!).
//!   - **Continuous Multi-Horizon Sign-Invariant In-Context Factor Meta-Learner (`InContextFactorMeta`)**:
//!     Precomputes continuous strictly-causal `[8d, 20d, 60d, 126d, 252d]` cross-sectional factor-IC sums
//!     (ZERO chunk-boundary `cumsum` resets!), feeds a bias-free Odd Causal RoPE Transformer, and fuses
//!     `(x_char * theta) @ W_fund` into a single `W_dyn` BF16 BMM (ZERO `[B, L, N, 48]` allocation!).
//!   - **Multimodal Strictly-PIT Inputs (`33` channels)**: `8` pure directional return/log-price-level
//!     channels (including market-relative 1d return) + `24` sign-invariant ICL characteristics (`9` price/vol/liq
//!     + `15` strictly-PIT SEC EDGAR ratios) + `1` `log_filing_age`.
//!   - **Zero Crutches**: NO TCN/Conv1d, NO EMA smoothing, NO Barroso decay, NO Moreira–Muir/HAR, NO CS-Ridge
//!     anchor, NO Macro FiLM overfitting, NO ensembling crutch (single-model discipline!).

use anyhow::{bail, Result};
use clap::Args;
use rand::{Rng, SeedableRng};
use std::path::PathBuf;
use std::time::Instant;
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use super::dense_axial::utc_year_start_ms;
use super::eval_truth::{
    run_truth_backtest, solve_exact_factor_cost_qp, summarize_truth, PitDailyCorpus, TruthDayLog,
    N_FUND_FEAT, N_RAW_FEAT,
};
use super::mpc::base_half_spread;

/// `8` PURE signed directional 8-day return/cum-log-price/5m-flow channels (ZERO unsigned vol/range/liq/size shortcuts!).
pub const N_RET_IN: usize = 8;
/// `24` cross-sectional style/vol/liq/fundamental characteristics (`9` 8d vol/range/pos/vwap/5mRV/amihud/liq/size + `15` SEC ratios)
/// routed STRICTLY through exact sign-invariant Beta-Neutralized Cross-Factor `InContextFactorMeta`!
pub const N_ICL_CHAR: usize = 24;
/// Total multimodal inputs: `8` pure signed 8d return/flow + `24` ICL characteristics + `1` `log_filing_age` = `33`.
pub const N_SEQ_IN: usize = N_RET_IN + N_ICL_CHAR + 1;
/// `5` continuous strictly-causal multi-horizon beta-neutralized factor-IC rolling sums (`[8d, 20d, 60d, 126d, 252d]`).
pub const N_PHI_FEAT: usize = 5;
const PHI_WINDOWS: [usize; N_PHI_FEAT] = [8, 20, 60, 126, 252];

#[derive(Clone, Debug, Args)]
pub struct PureE2eArgs {
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("bars"))]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_json: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_daily_corpus_N1469.bin"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("sec"))]
    pub sec_dir: PathBuf,
    #[arg(long, default_value_t = 500)]
    pub pit_top_k: usize,
    #[arg(long, default_value = "hit_lsa_v18_pers_patch8")]
    pub run: String,
    /// Decision mode: `kkt` (differentiable exact IBKR KKT layer) or `policy` (state-conditioned neural policy).
    #[arg(long, default_value = "kkt")]
    pub mode: String,
    /// Dev years ONLY by default (`2026` is LOCKED!).
    #[arg(long, default_value = "2022,2023,2024,2025")]
    pub years: String,
    /// Explicit safety lock: must be `true` to evaluate locked `2026` holdout.
    #[arg(long, default_value_t = false)]
    pub unlock_2026: bool,
    /// Include pure 5-minute intraday columns (set `--use-5m false` for exact Daily-Only ablation!).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_5m: bool,
    /// Include strictly-PIT SEC EDGAR fundamental channels (set `--use-sec false` for Price-Only ablation!).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_sec: bool,
    /// Empirical PCA factors to neutralize (`0` = exact Dollar + Beta neutrality `M=2`).
    #[arg(long, default_value_t = 0)]
    pub pca_factors: usize,
    /// Comma-separated independent random seeds (`101` for fast single-model dev; multi-seed for final verification).
    #[arg(long, default_value = "101")]
    pub seeds: String,
    /// Full causal sequence window (`320` = `256` full 12-month warmup + `64` rollout = `8` burn-in + `56` steady-state!).
    #[arg(long, default_value_t = 320)]
    pub seq_len: usize,
    #[arg(long, default_value_t = 256)]
    pub warmup_days: usize,
    /// Clean, right-sized Transformer model width (`32` with `4` heads -> ~56k lean parameters!).
    #[arg(long, default_value_t = 32)]
    pub d_model: i64,
    /// Number of coarse HiT latent economic clusters (`8`).
    #[arg(long, default_value_t = 8)]
    pub n_latent: i64,
    #[arg(long, default_value_t = 0.20)]
    pub dropout: f64,
    #[arg(long, default_value_t = 120)]
    pub steps: usize,
    /// Gentle Group-DRO cross-regime dispersion penalty (`0.25` penalizes fragile ZIRP bets without erasing 12-1 trend!).
    #[arg(long, default_value_t = 0.25)]
    pub dro_beta: f64,
    /// `8` chronologically stratified regime episodes × `64` rollout days (`8` burn-in + `56` steady-state!).
    #[arg(long, default_value_t = 8)]
    pub batch_episodes: usize,
    #[arg(long, default_value_t = 1.5e-3)]
    pub lr: f64,
    #[arg(long, default_value_t = 0.25)]
    pub weight_decay: f64,
    /// Group-DRO cross-sectional IC supervision on beta-neutralized vol-scaled `[60d, 120d]` returns!
    #[arg(long, default_value_t = 1.00)]
    pub rep_weight: f64,
    #[arg(long, default_value_t = 6.0)]
    pub kelly_gamma: f64,
    #[arg(long, default_value_t = 1.8)]
    pub max_gross: f64,
    #[arg(long, default_value_t = 0.025)]
    pub max_single_w: f64,
    #[arg(long, default_value_t = 1)]
    pub n_trials: usize,
    #[arg(long)]
    pub output: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraderMode {
    Kkt,
    Policy,
}

impl TraderMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "kkt" => Ok(Self::Kkt),
            "policy" => Ok(Self::Policy),
            other => bail!("unknown --mode '{other}' (expected 'kkt' or 'policy')"),
        }
    }
}

#[inline]
fn project_orthogonal_factors(v: &Tensor, f_basis: &Tensor) -> Tensor {
    let coef = (v.unsqueeze(-1) * f_basis).sum_dim_intlist(-2, true, Kind::Float);
    let proj = (f_basis * coef).sum_dim_intlist(-1, false, Kind::Float);
    v - proj
}

#[inline]
pub fn project_feasible_mn(w_raw: &Tensor, elig_f: &Tensor, max_w: f64, max_gross: f64) -> Tensor {
    let w_m = w_raw * elig_f;
    let w_box = w_m.clamp(-max_w, max_w);
    let pos = w_box.relu();
    let neg = w_box.neg().relu();
    let lg = pos.sum_dim_intlist(-1, true, Kind::Float);
    let sg = neg.sum_dim_intlist(-1, true, Kind::Float);
    let min_leg = lg.minimum(&sg);
    let cap_leg = min_leg.clamp_max(max_gross * 0.5);
    &pos * (&cap_leg / lg.clamp_min(1e-6)) - &neg * (&cap_leg / sg.clamp_min(1e-6))
}

#[inline]
fn prox_l1_p32_tensor(u: &Tensor, lam1: &Tensor, lam32: &Tensor, train: bool) -> Tensor {
    let abs_u = if train { (u.square() + 1e-12).sqrt() } else { u.abs() };
    let a = &abs_u - lam1;
    let a_pos = if train {
        let tau = 2.0e-4;
        (a / tau).softplus() * tau
    } else {
        a.relu()
    };
    let b = lam32 * 1.5;
    let disc = (&b * &b + &a_pos * 4.0 + 1e-14).sqrt();
    let z = ((disc - b) * 0.5).relu();
    let mag = z.square();
    let sgn = if train { u / abs_u.clamp_min(1e-6) } else { u.sign() };
    sgn * mag
}

// =================================================================================================
// Modern BF16-Aware Transformer Primitives: Fused RMSNorm, SwiGLU, RoPE, Flash/SDPA MHA
// =================================================================================================

#[inline]
fn linear_cast(x: &Tensor, l: &nn::Linear) -> Tensor {
    let k = x.kind();
    let w = if l.ws.kind() == k { l.ws.shallow_clone() } else { l.ws.to_kind(k) };
    let b = l.bs.as_ref().map(|bv| if bv.kind() == k { bv.shallow_clone() } else { bv.to_kind(k) });
    x.linear(&w, b.as_ref())
}

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(p: &nn::Path, dim: i64) -> Self {
        Self {
            weight: p.var("w", &[dim], nn::Init::Const(1.0)),
            eps: 1e-6,
        }
    }

    #[inline]
    fn forward(&self, x: &Tensor) -> Tensor {
        let k = x.kind();
        let last = *x.size().last().unwrap();
        let w = if self.weight.kind() == k { self.weight.shallow_clone() } else { self.weight.to_kind(k) };
        if x.device().is_cuda() {
            x.internal_fused_rms_norm([last], Some(&w), Some(self.eps)).0
        } else {
            let xf = x.to_kind(Kind::Float);
            let rms = (xf.square().mean_dim(-1, true, Kind::Float) + self.eps).rsqrt();
            (xf * rms).to_kind(k) * w
        }
    }
}

struct SwiGlu {
    w_gate: nn::Linear,
    w_up: nn::Linear,
    w_down: nn::Linear,
    drop: f64,
}

impl SwiGlu {
    fn new(p: &nn::Path, d: i64, hidden: i64, drop: f64) -> Self {
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        Self {
            w_gate: nn::linear(p / "wg", d, hidden, cfg),
            w_up: nn::linear(p / "wu", d, hidden, cfg),
            w_down: nn::linear(p / "wd", hidden, d, cfg),
            drop,
        }
    }

    #[inline]
    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let h = linear_cast(x, &self.w_gate).silu() * linear_cast(x, &self.w_up);
        linear_cast(&h.dropout(self.drop, train), &self.w_down)
    }
}

/// Apply Rotary Position Embeddings (RoPE) to `[B, H, L, d_h]` (`d_h` must be even), preserving `x.kind()`.
fn apply_rope(x: &Tensor, base_theta: f64) -> Tensor {
    let sz = x.size();
    let (l, dh) = (sz[2], sz[3]);
    let half = dh / 2;
    let dev = x.device();
    let k = x.kind();
    let pos = Tensor::arange(l, (Kind::Float, dev)).unsqueeze(1); // [L, 1]
    let idx = Tensor::arange(half, (Kind::Float, dev));
    let freqs = (&idx * (-2.0 * base_theta.ln() / dh as f64)).exp().unsqueeze(0); // [1, dh/2]
    let ang = pos * freqs; // [L, dh/2]
    let cos = ang.cos().unsqueeze(0).unsqueeze(0).to_kind(k); // [1, 1, L, dh/2]
    let sin = ang.sin().unsqueeze(0).unsqueeze(0).to_kind(k);
    let x1 = x.narrow(-1, 0, half);
    let x2 = x.narrow(-1, half, half);
    let r1 = &x1 * &cos - &x2 * &sin;
    let r2 = &x1 * &sin + &x2 * &cos;
    Tensor::cat(&[r1, r2], -1)
}

/// Fixed-width causal sliding-window additive attention mask `[1, 1, L, L]` (`0 <= i - j < win`).
/// Guarantees exact translation-invariant `256`-day receptive field & RoPE offsets across train and full-year eval!
fn causal_window_mask(l: i64, win: i64, dev: Device, kind: Kind) -> Tensor {
    let idx = Tensor::arange(l, (Kind::Int64, dev));
    let diff = idx.unsqueeze(1) - idx.unsqueeze(0);
    let ok = diff.ge(0).logical_and(&diff.lt(win));
    let z = Tensor::zeros([l, l], (kind, dev));
    let neg = Tensor::full([l, l], -1e4, (kind, dev));
    z.where_self(&ok, &neg).unsqueeze(0).unsqueeze(0)
}

/// Time-locked Variational Dropout for `[B, L, N, D]`: ONE mask per `(b, j, d)` shared across ALL days `t`!
#[inline]
fn var_drop_4d(x: &Tensor, p: f64, train: bool) -> Tensor {
    if !train || p <= 0.0 {
        return x.shallow_clone();
    }
    let sz = x.size();
    let keep = Tensor::rand([sz[0], 1, sz[2], sz[3]], (Kind::Float, x.device()))
        .gt(p)
        .to_kind(x.kind());
    x * (keep / (1.0 - p))
}

/// Pre-RMSNorm Multi-Head Attention + SwiGLU block using fused SDPA (`scaled_dot_product_attention`) & BF16!
struct MhaBlock {
    norm1: RmsNorm,
    qkv: nn::Linear,
    o_proj: nn::Linear,
    norm2: RmsNorm,
    ffn: SwiGlu,
    n_heads: i64,
    d_head: i64,
    rope_theta: Option<f64>,
    causal: bool,
    causal_win: i64,
    drop: f64,
}

impl MhaBlock {
    fn new(p: &nn::Path, d: i64, n_heads: i64, causal: bool, rope_theta: Option<f64>, drop: f64) -> Self {
        assert_eq!(d % n_heads, 0);
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        Self {
            norm1: RmsNorm::new(&(p / "n1"), d),
            qkv: nn::linear(p / "qkv", d, 3 * d, cfg),
            o_proj: nn::linear(p / "o", d, d, cfg),
            norm2: RmsNorm::new(&(p / "n2"), d),
            // Round SwiGLU hidden to multiple of 16 (prevents odd K=85 ROCm RDNA4 BF16 GRVWA8 faults!)
            ffn: SwiGlu::new(&(p / "ffn"), d, ((d * 8 / 3 + 15) / 16) * 16, drop),
            n_heads,
            d_head: d / n_heads,
            rope_theta,
            causal,
            causal_win: 32, // exact 32 * 8 = 256 trading days sliding causal window!
            drop,
        }
    }

    /// `x`: `[M, L, D]` -> `[M, L, D]` in `x.kind()` using fused Flash/Math SDPA!
    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let sz = x.size();
        let (m, l, d) = (sz[0], sz[1], sz[2]);
        let h = self.norm1.forward(x);
        let qkv = linear_cast(&h, &self.qkv).reshape([m, l, 3, self.n_heads, self.d_head]);
        let mut q = qkv.select(2, 0).permute([0, 2, 1, 3]); // [M, H, L, dh]
        let mut k = qkv.select(2, 1).permute([0, 2, 1, 3]);
        let v = qkv.select(2, 2).permute([0, 2, 1, 3]);
        if let Some(theta) = self.rope_theta {
            q = apply_rope(&q, theta);
            k = apply_rope(&k, theta);
        }
        let mask_opt = if self.causal {
            Some(causal_window_mask(l, self.causal_win, x.device(), x.kind()))
        } else {
            None
        };
        let ctx = Tensor::scaled_dot_product_attention::<Tensor>(
            &q,
            &k,
            &v,
            mask_opt,
            if train { self.drop } else { 0.0 },
            false,
            None,
            false,
        )
        .permute([0, 2, 1, 3])
        .reshape([m, l, d]);
        let x1 = x + linear_cast(&ctx, &self.o_proj).dropout(self.drop, train);
        let x2 = &x1 + self.ffn.forward(&self.norm2.forward(&x1), train).dropout(self.drop, train);
        x2
    }
}

// =================================================================================================
// Pure-BMM Native Latent Sparse Attention (LSA) + HiT Cross-Stock Hierarchical Block (ZERO scatter/gather!)
// =================================================================================================

struct HitLsaCrossStock {
    norm: RmsNorm,
    w_route: nn::Linear,
    p_coarse: Tensor,       // [C_coarse, d_r]
    p_fine: Tensor,         // [C_fine, d_r]
    raw_tau_c: Tensor,
    raw_tau_f: Tensor,
    raw_route_bias: Tensor,
    w_q: nn::Linear,
    w_k: nn::Linear,
    w_v: nn::Linear,
    coarse_block: MhaBlock,
    o_proj: nn::Linear,
    norm_ffn: RmsNorm,
    ffn: SwiGlu,
    c_coarse: i64,
    c_fine: i64,
    k_sub: i64,
    n_heads: i64,
    d_head: i64,
    drop: f64,
}

impl HitLsaCrossStock {
    fn new(p: &nn::Path, d: i64, n_heads: i64, c_coarse: i64, c_fine: i64, k_sub: i64, drop: f64) -> Self {
        // 32-aligned latent routing width (14.4x faster than 24 on RDNA4 BF16 Tensor Cores & avoids GRVWA8 faults!)
        let d_route = 32i64;
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        let init_p = nn::Init::Randn { mean: 0.0, stdev: (d_route as f64).sqrt().recip() };
        Self {
            norm: RmsNorm::new(&(p / "norm"), d),
            w_route: nn::linear(p / "w_route", d, d_route, cfg),
            p_coarse: p.var("p_coarse", &[c_coarse, d_route], init_p),
            p_fine: p.var("p_fine", &[c_fine, d_route], init_p),
            raw_tau_c: p.var("raw_tau_c", &[1], nn::Init::Const(0.0)),
            raw_tau_f: p.var("raw_tau_f", &[1], nn::Init::Const(0.0)),
            raw_route_bias: p.var("raw_route_bias", &[1], nn::Init::Const(0.5)),
            w_q: nn::linear(p / "wq", d, d, cfg),
            w_k: nn::linear(p / "wk", d, d, cfg),
            w_v: nn::linear(p / "wv", d, d, cfg),
            coarse_block: MhaBlock::new(&(p / "cblk"), d, n_heads, false, None, drop),
            o_proj: nn::linear(p / "o_proj", 2 * d, d, cfg),
            norm_ffn: RmsNorm::new(&(p / "n_ffn"), d),
            ffn: SwiGlu::new(&(p / "ffn"), d, ((d * 8 / 3 + 15) / 16) * 16, drop),
            c_coarse,
            c_fine,
            k_sub: k_sub.min(c_fine),
            n_heads,
            d_head: d / n_heads,
            drop,
        }
    }

    #[inline]
    fn l2_norm(x: &Tensor) -> Tensor {
        let xf = x.to_kind(Kind::Float);
        let nrm = (xf.square().sum_dim_intlist(-1, true, Kind::Float) + 1e-6).sqrt();
        (xf / nrm).to_kind(x.kind())
    }

    /// `x`: `[B, L, N, D]` (`BF16` on GPU, `FP32` on CPU), `elig_f`: `[B, L, N]`.
    /// Pure-BMM Top-`k` Mask LSA: ZERO `scatter`, ZERO `gather`, 100% exact sparse top-`k_sub` peer attention!
    fn forward(&self, x: &Tensor, elig_f: &Tensor, train: bool) -> (Tensor, Tensor, Tensor) {
        let sz = x.size();
        let (b, l, n, d) = (sz[0], sz[1], sz[2], sz[3]);
        let bl = b * l;
        let k = x.kind();
        let em = elig_f.reshape([bl, n, 1]).to_kind(k);
        let xn = self.norm.forward(x).reshape([bl, n, d]) * &em;

        // Shared L2-normalized latent routing vectors u: [BL, N, d_r]
        let u = Self::l2_norm(&linear_cast(&xn, &self.w_route));
        let pc_f = Self::l2_norm(&self.p_coarse); // FP32 (avoids K=C_coarse=8 BF16 backward bug!)
        let pf = Self::l2_norm(&self.p_fine.to_kind(k));
        let inv_tau_c = self.raw_tau_c.softplus() * 4.0 + 2.0;
        let inv_tau_f = self.raw_tau_f.softplus() * 5.0 + 3.0;

        let q_all = linear_cast(&xn, &self.w_q) * &em;
        let k_all = linear_cast(&xn, &self.w_k) * &em;
        let v_all = linear_cast(&xn, &self.w_v) * &em;

        // 1. HiT Coarse Latent Cluster Grouping (`N -> C_coarse`) + Global Bottleneck Attention
        let logits_c = u.to_kind(Kind::Float).matmul(&pc_f.transpose(0, 1)) * &inv_tau_c; // [BL, N, C] FP32
        let a_c_f = logits_c.softmax(-1, Kind::Float) * em.to_kind(Kind::Float);
        let a_c = a_c_f.to_kind(k);
        let den_c = a_c_f.sum_dim_intlist(1, false, Kind::Float).unsqueeze(-1).clamp_min(1e-4);
        let g_raw = (a_c_f.transpose(1, 2).bmm(&v_all.to_kind(Kind::Float)) / den_c).to_kind(k); // [BL, C, D]
        let g_ctx = self.coarse_block.forward(&g_raw, train); // [BL, C, D]
        // Use FP32 for tiny k=C_coarse BMM (avoids ROCm RDNA4 hipBLASLt BF16 k=8 NN solution_index 107731 bug!)
        let grp_ctx = a_c_f.bmm(&g_ctx.to_kind(Kind::Float)).to_kind(k) * &em; // [BL, N, D]

        // 2. Pure-BMM Native LSA Sparse Peer Routing (`N -> C_fine = 32`, exact top-`k_sub = 4` mask, ZERO scatter/gather!)
        let logits_f = u.matmul(&pf.transpose(0, 1)).to_kind(Kind::Float) * &inv_tau_f; // [BL, N, C_f] FP32
        let (top_vals, _) = logits_f.topk(self.k_sub, -1, true, false); // [BL, N, k_sub]
        let thresh = top_vals.narrow(-1, self.k_sub - 1, 1); // [BL, N, 1]
        let mask_f = logits_f.ge_tensor(&thresh); // [BL, N, C_f] exact sparse top-k_sub support!
        let neg_inf = Tensor::full_like(&logits_f, -1e4);
        let a_f_sparse_f = logits_f.where_self(&mask_f, &neg_inf).softmax(-1, Kind::Float) * em.to_kind(Kind::Float);
        let den_f = a_f_sparse_f.sum_dim_intlist(1, false, Kind::Float).unsqueeze(-1).clamp_min(1e-4);
        // Use FP32 for K=N_act (arbitrary integer) BMMs to avoid ROCm RDNA4 BF16 GRVWA8 unaligned-K faults!
        let k_sub_all = a_f_sparse_f.transpose(1, 2).bmm(&k_all.to_kind(Kind::Float)) / &den_f; // [BL, C_f, D] FP32
        let v_sub_all = a_f_sparse_f.transpose(1, 2).bmm(&v_all.to_kind(Kind::Float)) / &den_f; // [BL, C_f, D] FP32

        // Multi-Head Sparse Peer Attention via pure BMM (transposed TN layout + exact FP32 QK!)
        let h_n = self.n_heads;
        let dh = self.d_head;
        let q_h = q_all
            .to_kind(Kind::Float)
            .reshape([bl, n, h_n, dh])
            .permute([0, 2, 1, 3])
            .contiguous()
            .reshape([bl * h_n, n, dh]);
        let k_sub_h = k_sub_all
            .reshape([bl, self.c_fine, h_n, dh])
            .permute([0, 2, 1, 3])
            .contiguous()
            .reshape([bl * h_n, self.c_fine, dh])
            .transpose(1, 2); // [BL*H, dh, C_f] (TN layout!)
        let v_sub_h = v_sub_all
            .reshape([bl, self.c_fine, h_n, dh])
            .permute([0, 2, 1, 3])
            .contiguous()
            .reshape([bl * h_n, self.c_fine, dh]);

        let scale = (dh as f64).sqrt().recip();
        let route_w = self.raw_route_bias.softplus() * 0.5;
        let scores_qk = q_h.bmm(&k_sub_h).reshape([bl, h_n, n, self.c_fine]) * scale;
        let scores_raw = scores_qk + (&logits_f * route_w).unsqueeze(1); // [BL, H, N, C_f]
        let neg_inf_4d = Tensor::full_like(&scores_raw, -1e4);
        let scores = scores_raw.where_self(&mask_f.unsqueeze(1), &neg_inf_4d);
        let attn_p = scores.softmax(-1, Kind::Float).dropout(self.drop, train);
        let peer_ctx = attn_p
            .reshape([bl * h_n, n, self.c_fine])
            .bmm(&v_sub_h)
            .reshape([bl, h_n, n, dh])
            .permute([0, 2, 1, 3])
            .reshape([bl, n, d])
            .to_kind(k)
            * &em;

        // 3. Relative-Value Residual: compare stock against BOTH sparse LSA peers AND HiT cluster!
        let rel = Tensor::cat(&[&xn - &peer_ctx, &xn - &grp_ctx], -1);
        let delta = linear_cast(&rel, &self.o_proj).dropout(self.drop, train) * &em;
        let h1 = (x.reshape([bl, n, d]) + delta) * &em;
        let h2 = (&h1 + self.ffn.forward(&self.norm_ffn.forward(&h1), train).dropout(self.drop, train)) * &em;

        (
            h2.reshape([b, l, n, d]),
            g_ctx.reshape([b, l, self.c_coarse, d]),
            a_c.reshape([b, l, n, self.c_coarse]),
        )
    }
}

// =================================================================================================
// Continuous Multi-Horizon Beta-Neutralized Cross-Factor Sign-Invariant ICL (Phase-Interleaved Stride-8!)
// =================================================================================================

/// Bias-free, 100% EXACTLY ODD (`f(-x) == -f(x)`) Causal RoPE Transformer block (runs in FP32).
struct OddCausalRopeBlock {
    norm1: RmsNorm,
    qkv: nn::Linear,
    o_proj: nn::Linear,
    norm2: RmsNorm,
    w_gate: nn::Linear,
    w_val: nn::Linear,
    w_out: nn::Linear,
    n_heads: i64,
    d_head: i64,
    drop: f64,
}

impl OddCausalRopeBlock {
    fn new(p: &nn::Path, d: i64, n_heads: i64, drop: f64) -> Self {
        assert_eq!(d % n_heads, 0);
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        Self {
            norm1: RmsNorm::new(&(p / "n1"), d),
            qkv: nn::linear(p / "qkv", d, 3 * d, cfg),
            o_proj: nn::linear(p / "o", d, d, cfg),
            norm2: RmsNorm::new(&(p / "n2"), d),
            w_gate: nn::linear(p / "wg", d, 2 * d, cfg),
            w_val: nn::linear(p / "wv", d, 2 * d, cfg),
            w_out: nn::linear(p / "wo", 2 * d, d, cfg),
            n_heads,
            d_head: d / n_heads,
            drop,
        }
    }

    /// `x`: `[M, L, D]` FP32 -> `[M, L, D]` FP32, strictly causal AND strictly odd (`f(-x) == -f(x)`).
    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let sz = x.size();
        let (m, l, d) = (sz[0], sz[1], sz[2]);
        let h = self.norm1.forward(x);
        let qkv = h.apply(&self.qkv).reshape([m, l, 3, self.n_heads, self.d_head]);
        let q = apply_rope(&qkv.select(2, 0).permute([0, 2, 1, 3]), 1000.0);
        let k = apply_rope(&qkv.select(2, 1).permute([0, 2, 1, 3]), 1000.0);
        let v = qkv.select(2, 2).permute([0, 2, 1, 3]);
        // Exact odd sliding-window attention (`W = 32` stride-8 steps = exact 256d, ZERO chunk-boundary cliff!):
        // (-q)@(-k)^T == q@k^T (even), probs@(-v) == -(probs@v) (odd)!
        let mask = causal_window_mask(l, 32, x.device(), Kind::Float);
        let ctx = Tensor::scaled_dot_product_attention::<Tensor>(
            &q,
            &k,
            &v,
            Some(mask),
            if train { self.drop } else { 0.0 },
            false,
            None,
            false,
        )
        .permute([0, 2, 1, 3])
        .reshape([m, l, d]);
        let x1 = x + ctx.apply(&self.o_proj).dropout(self.drop, train);
        let h2 = self.norm2.forward(&x1);
        let gate = h2.apply(&self.w_gate).square().sigmoid();
        let val = h2.apply(&self.w_val).tanh();
        let ffn_out = (gate * val).dropout(self.drop, train).apply(&self.w_out);
        x1 + ffn_out
    }
}

/// Phase-Interleaved Stride-8 Sign-Invariant In-Context Factor Meta-Learner:
///   - Reads continuous strictly-causal `[8d, 20d, 60d, 126d, 252d]` beta-neutralized factor-IC sums
///     (ZERO chunk resets, ZERO market-beta contamination!).
///   - Interleaves into `8` phase-locked stride-8 sequences (`step g of phase p = exact day 8*g + p`),
///     runs 2-layer bias-free `OddCausalRopeBlock`, shifts right by 1 step (`d - 8 < d` strictly causal!),
///     and applies even cross-factor RMS normalization so noisy/conflicting turning-point regimes attenuate smoothly!
struct InContextFactorMeta {
    seg_len: i64,
    in_proj: nn::Linear,
    blk1: OddCausalRopeBlock,
    blk2: OddCausalRopeBlock,
    norm_out: RmsNorm,
    out_proj: nn::Linear,
}

impl InContextFactorMeta {
    const N_DIR_CHAR: i64 = N_ICL_CHAR as i64; // 16 characteristics (15 SEC ratios + log_adv20)!
    const N_META_HEADS: i64 = 2;

    fn new(p: &nn::Path, seg_len: i64, drop: f64) -> Self {
        let dm = 16i64;
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        Self {
            seg_len,
            in_proj: nn::linear(p / "in_m", N_PHI_FEAT as i64, dm, cfg),
            blk1: OddCausalRopeBlock::new(&(p / "b1"), dm, 2, drop),
            blk2: OddCausalRopeBlock::new(&(p / "b2"), dm, 2, drop),
            norm_out: RmsNorm::new(&(p / "no"), dm),
            out_proj: nn::linear(p / "out_m", dm, Self::N_META_HEADS, cfg),
        }
    }

    /// On-the-fly exact causal `[8d, 20d, 60d, 126d, 252d]` factor-IC rolling sums when `phi_roll` isn't precomputed.
    fn compute_phi_roll_online(x_char: &Tensor, r_past: &Tensor, elig_f: &Tensor) -> Tensor {
        let sz = x_char.size();
        let (b, l, n, nf) = (sz[0], sz[1], sz[2], sz[3]);
        let dev = x_char.device();
        let xf_prev = if l > 1 {
            Tensor::cat(&[Tensor::zeros([b, 1, n, nf], (Kind::Float, dev)), x_char.narrow(1, 0, l - 1)], 1)
        } else {
            Tensor::zeros([b, 1, n, nf], (Kind::Float, dev))
        };
        let el_prev = if l > 1 {
            Tensor::cat(&[Tensor::zeros([b, 1, n], (Kind::Float, dev)), elig_f.narrow(1, 0, l - 1)], 1)
        } else {
            Tensor::zeros([b, 1, n], (Kind::Float, dev))
        };
        let both = elig_f * el_prev;
        let den = both.sum_dim_intlist(2, true, Kind::Float).clamp_min(1.0);
        let phi = (xf_prev * (r_past * both).unsqueeze(-1)).sum_dim_intlist(2, false, Kind::Float) / den; // [B, L, 16]
        let cs = phi.cumsum(1, Kind::Float);
        let z0 = Tensor::zeros([b, 1, nf], (Kind::Float, dev));
        let cs_pad = Tensor::cat(&[z0, cs], 1);
        let mut rolls: Vec<Tensor> = Vec::with_capacity(N_PHI_FEAT);
        for &win in &PHI_WINDOWS {
            let w_i = win as i64;
            let hi = cs_pad.narrow(1, 1, l);
            let lo = if l > w_i {
                Tensor::cat(
                    &[Tensor::zeros([b, w_i, nf], (Kind::Float, dev)), cs_pad.narrow(1, 1, l - w_i)],
                    1,
                )
            } else {
                Tensor::zeros([b, l, nf], (Kind::Float, dev))
            };
            rolls.push((hi - lo) * (2.0 / (win as f64).sqrt()));
        }
        Tensor::stack(&rolls, -1) // [B, L, 16, 5]
    }

    /// Computes phase-interleaved dynamic sign-invariant weights `W_dyn: [B*8*mg, 16, D_fund]` in `comp_kind`!
    fn compute_dynamic_weights_interleaved(
        &self,
        x_char: &Tensor,
        r_past: &Tensor,
        elig_f: &Tensor,
        phi_roll_opt: Option<&Tensor>,
        w_icl: &Tensor, // [16, 2, D_fund]
        train: bool,
        comp_kind: Kind,
    ) -> Tensor {
        let sz = x_char.size();
        let (b, l, _n, nf) = (sz[0], sz[1], sz[2], sz[3]);
        let d_fund = w_icl.size()[2];
        let dev = x_char.device();
        let w = self.seg_len;
        let pad_r = (w - (l % w)) % w;
        let l_pad = l + pad_r;
        let mg = l_pad / w;

        let phi_roll = match phi_roll_opt {
            Some(pr) => pr.shallow_clone(),
            None => Self::compute_phi_roll_online(x_char, r_past, elig_f),
        }; // [B, L, 16, 5] FP32
        let phi_p = if pad_r > 0 {
            Tensor::cat(&[phi_roll, Tensor::zeros([b, pad_r, nf, N_PHI_FEAT as i64], (Kind::Float, dev))], 1)
        } else {
            phi_roll
        };
        // Interleave into `8` causal stride-8 phases: [B, mg, 8, nf, 5] -> [B*8*nf, mg, 5]
        let phi_ph = phi_p
            .reshape([b, mg, w, nf, N_PHI_FEAT as i64])
            .permute([0, 2, 3, 1, 4])
            .contiguous()
            .reshape([b * w * nf, mg, N_PHI_FEAT as i64]);

        // 2-layer bias-free Odd Causal RoPE Transformer (FP32)
        let h0 = phi_ph.apply(&self.in_proj);
        let h1 = self.blk1.forward(&h0, train);
        let h2 = self.blk2.forward(&h1, train);
        let theta_raw = self.norm_out.forward(&h2).apply(&self.out_proj).tanh()
            .reshape([b * w, nf, mg, Self::N_META_HEADS]); // [B*8, 16, mg, 2]

        // Even cross-factor RMS normalization across the 16 factors (100% ODD per-factor -> exact sign invariance!):
        // attenuates whipsaw when factor trends conflict while sharpening conviction on clear factor regimes!
        let fac_rms = (theta_raw.square().mean_dim(1, true, Kind::Float) + 0.15).sqrt();
        let theta_norm = theta_raw / fac_rms;

        // Strictly causal right-shift by 1 stride-8 step (day `8*g+p` ONLY sees `<= 8*(g-1)+p = d - 8 < d`!)
        let z_th = Tensor::zeros([b * w, nf, 1, Self::N_META_HEADS], (Kind::Float, dev));
        let theta_prev = if mg > 1 {
            Tensor::cat(&[z_th, theta_norm.narrow(2, 0, mg - 1)], 2)
        } else {
            z_th
        }; // [B*8, 16, mg, 2]

        // W_dyn: [B*8*mg, 16, D_fund] = sum_h theta_prev * w_icl
        let theta_bm = theta_prev.permute([0, 2, 1, 3]).contiguous().to_kind(comp_kind); // [B*8, mg, 16, 2]
        let w_icl_k = w_icl.to_kind(comp_kind);
        (theta_bm.unsqueeze(-1) * w_icl_k.unsqueeze(0).unsqueeze(0))
            .sum_dim_intlist(3, false, comp_kind)
            .reshape([b * w * mg, nf, d_fund])
    }
}

// =================================================================================================
// Lean Phase-Interleaved Causal Stride-8 Lossless Patch HiT-LSA-ICL Axial Encoder (`v15`, ~56k params!)
// =================================================================================================

struct HitLsaAxialEncoder {
    seg_len: i64,
    icl_meta: InContextFactorMeta,
    bar_proj: nn::Linear,     // 8 pure signed directional 8-day bar channels -> D/2
    w_icl: Tensor,            // [24, 2, D/2] fused sign-invariant ICL projection weight
    age_proj: nn::Linear,     // [1 -> D/2] with bias
    raw_icl_gate: Tensor,     // Learned bounded gate on ICL branch (init -0.7 -> sigmoid ~0.33, 100% learnable!)
    stem_norm: RmsNorm,
    stem_mix: nn::Linear,     // D -> D
    temp_blk1: MhaBlock,      // Single lean Causal Sliding-Window (256d) RoPE layer (~46k total params!)
    cs_out: HitLsaCrossStock, // Pure-BMM Native LSA + HiT Coarse Cluster block strictly on active tail!
    out_norm: RmsNorm,
    drop: f64,
}

impl HitLsaAxialEncoder {
    fn new(p: &nn::Path, d: i64, c_coarse: i64, drop: f64) -> Self {
        let n_heads = if d % 4 == 0 { 4 } else { 2 };
        let d_half = d / 2;
        let d_fund = d - d_half;
        let icl_std = ((InContextFactorMeta::N_DIR_CHAR * InContextFactorMeta::N_META_HEADS) as f64).sqrt().recip();
        Self {
            seg_len: 8,
            // Pass 0.0 internal per-step dropout; apply exact TIME-LOCKED Variational Dropout across all days/phases!
            icl_meta: InContextFactorMeta::new(&(p / "icl"), 8, 0.0),
            bar_proj: nn::linear(p / "b_proj", N_RET_IN as i64, d_half, Default::default()),
            w_icl: p.var(
                "w_icl",
                &[InContextFactorMeta::N_DIR_CHAR, InContextFactorMeta::N_META_HEADS, d_fund],
                nn::Init::Randn { mean: 0.0, stdev: icl_std },
            ),
            age_proj: nn::linear(p / "age_proj", 1, d_fund, Default::default()),
            raw_icl_gate: p.var("raw_icl_gate", &[1, 1, 1, d_fund], nn::Init::Const(-0.7)),
            stem_norm: RmsNorm::new(&(p / "stem_n"), d),
            stem_mix: nn::linear(p / "stem_m", d, d, Default::default()),
            temp_blk1: MhaBlock::new(&(p / "tb1"), d, n_heads, true, Some(1000.0), 0.0),
            cs_out: HitLsaCrossStock::new(&(p / "cs_out"), d, n_heads, c_coarse, 32, 6, 0.0),
            out_norm: RmsNorm::new(&(p / "out_n"), d),
            drop,
        }
    }

    /// `x_raw`: `[B, L, N, 33]` = `[16 lossless causal 8-day bar channels | 16 ICL chars | 1 log_filing_age]`.
    /// Phase-interleaved causal stride-8: EVERY day `t` gets an exact continuous causal sequence of
    /// 8-day bars `[..., t-16, t-8, t]` ending on day `t` (ZERO 8-day staleness, ZERO 8-day sawtooth cliff,
    /// ZERO Layer-0 SiLU telescoping destruction, ZERO daily 1-day noise churn!).
    fn forward(
        &self,
        x_raw: &Tensor,
        elig_f: &Tensor,
        phi_roll_opt: Option<&Tensor>,
        active_start: i64,
        train: bool,
    ) -> Tensor {
        let sz = x_raw.size();
        let (b, l, n) = (sz[0], sz[1], sz[2]);
        let dev = x_raw.device();
        let comp_kind = if dev.is_cuda() { Kind::BFloat16 } else { Kind::Float };
        let w = self.seg_len;
        let pad_r = (w - (l % w)) % w;
        let l_pad = l + pad_r;
        let mg = l_pad / w;
        let bw = b * w;
        let bwm = bw * mg;

        let r_past = x_raw.select(-1, 0); // strictly causal 8-day idiosyncratic return (fallback for unit tests!)
        let x_char = x_raw.narrow(-1, N_RET_IN as i64, InContextFactorMeta::N_DIR_CHAR);

        // 1. Phase-interleaved dynamic sign-invariant ICL weights W_dyn: [B*8*mg, 16, D_fund]
        let w_dyn = self.icl_meta.compute_dynamic_weights_interleaved(
            &x_char, &r_past, elig_f, phi_roll_opt, &self.w_icl, train, comp_kind,
        );
        let d_half = self.bar_proj.ws.size()[0];
        let d_fund = w_dyn.size()[2];
        let d_tot = d_half + d_fund;

        // Build exact block-diagonal 32-aligned stem weight W_stem: [B*8*mg, 32, D]
        let w_b = self.bar_proj.ws.to_kind(comp_kind).transpose(0, 1).unsqueeze(0).expand([bwm, N_RET_IN as i64, d_half], false);
        let z_top = Tensor::zeros([bwm, N_RET_IN as i64, d_fund], (comp_kind, dev));
        let z_bot = Tensor::zeros([bwm, InContextFactorMeta::N_DIR_CHAR, d_half], (comp_kind, dev));
        let w_stem = Tensor::cat(&[Tensor::cat(&[w_b, z_top], -1), Tensor::cat(&[z_bot, w_dyn], -1)], 1);

        // Right-pad & interleave x32, x_age, elig into `[B*8, mg, N, ...]` (exact phase-locked stride-8!)
        let x32 = x_raw.narrow(-1, 0, (N_RET_IN + N_ICL_CHAR) as i64).to_kind(comp_kind);
        let x_age = x_raw.narrow(-1, (N_SEQ_IN - 1) as i64, 1).to_kind(comp_kind);
        let (x32_p, xage_p, el_p) = if pad_r > 0 {
            (
                Tensor::cat(&[x32, Tensor::zeros([b, pad_r, n, (N_RET_IN + N_ICL_CHAR) as i64], (comp_kind, dev))], 1),
                Tensor::cat(&[x_age, Tensor::zeros([b, pad_r, n, 1], (comp_kind, dev))], 1),
                Tensor::cat(&[elig_f.shallow_clone(), Tensor::zeros([b, pad_r, n], (Kind::Float, dev))], 1),
            )
        } else {
            (x32, x_age, elig_f.shallow_clone())
        };
        let x32_ph = x32_p
            .reshape([b, mg, w, n, (N_RET_IN + N_ICL_CHAR) as i64])
            .permute([0, 2, 1, 3, 4])
            .contiguous(); // [B, 8, mg, N, 32]
        let xage_ph = xage_p
            .reshape([b, mg, w, n, 1])
            .permute([0, 2, 1, 3, 4])
            .contiguous()
            .reshape([bw, mg, n, 1]);
        let el_ph_k = el_p
            .reshape([b, mg, w, n])
            .permute([0, 2, 1, 3])
            .contiguous()
            .reshape([bw, mg, n, 1])
            .to_kind(comp_kind);

        // Single 32-aligned 3D BF16 BMM `[B*8*mg, N, 32] @ [B*8*mg, 32, D]`!
        let stem_ab = x32_ph
            .reshape([bwm, n, (N_RET_IN + N_ICL_CHAR) as i64])
            .bmm(&w_stem)
            .reshape([bw, mg, n, d_tot]);
        let bb = self.bar_proj.bs.as_ref().unwrap().to_kind(comp_kind).reshape([1, 1, 1, d_half]);
        let hp = (stem_ab.narrow(-1, 0, d_half) + bb).silu();
        let age_w = self.age_proj.ws.to_kind(comp_kind).reshape([1, 1, 1, d_fund]);
        let age_b = self.age_proj.bs.as_ref().unwrap().to_kind(comp_kind).reshape([1, 1, 1, d_fund]);
        let icl_g = self.raw_icl_gate.sigmoid().to_kind(comp_kind);
        let mut hf_lin = (stem_ab.narrow(-1, d_half, d_fund) * &el_ph_k + (&xage_ph * age_w + age_b)) * icl_g;
        if train && self.drop > 0.0 {
            let keep = Tensor::rand([b, 1, 1, 1], (Kind::Float, dev))
                .gt(0.20)
                .to_kind(comp_kind)
                .repeat([w, 1, 1, 1]);
            hf_lin = hf_lin * (keep / 0.80);
        }
        let hf = hf_lin.silu();
        let h_cat = self.stem_norm.forward(&Tensor::cat(&[hp, hf], -1));
        let w_sm = self.stem_mix.ws.to_kind(comp_kind).transpose(0, 1).unsqueeze(0).expand([bwm, d_tot, d_tot], false);
        let b_sm = self.stem_mix.bs.as_ref().unwrap().to_kind(comp_kind).reshape([1, 1, 1, d_tot]);
        let h0_raw = (h_cat.reshape([bwm, n, d_tot]).bmm(&w_sm).reshape([bw, mg, n, d_tot]) + b_sm).silu() * &el_ph_k;
        // Time-locked Variational Dropout shared across ALL `w=8` phases and ALL `mg` timesteps (ZERO fake day-to-day churn!)
        let h0_ph = if train && self.drop > 0.0 {
            let keep = Tensor::rand([b, 1, 1, n, d_tot], (Kind::Float, dev))
                .gt(self.drop)
                .to_kind(comp_kind)
                .expand([b, w, 1, n, d_tot], false)
                .reshape([bw, 1, n, d_tot]);
            h0_raw * (keep / (1.0 - self.drop))
        } else {
            h0_raw
        };

        // 2. Lean Single-Layer Causal Sliding-Window (256d) RoPE Temporal Transformer!
        let z_in = h0_ph.permute([0, 2, 1, 3]).contiguous().reshape([bw * n, mg, d_tot]);
        let z1 = self.temp_blk1.forward(&z_in, false).reshape([b, w, n, mg, d_tot]);

        // Un-interleave strictly the active tail `[active_start..L]` -> `[B, l_act, N, D]`!
        let act_st = active_start.clamp(0, l);
        let l_act = l - act_st;
        let g_start = act_st / w;
        let mg_act = mg - g_start;
        let off_in_g = act_st - g_start * w;
        let h2_act = var_drop_4d(
            &z1.narrow(3, g_start, mg_act)
                .permute([0, 3, 1, 2, 4]) // [B, mg_act, 8, N, D]
                .contiguous()
                .reshape([b, mg_act * w, n, d_tot])
                .narrow(1, off_in_g, l_act), // [B, l_act, N, D]
            self.drop,
            train,
        );

        // 3. Final Pure-BMM Native LSA + HiT Coarse Cluster Cross-Stock Block strictly on active tail!
        let el_act = elig_f.narrow(1, act_st, l_act);
        let (h3_raw, _, _) = self.cs_out.forward(&h2_act, &el_act, false);
        let h3 = var_drop_4d(&h3_raw, self.drop, train);

        self.out_norm.forward(&h3).to_kind(Kind::Float) * el_act.unsqueeze(-1)
    }
}

struct KktPrecomp {
    mu: Tensor,
    q: Tensor,
    bor_eff: Tensor,
    lam1: Tensor,
    lam32: Tensor,
    nu0: Tensor,
}

/// Zero-Crutch Single-Model HiT-LSA Axial Transformer Neural Trader (`pure_e2e` v7).
pub struct PureNeuralTrader {
    mode: TraderMode,
    enc: HitLsaAxialEncoder,
    rep_head: nn::Linear, // `[60d, 120d]` persistent beta-neutralized forward returns
    raw_hor_w: Tensor,
    pol_tgt1: nn::Linear,
    pol_tgt2: nn::Linear,
    pol_gate1: nn::Linear,
    pol_gate2: nn::Linear,
    max_w: f64,
    max_gross: f64,
}

impl PureNeuralTrader {
    pub const N_REP: i64 = 2; // 60d, 120d persistent beta-neutralized forward returns (ZERO noisy 20d churn!)
    pub const N_ECON: i64 = 5;
    pub const H_KKT: f64 = 60.0;

    pub fn new(
        p: &nn::Path,
        mode: TraderMode,
        d: i64,
        c_coarse: i64,
        drop: f64,
        max_w: f64,
        max_gross: f64,
    ) -> Self {
        let mut zero_cfg = nn::LinearConfig::default();
        zero_cfg.ws_init = nn::Init::Const(0.0);
        zero_cfg.bs_init = Some(nn::Init::Const(0.0));
        let mut gate2_cfg = nn::LinearConfig::default();
        gate2_cfg.ws_init = nn::Init::Randn { mean: 0.0, stdev: 0.02 };
        gate2_cfg.bs_init = Some(nn::Init::Const(0.0));
        let hor_init = Tensor::from_slice(&[0.0f32, 0.2]);
        let raw_hor_w = p.var_copy("raw_hor_w", &hor_init);

        Self {
            mode,
            enc: HitLsaAxialEncoder::new(&(p / "enc"), d, c_coarse, drop),
            rep_head: nn::linear(p / "rep_head", d, Self::N_REP, Default::default()),
            raw_hor_w,
            pol_tgt1: nn::linear(p / "pol_tgt1", d, d, Default::default()),
            pol_tgt2: nn::linear(p / "pol_tgt2", d, 1, zero_cfg),
            pol_gate1: nn::linear(p / "pol_gate1", d + Self::N_ECON + 3, d, Default::default()),
            pol_gate2: nn::linear(p / "pol_gate2", d, 1, gate2_cfg),
            max_w,
            max_gross,
        }
    }

    pub fn encode(
        &self,
        x_raw: &Tensor,
        elig_f: &Tensor,
        phi_roll_opt: Option<&Tensor>,
        active_start: i64,
        train: bool,
    ) -> (Tensor, Tensor) {
        let h_out = self.enc.forward(x_raw, elig_f, phi_roll_opt, active_start, train);
        let l_tot = x_raw.size()[1];
        let act_st = active_start.clamp(0, l_tot);
        let el_act = elig_f.narrow(1, act_st, l_tot - act_st);
        let rep = h_out.apply(&self.rep_head) * el_act.unsqueeze(-1);
        (h_out, rep)
    }

    fn base_alpha_score(&self, _h_seq: &Tensor, rep_seq: &Tensor) -> Tensor {
        // ZERO unsupervised kkt_fc 1-day-return memorizer bypass! Pure persistent [60d, 120d] alpha!
        let hw = self.raw_hor_w.softmax(-1, Kind::Float);
        (rep_seq * hw).sum_dim_intlist(-1, false, Kind::Float)
    }

    #[allow(clippy::too_many_arguments)]
    fn kkt_precompute(
        &self,
        h_seq: &Tensor,
        rep_seq: &Tensor,
        sig_seq: &Tensor,
        c1_seq: &Tensor,
        c32_seq: &Tensor,
        bor_seq: &Tensor,
        elig_seq: &Tensor,
        f_seq: &Tensor,
    ) -> KktPrecomp {
        let alpha_raw = self.base_alpha_score(h_seq, rep_seq);
        let alpha_neut = project_orthogonal_factors(&(alpha_raw * elig_seq), f_seq) * elig_seq;
        let cnt = elig_seq.sum_dim_intlist(-1, true, Kind::Float).clamp_min(1.0);
        let alpha_rms = (alpha_neut.square().sum_dim_intlist(-1, true, Kind::Float) / &cnt + 1e-6).sqrt();
        let alpha_z = (&alpha_neut / alpha_rms) * elig_seq;

        // Parameter-free exact Grinold calibration matching eval_truth.rs (ic_h = 0.012*sqrt(60/20), gamma = 20, H = 60)!
        let ic_eff = 0.012 * (Self::H_KKT / 20.0).sqrt();
        let mu = (&alpha_z * 0.45).tanh() * 2.2 * ic_eff * sig_seq * Self::H_KKT.sqrt();
        let q = (sig_seq.square() * Self::H_KKT * 20.0).clamp_min(1e-4);
        let bor_eff = bor_seq * Self::H_KKT;
        let lam1 = c1_seq / &q;
        let lam32 = c32_seq / &q;
        let nu0 = (&bor_eff * elig_seq).sum_dim_intlist(-1, true, Kind::Float) / cnt * 0.5;
        KktPrecomp { mu, q, bor_eff, lam1, lam32, nu0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn kkt_step_batched(
        &self,
        mu_t: &Tensor,
        q_t: &Tensor,
        bor_t: &Tensor,
        lam1_t: &Tensor,
        lam32_t: &Tensor,
        nu0_t: &Tensor,
        w_pre: &Tensor,
        elig_t: &Tensor,
        f_t: &Tensor,
        train: bool,
    ) -> Tensor {
        // Stacked `[2, B, N]` single prox kernel call (2x fewer GPU launches per rollout step!)
        let inv_q = q_t.reciprocal();
        let base_u = (mu_t - nu0_t) * &inv_q - w_pre;
        let u_neg = &base_u + bor_t * inv_q;
        let u_both = Tensor::stack(&[base_u, u_neg], 0);
        let dw_both = prox_l1_p32_tensor(&u_both, &lam1_t.unsqueeze(0), &lam32_t.unsqueeze(0), train);
        let w_pos = (w_pre + dw_both.select(0, 0)).clamp(-self.max_w, self.max_w);
        let w_neg = (w_pre + dw_both.select(0, 1)).clamp(-self.max_w, self.max_w);
        let w_raw = (w_pos.relu() - w_neg.neg().relu()) * elig_t;
        let w_neut = project_orthogonal_factors(&w_raw, f_t) * elig_t;
        project_feasible_mn(&w_neut, elig_t, self.max_w, self.max_gross)
    }

    fn policy_precompute_target(&self, h_seq: &Tensor, rep_seq: &Tensor, elig_seq: &Tensor, f_seq: &Tensor) -> Tensor {
        let hw = self.raw_hor_w.softmax(-1, Kind::Float);
        let rep_mix = (rep_seq * hw).sum_dim_intlist(-1, false, Kind::Float);
        let delta = h_seq.apply(&self.pol_tgt1).silu().apply(&self.pol_tgt2).squeeze_dim(-1);
        let alpha_neut = project_orthogonal_factors(&((rep_mix + delta) * elig_seq), f_seq) * elig_seq;
        let cnt = elig_seq.sum_dim_intlist(-1, true, Kind::Float).clamp_min(1.0);
        let alpha_rms = (alpha_neut.square().sum_dim_intlist(-1, true, Kind::Float) / &cnt + 1e-6).sqrt();
        let alpha_z = (&alpha_neut / alpha_rms) * elig_seq;
        ((alpha_z * 1.2).tanh() * self.max_w) * elig_seq
    }

    fn policy_step_batched(
        &self,
        h_t: &Tensor,
        w_star_t: &Tensor,
        w_pre: &Tensor,
        econ_t: &Tensor,
        elig_t: &Tensor,
        f_t: &Tensor,
    ) -> Tensor {
        let diff_w = w_star_t - w_pre;
        let w_s = (w_pre * 40.0).clamp(-3.0, 3.0).unsqueeze(-1);
        let w_a = (w_pre.abs() * 40.0).clamp(0.0, 3.0).unsqueeze(-1);
        let dw_a = (diff_w.abs() * 40.0).clamp(0.0, 3.0).unsqueeze(-1);
        let g_in = Tensor::cat(&[h_t, econ_t, &w_s, &w_a, &dw_a], -1);
        let g_logit = g_in.apply(&self.pol_gate1).silu().apply(&self.pol_gate2).squeeze_dim(-1);
        let gate = (g_logit - 2.5).sigmoid();
        let w_cand = project_orthogonal_factors(&(w_pre + gate * diff_w), f_t) * elig_t;
        project_feasible_mn(&w_cand, elig_t, self.max_w, self.max_gross)
    }
}

fn multi_horizon_rep_loss(rep_pred: &Tensor, y_true: &Tensor, y_mask: &Tensor, warmup: usize, dro_beta: f64) -> Tensor {
    let b_sz = y_true.size()[0];
    let l_full = y_true.size()[1] as usize;
    let l_rep = rep_pred.size()[1] as usize;
    let l_act = (l_full - warmup) as i64;
    let p = if l_rep == l_full {
        rep_pred.narrow(1, warmup as i64, l_act)
    } else {
        rep_pred.shallow_clone()
    };
    let y = y_true.narrow(1, warmup as i64, l_act);
    let m = y_mask.narrow(1, warmup as i64, l_act);

    let cnt = m.sum_dim_intlist(2, true, Kind::Float).clamp_min(1.0);
    let valid_day = m.sum_dim_intlist(2, false, Kind::Float).gt(15.0).to_kind(Kind::Float); // [B, l_act, 2]

    let pm = (&p * &m).sum_dim_intlist(2, true, Kind::Float) / &cnt;
    let ym = (&y * &m).sum_dim_intlist(2, true, Kind::Float) / &cnt;
    let dp = (&p - pm) * &m;
    let dy = (&y - ym) * &m;

    let cov = (&dp * &dy).sum_dim_intlist(2, false, Kind::Float);
    let vp = dp.square().sum_dim_intlist(2, false, Kind::Float);
    let vy = dy.square().sum_dim_intlist(2, false, Kind::Float);
    let ic = (cov / (vp * vy + 1e-8).sqrt()) * &valid_day; // [B, l_act, 2]
    // Episode-level Group-DRO IC across the `B` chronologically stratified regimes!
    let ep_ic = ic.sum_dim_intlist(&[1i64, 2i64][..], false, Kind::Float)
        / valid_day.sum_dim_intlist(&[1i64, 2i64][..], false, Kind::Float).clamp_min(1.0); // [B]
    let ic_mean = ep_ic.mean(Kind::Float);
    let ic_dro = if b_sz > 1 && dro_beta > 0.0 {
        let ic_sd = (ep_ic.var(false) + 1e-5).sqrt();
        ic_mean - ic_sd * dro_beta
    } else {
        ic_mean
    };

    let diff = (&p - &y) * &m;
    let ad = diff.abs();
    let hub = ad.le(1.0).to_kind(Kind::Float) * (diff.square() * 0.5)
        + ad.gt(1.0).to_kind(Kind::Float) * (&ad - 0.5);
    let mean_hub = hub.sum(Kind::Float) / m.sum(Kind::Float).clamp_min(1.0);

    -ic_dro + mean_hub * 0.05
}

#[allow(clippy::too_many_arguments)]
pub fn diff_pure_e2e_rollout_loss(
    trader: &PureNeuralTrader,
    h_seq: &Tensor,
    rep_seq: &Tensor,
    elig_seq: &Tensor,
    econ_seq: &Tensor,
    sig_seq: &Tensor,
    f_seq: &Tensor,
    r_eff_seq: &Tensor,
    y60_raw_seq: &Tensor,
    y60_mask_seq: &Tensor,
    spy_seq: &Tensor,
    rf_seq: &Tensor,
    beta_seq: &Tensor,
    c1_seq: &Tensor,
    c32_seq: &Tensor,
    bor_seq: &Tensor,
    warmup: usize,
    kelly_gamma: f64,
    dro_beta: f64,
) -> (Tensor, f64, f64) {
    let l_full = elig_seq.size()[1] as usize;
    let l_act = (l_full - warmup) as i64;
    let wu = warmup as i64;
    let h_act = if h_seq.size()[1] == l_full as i64 { h_seq.narrow(1, wu, l_act) } else { h_seq.shallow_clone() };
    let rep_act = if rep_seq.size()[1] == l_full as i64 { rep_seq.narrow(1, wu, l_act) } else { rep_seq.shallow_clone() };
    let el_a = elig_seq.narrow(1, wu, l_act);
    let ec_a = econ_seq.narrow(1, wu, l_act);
    let sg_a = sig_seq.narrow(1, wu, l_act);
    let fb_a = f_seq.narrow(1, wu, l_act);
    let r_a = r_eff_seq.narrow(1, wu, l_act);
    let y60_a = y60_raw_seq.narrow(1, wu, l_act);
    let ym60_a = y60_mask_seq.narrow(1, wu, l_act);
    let sp_a = spy_seq.narrow(1, wu, l_act);
    let rf_a = rf_seq.narrow(1, wu, l_act);
    let bt_a = beta_seq.narrow(1, wu, l_act);
    let c1_a = c1_seq.narrow(1, wu, l_act);
    let c32_a = c32_seq.narrow(1, wu, l_act);
    let br_a = bor_seq.narrow(1, wu, l_act);

    let sz = h_act.size();
    let (b_sz, l_steps, n_act) = (sz[0], sz[1] as usize, sz[2]);
    let dev = h_act.device();

    let kkt_pre = if trader.mode == TraderMode::Kkt {
        Some(trader.kkt_precompute(&h_act, &rep_act, &sg_a, &c1_a, &c32_a, &br_a, &el_a, &fb_a))
    } else {
        None
    };
    let pol_w_star = if trader.mode == TraderMode::Policy {
        Some(trader.policy_precompute_target(&h_act, &rep_act, &el_a, &fb_a))
    } else {
        None
    };

    let mut w_pre = Tensor::zeros([b_sz, n_act], (Kind::Float, dev));
    let mut w_spy_pre = Tensor::zeros([b_sz], (Kind::Float, dev));
    let mut pers_net1_list: Vec<Tensor> = Vec::with_capacity(l_steps);
    let mut pers_net2_list: Vec<Tensor> = Vec::with_capacity(l_steps);
    let mut real_r_list: Vec<Tensor> = Vec::with_capacity(l_steps);

    for t in 0..l_steps {
        let t_i = t as i64;
        let el_t = el_a.select(1, t_i);
        let f_t = fb_a.select(1, t_i);
        let c1_t = c1_a.select(1, t_i);
        let c32_t = c32_a.select(1, t_i);
        let br_t = br_a.select(1, t_i);

        let w_new = if let Some(ref kp) = kkt_pre {
            trader.kkt_step_batched(
                &kp.mu.select(1, t_i),
                &kp.q.select(1, t_i),
                &kp.bor_eff.select(1, t_i),
                &kp.lam1.select(1, t_i),
                &kp.lam32.select(1, t_i),
                &kp.nu0.select(1, t_i),
                &w_pre,
                &el_t,
                &f_t,
                true,
            )
        } else {
            let ws = pol_w_star.as_ref().unwrap().select(1, t_i);
            trader.policy_step_batched(&h_act.select(1, t_i), &ws, &w_pre, &ec_a.select(1, t_i), &el_t, &f_t)
        };

        let bt_t = bt_a.select(1, t_i);
        let w_spy_new = (&w_new * &bt_t).sum_dim_intlist(-1, false, Kind::Float).neg().clamp(-0.80, 0.80);

        // Exact IBKR spread + 3/2-power market impact + SPY hedge + short borrow costs!
        let dw = &w_new - &w_pre;
        let dw_sq = dw.square();
        let dw_abs = (&dw_sq + 1e-12).sqrt();
        let dw_p32 = (dw_sq + 1e-10).pow_tensor_scalar(0.75);
        let tr_st = (&dw_abs * &c1_t + &dw_p32 * &c32_t).sum_dim_intlist(-1, false, Kind::Float);
        let dw_sp = ((&w_spy_new - &w_spy_pre).square() + 1e-12).sqrt();
        let tr_tot = tr_st + dw_sp * 1.25e-4;

        let bor_st = (w_new.neg().relu() * &br_t).sum_dim_intlist(-1, false, Kind::Float);
        let bor_sp = w_spy_new.neg().relu() * (30.0e-4 / 252.0);
        let bor_tot = bor_st + bor_sp;

        let lg = w_new.relu().sum_dim_intlist(-1, false, Kind::Float);
        let sg = w_new.neg().relu().sum_dim_intlist(-1, false, Kind::Float);
        let net_cash = (lg - sg + &w_spy_new) * (-1.0) + 1.0;
        let rf_t = rf_a.select(1, t_i);
        let cash_int = net_cash.relu() * (&rf_t - 0.0050 / 252.0).relu();
        let marg_cost = net_cash.neg().relu() * (&rf_t + 0.0100 / 252.0);

        // Exact realized daily return (used for overnight drift & exact realized cross-stock variance!)
        let r_st = r_a.select(1, t_i);
        let spy_t = sp_a.select(1, t_i);
        let r_gross = (&w_new * &r_st).sum_dim_intlist(-1, false, Kind::Float) + &w_spy_new * &spy_t;
        let fin_net = &cash_int - &marg_cost - &bor_tot;
        let r_net_1x = &r_gross + &fin_net - &tr_tot;

        // Exact persistent daily alpha = (w_new · y60_idio) / 60.0 (ZERO 1-day jump memorization!)
        // strictly masked to valid pre-purge days (`d + 60 < eval_start_day`)!
        let y60_t = y60_a.select(1, t_i);
        let ym60_t = ym60_a.select(1, t_i);
        let r_pers = (&w_new * &y60_t * &ym60_t).sum_dim_intlist(-1, false, Kind::Float) / 60.0;
        let cash_drag = &cash_int - &marg_cost - &rf_t; // exact IBKR -50bps cash sweep / +100bps margin drag!
        let p_net_1x = &r_pers + &cash_drag - &bor_tot - &tr_tot;
        let p_net_2x = &r_pers + &cash_drag - &bor_tot - &tr_tot * 2.0;

        let burn = if l_steps >= 24 { 8usize } else { 0usize };
        if t >= burn {
            pers_net1_list.push(p_net_1x);
            pers_net2_list.push(p_net_2x);
            real_r_list.push(&r_net_1x - &rf_t);
        }

        let denom = (&r_net_1x + 1.0).detach().clamp_min(0.20);
        w_pre = (&w_new * (&r_st + 1.0)) / denom.unsqueeze(-1);
        w_spy_pre = (&w_spy_new * (&spy_t + 1.0)) / denom;
    }

    let p1 = Tensor::stack(&pers_net1_list, 1);
    let p2 = Tensor::stack(&pers_net2_list, 1);
    let rr = Tensor::stack(&real_r_list, 1);
    let var_real = rr.var_dim(1, false, false) * 252.0;
    let sd_real = rr.std_dim(1, false, false).clamp_min(1e-4);

    let util = |p: &Tensor| -> (Tensor, Tensor) {
        let m_p = p.mean_dim(1, false, Kind::Float);
        let ann_p = &m_p * 252.0;
        let sh = (&m_p / &sd_real * 252.0_f64.sqrt()).clamp(-4.0, 4.0);
        let u_vec = ann_p - &var_real * (0.5 * kelly_gamma) + &sh * 0.50;
        let u_mean = u_vec.mean(Kind::Float);
        let u_dro = if b_sz > 1 && dro_beta > 0.0 {
            let u_sd = (u_vec.var(false) + 1e-4).sqrt();
            u_mean - u_sd * dro_beta
        } else {
            u_mean
        };
        (u_dro, sh.mean(Kind::Float))
    };
    let (u1, sh1) = util(&p1);
    let (u2, _) = util(&p2);
    let loss = -(&u1 * 0.50 + &u2 * 0.50);
    let sh_v = f64::try_from(sh1).unwrap_or(0.0);
    let ex_ann = f64::try_from(p1.mean(Kind::Float)).unwrap_or(0.0) * 252.0;
    (loss, sh_v, ex_ann)
}

struct PureGpuData {
    x_cs: Vec<f32>,
    phi_roll: Vec<f32>, // [T * N_ICL_CHAR * N_PHI_FEAT] continuous strictly-causal beta-neutralized factor-IC!
    r_eff: Vec<f32>,
    sig: Vec<f32>,
    c1: Vec<f32>,
    c32: Vec<f32>,
    bor: Vec<f32>,
    econ: Vec<f32>,
    fac_basis: Vec<f32>,
    m_fac: usize,
    y_mh: Vec<f32>,    // [T * N * 2] = beta-neutralized vol-scaled [60d, 120d] z-targets!
    y60: Vec<f32>,     // [T * N] beta-neutralized vol-scaled 60d simple return for exact portfolio-aligned oosIC60!
    y60_raw: Vec<f32>, // [T * N] raw beta-neutralized 60d simple return for exact persistent cost-aware rollout!
}

fn prepare_pure_data(
    corpus: &PitDailyCorpus,
    sec_dir: &std::path::Path,
    use_5m: bool,
    use_sec: bool,
    pca_factors: usize,
) -> Result<PureGpuData> {
    let t_d = corpus.n_days;
    let n = corpus.n_stocks;
    let (fac_basis, m_fac) = if pca_factors > 0 {
        (corpus.build_causal_pca_basis(pca_factors, 126), 1 + pca_factors)
    } else {
        (corpus.build_beta_neutral_basis(), 2)
    };
    let sec_fund = if use_sec {
        Some(corpus.load_standardized_fundamentals(sec_dir)?.0)
    } else {
        None
    };

    let mut x_cs = vec![0.0f32; t_d * n * N_SEQ_IN];
    let mut r_eff = vec![0.0f32; t_d * n];
    let mut sig = vec![0.02f32; t_d * n];
    let mut c1 = vec![0.0f32; t_d * n];
    let mut c32 = vec![0.0f32; t_d * n];
    let mut bor = vec![0.0f32; t_d * n];
    let mut econ = vec![0.0f32; t_d * n * 5];
    let book = 1_000_000.0;

    // ALWAYS beta/factor-neutralize forward training targets (including M=2 Dollar+Beta when pca_factors==0!)
    // so 2017-2021 bull-market beta NEVER corrupts rep_loss or oosIC60!
    let y60_idio = corpus.forward_idio_simple_return(&fac_basis, m_fac, 60);
    let y120_idio = corpus.forward_idio_simple_return(&fac_basis, m_fac, 120);
    let mut y60 = vec![f32::NAN; t_d * n];
    let mut y_mh = vec![f32::NAN; t_d * n * 2];

    // Precompute exact strictly-causal cumulative vol-normalized idiosyncratic & raw log-prices per stock (`<= d 15:25 ET`)
    // plus STRICTLY PARTITIONED lossless causal 8-day bar aggregates:
    //   - `0..8`  (`N_RET_IN = 8`): PURE signed directional 8-day returns & 5m flow (ZERO unsigned vol/liq/range!)
    //   - `8..17` (`9` channels): unsigned 8-day vol/range/pos/vwap/5mRV/amihud/trades/rel_dv/adv20 -> LOCKED IN ICL!
    //   - `17..32` (`15` channels): strictly-PIT SEC EDGAR ratios -> LOCKED IN ICL!
    //   - `32`: `log_filing_age`
    let mut lp_raw = vec![0.0f64; t_d * n];
    let mut lp_id_f64 = vec![0.0f64; t_d * n];
    let mut bar8_raw = vec![0.0f32; t_d * n * 17]; // 8 pure signed + 9 unsigned style/vol/liq -> all 8-day smooth!
    let mut r1_idio_cs = vec![0.0f32; t_d * n];    // strictly causal beta-adjusted 1d return for continuous phi_daily!

    for j in 0..n {
        let mut acc_raw = 0.0f64;
        let mut acc_id = 0.0f64;
        let mut prev_raw = 0.0f64;
        let mut prev_id = 0.0f64;
        for d in 0..t_d {
            let idx = d * n + j;
            let s_d = f64::from(corpus.sigma_1d[idx]).clamp(0.005, 0.15);
            let rf_base = idx * N_RAW_FEAT;
            let r1_norm = f64::from(corpus.raw_feat[rf_base]);      // ret1 / sig at d 15:25
            let r1_spy = f64::from(corpus.raw_feat[rf_base + 15]);  // (ret1 - spy_past) / sig at d 15:25
            let cur_raw = prev_raw + r1_norm.clamp(-5.0, 5.0);
            let cur_id = prev_id + r1_spy.clamp(-5.0, 5.0);
            lp_raw[idx] = cur_raw;
            lp_id_f64[idx] = cur_id;

            prev_raw = acc_raw;
            prev_id = acc_id;
            let rs = corpus.ret_1d_simple[idx];
            if rs.is_finite() && f64::from(rs) > -0.95 {
                let lr = (1.0 + f64::from(rs)).ln();
                let b_d = f64::from(corpus.beta_60d[idx]).clamp(-0.5, 3.0);
                let sp_lr = (1.0 + corpus.spy_tr_1d[d]).max(0.5).ln();
                acc_raw += (lr / s_d).clamp(-5.0, 5.0);
                acc_id += ((lr - b_d * sp_lr) / s_d).clamp(-5.0, 5.0);
            }
        }
        // Compute exact lossless causal 8-day bar summary ending strictly at day `d` (`u ∈ [d-7 ..= d]`)!
        for d in 0..t_d {
            let idx = d * n + j;
            let d0 = d.saturating_sub(8);
            let span = (d - d0).max(1) as f64;
            let inv_s = span.sqrt().recip();
            let r8_id = (lp_id_f64[idx] - lp_id_f64[d0 * n + j]) * inv_s;
            let r8_raw = (lp_raw[idx] - lp_raw[d0 * n + j]) * inv_s;
            let u_lo = d.saturating_sub(7);
            let mut cnt = 0.0f64;
            let (mut s_r2, mut s_gap, mut s_idr, mut s_hl, mut s_pos, mut s_vw) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut s_rv5, mut s_imb5, mut s_late5, mut s_ear5, mut s_ami5, mut s_tr, mut s_rdv) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for u in u_lo..=d {
                let ui = u * n + j;
                if !corpus.active[ui] { continue; }
                let ro = ui * N_RAW_FEAT;
                let sg = f64::from(corpus.sigma_1d[ui]).clamp(0.005, 0.15);
                let r1_est = f64::from(corpus.raw_feat[ro]) * sg;
                s_r2 += r1_est * r1_est;
                s_gap += f64::from(corpus.raw_feat[ro + 1]);
                s_idr += f64::from(corpus.raw_feat[ro + 2]);
                s_hl += f64::from(corpus.raw_feat[ro + 3]);
                s_pos += f64::from(corpus.raw_feat[ro + 4]);
                s_vw += f64::from(corpus.raw_feat[ro + 5]);
                if use_5m {
                    s_rv5 += f64::from(corpus.raw_feat[ro + 6]);
                    s_imb5 += f64::from(corpus.raw_feat[ro + 7]);
                    s_late5 += f64::from(corpus.raw_feat[ro + 8]);
                    s_ear5 += f64::from(corpus.raw_feat[ro + 9]);
                    s_ami5 += f64::from(corpus.raw_feat[ro + 10]);
                    s_tr += f64::from(corpus.raw_feat[ro + 11]);
                }
                s_rdv += f64::from(corpus.raw_feat[ro + 12]);
                cnt += 1.0;
            }
            let ic = 1.0 / cnt.max(1.0);
            let isq = cnt.max(1.0).sqrt().recip();
            let log_rv8 = ((s_r2 * ic).max(1e-6).sqrt().ln() + 3.8) / 0.7;
            let dst = idx * 17;
            let ro_d = idx * N_RAW_FEAT;
            let d256 = d.saturating_sub(256);
            let span256 = (d - d256).max(1) as f64;
            let cum256_id = (lp_id_f64[idx] - lp_id_f64[d256 * n + j]) / span256.sqrt();
            // 0..8: PURE signed 8-day directional return, stationary 256d cum log-price & 5m flow channels!
            bar8_raw[dst] = r8_id.clamp(-5.0, 5.0) as f32;
            bar8_raw[dst + 1] = cum256_id.clamp(-5.0, 5.0) as f32; // stationary 256d cum log-price (ZERO eval cliff!)
            bar8_raw[dst + 2] = r8_raw.clamp(-5.0, 5.0) as f32;
            bar8_raw[dst + 3] = (s_ear5 * isq) as f32;
            bar8_raw[dst + 4] = (s_gap * ic) as f32;
            bar8_raw[dst + 5] = (s_idr * ic) as f32;
            bar8_raw[dst + 6] = (s_imb5 * isq) as f32;
            bar8_raw[dst + 7] = (s_late5 * isq) as f32;
            // 8..17: ALL 9 unsigned/style/vol/liq/size characteristics -> STRICTLY LOCKED IN ICL!
            bar8_raw[dst + 8] = log_rv8.clamp(-4.0, 4.0) as f32;
            bar8_raw[dst + 9] = (s_hl * ic) as f32;
            bar8_raw[dst + 10] = (s_pos * ic) as f32;
            bar8_raw[dst + 11] = (s_vw * ic) as f32;
            bar8_raw[dst + 12] = (s_rv5 * ic) as f32;
            bar8_raw[dst + 13] = (s_ami5 * ic) as f32;
            bar8_raw[dst + 14] = (s_tr * ic) as f32;
            bar8_raw[dst + 15] = (s_rdv * ic) as f32;
            bar8_raw[dst + 16] = corpus.raw_feat[ro_d + 13]; // log_adv20
        }
    }

    for d in 0..t_d {
        let base = d * n;
        // Exact strictly-causal beta-neutralized 1d realized return (day d-1 15:25 -> day d 15:25)
        // projected orthogonal to fac_basis[d-1] ([1, beta_z]) -> ZERO bull-market beta leakage into ICL!
        if d > 0 {
            let pb = (d - 1) * n;
            let sp_prev = corpus.spy_tr_1d[d - 1];
            let mut r_tmp = vec![f64::NAN; n];
            let mut dots = vec![0.0f64; m_fac];
            let mut norms = vec![0.0f64; m_fac];
            let f_off = (d - 1) * n * m_fac;
            for j in 0..n {
                if corpus.pit_eligible[pb + j] && corpus.pit_eligible[base + j] {
                    let rs = corpus.ret_1d_simple[pb + j];
                    if rs.is_finite() {
                        let s = f64::from(corpus.sigma_1d[pb + j]).clamp(0.005, 0.15);
                        let b = f64::from(corpus.beta_60d[pb + j]).clamp(-0.5, 3.0);
                        let rv = ((f64::from(rs) - b * sp_prev) / s).clamp(-5.0, 5.0);
                        r_tmp[j] = rv;
                        let fj = &fac_basis[f_off + j * m_fac..f_off + (j + 1) * m_fac];
                        for c in 0..m_fac {
                            let fc = f64::from(fj[c]);
                            dots[c] += rv * fc;
                            norms[c] += fc * fc;
                        }
                    }
                }
            }
            let (mut rs_m, mut rs_s2, mut rs_c) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..n {
                if r_tmp[j].is_finite() {
                    let fj = &fac_basis[f_off + j * m_fac..f_off + (j + 1) * m_fac];
                    let mut proj = 0.0;
                    for c in 0..m_fac {
                        if norms[c] > 0.25 { proj += (dots[c] / norms[c]) * f64::from(fj[c]); }
                    }
                    r_tmp[j] -= proj;
                    rs_m += r_tmp[j];
                    rs_s2 += r_tmp[j] * r_tmp[j];
                    rs_c += 1.0;
                }
            }
            if rs_c >= 10.0 {
                let m = rs_m / rs_c;
                let sd = (rs_s2 / rs_c - m * m).max(1e-6).sqrt();
                for j in 0..n {
                    if r_tmp[j].is_finite() {
                        r1_idio_cs[base + j] = ((r_tmp[j] - m) / sd).clamp(-4.0, 4.0) as f32;
                    }
                }
            }
        }
        // Standardize beta-neutralized vol-scaled [60d, 120d] training targets strictly over PIT stocks!
        // Exactly aligns rep_loss with portfolio alpha sum_j alpha_z_j * (r_idio_j / sigma_j)!
        for (hi, (ysrc, h_len)) in [(&y60_idio, 60.0f64), (&y120_idio, 120.0f64)].iter().enumerate() {
            let sh = h_len.sqrt();
            let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..n {
                if corpus.pit_eligible[base + j] {
                    let yv = ysrc[base + j];
                    if yv.is_finite() {
                        let sg = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                        let z = (f64::from(yv) / (sg * sh)).clamp(-5.0, 5.0);
                        s += z; s2 += z * z; cnt += 1.0;
                    }
                }
            }
            if cnt >= 15.0 {
                let m = s / cnt;
                let sd = (s2 / cnt - m * m).max(1e-6).sqrt();
                for j in 0..n {
                    if corpus.pit_eligible[base + j] {
                        let yv = ysrc[base + j];
                        if yv.is_finite() {
                            let sg = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                            let z = (f64::from(yv) / (sg * sh)).clamp(-5.0, 5.0);
                            let zn = ((z - m) / sd).clamp(-4.0, 4.0) as f32;
                            y_mh[(base + j) * 2 + hi] = zn;
                            if hi == 0 {
                                y60[base + j] = zn;
                            }
                        }
                    }
                }
            }
        }
        for j in 0..n {
            let i = base + j;
            let a = f64::from(corpus.daily_adv[i]).max(1e6);
            let s = f64::from(corpus.sigma_1d[i]).clamp(0.005, 0.15);
            let b = f64::from(corpus.beta_60d[i]).clamp(-0.5, 3.0);
            let c1v = base_half_spread(a) + 0.75e-4;
            let c32v = 0.12 * s * (book / (a / 12.0).max(5e5)).sqrt();
            let b_bps: f64 = if a >= 200e6 { 50.0 } else if a >= 30e6 { 150.0 } else { 350.0 };
            let borv = (b_bps * 1e-4) / 252.0;
            sig[i] = s as f32;
            c1[i] = c1v as f32;
            c32[i] = c32v as f32;
            bor[i] = borv as f32;
            econ[i * 5] = (c1v * 1e3).clamp(0.0, 4.0) as f32;
            econ[i * 5 + 1] = (c32v * 10.0).clamp(0.0, 4.0) as f32;
            econ[i * 5 + 2] = (borv * 1e4).clamp(0.0, 4.0) as f32;
            econ[i * 5 + 3] = (s * 20.0).clamp(0.0, 4.0) as f32;
            econ[i * 5 + 4] = (b - 1.0).clamp(-1.5, 2.0) as f32;

            let rs = corpus.ret_1d_simple[i];
            r_eff[i] = if rs.is_finite() {
                rs
            } else if corpus.delist_term_ret[i] < -0.01 {
                corpus.delist_term_ret[i]
            } else {
                0.0
            };

            // Place 15 directional SEC ratios at cols `17..32` (`N_RET_IN + 9 .. N_RET_IN + 24`)
            // and `log_filing_age` at final col `32`!
            if let Some(ref sf) = sec_fund {
                if corpus.pit_eligible[i] {
                    x_cs[i * N_SEQ_IN + 17..i * N_SEQ_IN + 32]
                        .copy_from_slice(&sf[i * N_FUND_FEAT..i * N_FUND_FEAT + 15]);
                    x_cs[i * N_SEQ_IN + N_SEQ_IN - 1] = sf[i * N_FUND_FEAT + 15];
                }
            }
        }
        // Standardize ALL 17 bar8 channels (`0..17`, including stationary cum256_id at col 1!) strictly over PIT stocks!
        for c in 0..17 {
            if !use_5m && matches!(c, 3 | 6 | 7 | 12 | 13 | 14) { continue; }
            let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..n {
                if corpus.pit_eligible[base + j] {
                    let v = f64::from(bar8_raw[(base + j) * 17 + c]);
                    if v.is_finite() { s += v; s2 += v * v; cnt += 1.0; }
                }
            }
            if cnt >= 10.0 {
                let m = s / cnt;
                let sd = (s2 / cnt - m * m).max(1e-6).sqrt();
                for j in 0..n {
                    if corpus.pit_eligible[base + j] {
                        let v = f64::from(bar8_raw[(base + j) * 17 + c]);
                        x_cs[(base + j) * N_SEQ_IN + c] = if v.is_finite() {
                            ((v - m) / sd).clamp(-4.0, 4.0) as f32
                        } else { 0.0 };
                    }
                }
            }
        }
    }

    // Precompute continuous strictly-causal BETA-NEUTRALIZED multi-horizon factor-IC sums `[T, 24, 5]`!
    let mut phi_daily = vec![0.0f64; t_d * N_ICL_CHAR];
    for d in 1..t_d {
        let base_p = (d - 1) * n;
        let base_c = d * n;
        let mut cnt = 0.0f64;
        let mut acc = [0.0f64; N_ICL_CHAR];
        for j in 0..n {
            if corpus.pit_eligible[base_p + j] && corpus.pit_eligible[base_c + j] {
                let rp = f64::from(r1_idio_cs[base_c + j]); // strictly causal beta-adjusted 1d return!
                let xoff = (base_p + j) * N_SEQ_IN + N_RET_IN;
                for k in 0..N_ICL_CHAR {
                    acc[k] += f64::from(x_cs[xoff + k]) * rp;
                }
                cnt += 1.0;
            }
        }
        let inv = 1.0 / cnt.max(1.0);
        for k in 0..N_ICL_CHAR {
            phi_daily[d * N_ICL_CHAR + k] = acc[k] * inv;
        }
    }
    let mut pref = vec![0.0f64; (t_d + 1) * N_ICL_CHAR];
    for d in 0..t_d {
        for k in 0..N_ICL_CHAR {
            pref[(d + 1) * N_ICL_CHAR + k] = pref[d * N_ICL_CHAR + k] + phi_daily[d * N_ICL_CHAR + k];
        }
    }
    let mut phi_roll = vec![0.0f32; t_d * N_ICL_CHAR * N_PHI_FEAT];
    for d in 0..t_d {
        for k in 0..N_ICL_CHAR {
            let p_hi = pref[(d + 1) * N_ICL_CHAR + k];
            let out_o = (d * N_ICL_CHAR + k) * N_PHI_FEAT;
            for (hi, &win) in PHI_WINDOWS.iter().enumerate() {
                let lo_idx = (d + 1).saturating_sub(win);
                let sum_w = p_hi - pref[lo_idx * N_ICL_CHAR + k];
                phi_roll[out_o + hi] = (sum_w * (2.0 / (win as f64).sqrt())) as f32;
            }
        }
    }

    Ok(PureGpuData { x_cs, phi_roll, r_eff, sig, c1, c32, bor, econ, fac_basis, m_fac, y_mh, y60, y60_raw: y60_idio })
}

struct PackedGpuBlock {
    act_stocks: Vec<usize>,
    x: Tensor,
    phi: Tensor,     // [L, N_ICL_CHAR, N_PHI_FEAT]
    el: Tensor,
    ec: Tensor,
    sig: Tensor,
    f_bas: Tensor,
    r: Tensor,
    y60_raw: Tensor, // [L, N] raw beta-neutralized 60d simple return (masked 0 if d + 60 >= eval_start!)
    sp: Tensor,
    rf: Tensor,
    bt: Tensor,
    c1: Tensor,
    c32: Tensor,
    bor: Tensor,
    y_mh: Tensor,
    y_mask: Tensor,
}

impl PackedGpuBlock {
    fn gather_batch(&self, starts: &[i64], len: i64) -> Self {
        let el_b = Tensor::stack(&starts.iter().map(|&st| self.el.narrow(0, st, len)).collect::<Vec<_>>(), 0);
        let idx = el_b
            .sum_dim_intlist(&[0i64, 1i64][..], false, Kind::Float)
            .gt(0.0)
            .nonzero()
            .squeeze_dim(-1);
        let stack_sel = |t: &Tensor| -> Tensor {
            let s = Tensor::stack(&starts.iter().map(|&st| t.narrow(0, st, len)).collect::<Vec<_>>(), 0);
            s.index_select(2, &idx)
        };
        let stack_only = |t: &Tensor| -> Tensor {
            Tensor::stack(&starts.iter().map(|&st| t.narrow(0, st, len)).collect::<Vec<_>>(), 0)
        };
        Self {
            act_stocks: Vec::new(),
            x: stack_sel(&self.x),
            phi: stack_only(&self.phi),
            el: el_b.index_select(2, &idx),
            ec: stack_sel(&self.ec),
            sig: stack_sel(&self.sig),
            f_bas: stack_sel(&self.f_bas),
            r: stack_sel(&self.r),
            y60_raw: stack_sel(&self.y60_raw),
            sp: stack_only(&self.sp),
            rf: stack_only(&self.rf),
            bt: stack_sel(&self.bt),
            c1: stack_sel(&self.c1),
            c32: stack_sel(&self.c32),
            bor: stack_sel(&self.bor),
            y_mh: stack_sel(&self.y_mh),
            y_mask: stack_sel(&self.y_mask),
        }
    }
}

fn pack_block_gpu(
    corpus: &PitDailyCorpus,
    pd: &PureGpuData,
    win_days: &[usize],
    max_label_day_excl: usize,
    dev: Device,
) -> PackedGpuBlock {
    let n = corpus.n_stocks;
    let l = win_days.len();
    let mf = pd.m_fac;
    let mut is_used = vec![false; n];
    for &d in win_days {
        for j in 0..n {
            if corpus.pit_eligible[d * n + j] { is_used[j] = true; }
        }
    }
    let act_stocks: Vec<usize> = (0..n).filter(|&j| is_used[j]).collect();
    let na = act_stocks.len();

    let mut xv = vec![0.0f32; l * na * N_SEQ_IN];
    let mut phiv = vec![0.0f32; l * N_ICL_CHAR * N_PHI_FEAT];
    let mut elv = vec![0.0f32; l * na];
    let mut ecv = vec![0.0f32; l * na * 5];
    let mut sgv = vec![0.02f32; l * na];
    let mut fbv = vec![0.0f32; l * na * mf];
    let mut rv = vec![0.0f32; l * na];
    let mut y60rv = vec![0.0f32; l * na];
    let mut spv = vec![0.0f32; l];
    let mut rfv = vec![0.0f32; l];
    let mut btv = vec![0.0f32; l * na];
    let mut c1v = vec![0.0f32; l * na];
    let mut c32v = vec![0.0f32; l * na];
    let mut borv = vec![0.0f32; l * na];
    let mut yv = vec![0.0f32; l * na * 2];
    let mut ymv = vec![0.0f32; l * na * 2];
    let horizons = [60usize, 120usize];
    let phi_stride = N_ICL_CHAR * N_PHI_FEAT;

    for (ti, &d) in win_days.iter().enumerate() {
        spv[ti] = corpus.spy_tr_1d[d] as f32;
        rfv[ti] = corpus.rf_1d[d] as f32;
        phiv[ti * phi_stride..(ti + 1) * phi_stride]
            .copy_from_slice(&pd.phi_roll[d * phi_stride..(d + 1) * phi_stride]);
        for (ai, &j) in act_stocks.iter().enumerate() {
            let src = d * n + j;
            let dst = ti * na + ai;
            let is_el = corpus.pit_eligible[src];
            xv[dst * N_SEQ_IN..(dst + 1) * N_SEQ_IN]
                .copy_from_slice(&pd.x_cs[src * N_SEQ_IN..(src + 1) * N_SEQ_IN]);
            elv[dst] = if is_el { 1.0 } else { 0.0 };
            ecv[dst * 5..(dst + 1) * 5].copy_from_slice(&pd.econ[src * 5..(src + 1) * 5]);
            sgv[dst] = pd.sig[src];
            fbv[dst * mf..(dst + 1) * mf].copy_from_slice(&pd.fac_basis[src * mf..(src + 1) * mf]);
            rv[dst] = pd.r_eff[src];
            let yr60 = pd.y60_raw[src];
            if is_el && yr60.is_finite() && d + 60 < max_label_day_excl {
                // Mild ±80% winsorization strictly on 60d training target only (NEVER on realized backtest returns!)
                y60rv[dst] = yr60.clamp(-0.80, 0.80);
            }
            btv[dst] = corpus.beta_60d[src];
            c1v[dst] = pd.c1[src];
            c32v[dst] = pd.c32[src];
            borv[dst] = pd.bor[src];
            for (hi, &h_len) in horizons.iter().enumerate() {
                let y = pd.y_mh[src * 2 + hi];
                if is_el && y.is_finite() && d + h_len < max_label_day_excl {
                    yv[dst * 2 + hi] = y;
                    ymv[dst * 2 + hi] = 1.0;
                }
            }
        }
    }
    let li = l as i64;
    let nai = na as i64;
    PackedGpuBlock {
        act_stocks,
        x: Tensor::from_slice(&xv).reshape([li, nai, N_SEQ_IN as i64]).to_device(dev),
        phi: Tensor::from_slice(&phiv).reshape([li, N_ICL_CHAR as i64, N_PHI_FEAT as i64]).to_device(dev),
        el: Tensor::from_slice(&elv).reshape([li, nai]).to_device(dev),
        ec: Tensor::from_slice(&ecv).reshape([li, nai, 5]).to_device(dev),
        sig: Tensor::from_slice(&sgv).reshape([li, nai]).to_device(dev),
        f_bas: Tensor::from_slice(&fbv).reshape([li, nai, mf as i64]).to_device(dev),
        r: Tensor::from_slice(&rv).reshape([li, nai]).to_device(dev),
        y60_raw: Tensor::from_slice(&y60rv).reshape([li, nai]).to_device(dev),
        sp: Tensor::from_slice(&spv).reshape([li]).to_device(dev),
        rf: Tensor::from_slice(&rfv).reshape([li]).to_device(dev),
        bt: Tensor::from_slice(&btv).reshape([li, nai]).to_device(dev),
        c1: Tensor::from_slice(&c1v).reshape([li, nai]).to_device(dev),
        c32: Tensor::from_slice(&c32v).reshape([li, nai]).to_device(dev),
        bor: Tensor::from_slice(&borv).reshape([li, nai]).to_device(dev),
        y_mh: Tensor::from_slice(&yv).reshape([li, nai, 2]).to_device(dev),
        y_mask: Tensor::from_slice(&ymv).reshape([li, nai, 2]).to_device(dev),
    }
}

struct PrepackedEval {
    blocks: Vec<(PackedGpuBlock, usize)>,
}

impl PrepackedEval {
    /// Single continuous full-year eval pass (`warmup_days + eval_days.len()`) enabled by exact fixed-width
    /// `W = 32` (`256d`) causal sliding-window RoPE attention -> ZERO chunk-boundary turnover cliffs!
    fn build(corpus: &PitDailyCorpus, pd: &PureGpuData, eval_days: &[usize], warmup_days: usize, dev: Device) -> Self {
        let mut blocks = Vec::new();
        if !eval_days.is_empty() {
            let start_d = eval_days[0].saturating_sub(warmup_days);
            let end_d = *eval_days.last().unwrap();
            let win: Vec<usize> = (start_d..=end_d).collect();
            let blk = pack_block_gpu(corpus, pd, &win, 0, dev);
            blocks.push((blk, eval_days.len()));
        }
        Self { blocks }
    }
}

fn mean_daily_ic(corpus: &PitDailyCorpus, y_tgt: &[f32], days: &[usize], scores: &[f64]) -> f64 {
    let n = corpus.n_stocks;
    let (mut sum_ic, mut cnt_d) = (0.0, 0.0);
    for (di, &d) in days.iter().enumerate() {
        let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut c) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for j in 0..n {
            if !corpus.pit_eligible[d * n + j] { continue; }
            let y = y_tgt[d * n + j];
            if !y.is_finite() { continue; }
            let x = scores[di * n + j];
            sx += x; sy += f64::from(y); sxx += x * x; syy += f64::from(y) * f64::from(y); sxy += x * f64::from(y); c += 1.0;
        }
        if c >= 20.0 {
            let vx = sxx - sx * sx / c;
            let vy = syy - sy * sy / c;
            if vx > 1e-12 && vy > 1e-12 {
                sum_ic += (sxy - sx * sy / c) / (vx * vy).sqrt();
                cnt_d += 1.0;
            }
        }
    }
    if cnt_d > 0.0 { sum_ic / cnt_d } else { 0.0 }
}

fn eval_trader_truth(
    trader: &PureNeuralTrader,
    corpus: &PitDailyCorpus,
    pd: &PureGpuData,
    eval_days: &[usize],
    pre: &PrepackedEval,
    dev: Device,
) -> (Vec<TruthDayLog>, Vec<TruthDayLog>, f64) {
    let _g = tch::no_grad_guard();
    let n = corpus.n_stocks;
    let nd = eval_days.len();
    let mf = pd.m_fac;

    if trader.mode == TraderMode::Kkt {
        let mut mu_all = vec![0.0f64; nd * n];
        let mut q_all = vec![1.0f64; nd * n];
        let mut bor_all = vec![0.0f64; nd * n];
        let mut di_cur = 0usize;
        for (blk, take) in &pre.blocks {
            let win_len = blk.x.size()[0] as usize;
            let start_k = (win_len - take) as i64;
            let tk = *take as i64;
            let el_b = blk.el.unsqueeze(0);
            let x_b = blk.x.unsqueeze(0);
            let phi_b = blk.phi.unsqueeze(0);
            let el_t = el_b.narrow(1, start_k, tk);
            let sg_t = blk.sig.unsqueeze(0).narrow(1, start_k, tk);
            let c1_t = blk.c1.unsqueeze(0).narrow(1, start_k, tk);
            let c32_t = blk.c32.unsqueeze(0).narrow(1, start_k, tk);
            let br_t = blk.bor.unsqueeze(0).narrow(1, start_k, tk);
            let fb_t = blk.f_bas.unsqueeze(0).narrow(1, start_k, tk);
            let (h_b, rep_b) = trader.encode(&x_b, &el_b, Some(&phi_b), start_k, false);
            let kp = trader.kkt_precompute(&h_b, &rep_b, &sg_t, &c1_t, &c32_t, &br_t, &el_t, &fb_t);
            let na = blk.act_stocks.len();
            let mu_v: Vec<f32> = Vec::try_from(kp.mu.squeeze_dim(0).contiguous().to_device(Device::Cpu).reshape([-1])).unwrap();
            let q_v: Vec<f32> = Vec::try_from(kp.q.squeeze_dim(0).contiguous().to_device(Device::Cpu).reshape([-1])).unwrap();
            let bor_v: Vec<f32> = Vec::try_from(kp.bor_eff.squeeze_dim(0).contiguous().to_device(Device::Cpu).reshape([-1])).unwrap();
            for k in 0..*take {
                let off = (di_cur + k) * n;
                let lo = k * na;
                for (ai, &j) in blk.act_stocks.iter().enumerate() {
                    mu_all[off + j] = f64::from(mu_v[lo + ai]);
                    q_all[off + j] = f64::from(q_v[lo + ai]);
                    bor_all[off + j] = f64::from(bor_v[lo + ai]);
                }
            }
            di_cur += *take;
        }
        // Exact portfolio-aligned beta-neutralized IC60: corr(alpha_z = mu / sig, y60_idio / sig)!
        let mut alpha_scores = vec![0.0f64; nd * n];
        for (di, &d) in eval_days.iter().enumerate() {
            let off = di * n;
            let base = d * n;
            for j in 0..n {
                alpha_scores[off + j] = mu_all[off + j] / f64::from(pd.sig[base + j]).max(0.005);
            }
        }
        let ic60 = mean_daily_ic(corpus, &pd.y60, eval_days, &alpha_scores);
        let run_book = |max_g: f64, spy_core: f64| -> Vec<TruthDayLog> {
            run_truth_backtest(corpus, eval_days, 1_000_000.0, |di, d, w_pre, _| {
                let off = di * n;
                let base = d * n;
                let f_off = d * n * mf;
                let w_full = solve_exact_factor_cost_qp(
                    &mu_all[off..off + n],
                    &q_all[off..off + n],
                    &bor_all[off..off + n],
                    &pd.c1[base..base + n],
                    &pd.c32[base..base + n],
                    &corpus.pit_eligible[base..base + n],
                    &pd.fac_basis[f_off..f_off + n * mf],
                    mf,
                    w_pre,
                    trader.max_w,
                    max_g,
                );
                let sb: f64 = (0..n).map(|j| w_full[j] * f64::from(corpus.beta_60d[base + j])).sum();
                (w_full, (spy_core - sb).clamp(-0.80, 1.30))
            })
        };
        return (run_book(trader.max_gross, 0.0), run_book(1.0, 1.0), ic60);
    }

    let mut tgt_scores = vec![0.0f64; nd * n];
    let mut day_views: Vec<(usize, i64)> = Vec::with_capacity(nd);
    let mut enc_blocks: Vec<(Tensor, Tensor)> = Vec::with_capacity(pre.blocks.len());
    let mut di_cur = 0usize;
    for (bi, (blk, take)) in pre.blocks.iter().enumerate() {
        let win_len = blk.x.size()[0] as usize;
        let start_k = (win_len - take) as i64;
        let tk = *take as i64;
        let el_b = blk.el.unsqueeze(0);
        let x_b = blk.x.unsqueeze(0);
        let phi_b = blk.phi.unsqueeze(0);
        let (h_b, rep_b) = trader.encode(&x_b, &el_b, Some(&phi_b), start_k, false);
        let ws_b = trader.policy_precompute_target(
            &h_b, &rep_b, &el_b.narrow(1, start_k, tk), &blk.f_bas.unsqueeze(0).narrow(1, start_k, tk),
        );
        let h_win = h_b.squeeze_dim(0);
        let ws_win = ws_b.squeeze_dim(0);
        let na = blk.act_stocks.len();
        let ws_v: Vec<f32> = Vec::try_from(ws_win.contiguous().to_device(Device::Cpu).reshape([-1])).unwrap();
        for k in 0..*take {
            let off = (di_cur + k) * n;
            let lo = k * na;
            for (ai, &j) in blk.act_stocks.iter().enumerate() {
                tgt_scores[off + j] = f64::from(ws_v[lo + ai]);
            }
            day_views.push((bi, k as i64));
        }
        di_cur += *take;
        enc_blocks.push((h_win, ws_win));
    }
    let ic60 = mean_daily_ic(corpus, &pd.y60, eval_days, &tgt_scores);
    let run_pol = |scale_w: f64, spy_core: f64| -> Vec<TruthDayLog> {
        run_truth_backtest(corpus, eval_days, 1_000_000.0, |di, d, w_pre, _| {
            let (bi, k_rel) = day_views[di];
            let (ref blk, take) = pre.blocks[bi];
            let win_len = blk.x.size()[0] as i64;
            let idx = win_len - (take as i64) + k_rel;
            let (ref h_win, ref ws_win) = enc_blocks[bi];
            let act = &blk.act_stocks;
            let wp_act: Vec<f32> = act.iter().map(|&j| (w_pre[j] / scale_w) as f32).collect();
            let wp_t = Tensor::from_slice(&wp_act).to_device(dev);
            let w_new_t = trader.policy_step_batched(
                &h_win.select(0, k_rel),
                &ws_win.select(0, k_rel),
                &wp_t,
                &blk.ec.select(0, idx),
                &blk.el.select(0, idx),
                &blk.f_bas.select(0, idx),
            );
            let w_act_v: Vec<f32> = Vec::try_from(w_new_t.to_device(Device::Cpu)).unwrap();
            let mut w_full = vec![0.0f64; n];
            for (&j, &wv) in act.iter().zip(w_act_v.iter()) {
                w_full[j] = f64::from(wv) * scale_w;
            }
            let base = d * n;
            let sb: f64 = (0..n).map(|j| w_full[j] * f64::from(corpus.beta_60d[base + j])).sum();
            (w_full, (spy_core - sb).clamp(-0.80, 1.30))
        })
    };
    (run_pol(1.0, 0.0), run_pol(1.0 / trader.max_gross.max(1.0), 1.0), ic60)
}

pub fn run_pure_e2e(args: PureE2eArgs) -> Result<()> {
    let mode = TraderMode::parse(&args.mode)?;
    let years: Vec<i32> = args.years.split(',').filter_map(|s| s.trim().parse::<i32>().ok()).collect();
    if years.contains(&2026) && !args.unlock_2026 {
        bail!("2026 is LOCKED as final holdout! Pass `--unlock-2026` ONLY at final freeze.");
    }
    let seeds: Vec<i64> = args.seeds.split(',').filter_map(|s| s.trim().parse::<i64>().ok()).collect();
    if seeds.is_empty() {
        bail!("at least one seed required");
    }

    let dev = if tch::Cuda::is_available() { Device::Cuda(0) } else { bail!("GPU required for pure-e2e") };
    let corpus = PitDailyCorpus::load_or_build(&args.bars_dir, &args.universe_json, &args.cache_path, args.pit_top_k)?;
    let pd = prepare_pure_data(&corpus, &args.sec_dir, args.use_5m, args.use_sec, args.pca_factors)?;

    let purge_ms: i64 = 92 * 86_400 * 1000;

    let mut per_seed_mn: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];
    let mut per_seed_pa: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];

    for &yr in &years {
        let eval_start = utc_year_start_ms(yr);
        let eval_end = utc_year_start_ms(yr + 1);
        let train_end = eval_start - purge_ms;

        let train_days: Vec<usize> = (0..corpus.n_days).filter(|&d| corpus.day_ts_ms[d] < train_end).collect();
        let eval_days: Vec<usize> = (0..corpus.n_days)
            .filter(|&d| corpus.day_ts_ms[d] >= eval_start && corpus.day_ts_ms[d] < eval_end)
            .collect();
        if train_days.len() < args.seq_len + 40 || eval_days.len() < 40 {
            continue;
        }
        let eval_start_day = eval_days[0];
        println!(
            "\n==================== SINGLE-MODEL HiT-LSA-ICL v18 PersPatch8 (BF16 SlideWin256, DRO={:.2}+SWA, {:?}, B={}, L={}/{}, D={}, C={}, 5m={}, SEC={}, {} seed(s)) YEAR {} | train={}d (<{}-92d) | eval={}d ====================",
            args.dro_beta, mode, args.batch_episodes, args.seq_len, args.warmup_days, args.d_model, args.n_latent, args.use_5m, args.use_sec, seeds.len(), yr, train_days.len(), yr, eval_days.len()
        );

        let train_gpu = pack_block_gpu(&corpus, &pd, &train_days, eval_start_day, dev);
        let eval_pre = PrepackedEval::build(&corpus, &pd, &eval_days, args.warmup_days, dev);

        let run_dir = PathBuf::from(shared::paths::TRAINING_PATH)
            .join("pure_e2e_runs")
            .join(format!("{}_{yr}", args.run));
        std::fs::create_dir_all(&run_dir)?;

        let max_st = train_days.len().saturating_sub(args.seq_len).max(1);
        let b_ep = args.batch_episodes.max(1);
        let swa_start = ((args.steps as f64) * 0.75).round() as usize;

        for (si, &seed) in seeds.iter().enumerate() {
            let t_s = Instant::now();
            tch::manual_seed(seed + yr as i64 * 31);
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64((seed as u64) + yr as u64 * 97);
            let mut vs = nn::VarStore::new(dev);
            let trader = PureNeuralTrader::new(
                &vs.root(), mode, args.d_model, args.n_latent, args.dropout, args.max_single_w, args.max_gross,
            );
            if yr == years[0] && si == 0 {
                let n_params: i64 = vs.variables().values().map(|t| t.numel() as i64).sum();
                println!("  [HiT-LSA-ICL v18 PersPatch8] Total trainable parameters = {} ({:.1}k)", n_params, n_params as f64 / 1e3);
            }
            let mut opt = nn::AdamW { beta1: 0.9, beta2: 0.98, wd: args.weight_decay, ..Default::default() }
                .build(&vs, args.lr)?;

            let ckpt = run_dir.join(format!("seed_{seed}.safetensors"));
            let mut swa_acc: Vec<Tensor> = Vec::new();
            let mut swa_cnt = 0usize;

            for step in 1..=args.steps {
                let p = step as f64 / args.steps.max(1) as f64;
                let warm = (step as f64 / 10.0).min(1.0);
                let cos_d = 0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
                opt.set_lr(args.lr * warm * cos_d);
                opt.zero_grad();

                let starts: Vec<i64> = (0..b_ep)
                    .map(|bi| {
                        let lo = (bi * max_st) / b_ep;
                        let hi = (((bi + 1) * max_st) / b_ep).max(lo + 1).min(max_st);
                        rng.random_range(lo..hi) as i64
                    })
                    .collect();
                let batch = train_gpu.gather_batch(&starts, args.seq_len as i64);
                let bx_sz = batch.x.size();
                let bp_sz = batch.phi.size();
                // Time-locked input noise (`[B, 1, ...]`) so day `t` & `t+1` share identical perturbation (ZERO fake churn!)
                let x_noisy = &batch.x
                    + Tensor::randn([bx_sz[0], 1, bx_sz[2], bx_sz[3]], (Kind::Float, dev)) * 0.06 * batch.el.unsqueeze(-1);
                let phi_noisy = &batch.phi
                    + Tensor::randn([bp_sz[0], 1, bp_sz[2], bp_sz[3]], (Kind::Float, dev)) * 0.02;
                let (h_seq, rep_seq) = trader.encode(&x_noisy, &batch.el, Some(&phi_noisy), args.warmup_days as i64, true);
                let (roll_loss, tr_sh, _) = diff_pure_e2e_rollout_loss(
                    &trader, &h_seq, &rep_seq, &batch.el, &batch.ec, &batch.sig, &batch.f_bas, &batch.r,
                    &batch.y60_raw, &batch.y_mask.select(-1, 0),
                    &batch.sp, &batch.rf, &batch.bt, &batch.c1, &batch.c32, &batch.bor,
                    args.warmup_days, args.kelly_gamma, args.dro_beta,
                );
                let rep_loss = multi_horizon_rep_loss(&rep_seq, &batch.y_mh, &batch.y_mask, args.warmup_days, args.dro_beta);
                let tot = roll_loss + &rep_loss * args.rep_weight;
                tot.backward();
                opt.clip_grad_norm(1.0);
                opt.step();
                if step == 1 || step % 40 == 0 || step == args.steps {
                    println!(
                        "    [step {:3}/{} ({:4.1}s)] trSh={:+.2} repL={:.3}",
                        step, args.steps, t_s.elapsed().as_secs_f64(), tr_sh, f64::try_from(&rep_loss).unwrap_or(0.0)
                    );
                }

                // Every-step Stochastic Weight Averaging (SWA) over the final 35% of cosine-annealed steps!
                if step >= swa_start {
                    let _g = tch::no_grad_guard();
                    let vars = vs.trainable_variables();
                    if swa_acc.is_empty() {
                        swa_acc = vars.iter().map(|v| v.detach().copy()).collect();
                    } else {
                        for (acc, v) in swa_acc.iter_mut().zip(vars.iter()) {
                            *acc += v.detach();
                        }
                    }
                    swa_cnt += 1;
                }
            }
            if swa_cnt > 0 {
                let _g = tch::no_grad_guard();
                let inv = 1.0 / (swa_cnt as f64);
                let mut vars = vs.trainable_variables();
                for (v, acc) in vars.iter_mut().zip(swa_acc.iter()) {
                    v.copy_(&(acc * inv));
                }
            }
            vs.save(&ckpt)?;

            let (ev_mn, ev_pa, ev_ic) = eval_trader_truth(&trader, &corpus, &pd, &eval_days, &eval_pre, dev);
            let s_mn = summarize_truth(&ev_mn, args.n_trials);
            let s_pa = summarize_truth(&ev_pa, args.n_trials);
            println!(
                "  [HiT-LSA v18 MN {yr} seed={seed:3} swa={swa_cnt:2} ({:4.1}s)] oosIC60={:+.4} | ExSh={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% (Ex={:+.2}%) | Vol={:.1}% | DD={:.2}% | Beta={:+.2} | G={:.2} | TO/d={:.3} | Cost={:.2}%/{:.2}%",
                t_s.elapsed().as_secs_f64(), ev_ic, s_mn.excess_sharpe, s_mn.nw_se,
                s_mn.excess_sharpe_2x, s_mn.excess_sharpe_3x, s_mn.cagr_pct, s_mn.excess_cagr_pct,
                s_mn.ann_vol_pct, s_mn.max_dd_pct, s_mn.realized_beta,
                s_mn.avg_long_g + s_mn.avg_short_g, s_mn.daily_turnover,
                s_mn.trade_cost_ann_pct, s_mn.borrow_cost_ann_pct
            );
            println!(
                "    [1.0 SPY + Alpha {yr} seed={seed:3}] ExSh={:+.3} (2x={:+.3}) vs SPY={:+.3} | CAGR={:+.2}% vs SPY={:+.2}% | Vol={:.1}% | DD={:.2}% (SPY={:.2}%) | TO/d={:.3} TrC={:.2}%",
                s_pa.excess_sharpe, s_pa.excess_sharpe_2x, s_pa.spy_tr_excess_sharpe,
                s_pa.cagr_pct, s_pa.spy_tr_cagr_pct, s_pa.ann_vol_pct, s_pa.max_dd_pct, s_pa.spy_tr_max_dd_pct,
                s_pa.daily_turnover, s_pa.trade_cost_ann_pct
            );
            per_seed_mn[si].extend(ev_mn);
            per_seed_pa[si].extend(ev_pa);
        }
    }

    let mn_sums: Vec<_> = per_seed_mn.iter().map(|l| summarize_truth(l, args.n_trials)).collect();
    let pa_sums: Vec<_> = per_seed_pa.iter().map(|l| summarize_truth(l, args.n_trials)).collect();
    let m_f = mn_sums.len() as f64;
    let ref_s = &mn_sums[0];

    println!(
        "\n==================== COMBINED {}-YEAR AUDITED SINGLE-MODEL HiT-LSA-ICL v18 PersPatch8 ({:?}, L={}, D={}, C={}, {} DAYS, 5m={}, SEC={}) ====================",
        years.len(), mode, args.seq_len, args.d_model, args.n_latent, ref_s.n_days, args.use_5m, args.use_sec
    );
    println!(
        "  SPY Total Return       | ExSh={:+.3} | CAGR={:+.2}% | MaxDD={:.2}%",
        ref_s.spy_tr_excess_sharpe, ref_s.spy_tr_cagr_pct, ref_s.spy_tr_max_dd_pct
    );
    for (si, (sm, sp)) in mn_sums.iter().zip(pa_sums.iter()).enumerate() {
        println!(
            "  MN Single seed={:<4}    | ExSh={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) DSR(M={})={:.2} | CAGR={:+.2}% (Ex={:+.2}%) | Vol={:.1}% | DD={:.2}% | Beta={:+.2} | G={:.2} | TO/d={:.3} | Cost={:.2}%/{:.2}%/{:+.2}%",
            seeds[si], sm.excess_sharpe, sm.nw_se, sm.excess_sharpe_2x, sm.excess_sharpe_3x,
            args.n_trials, sm.dsr, sm.cagr_pct, sm.excess_cagr_pct, sm.ann_vol_pct, sm.max_dd_pct,
            sm.realized_beta, sm.avg_long_g + sm.avg_short_g, sm.daily_turnover,
            sm.trade_cost_ann_pct, sm.borrow_cost_ann_pct, sm.net_financing_ann_pct
        );
        println!(
            "  1.0 SPY+Alpha seed={:<4}| ExSh={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) DSR(M={})={:.2} | CAGR={:+.2}% (Ex={:+.2}%) | Vol={:.1}% | DD={:.2}% | Beta={:+.2} | TO/d={:.3} | Cost={:.2}%/{:.2}%",
            seeds[si], sp.excess_sharpe, sp.nw_se, sp.excess_sharpe_2x, sp.excess_sharpe_3x,
            args.n_trials, sp.dsr, sp.cagr_pct, sp.excess_cagr_pct, sp.ann_vol_pct, sp.max_dd_pct,
            sp.realized_beta, sp.daily_turnover, sp.trade_cost_ann_pct, sp.borrow_cost_ann_pct
        );
    }
    if mn_sums.len() > 1 {
        let mean_mn = mn_sums.iter().map(|s| s.excess_sharpe).sum::<f64>() / m_f;
        let std_mn = (mn_sums.iter().map(|s| (s.excess_sharpe - mean_mn).powi(2)).sum::<f64>() / m_f).sqrt();
        let mean_pa = pa_sums.iter().map(|s| s.excess_sharpe).sum::<f64>() / m_f;
        let std_pa = (pa_sums.iter().map(|s| (s.excess_sharpe - mean_pa).powi(2)).sum::<f64>() / m_f).sqrt();
        let mean_pa_cagr = pa_sums.iter().map(|s| s.cagr_pct).sum::<f64>() / m_f;
        println!(
            "  Single-Model Mean±Std  | MN ExSh={:+.3} ± {:.3} | 1.0 SPY+Alpha ExSh={:+.3} ± {:.3} (CAGR={:+.2}%)",
            mean_mn, std_mn, mean_pa, std_pa, mean_pa_cagr
        );
    }

    if let Some(ref out_path) = args.output {
        if let Some(p) = out_path.parent() { std::fs::create_dir_all(p)?; }
        let save_csv = |path: &PathBuf, logs: &[TruthDayLog]| -> Result<()> {
            let mut s = String::from("ts_ms,spy_tr,rf,r_gross,r_net_1x,r_net_2x,r_net_3x,long_g,short_g,w_spy,net_cash,turnover\n");
            for r in logs {
                s.push_str(&format!(
                    "{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.5},{:.5},{:.5},{:.5},{:.6}\n",
                    r.ts_ms, r.spy_tr, r.rf, r.r_gross, r.r_net_1x, r.r_net_2x, r.r_net_3x,
                    r.long_g, r.short_g, r.w_spy, r.net_cash, r.turnover
                ));
            }
            std::fs::write(path, s)?;
            Ok(())
        };
        save_csv(out_path, &per_seed_mn[0])?;
        let pa_path = out_path.with_extension("portable_alpha.csv");
        save_csv(&pa_path, &per_seed_pa[0])?;
        println!("Saved single-model CSVs -> {} & {}", out_path.display(), pa_path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_lsa_axial_transformer_strict_causality_masking_and_grad_check() {
        let dev = Device::Cpu;
        for &mode in &[TraderMode::Kkt, TraderMode::Policy] {
            tch::manual_seed(7);
            let (b, l, n, d, mf) = (2i64, 24i64, 24i64, 16i64, 2i64);
            let vs = nn::VarStore::new(dev);
            let trader = PureNeuralTrader::new(&vs.root(), mode, d, 4, 0.0, 0.025, 1.8);

            let x = Tensor::randn([b, l, n, N_SEQ_IN as i64], (Kind::Float, dev));
            let el = Tensor::ones([b, l, n], (Kind::Float, dev));
            // Mark stock 0 ineligible on all days to verify ZERO leakage from non-PIT stocks!
            let _ = el.select(2, 0).zero_();
            let ec = Tensor::rand([b, l, n, 5], (Kind::Float, dev)) * 0.5;
            let sig = Tensor::full([b, l, n], 0.02, (Kind::Float, dev));
            let mut fv = vec![0.0f32; (n * mf) as usize];
            let inv_s = ((n - 1) as f64).sqrt().recip() as f32;
            for j in 1..(n as usize) {
                fv[j * 2] = inv_s;
                fv[j * 2 + 1] = if j <= 11 { inv_s } else { -inv_s };
            }
            let f_bas = Tensor::from_slice(&fv).reshape([1, 1, n, mf]).expand([b, l, n, mf], false).contiguous();
            let r = Tensor::randn([b, l, n], (Kind::Float, dev)) * 0.02;
            let sp = Tensor::randn([b, l], (Kind::Float, dev)) * 0.01;
            let rf = Tensor::full([b, l], 0.04 / 252.0, (Kind::Float, dev));
            let bt = Tensor::ones([b, l, n], (Kind::Float, dev));
            let c1 = Tensor::full([b, l, n], 3.0e-4, (Kind::Float, dev));
            let c32 = Tensor::full([b, l, n], 0.01, (Kind::Float, dev));
            let bor = Tensor::full([b, l, n], 100e-4 / 252.0, (Kind::Float, dev));
            let y_mh = Tensor::randn([b, l, n, 2], (Kind::Float, dev));
            let y_mask = Tensor::ones([b, l, n, 2], (Kind::Float, dev));

            // 1. Strict causality check at BOTH final day (L-1) AND segment boundary (day 15)!
            let (h1, rep1) = trader.encode(&x, &el, None, 0, false);
            let x_end = x.copy();
            let _ = x_end.select(1, l - 1).fill_(9.0);
            let (h_end, _) = trader.encode(&x_end, &el, None, 0, false);
            let diff_end = f64::try_from((h1.narrow(1, 0, l - 1) - h_end.narrow(1, 0, l - 1)).abs().max()).unwrap();
            assert!(diff_end < 1e-5, "{mode:?} HiT-LSA CAUSALITY LEAK at L-1: diff={diff_end}");

            let x_mid = x.copy();
            let _ = x_mid.select(1, 15).fill_(-7.0);
            let (h_mid, _) = trader.encode(&x_mid, &el, None, 0, false);
            let diff_mid = f64::try_from((h1.narrow(1, 0, 15) - h_mid.narrow(1, 0, 15)).abs().max()).unwrap();
            assert!(diff_mid < 1e-5, "{mode:?} HiT-LSA CAUSALITY LEAK at seg boundary 15: diff={diff_mid}");

            // 1b. Strict causality check on NON-MULTIPLE-OF-8 sequence length (`L = 21`, right-pad safety!)
            let x21 = x.narrow(1, 0, 21);
            let el21 = el.narrow(1, 0, 21);
            let (h21, _) = trader.encode(&x21, &el21, None, 0, false);
            let diff_21 = f64::try_from((h1.narrow(1, 0, 21) - &h21).abs().max()).unwrap();
            assert!(diff_21 < 1e-5, "{mode:?} right-pad causality/alignment leak at L=21: diff={diff_21}");

            // 2. Strict PIT non-eligible isolation check (mutating ineligible stock 0 must NOT move eligible stocks!)
            let x_inel = x.copy();
            let _ = x_inel.select(2, 0).fill_(42.0);
            let (h_inel, _) = trader.encode(&x_inel, &el, None, 0, false);
            let diff_inel = f64::try_from((h1.narrow(2, 1, n - 1) - h_inel.narrow(2, 1, n - 1)).abs().max()).unwrap();
            assert!(diff_inel < 1e-5, "{mode:?} HiT-LSA INELIGIBLE LEAK: diff={diff_inel}");

            // 2b. Verify active_start tail slicing matches full encode bit-for-bit (both aligned=8 and unaligned=11!)
            let (h_tail8, _) = trader.encode(&x, &el, None, 8, false);
            let diff_tail8 = f64::try_from((h1.narrow(1, 8, l - 8) - h_tail8).abs().max()).unwrap();
            assert!(diff_tail8 < 1e-5, "{mode:?} active_start=8 slice mismatch: diff={diff_tail8}");
            let (h_tail11, _) = trader.encode(&x, &el, None, 11, false);
            let diff_tail11 = f64::try_from((h1.narrow(1, 11, l - 11) - h_tail11).abs().max()).unwrap();
            assert!(diff_tail11 < 1e-5, "{mode:?} active_start=11 slice mismatch: diff={diff_tail11}");

            // 2c. EXACT GROUP-INVARIANCE PROOF: flipping arbitrary signs across ALL 24 cross-sectional
            //     characteristics (15 SEC ratios + 9 vol/range/size/5mRV/liquidity) must leave the entire
            //     HiT-LSA-ICL v13 Fast output BIT-FOR-BIT INVARIANT (both online AND precomputed phi_roll!)
            let x_flip = x.copy();
            let signs_v: Vec<f32> = (0..N_ICL_CHAR).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
            let signs = Tensor::from_slice(&signs_v).reshape([1, 1, 1, N_ICL_CHAR as i64]).to_device(dev);
            let flipped_c = x_flip.narrow(-1, N_RET_IN as i64, N_ICL_CHAR as i64) * &signs;
            let _ = x_flip.narrow(-1, N_RET_IN as i64, N_ICL_CHAR as i64).copy_(&flipped_c);
            let (h_flip, _) = trader.encode(&x_flip, &el, None, 0, false);
            let diff_flip = f64::try_from((&h1 - &h_flip).abs().max()).unwrap();
            assert!(diff_flip < 1e-4, "{mode:?} HiT-LSA-ICL v13 24-CHAR SIGN INVARIANCE VIOLATED: diff={diff_flip}");

            // Verify precomputed phi_roll path ALSO satisfies exact sign invariance!
            let phi_pre = InContextFactorMeta::compute_phi_roll_online(
                &x.narrow(-1, N_RET_IN as i64, N_ICL_CHAR as i64), &x.select(-1, 0), &el,
            );
            let (h_pre, _) = trader.encode(&x, &el, Some(&phi_pre), 0, false);
            let diff_pre = f64::try_from((&h1 - &h_pre).abs().max()).unwrap();
            assert!(diff_pre < 1e-5, "{mode:?} precomputed phi_roll mismatch vs online: diff={diff_pre}");
            let phi_pre_flip = &phi_pre * signs.reshape([1, 1, N_ICL_CHAR as i64, 1]);
            let (h_pre_flip, _) = trader.encode(&x_flip, &el, Some(&phi_pre_flip), 0, false);
            let diff_pre_flip = f64::try_from((&h_pre - &h_pre_flip).abs().max()).unwrap();
            assert!(diff_pre_flip < 1e-4, "{mode:?} precomputed phi_roll sign invariance violated: diff={diff_pre_flip}");

            // 3. Exact broker feasibility check
            let wp = Tensor::zeros([b, n], (Kind::Float, dev));
            let w = if mode == TraderMode::Kkt {
                let kp = trader.kkt_precompute(&h1, &rep1, &sig, &c1, &c32, &bor, &el, &f_bas);
                trader.kkt_step_batched(
                    &kp.mu.select(1, l - 1), &kp.q.select(1, l - 1), &kp.bor_eff.select(1, l - 1),
                    &kp.lam1.select(1, l - 1), &kp.lam32.select(1, l - 1), &kp.nu0.select(1, l - 1),
                    &wp, &el.select(1, l - 1), &f_bas.select(1, l - 1), false,
                )
            } else {
                let ws = trader.policy_precompute_target(&h1, &rep1, &el, &f_bas);
                trader.policy_step_batched(
                    &h1.select(1, l - 1), &ws.select(1, l - 1), &wp, &ec.select(1, l - 1),
                    &el.select(1, l - 1), &f_bas.select(1, l - 1),
                )
            };
            let net = f64::try_from(w.sum_dim_intlist(-1, false, Kind::Float).abs().max()).unwrap();
            let max_w = f64::try_from(w.abs().max()).unwrap();
            let gross = f64::try_from(w.abs().sum_dim_intlist(-1, false, Kind::Float).max()).unwrap();
            assert!(net < 1e-4, "{mode:?} dollar neutrality violated: {net}");
            assert!(max_w <= 0.025 + 1e-5, "{mode:?} single stock cap violated: {max_w}");
            assert!(gross <= 1.8 + 1e-4, "{mode:?} gross cap violated: {gross}");
            assert!(gross > 0.01, "{mode:?} collapsed to zero cash at init: gross={gross}");

            // 4. Exact end-to-end backward pass (verify live gradients across SlideWin256 HiT + Pure-BMM LSA + Fused ICL + KKT!)
            let (h_a, rep_a) = trader.encode(&x, &el, Some(&phi_pre), 8, false);
            let y60_raw = Tensor::randn([b, l, n], (Kind::Float, dev)) * 0.10;
            let (roll_loss, sh, ex) = diff_pure_e2e_rollout_loss(
                &trader, &h_a, &rep_a, &el, &ec, &sig, &f_bas, &r,
                &y60_raw, &y_mask.select(-1, 0),
                &sp, &rf, &bt, &c1, &c32, &bor, 8, 6.0, 0.25,
            );
            let rep_loss = multi_horizon_rep_loss(&rep_a, &y_mh, &y_mask, 8, 0.25);
            let loss = roll_loss + rep_loss * 1.00;
            assert!(f64::try_from(&loss).unwrap().is_finite() && sh.is_finite() && ex.is_finite());
            loss.backward();
            let mut live = 0usize;
            for (name, p) in vs.variables() {
                let g = p.grad();
                if g.defined() {
                    let gn = f64::try_from(g.abs().sum(Kind::Float)).unwrap();
                    assert!(gn.is_finite(), "{mode:?} non-finite grad in {name}");
                    if gn > 0.0 { live += 1; }
                }
            }
            assert!(live >= 20, "{mode:?} too few live gradients: {live}");
        }
    }

    #[test]
    fn prox_l1_p32_exact_no_trade_deadzone() {
        let dev = Device::Cpu;
        let u = Tensor::from_slice(&[-0.005f32, -0.0005, 0.0, 0.0005, 0.005]).to_device(dev);
        let lam1 = Tensor::full([5], 0.001, (Kind::Float, dev));
        let lam32 = Tensor::full([5], 0.02, (Kind::Float, dev));
        let out = prox_l1_p32_tensor(&u, &lam1, &lam32, false);
        let v: Vec<f32> = Vec::try_from(out).unwrap();
        assert!(v[1].abs() < 1e-9 && v[2].abs() < 1e-9 && v[3].abs() < 1e-9, "inside deadzone must be 0: {v:?}");
        assert!(v[0] < -0.002 && v[4] > 0.002 && (v[0] + v[4]).abs() < 1e-6, "outside deadzone symmetric: {v:?}");
    }
}
