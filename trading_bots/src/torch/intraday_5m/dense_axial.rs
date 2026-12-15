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
use super::baselines::{load_or_freeze_mpc_settings, FrozenMpcSettings};
use super::dataset::{GpuIntraday5mStore, Intraday5mPanel, HORIZONS_5M, N_HORIZONS_5M};
use super::mmap_store::{AsyncMmapPrefetcher, MmapDenseBatcher, MmapIntraday5m};
use super::mpc::{
    freeze_gp_dynamic_oof, freeze_mpc_intraday_160m_oof, freeze_mpc_trade_ready_oof,
    run_gp_dynamic_backtest_5m, run_mpc_backtest_5m, ReturnCalibrator5m,
};
use super::runner::Eval5mMpcReport;
use crate::torch::model::rope::RotaryEmbedding;
use crate::torch::optim::muon::{Muon, MuonConfig, Orthogonalizer, StepKind};

/// Pure intraday microstructure horizons (`5m, 10m, 20m, 40m, 80m, 160m`, ZERO `1d/2d`!).
const LOSS_HW_INTRADAY: [f32; N_HORIZONS_5M] = [0.08, 0.14, 0.20, 0.24, 0.20, 0.14, 0.0, 0.0];
const LOSS_HW_BALANCED: [f32; N_HORIZONS_5M] = [0.05, 0.07, 0.10, 0.13, 0.15, 0.17, 0.18, 0.15];

fn default_true() -> bool {
    true
}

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

struct CrossStockCache {
    m_f: Tensor,         // [BL, N, 1] kind
    onehot: Tensor,      // [BL, N, S] kind (masked)
    onehot_t: Tensor,    // [BL, S, N] kind (masked)
    sec_inv_cnt: Tensor, // [BL, S, 1] kind
    liq_w_k: Tensor,     // [BL, N, 1] kind
}

impl CrossStockCache {
    fn new(
        sector_ids: &Tensor,
        stock_mask: &Tensor,
        liq_w_float: &Tensor,
        n_sectors: i64,
        kind: Kind,
    ) -> Self {
        let m_f = stock_mask.unsqueeze(-1).to_kind(kind);
        let onehot = sector_ids
            .clamp(0, n_sectors - 1)
            .one_hot(n_sectors)
            .to_kind(kind)
            * &m_f;
        let onehot_t = onehot.transpose(1, 2).contiguous();
        let sec_inv_cnt = onehot
            .sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
            .clamp_min(1.0)
            .reciprocal()
            .unsqueeze(-1)
            .to_kind(kind);
        let liq_w_k = if kind == Kind::Float {
            liq_w_float.shallow_clone()
        } else {
            liq_w_float.to_kind(kind)
        };
        Self {
            m_f,
            onehot,
            onehot_t,
            sec_inv_cnt,
            liq_w_k,
        }
    }

    #[inline]
    fn sector_demean(&self, x: &Tensor) -> Tensor {
        let sec_mean = self.onehot_t.bmm(&(x * &self.m_f)) * &self.sec_inv_cnt;
        (x - self.onehot.bmm(&sec_mean)) * &self.m_f
    }

    /// Exact within-sector dispersion-normalized Z-score (`rel_sec / sqrt(sec_var + 1e-4)`):
    /// makes cross-sectional dislocations regime-invariant across low-vol and high-vol markets!
    #[inline]
    fn sector_zscore(&self, x: &Tensor) -> Tensor {
        let rel = self.sector_demean(x);
        let rel_sq = (&rel * &rel).to_kind(Kind::Float);
        let oh_t_f = self.onehot_t.to_kind(Kind::Float);
        let cnt_f = self.sec_inv_cnt.to_kind(Kind::Float);
        let sec_var = oh_t_f.bmm(&rel_sq) * cnt_f; // [BL, S, D]
        let sec_inv_std = (sec_var + 1e-4).rsqrt().clamp_max(20.0).to_kind(x.kind());
        (rel * self.onehot.bmm(&sec_inv_std)) * &self.m_f
    }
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
    #[serde(default = "default_true")]
    pub use_cross_stock: bool,
    /// Use full all-to-all `N x N` Multi-Head QK-Norm Cross-Stock FlashAttention instead of K=24 latent clusters!
    #[serde(default)]
    pub cross_stock_attn: bool,
    /// Hybrid Cross-Stock Block: Dispersion-Normalized Sector Z-Score + K=24 Liquidity-Leader Residual + Full 512x512 Cross-Stock FlashAttention!
    #[serde(default)]
    pub hybrid_cross_stock: bool,
}

/// Contemporaneous Full-Universe Cross-Stock Factor & Peer Block along `N` (`[B*L, N, D]`).
/// Strictly causal at every individual bar `t`: zero cross-time leakage!
/// Memory-bandwidth optimized: combines sector contrast, learned latent cluster residual, and
/// liquidity-weighted leader spillover in ONE fused factor projection with ZERO FP32 full-tensor
/// casts and ZERO `4D` concat copies (~4x less VRAM bandwidth than naive 4-branch concat!).
struct AxialCrossStockBlock {
    clust_logits: nn::Linear,
    fac_val: nn::Linear,
    fac_up: nn::Linear,
    fac_dn: nn::Linear,
    mix_sec: nn::Linear,
    mix_peer: nn::Linear,
    dropout: f64,
}

impl AxialCrossStockBlock {
    fn new(path: nn::Path, d: i64, n_factors: i64, dropout: f64) -> Self {
        let m = n_factors.max(8);
        Self {
            clust_logits: linear_no_bias(&path / "clust_logits", d, m),
            fac_val: linear_no_bias(&path / "fac_val", d, d),
            // Jointly refines `[clust_mean, leader_state]` (`2D -> 2D -> D`) in tiny `[BL, K, D]` space!
            fac_up: linear_no_bias(&path / "fac_up", 2 * d, 2 * d),
            fac_dn: linear_no_bias(&path / "fac_dn", 2 * d, d),
            mix_sec: linear_zero(&path / "mix_sec", d, d, false),
            mix_peer: linear_zero(&path / "mix_peer", d, d, false),
            dropout,
        }
    }

    fn forward(
        &self,
        x: &Tensor, // [BL, N, D]
        cache: &CrossStockCache,
        train: bool,
    ) -> Tensor {
        let kind = x.kind();
        let h = rms_norm(x);
        // 1. Exact within-sector contrast (zero market + zero sector mean, BF16 bmm!)
        let rel_sec = cache.sector_demean(&h);

        // 2. Soft cluster memberships `[BL, N, K]` (tiny K=24 -> fast softmax)
        let c = linear_cast(&h, &self.clust_logits)
            .softmax(-1, Kind::Float)
            .to_kind(kind)
            * &cache.m_f;
        let c_inv = c
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .reciprocal()
            .to_kind(kind);
        let c_liq = &c * &cache.liq_w_k;
        let cl_inv = c_liq
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .reciprocal()
            .to_kind(kind);

        // 3. Single value projection + joint cluster/leader contraction in tiny `[BL, K, D]` space!
        let v = linear_cast(&h, &self.fac_val) * &cache.m_f;
        let clust_mean = (&c * c_inv).transpose(1, 2).bmm(&v); // [BL, K, D]
        let leader_state = (c_liq * cl_inv).transpose(1, 2).bmm(&v); // [BL, K, D]
        let fac_in = Tensor::cat(&[&clust_mean, &leader_state], -1); // tiny [BL, K, 2D] (< 2 MB!)
        let peer_target = &clust_mean
            + linear_cast(
                &fused_kernels::relu_square(&linear_cast(&rms_norm(&fac_in), &self.fac_up)),
                &self.fac_dn,
            );
        let rel_peer = (&v - c.bmm(&peer_target)) * &cache.m_f;

        // 4. Separate `D->D` projections (ZERO 200 MB `cat` allocation!)
        let delta = linear_cast(&rel_sec, &self.mix_sec) + linear_cast(&rel_peer, &self.mix_peer);
        (x + delta.dropout(self.dropout, train)) * &cache.m_f
    }
}

/// True All-to-All `N x N` Multi-Head QK-Norm Cross-Stock FlashAttention (`[B*L, H, N=512, hd]`).
/// Combines exact zero-cost within-sector contrast (`mix_sec`) with full pairwise stock-to-stock
/// FlashAttention across all 512 stocks at every individual 5m bar `t` (strictly causal in time!).
/// Masked/delisted stocks have zeroed `k, v` (zero-value attention sinks -> 100% FlashAttention speed,
/// zero mask allocation, 100% HIPGraph/CUDAGraph compatible!).
struct AxialCrossStockAttnBlock {
    n_heads: i64,
    head_dim: i64,
    qkv: nn::Linear,
    attn_gate: nn::Linear,
    o_proj: nn::Linear,
    mix_sec: nn::Linear,
    dropout: f64,
}

impl AxialCrossStockAttnBlock {
    fn new(path: nn::Path, d: i64, n_heads: i64, dropout: f64) -> Self {
        Self {
            n_heads,
            head_dim: d / n_heads,
            qkv: linear_no_bias(&path / "cs_qkv", d, 3 * d),
            attn_gate: linear_zero(&path / "cs_agate", d.min(16), n_heads, true),
            o_proj: linear_zero(&path / "cs_oproj", d, d, false),
            mix_sec: linear_zero(&path / "cs_msec", d, d, false),
            dropout,
        }
    }

    fn forward(&self, x: &Tensor, cache: &CrossStockCache, train: bool) -> Tensor {
        let sz = x.size();
        let (bl, n, d) = (sz[0], sz[1], sz[2]);
        let h = rms_norm(x);
        let rel_sec = cache.sector_demean(&h);

        let qkv = linear_cast(&h, &self.qkv);
        let parts = qkv.split_with_sizes([d, d, d], -1);
        let m4 = cache.m_f.unsqueeze(2); // [BL, N, 1, 1]
        let q = (rms_norm(&parts[0].reshape([bl, n, self.n_heads, self.head_dim])) * &m4)
            .transpose(1, 2); // [BL, H, N, hd]
        let k = (rms_norm(&parts[1].reshape([bl, n, self.n_heads, self.head_dim])) * &m4)
            .transpose(1, 2); // [BL, H, N, hd]
        let v = (parts[2].reshape([bl, n, self.n_heads, self.head_dim]) * &m4)
            .transpose(1, 2); // [BL, H, N, hd]

        let y = Tensor::scaled_dot_product_attention::<Tensor>(
            &q, &k, &v, None, 0.0, false, None, false,
        )
        .transpose(1, 2); // [BL, N, H, hd]
        let gate = (linear_cast(&h.narrow(2, 0, d.min(16)), &self.attn_gate).sigmoid() * 2.0)
            .unsqueeze(-1);
        let ctx = (y * gate).reshape([bl, n, d]);
        let delta = linear_cast(&ctx, &self.o_proj) + linear_cast(&rel_sec, &self.mix_sec);
        (x + delta.dropout(self.dropout, train)) * &cache.m_f
    }
}

/// Hybrid Cross-Stock Block combining ALL THREE complementary institutional cross-sectional signals:
///   1. Dispersion-normalized within-sector Z-score (`sector_zscore` -> regime-invariant stat-arb),
///   2. K=24 liquidity-weighted leader-factor residual (`v - c @ peer_target` -> broad universe IC),
///   3. Full `512 x 512` Multi-Head QK-Norm Cross-Stock FlashAttention (sharp pairwise lead-lag & liquid alpha!).
struct AxialHybridCrossStockBlock {
    n_heads: i64,
    head_dim: i64,
    clust_logits: nn::Linear,
    fac_val: nn::Linear,
    fac_up: nn::Linear,
    fac_dn: nn::Linear,
    qkv: nn::Linear,
    attn_gate: nn::Linear,
    o_proj: nn::Linear,
    mix_sec: nn::Linear,
    mix_peer: nn::Linear,
    dropout: f64,
}

impl AxialHybridCrossStockBlock {
    fn new(path: nn::Path, d: i64, n_heads: i64, n_factors: i64, dropout: f64) -> Self {
        let m = n_factors.max(8);
        Self {
            n_heads,
            head_dim: d / n_heads,
            clust_logits: linear_no_bias(&path / "clust_logits", d, m),
            fac_val: linear_no_bias(&path / "fac_val", d, d),
            fac_up: linear_no_bias(&path / "fac_up", 2 * d, 2 * d),
            fac_dn: linear_no_bias(&path / "fac_dn", 2 * d, d),
            qkv: linear_no_bias(&path / "cs_qkv", d, 3 * d),
            attn_gate: linear_zero(&path / "cs_agate", d.min(16), n_heads, true),
            o_proj: linear_zero(&path / "cs_oproj", d, d, false),
            mix_sec: linear_zero(&path / "mix_sec", d, d, false),
            mix_peer: linear_zero(&path / "mix_peer", d, d, false),
            dropout,
        }
    }

    fn forward(&self, x: &Tensor, cache: &CrossStockCache, train: bool) -> Tensor {
        let kind = x.kind();
        let sz = x.size();
        let (bl, n, d) = (sz[0], sz[1], sz[2]);
        let h = rms_norm(x);

        // 1. Regime-invariant dispersion-normalized within-sector Z-score
        let rel_sec_z = cache.sector_zscore(&h);

        // 2. K=24 liquidity-weighted leader-factor residual
        let c = linear_cast(&h, &self.clust_logits)
            .softmax(-1, Kind::Float)
            .to_kind(kind)
            * &cache.m_f;
        let c_inv = c
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .reciprocal()
            .to_kind(kind);
        let c_liq = &c * &cache.liq_w_k;
        let cl_inv = c_liq
            .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
            .clamp_min(1e-3)
            .reciprocal()
            .to_kind(kind);
        let v_fac = linear_cast(&h, &self.fac_val) * &cache.m_f;
        let clust_mean = (&c * c_inv).transpose(1, 2).bmm(&v_fac);
        let leader_state = (c_liq * cl_inv).transpose(1, 2).bmm(&v_fac);
        let fac_in = Tensor::cat(&[&clust_mean, &leader_state], -1);
        let peer_target = &clust_mean
            + linear_cast(
                &fused_kernels::relu_square(&linear_cast(&rms_norm(&fac_in), &self.fac_up)),
                &self.fac_dn,
            );
        let rel_peer = (&v_fac - c.bmm(&peer_target)) * &cache.m_f;

        // 3. Full 512 x 512 Multi-Head QK-Norm Cross-Stock FlashAttention
        let qkv = linear_cast(&h, &self.qkv);
        let parts = qkv.split_with_sizes([d, d, d], -1);
        let m4 = cache.m_f.unsqueeze(2);
        let q = (rms_norm(&parts[0].reshape([bl, n, self.n_heads, self.head_dim])) * &m4)
            .transpose(1, 2);
        let k = (rms_norm(&parts[1].reshape([bl, n, self.n_heads, self.head_dim])) * &m4)
            .transpose(1, 2);
        let v = (parts[2].reshape([bl, n, self.n_heads, self.head_dim]) * &m4).transpose(1, 2);
        let y = Tensor::scaled_dot_product_attention::<Tensor>(
            &q, &k, &v, None, 0.0, false, None, false,
        )
        .transpose(1, 2);
        let gate = (linear_cast(&h.narrow(2, 0, d.min(16)), &self.attn_gate).sigmoid() * 2.0)
            .unsqueeze(-1);
        let ctx = (y * gate).reshape([bl, n, d]);

        let delta = linear_cast(&rel_sec_z, &self.mix_sec)
            + linear_cast(&rel_peer, &self.mix_peer)
            + linear_cast(&ctx, &self.o_proj);
        (x + delta.dropout(self.dropout, train)) * &cache.m_f
    }
}

enum CrossStockLayer {
    LatentFactor(AxialCrossStockBlock),
    FullAttn(AxialCrossStockAttnBlock),
    Hybrid(AxialHybridCrossStockBlock),
}

impl CrossStockLayer {
    fn forward(&self, x: &Tensor, cache: &CrossStockCache, train: bool) -> Tensor {
        match self {
            Self::LatentFactor(b) => b.forward(x, cache, train),
            Self::FullAttn(b) => b.forward(x, cache, train),
            Self::Hybrid(b) => b.forward(x, cache, train),
        }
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
        let act = fused_kernels::relu_square(&linear_cast(&hm, &self.up));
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
    cross_stock: Option<CrossStockLayer>,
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
            cross_stock: cfg.use_cross_stock.then(|| {
                if cfg.hybrid_cross_stock {
                    CrossStockLayer::Hybrid(AxialHybridCrossStockBlock::new(
                        &path / "cross_hyb",
                        d,
                        nh,
                        cfg.n_latent_factors,
                        cfg.dropout,
                    ))
                } else if cfg.cross_stock_attn {
                    CrossStockLayer::FullAttn(AxialCrossStockAttnBlock::new(
                        &path / "cross_attn",
                        d,
                        nh,
                        cfg.dropout,
                    ))
                } else {
                    CrossStockLayer::LatentFactor(AxialCrossStockBlock::new(
                        &path / "cross",
                        d,
                        cfg.n_latent_factors,
                        cfg.dropout,
                    ))
                }
            }),
            ffn,
            dropout: cfg.dropout,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &Tensor,          // [B, L, N, D]
        x_macro_bl: &Tensor, // [B*L, F_macro]
        cache: &CrossStockCache,
        cos: &Tensor,        // [L, hd/2]
        sin: &Tensor,        // [L, hd/2]
        v0: Option<&Tensor>, // [B*N, L, H, hd]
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
        let h_cs = if let Some(cs) = &self.cross_stock {
            cs.forward(&h_bl, cache, train)
        } else {
            h_bl
        };

        // 3. Feedforward (Dense Macro-FiLM ReLU^2 or Kimi LatentMoE): [B*L, N, D]
        let h_out = (self.ffn.forward(&h_cs, x_macro_bl, train) * &cache.m_f).reshape([b, l, n, d]);
        (h_out, v_raw)
    }
}

pub struct DenseAxialOutput {
    pub mu_z: Tensor,        // [B, L, N, H] f32
    pub pred_log_rv: Tensor, // [B, L, N, H] f32
    pub h_final: Tensor,     // [B, L, N, D] bf16 (final RMS-normed spatiotemporal representation)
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
            // Cross-stock Factor, Full N x N FlashAttention, or Hybrid Block
            if self.cfg.use_cross_stock {
                if self.cfg.hybrid_cross_stock {
                    fwd += 2.0 * tok * (d * d + 2.0 * d * d + 2.0 * d * lf + d * 4.0 * d);
                    fwd += 4.0 * (b_seq * l) as f64 * nh * (n as f64) * (n as f64) * hd;
                } else if self.cfg.cross_stock_attn {
                    fwd += 2.0 * tok * d * (5.0 * d); // qkv + o_proj + mix_sec
                    fwd += 4.0 * (b_seq * l) as f64 * nh * (n as f64) * (n as f64) * hd;
                } else {
                    fwd += 2.0 * tok * (d * d + 2.0 * d * d + 2.0 * d * lf);
                }
            }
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

        // Precompute masks, sector one-hot & inverse counts, and causal liquidity weights ONCE across all layers!
        let liq_w_bl = if f_in >= 49 {
            (x_bl.select(-1, 48).to_kind(Kind::Float) * 1.5).sigmoid().unsqueeze(-1)
        } else {
            Tensor::full([bl, n, 1], 0.5, (Kind::Float, x_in.device()))
        };
        let cache = CrossStockCache::new(&sec_bl, &mask_bl, &liq_w_bl, self.cfg.n_sectors, kind);

        // 1. Wide contemporaneous sector-demeaned representation (BF16 GEMM -> tiny FP32 output!)
        let x_sec = cache.sector_demean(&x_bl);
        let x_wide = Tensor::cat(&[&x_bl, &x_sec], -1) * &cache.m_f; // [BL, N, 2*F_in] bf16
        let wide_mu = linear_cast(&x_wide, &self.wide_mu);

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
        let mut h = ((linear_cast(&x_wide, &self.deep_in).silu() + sec_e) * fg + fb) * &cache.m_f;
        let mut h4 = h.reshape([b, l, n, d]);
        if l > 1 {
            let g_in = h4.narrow(1, 1, l - 1).narrow(3, 0, d.min(16));
            let sg = linear_cast(&g_in, &self.smear_gate).sigmoid() * self.smear_lambda.to_kind(kind);
            let h_rest = h4.narrow(1, 1, l - 1) + sg * h4.narrow(1, 0, l - 1);
            h4 = Tensor::cat(&[h4.narrow(1, 0, 1), h_rest], 1);
        }
        h = rms_norm(&h4.reshape([bl, n, d])) * &cache.m_f;
        let mut h_cur = h.reshape([b, l, n, d]);
        let x0 = h_cur.shallow_clone();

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
                &cache,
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

        // 4. BF16 Residual Output Heads -> cast ONLY tiny `[BL, N, 8]` logits to FP32!
        let hn = rms_norm(&h_cur.reshape([bl, n, d]));
        let dh = linear_cast(&hn, &self.deep_mu_h)
            .silu()
            .dropout(self.cfg.dropout, train);
        let mu_intra = (&wide_mu + linear_cast(&dh, &self.deep_mu_o)).to_kind(Kind::Float);
        let mu_bl = if let (Some(w_ov), Some(d_ov)) = (&self.wide_mu_over, &self.deep_mu_o_over) {
            let ov = is_overnight.reshape([bl, 1, 1]).to_kind(Kind::Float);
            let mu_ov = (linear_cast(&x_wide, w_ov) + linear_cast(&dh, d_ov)).to_kind(Kind::Float);
            &mu_intra * (1.0 - &ov) + mu_ov * ov
        } else {
            mu_intra
        };
        let vh = linear_cast(&hn, &self.vol_h).silu();
        let lrv_bl = (linear_cast(&vh, &self.vol_o).to_kind(Kind::Float) / 2.5).tanh() * 2.5;

        let nh = N_HORIZONS_5M as i64;
        DenseAxialOutput {
            mu_z: mu_bl.reshape([b, l, n, nh]),
            pred_log_rv: lrv_bl.reshape([b, l, n, nh]),
            h_final: hn.reshape([b, l, n, d]),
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
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_frozen_mpc_160m.json"))]
    pub mpc_settings_path: PathBuf,
    #[arg(long, default_value_t = 8)]
    pub n_seq: i64,
    #[arg(long, default_value_t = 32)]
    pub seg_len: i64,
    #[arg(long, default_value_t = 8)]
    pub warmup_bars: i64,
    #[arg(long, default_value_t = 192)]
    pub d_model: i64,
    #[arg(long, default_value_t = 3)]
    pub n_heads: i64,
    #[arg(long, default_value_t = 3)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 24)]
    pub n_latent_factors: i64,
    #[arg(long, default_value_t = 0.35)]
    pub dropout: f64,
    #[arg(long, default_value_t = 2500)]
    pub steps: usize,
    #[arg(long, default_value_t = 250)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 6)]
    pub patience: usize,
    #[arg(long, default_value_t = 5.0e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 3.0e-3)]
    pub muon_lr: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_muon: bool,
    #[arg(long, default_value_t = 0.18)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.05)]
    pub feat_noise: f64,
    #[arg(long, default_value_t = 0.15)]
    pub feat_drop: f64,
    #[arg(long, default_value_t = 0.50)]
    pub icir_weight: f64,
    #[arg(long, default_value_t = 1.0)]
    pub w_sec_ic: f64,
    #[arg(long, default_value_t = 0.6)]
    pub w_cs_ic: f64,
    #[arg(long, default_value_t = 0.25)]
    pub w_huber: f64,
    #[arg(long, default_value_t = 0.14)]
    pub w_smooth: f64,
    #[arg(long, default_value_t = 0.25)]
    pub w_vol: f64,
    #[arg(long, default_value = "intraday")]
    pub horizon_profile: String,
    #[arg(long, default_value_t = 0.0)]
    pub liq_loss_weight: f64,
    /// Cost-aware tradability blend `w_i = (1 - tw) + tw * (sigma_bar / half_spread)` in `[0.0, 1.0]`.
    #[arg(long, default_value_t = 0.0)]
    pub tradability_weight: f64,
    /// Mask out training targets (t, h) whose forward window crosses the 16:00 close into the overnight gap!
    #[arg(long, default_value_t = false)]
    pub same_session_targets: bool,
    /// Enable HIPGraph / CUDAGraph capture of fwd+loss+bwd+clip and NorMuon optimizer step!
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_cuda_graphs: bool,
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
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_cross_stock: bool,
    /// Use full all-to-all N x N Multi-Head QK-Norm Cross-Stock FlashAttention instead of K=24 latent clusters!
    #[arg(long, default_value_t = false)]
    pub cross_stock_attn: bool,
    /// Hybrid Cross-Stock Block: Sector Dispersion Z-Score + K=24 Leader Residual + Full 512x512 Cross-Stock FlashAttention!
    #[arg(long, default_value_t = false)]
    pub hybrid_cross_stock: bool,
    /// Weight of end-to-end differentiable cost- & sector-neutral net-Sharpe portfolio loss (`0.0` = off).
    #[arg(long, default_value_t = 0.0)]
    pub w_port: f64,
    /// Spread/turnover cost multiplier inside `diff_net_sharpe_loss` (higher = smoother lower-turnover alpha).
    #[arg(long, default_value_t = 1.5)]
    pub port_cost_mult: f64,
    /// Optional expanding-window walk-forward calendar year (e.g. 2022..2026); trains strictly `< (Y-1) - 14d`,
    /// calibrates & early-stops strictly on `Y-1`, and evaluates OOS on full calendar year `Y`!
    #[arg(long)]
    pub wf_eval_year: Option<i32>,
    /// Use trade-ready IBKR-proxy OOF MPC (`0.75 bps`, `$0.50` min ticket, tiered borrow, healthy gross >= 0.45).
    #[arg(long, default_value_t = false)]
    pub trade_ready_mpc: bool,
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
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_frozen_mpc_160m.json"))]
    pub mpc_settings_path: PathBuf,
    /// Optional: freeze pure-intraday `160m` MPC settings strictly OOF on unseen `inner_cal` and save to this path.
    #[arg(long)]
    pub freeze_mpc_out: Option<PathBuf>,
    /// Freeze trade-ready IBKR-proxy MPC (`0.75bps`, `$0.50` min ticket, tiered borrow, healthy gross >= 0.45).
    #[arg(long, default_value_t = false)]
    pub trade_ready_mpc: bool,
    /// Evaluate using the exact Gârleanu-Pedersen exponential alpha-decay dynamic executor (zero zombie lock-in!).
    #[arg(long, default_value_t = false)]
    pub gp_dynamic: bool,
    /// Optional walk-forward calendar year (e.g. 2022..2026) for OOF cal on `Y-1` -> OOS eval on `Y`.
    #[arg(long)]
    pub wf_eval_year: Option<i32>,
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

/// Sliding-window strictly causal inference over ANY decision slice `dec_indices` (contiguous OR chunked!).
/// Splits `dec_indices` into maximal contiguous runs first so non-contiguous chunk boundaries NEVER
/// bleed across segments, then slides `seg_len` windows by `stride = seg_len - warmup_bars`.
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

    // Split `dec_indices` into maximal contiguous runs `[run_start..run_end)` first!
    let mut windows: Vec<(usize, usize, Vec<i64>)> = Vec::new();
    let mut run_start = 0usize;
    while run_start < n_t {
        let mut run_end = run_start + 1;
        while run_end < n_t && dec_indices[run_end] == dec_indices[run_end - 1] + 1 {
            run_end += 1;
        }
        let mut pos = run_start;
        while pos < run_end {
            let take = stride.min(run_end - pos);
            let end_pos = pos + take; // exclusive, guaranteed contiguous in `run_start..run_end`!
            let end_dec = dec_indices[end_pos - 1];
            let mut win_ids = vec![0i64; sl];
            for j in 0..sl {
                let back = sl - 1 - j;
                win_ids[j] = end_dec.saturating_sub(back) as i64;
            }
            windows.push((pos, take, win_ids));
            pos = end_pos;
        }
        run_start = run_end;
    }

    tch::no_grad(|| {
        let batch_wins = 8usize;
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

/// Zero-copy mmap sliding-window inference (`~0.05 GB` VRAM, ~16x throughput!).
pub fn predict_split_mmap(
    model: &DenseAxialNet,
    store: &MmapIntraday5m,
    device: Device,
    dec_indices: &[usize],
    seg_len: i64,
    warmup_bars: i64,
) -> (Vec<f32>, Vec<f32>) {
    let n_t = dec_indices.len();
    let n_s = store.hdr.n_stocks;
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

    let mut windows: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    let mut run_start = 0usize;
    while run_start < n_t {
        let mut run_end = run_start + 1;
        while run_end < n_t && dec_indices[run_end] == dec_indices[run_end - 1] + 1 {
            run_end += 1;
        }
        let mut pos = run_start;
        while pos < run_end {
            let take = stride.min(run_end - pos);
            let end_pos = pos + take;
            let end_dec = dec_indices[end_pos - 1];
            let mut win_ids = vec![0usize; sl];
            for j in 0..sl {
                let back = sl - 1 - j;
                win_ids[j] = end_dec.saturating_sub(back);
            }
            windows.push((pos, take, win_ids));
            pos = end_pos;
        }
        run_start = run_end;
    }

    let batch_wins = 16usize;
    let mut batcher = MmapDenseBatcher::new(store, device, batch_wins as i64, sl as i64);
    tch::no_grad(|| {
        for chunk in windows.chunks(batch_wins) {
            let refs: Vec<&[usize]> = chunk.iter().map(|(_, _, w)| w.as_slice()).collect();
            batcher.fill_explicit_windows(store, &refs);
            let out = model.forward(
                &batcher.x_in,
                &batcher.x_macro,
                &batcher.is_overnight,
                &batcher.sector_ids,
                &batcher.stock_mask,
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

/// Segment-clustered differentiable Cross-Sectional IC + ICIR loss over `[B_seq, sup_bars, N, H]`:
/// averages per-bar IC inside each contiguous segment FIRST (`[B_seq, H]`), then computes `mean / std`
/// strictly across the `B_seq` independent segments (exact differentiable mirror of daily-clustered ICIR!).
pub(super) fn seg_cs_icir_loss(
    pred: &Tensor,                 // [B_seq * sup, N, H]
    target: &Tensor,               // [B_seq * sup, N, H]
    mask: &Tensor,                 // [B_seq * sup, N, H] bool
    n_seq: i64,
    sup_bars: i64,
    hw_norm_1d: &Tensor,           // [H] pre-normalized GPU tensor (zero CPU->GPU copy for CUDA/HIP graph!)
    icir_weight: f64,
    stock_weights: Option<&Tensor>, // [B_seq * sup, N, 1] positive f32
) -> (Tensor, Tensor) {
    let nh = N_HORIZONS_5M as i64;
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
    let cov = (&pc * &yc * &m).sum_dim_intlist([1i64].as_slice(), false, Kind::Float); // [B_seq*sup, H]
    let pn = (pc.square() * &m).sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let yn = (yc.square() * &m).sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1e-8).sqrt();
    let ic = (cov / (pn * yn)).reshape([n_seq, sup_bars, nh]);
    let valid_b = m_bool
        .sum_dim_intlist([1i64].as_slice(), false, Kind::Float)
        .ge(20.0)
        .to_kind(Kind::Float)
        .reshape([n_seq, sup_bars, nh]);
    let seg_cnt = valid_b.sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1.0); // [B_seq, H]
    let seg_ic = (&ic * &valid_b).sum_dim_intlist([1i64].as_slice(), false, Kind::Float) / &seg_cnt; // [B_seq, H]
    let seg_ok = valid_b.sum_dim_intlist([1i64].as_slice(), false, Kind::Float).ge(1.0).to_kind(Kind::Float);
    let n_ok = seg_ok.sum_dim_intlist([0i64].as_slice(), false, Kind::Float).clamp_min(1.0);
    let mean_ic = (&seg_ic * &seg_ok).sum_dim_intlist([0i64].as_slice(), false, Kind::Float) / &n_ok;
    let var_ic = ((&seg_ic - mean_ic.unsqueeze(0)).square() * &seg_ok)
        .sum_dim_intlist([0i64].as_slice(), false, Kind::Float)
        / &n_ok;
    let icir = &mean_ic / (var_ic.clamp_min(1e-8).sqrt() + 0.05);
    let obj = ((&mean_ic + &icir * icir_weight) * hw_norm_1d).sum(Kind::Float);
    (-obj, (&mean_ic * hw_norm_1d).sum(Kind::Float))
}

pub(super) fn seg_within_sector_icir_loss(
    pred: &Tensor,
    target: &Tensor,
    sector_ids: &Tensor,
    mask: &Tensor,
    n_sectors: i64,
    n_seq: i64,
    sup_bars: i64,
    hw_norm_1d: &Tensor,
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
        .to_kind(Kind::Float);
    let oh_t = onehot.transpose(1, 2);
    let sc = oh_t.bmm(&m).clamp_min(1.0);
    let p_sm = oh_t.bmm(&(pred * &m)) / &sc;
    let y_sm = oh_t.bmm(&(target * &m)) / &sc;
    let p_rel = (pred - onehot.bmm(&p_sm)) * &m_bool;
    let y_rel = (target - onehot.bmm(&y_sm)) * &m_bool;
    let (loss, _) = seg_cs_icir_loss(&p_rel, &y_rel, mask, n_seq, sup_bars, hw_norm_1d, icir_weight, stock_weights);
    loss
}

/// Horizon-weighted contiguous smoothness loss (zero gradient on zero-weighted horizons like `1d/2d`!).
pub(super) fn hw_block_smoothness_loss(
    pred: &Tensor, // [n_seq * sup_bars, N, H]
    mask: &Tensor, // [n_seq * sup_bars, N, H] bool
    n_seq: i64,
    sup_bars: i64,
    hw_norm: &Tensor, // [1, 1, 1, H]
) -> Tensor {
    if sup_bars < 2 {
        return Tensor::zeros([], (Kind::Float, pred.device()));
    }
    let sz = pred.size();
    let (n, h) = (sz[1], sz[2]);
    let p = pred.reshape([n_seq, sup_bars, n, h]);
    let m = mask.reshape([n_seq, sup_bars, n, h]).to_kind(Kind::Float);
    let p0 = p.narrow(1, 0, sup_bars - 1);
    let p1 = p.narrow(1, 1, sup_bars - 1);
    let both = m.narrow(1, 0, sup_bars - 1) * m.narrow(1, 1, sup_bars - 1) * hw_norm;
    let num = ((p1 - p0).square() * &both).sum(Kind::Float);
    let den = both.sum(Kind::Float).clamp_min(1.0);
    num / den
}

/// Horizon-weighted QLIKE volatility loss (zero gradient on inactive horizons!).
pub(super) fn hw_qlike_vol_loss(
    pred_log_rv: &Tensor,
    target_log_rv: &Tensor,
    mask: &Tensor,
    hw_norm: &Tensor, // [1, 1, H]
) -> Tensor {
    let diff = ((target_log_rv - pred_log_rv) * 2.0).clamp(-4.0, 4.0);
    let ql = diff.exp() - diff - 1.0;
    let m = mask.to_kind(Kind::Float) * hw_norm;
    (ql * &m).sum(Kind::Float) / m.sum(Kind::Float).clamp_min(1.0)
}

/// End-to-end differentiable cost-, volatility-, and sector-neutral portfolio net-Sharpe loss
/// computed directly over each `sup_bars`-bar training sequence (`100%` GPU-resident & HIPGraph safe!).
/// Teaches the Transformer to maximize realized next-bar executable return net of ToD+ADV spreads
/// on exact cross-bar weight turnover `|w_t - w_{t-1}|`, mirroring the session-bounded Boyd-GP MPC!
#[allow(clippy::too_many_arguments)]
fn diff_net_sharpe_loss(
    mu_s: &Tensor,        // [B*T, N, H] f32
    stock_mask: &Tensor,  // [B, T, N] bool
    sector_ids: &Tensor,  // [B, T, N] i64
    is_overnight: &Tensor,// [B, T] bool
    step_ret: &Tensor,    // [B, T, N] f32
    half_spread: &Tensor, // [B, T, N] f32
    n_sectors: i64,
    n_seq: i64,
    sup_bars: i64,
    cost_mult: f64,
) -> Tensor {
    let n = mu_s.size()[1];
    let bt = n_seq * sup_bars;
    // Composite multi-horizon intraday alpha score (`10m, 20m, 40m, 80m, 160m`)
    let score = (mu_s.select(-1, 1) * 0.10
        + mu_s.select(-1, 2) * 0.20
        + mu_s.select(-1, 3) * 0.25
        + mu_s.select(-1, 4) * 0.25
        + mu_s.select(-1, 5) * 0.20)
        .reshape([bt, n]);

    let m = stock_mask.reshape([bt, n]).to_kind(Kind::Float);
    let oh = sector_ids
        .reshape([bt, n])
        .clamp(0, n_sectors - 1)
        .one_hot(n_sectors)
        .to_kind(Kind::Float)
        * m.unsqueeze(-1);
    let cnt = oh.sum_dim_intlist([1i64].as_slice(), false, Kind::Float).clamp_min(1.0);
    let sec_mean = oh.transpose(1, 2).bmm(&score.unsqueeze(-1)).squeeze_dim(-1) / cnt; // [BT, S]
    let s_sec = (score - oh.bmm(&sec_mean.unsqueeze(-1)).squeeze_dim(-1)) * &m;

    let sd = ((&s_sec * &s_sec).sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
        / m.sum_dim_intlist([1i64].as_slice(), true, Kind::Float).clamp_min(1.0))
    .clamp_min(1e-6)
    .sqrt();
    // Bounded smooth long/short weights, exact L1 gross = 1.0 (scaled to 0.35 on overnight steps!)
    let w_raw = (s_sec / sd).tanh() * &m;
    let l1 = w_raw
        .abs()
        .sum_dim_intlist([1i64].as_slice(), true, Kind::Float)
        .clamp_min(1e-4);
    let ov_scale = is_overnight.reshape([bt, 1]).to_kind(Kind::Float) * (-0.65) + 1.0;
    let w = (w_raw / l1 * ov_scale).reshape([n_seq, sup_bars, n]);

    let w_cur = w.narrow(1, 1, sup_bars - 1);
    let w_prev = w.narrow(1, 0, sup_bars - 1);
    let dw_smooth = ((&w_cur - &w_prev).square() + 1e-10).sqrt();
    let r_cur = step_ret.narrow(1, 1, sup_bars - 1);
    let sp_cur = half_spread.narrow(1, 1, sup_bars - 1);

    let gross_bar = (&w_cur * r_cur).sum_dim_intlist([-1i64].as_slice(), false, Kind::Float);
    let cost_bar = (dw_smooth * sp_cur * cost_mult).sum_dim_intlist([-1i64].as_slice(), false, Kind::Float);
    let net_bar = gross_bar - cost_bar; // [B_seq, sup_bars - 1]
    let mean_r = net_bar.mean(Kind::Float);
    let std_r = (net_bar.var(false) + 1e-10).sqrt();
    -(mean_r / std_r)
}

/// Helper: exact UTC epoch milliseconds for Jan 1 `year` (no chrono dependency needed).
pub(super) fn utc_year_start_ms(year: i32) -> i64 {
    let mut days: i64 = 0;
    for y in 1970..year {
        let leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
        days += if leap { 366 } else { 365 };
    }
    days * 86_400_000
}

/// Strictly causal expanding-window walk-forward split for calendar year `eval_year`:
/// - `train_idx`: `< (eval_year - 1)-01-01 - 14d`
/// - `cal_idx`: `(eval_year - 1)-01-01 .. (eval_year - 1)-12-17` (14-day purge on both sides!)
/// - `val_sel_idx`: last 40% of `cal_idx` (strictly inside `eval_year - 1` — ZERO peeking at `eval_year`!)
/// - `eval_idx`: full calendar year `eval_year` (`eval_year-01-01 .. (eval_year+1)-01-01`)
fn build_walk_forward_splits(
    dec_ts_ms: &[i64],
    eval_year: i32,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let purge_ms: i64 = 14 * 86_400_000;
    let cal_start = utc_year_start_ms(eval_year - 1);
    let eval_start = utc_year_start_ms(eval_year);
    let eval_end = utc_year_start_ms(eval_year + 1);
    let train_end = cal_start - purge_ms;
    let cal_end = eval_start - purge_ms;

    let mut tr = Vec::new();
    let mut cal = Vec::new();
    let mut ev = Vec::new();
    for (k, &ts) in dec_ts_ms.iter().enumerate() {
        if ts < train_end {
            tr.push(k);
        } else if ts >= cal_start && ts < cal_end {
            cal.push(k);
        } else if ts >= eval_start && ts < eval_end {
            ev.push(k);
        }
    }
    let sel_start = (cal.len() * 60) / 100;
    let val_sel = cal[sel_start..].to_vec();
    (tr, cal, val_sel, ev)
}

pub fn run_train_dense_axial(args: DenseAxialTrainArgs) -> Result<()> {
    let dev = gpu_device()?;
    tch::manual_seed(args.seed);
    // Guarantee FlashAttention / MemEfficient SDPA on ROCm & CUDA (prevent accidental Math fallback!)
    let _ = set_sdpa_backends(true, true, true, false);

    let run_dir = Path::new(shared::paths::TRAINING_PATH)
        .join("intraday_5m_runs")
        .join(&args.run);
    std::fs::create_dir_all(&run_dir)?;

    // Zero-copy mmap store (~5ms load, ~10MB heap, ~0.05GB dataset VRAM instead of 26GB RAM + 21GB VRAM!)
    if !args.cache_path.is_file() {
        let _ = Intraday5mPanel::load_or_build(
            &args.bars_dir,
            &args.universe_path,
            Some(&args.daily_meta_path),
            args.max_equities,
            args.decision_stride,
            args.start_year,
            Some(&args.cache_path),
        )?;
    }
    let mmap = std::sync::Arc::new(MmapIntraday5m::open_or_convert(&args.cache_path)?);
    // Compact eval-only panel (~4 GB vs 26 GB — omits prim_5m, y_exec_raw, and 63 unused stock cols!)
    let panel = mmap.build_eval_panel();

    let (train_indices, cal_indices, sel_full_indices, eval_indices, eval_label): (
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        String,
    ) = if let Some(yr) = args.wf_eval_year {
        let (tr, cal, sel, ev) = build_walk_forward_splits(&panel.dec_ts_ms, yr);
        println!(
            "=== Walk-Forward Split (OOS Year {yr}) | train={} | cal={} (sel={}) | oos_eval={} ===",
            tr.len(),
            cal.len(),
            sel.len(),
            ev.len()
        );
        (tr, cal, sel, ev, format!("wf_{yr}"))
    } else {
        (
            mmap.hdr.inner_train_idx.clone(),
            panel.inner_cal_idx.clone(),
            panel.val_idx.clone(),
            panel.val_idx.clone(),
            "val".to_string(),
        )
    };

    let mut batcher = MmapDenseBatcher::new(&mmap, dev, args.n_seq, args.seg_len);
    let prefetcher = AsyncMmapPrefetcher::spawn(
        std::sync::Arc::clone(&mmap),
        train_indices,
        dev,
        args.n_seq,
        args.seg_len,
        args.seed as u64,
        args.same_session_targets,
    );

    let mcfg = DenseAxialConfig {
        f_in: mmap.hdr.f_in as i64,
        f_macro: mmap.hdr.f_macro as i64,
        n_sectors: mmap.hdr.n_sectors,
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
        use_cross_stock: args.use_cross_stock,
        cross_stock_attn: args.cross_stock_attn,
        hybrid_cross_stock: args.hybrid_cross_stock,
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
    let n_stocks = mmap.hdr.n_stocks as i64;
    let step_flops = model.est_step_flops(args.n_seq, args.seg_len, n_stocks);
    println!(
        "=== DenseAxial 5m Train (mmap+graph): {} | params={n_params} | B_seq={} x L={} (sup={} bars = {} cs/step) x N={} | D={} H={} L={} | cross={} cs_attn={} w_port={:.2} trad_w={:.2} graph={} | {:.2} TFLOP/step ===",
        args.run,
        args.n_seq,
        args.seg_len,
        sup_bars,
        args.n_seq * sup_bars,
        n_stocks,
        args.d_model,
        args.n_heads,
        args.n_layers,
        args.use_cross_stock,
        args.cross_stock_attn,
        args.w_port,
        args.tradability_weight,
        args.use_cuda_graphs,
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
            capture_step_graphs: false, // Benchmarked: eager NorMuon is 4.6ms vs 14.5ms graphed on R9700!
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
    let hw_vec_t = Tensor::from_slice(&loss_hw).to_device(dev);
    let hw_norm_1d = &hw_vec_t / hw_vec_t.sum(Kind::Float).clamp_min(1e-8);
    let hw_norm_3d = hw_norm_1d.reshape([1, 1, N_HORIZONS_5M as i64]);
    let hw_norm_4d = hw_norm_3d.unsqueeze(0);

    // Full periodic selection (`step_by(2)` over ALL `sel_full_indices` -> ~1.2s, zero subset variance!)
    let val_eval_idx: Vec<usize> = sel_full_indices.iter().copied().step_by(2).collect();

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

    // Build reusable forward + loss + backward + GPU grad-clip closure on static `batcher` GPU buffers!
    let b_sup = args.n_seq * sup_bars;
    let nh = N_HORIZONS_5M as i64;
    let n_sectors = mmap.hdr.n_sectors;

    let run_fwd_bwd_clip = |batcher: &MmapDenseBatcher, opt: &mut Opt, acc_buf: &mut Tensor| {
        match opt {
            Opt::AdamW(o) => o.zero_grad(),
            Opt::Muon(m) => m.zero_grad(),
        }
        let stock_w = if args.tradability_weight > 0.0 {
            let tw = args.tradability_weight.clamp(0.0, 1.0);
            let tr = batcher
                .trad_w
                .narrow(1, args.warmup_bars, sup_bars)
                .to_kind(Kind::Float);
            Some(
                (&tr * tw + (1.0 - tw))
                    .clamp_min(0.25)
                    .reshape([b_sup, n_stocks, 1]),
            )
        } else if args.liq_loss_weight > 0.0 && mcfg.f_in >= 49 {
            let s = (batcher
                .x_in
                .narrow(1, args.warmup_bars, sup_bars)
                .select(-1, 48)
                .to_kind(Kind::Float)
                * 1.5)
                .sigmoid();
            Some(
                ((&s - 0.5) * args.liq_loss_weight + 1.0)
                    .clamp_min(0.25)
                    .reshape([b_sup, n_stocks, 1]),
            )
        } else {
            None
        };

        let mut x_in = if args.feat_noise > 0.0 {
            &batcher.x_in + Tensor::randn_like(&batcher.x_in) * args.feat_noise
        } else {
            batcher.x_in.shallow_clone()
        };
        if args.feat_drop > 0.0 {
            let keep = Tensor::rand([1, 1, 1, mcfg.f_in], (Kind::Float, dev))
                .ge(args.feat_drop)
                .to_kind(x_in.kind());
            x_in = x_in * keep * (1.0 / (1.0 - args.feat_drop));
        }

        let out = model.forward(
            &x_in,
            &batcher.x_macro,
            &batcher.is_overnight,
            &batcher.sector_ids,
            &batcher.stock_mask,
            true,
        );

        let mu_s = out.mu_z.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n_stocks, nh]);
        let lrv_s = out.pred_log_rv.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n_stocks, nh]);
        let yr_s = batcher.y_resid.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n_stocks, nh]);
        let ye_s = batcher.y_exec_z.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n_stocks, nh]);
        let yv_s = batcher.y_valid.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n_stocks, nh]);
        let ylrv_s = batcher.y_log_rv.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n_stocks, nh]);
        let sec_s = batcher.sector_ids.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n_stocks]);

        let l_sec = seg_within_sector_icir_loss(
            &mu_s,
            &yr_s,
            &sec_s,
            &yv_s,
            n_sectors,
            args.n_seq,
            sup_bars,
            &hw_norm_1d,
            args.icir_weight,
            stock_w.as_ref(),
        );
        let (l_cs, tr_ic) = seg_cs_icir_loss(
            &mu_s,
            &ye_s,
            &yv_s,
            args.n_seq,
            sup_bars,
            &hw_norm_1d,
            args.icir_weight,
            stock_w.as_ref(),
        );
        let mf = yv_s.to_kind(Kind::Float) * &hw_norm_3d;
        let l_huber = (mu_s.huber_loss(&yr_s, tch::Reduction::None, 2.0) * &mf).sum(Kind::Float)
            / mf.sum(Kind::Float).clamp_min(1.0);
        let l_smooth = hw_block_smoothness_loss(&mu_s, &yv_s, args.n_seq, sup_bars, &hw_norm_4d);
        let l_vol = hw_qlike_vol_loss(&lrv_s, &ylrv_s, &yv_s, &hw_norm_3d);

        let mut loss = &l_sec * args.w_sec_ic
            + &l_cs * args.w_cs_ic
            + &l_huber * args.w_huber
            + &l_smooth * args.w_smooth
            + &l_vol * args.w_vol;

        if args.w_port > 0.0 && sup_bars > 1 {
            let l_port = diff_net_sharpe_loss(
                &mu_s,
                &batcher.stock_mask.narrow(1, args.warmup_bars, sup_bars),
                &batcher.sector_ids.narrow(1, args.warmup_bars, sup_bars),
                &batcher.is_overnight.narrow(1, args.warmup_bars, sup_bars),
                &batcher.step_ret.narrow(1, args.warmup_bars, sup_bars),
                &batcher.half_spread.narrow(1, args.warmup_bars, sup_bars),
                n_sectors,
                args.n_seq,
                sup_bars,
                args.port_cost_mult,
            );
            loss = loss + l_port * args.w_port;
        }

        loss.backward();

        // 100% GPU-resident branchless global grad-norm clipping (ZERO CPU-GPU syncs!)
        tch::no_grad(|| {
            let mut sq_t = Tensor::zeros([], (Kind::Float, dev));
            for (_, p) in &raw_vars {
                let g = p.grad();
                if g.defined() {
                    sq_t += g.square().sum(Kind::Float);
                }
            }
            let sc = (sq_t.sqrt().clamp_min(1e-6).reciprocal() * 1.5).clamp_max(1.0);
            for (_, p) in &raw_vars {
                let mut g = p.grad();
                if g.defined() {
                    let _ = g.g_mul_(&sc);
                }
            }
            *acc_buf += Tensor::stack(&[loss.detach(), tr_ic.detach(), l_vol.detach()], 0);
        });
    };

    // Attempt full HIPGraph / CUDAGraph capture of fwd+loss+bwd+clip!
    let mut fwd_bwd_graph: Option<crate::torch::cuda::graph::CudaGraph> = None;
    if args.use_cuda_graphs && crate::torch::cuda::graph::CudaGraph::is_available() {
        prefetcher.next_into(&mut batcher);
        if let Ok(Some(graph)) = crate::torch::cuda::graph::CudaGraph::new(dev) {
            let cap = graph.with_stream_scope(|g| {
                for _ in 0..3 {
                    run_fwd_bwd_clip(&batcher, &mut opt, &mut acc);
                }
                g.capture(|| {
                    run_fwd_bwd_clip(&batcher, &mut opt, &mut acc);
                })
            });
            let _ = acc.zero_();
            match cap {
                Ok(Ok(())) => {
                    println!("  [HIP/CUDA Graph] Captured full DenseAxial fwd+loss+bwd+clip graph!");
                    fwd_bwd_graph = Some(graph);
                }
                Ok(Err(e)) => println!("  [HIP/CUDA Graph skipped, falling back to eager: {e}]"),
                Err(e) => println!("  [HIP/CUDA Graph scope error, falling back to eager: {e}]"),
            }
        }
    }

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

        prefetcher.next_into(&mut batcher);

        if let Some(ref graph) = fwd_bwd_graph {
            let _ = graph.with_stream_scope(|g| g.replay());
        } else {
            run_fwd_bwd_clip(&batcher, &mut opt, &mut acc);
        }

        match &mut opt {
            Opt::AdamW(o) => o.step(),
            Opt::Muon(m) => m.step(StepKind::Primary),
        }

        let decay = args.ema_decay.min((1.0 + step as f64) / (10.0 + step as f64));
        tch::no_grad(|| {
            for (pe, pr) in &ema_pairs {
                let _ = pe.shallow_clone().lerp_(pr, 1.0 - decay);
            }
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

            let (v_mu_full, v_lrv_full) =
                predict_split_mmap(&ema_model, &mmap, dev, &sel_full_indices, args.seg_len, args.warmup_bars);
            let row_len = (n_stocks as usize) * N_HORIZONS_5M;
            let mut v_mu_sub = Vec::with_capacity(val_eval_idx.len() * row_len);
            let mut v_lrv_sub = Vec::with_capacity(val_eval_idx.len() * row_len);
            for k in (0..sel_full_indices.len()).step_by(2) {
                v_mu_sub.extend_from_slice(&v_mu_full[k * row_len..(k + 1) * row_len]);
                v_lrv_sub.extend_from_slice(&v_lrv_full[k * row_len..(k + 1) * row_len]);
            }
            let metrics = evaluate_predictions_5m(&panel, &val_eval_idx, &v_mu_sub, Some(&v_lrv_sub));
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
            let w_ql: f64 = metrics
                .iter()
                .zip(loss_hw.iter())
                .map(|(m, &w)| m.vol_qlike_ratio.unwrap_or(1.0) * f64::from(w))
                .sum::<f64>()
                / hw_sum;
            let sel_score = 120.0 * w_sric + 80.0 * w_ric - 0.15 * w_ql;

            println!(
                "[step {:4}/{}] {:5.1} ms/step ({:5.1} TFLOPS) | tr_loss={:.3} tr_ic={:+.4} | VAL wRIC={:+.5} wSecRIC={:+.5} | 20m/40m/80m/160m SecRIC={:+.4}/{:+.4}/{:+.4}/{:+.4} | wQL={:.4} | sel={:+.3}",
                step, args.steps, ms_per_step, tflops, means[0], means[1],
                w_ric, w_sric,
                metrics[2].sec_rank_ic, metrics[3].sec_rank_ic, metrics[4].sec_rank_ic, metrics[5].sec_rank_ic,
                w_ql, sel_score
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

    // Final full native-5m evaluation through strictly OOF calibrator + OOF-frozen Boyd-GP MPC!
    drop(fwd_bwd_graph);
    ema_vs.load(run_dir.join("best.safetensors"))?;
    let (cal_mu_full, cal_lrv_full) =
        predict_split_mmap(&ema_model, &mmap, dev, &cal_indices, args.seg_len, args.warmup_bars);
    let frozen = if args.wf_eval_year.is_none() && !args.trade_ready_mpc && args.mpc_settings_path.is_file() {
        load_or_freeze_mpc_settings(&panel, &args.mpc_settings_path, false)?
    } else if args.trade_ready_mpc {
        let cal_pvol = extract_pred_vol_dense(&panel, &cal_indices, &cal_lrv_full);
        let intra_only = args.horizon_profile != "balanced";
        let (mpc, kappa) = freeze_mpc_trade_ready_oof(&panel, &cal_indices, &cal_mu_full, Some(&cal_pvol), intra_only);
        FrozenMpcSettings { mpc, shrink_kappa: kappa }
    } else {
        let cal_pvol = extract_pred_vol_dense(&panel, &cal_indices, &cal_lrv_full);
        let intra_only = args.horizon_profile != "balanced";
        let (mpc, kappa) = if args.wf_eval_year.is_some() {
            freeze_mpc_trade_ready_oof(&panel, &cal_indices, &cal_mu_full, Some(&cal_pvol), intra_only)
        } else {
            freeze_mpc_intraday_160m_oof(&panel, &cal_mu_full, Some(&cal_pvol))
        };
        let f = FrozenMpcSettings { mpc, shrink_kappa: kappa };
        if args.wf_eval_year.is_none() {
            if let Some(p) = args.mpc_settings_path.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::fs::write(&args.mpc_settings_path, serde_json::to_string_pretty(&f)?)?;
            println!("Saved OOF-frozen pure-intraday 160m MPC -> {}", args.mpc_settings_path.display());
        }
        f
    };
    let cal = ReturnCalibrator5m::fit(&panel, &cal_indices, &cal_mu_full, frozen.shrink_kappa);

    let (val_mu, val_lrv) =
        predict_split_mmap(&ema_model, &mmap, dev, &eval_indices, args.seg_len, args.warmup_bars);
    let metrics = evaluate_predictions_5m(&panel, &eval_indices, &val_mu, Some(&val_lrv));
    let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_ql = metrics.iter().map(|m| m.vol_qlike_ratio.unwrap_or(1.0)).sum::<f64>() / metrics.len() as f64;

    let (bt_causal, day_ret_c) = run_mpc_backtest_5m(&panel, &eval_indices, &val_mu, None, &cal, &frozen.mpc, &eval_label);
    let pvol = extract_pred_vol_dense(&panel, &eval_indices, &val_lrv);
    let (bt_nvol, day_ret_n) = run_mpc_backtest_5m(&panel, &eval_indices, &val_mu, Some(&pvol), &cal, &frozen.mpc, &eval_label);

    println!(
        "\n=== Best DenseAxial {} (step={best_step}) Full Native-5m {} | mean_RIC={mean_ric:+.5} mean_SecRIC={mean_sric:+.5} mean_QL={mean_ql:.4} ===",
        args.run, eval_label.to_uppercase()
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
    let _ = set_sdpa_backends(true, true, true, false);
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
    if !args.cache_path.is_file() {
        let _ = Intraday5mPanel::load_or_build(
            &args.bars_dir,
            &args.universe_path,
            Some(&args.daily_meta_path),
            args.max_equities,
            args.decision_stride,
            args.start_year,
            Some(&args.cache_path),
        )?;
    }
    let mmap = MmapIntraday5m::open_or_convert(&args.cache_path)?;
    let panel = mmap.build_eval_panel();
    let (cal_indices, dec_indices_vec, split_label): (Vec<usize>, Vec<usize>, String) =
        if let Some(yr) = args.wf_eval_year {
            let (_tr, cal, _sel, ev) = build_walk_forward_splits(&panel.dec_ts_ms, yr);
            (cal, ev, format!("wf_{yr}"))
        } else {
            let ev = match args.split.as_str() {
                "val" => panel.val_idx.clone(),
                "test" => panel.test_idx.clone(),
                other => bail!("unknown split `{other}`; expected val or test"),
            };
            (panel.inner_cal_idx.clone(), ev, args.split.clone())
        };
    let dec_indices = dec_indices_vec.as_slice();

    let mut vs = nn::VarStore::new(dev);
    let model = DenseAxialNet::new(&vs.root(), &meta.model_config);
    vs.load(dir.join("best.safetensors"))?;

    let (cal_mu, cal_lrv) = predict_split_mmap(
        &model,
        &mmap,
        dev,
        &cal_indices,
        meta.model_config.seg_len,
        meta.model_config.warmup_bars,
    );
    let (ev_mu, ev_lrv) = predict_split_mmap(
        &model,
        &mmap,
        dev,
        dec_indices,
        meta.model_config.seg_len,
        meta.model_config.warmup_bars,
    );

    // Compute exact SPY Buy&Hold benchmark on `dec_indices`
    let (spy_sh, spy_cagr, spy_dd) = {
        let mut day_spy: Vec<f64> = Vec::new();
        let mut cur_slot = usize::MAX;
        for &di in dec_indices {
            let sl = panel.dec_tod_slot[di];
            if day_spy.is_empty() || sl <= cur_slot {
                day_spy.push(0.0);
            }
            cur_slot = sl;
            let r = f64::from(panel.spy_step_ret[di]);
            if r.is_finite() {
                *day_spy.last_mut().unwrap() += r;
            }
        }
        let nd = day_spy.len().max(1) as f64;
        let mean = day_spy.iter().sum::<f64>() / nd;
        let var = day_spy.iter().map(|&r| (r - mean).powi(2)).sum::<f64>() / nd;
        let sh = if var > 1e-16 { mean / var.sqrt() * 252.0_f64.sqrt() } else { 0.0 };
        let mut eq = 1.0;
        let mut pk = 1.0;
        let mut dd = 0.0f64;
        for &r in &day_spy {
            eq *= (1.0 + r).max(0.01);
            if eq > pk { pk = eq; }
            dd = dd.min(eq / pk - 1.0);
        }
        let cagr = (eq.powf(252.0 / nd) - 1.0) * 100.0;
        (sh, cagr, dd * 100.0)
    };

    // Auto-detect whether this checkpoint has active 1d/2d predictions (`balanced` profile)
    let has_multiday = (0..cal_mu.len() / N_HORIZONS_5M)
        .step_by(64)
        .any(|i| cal_mu[i * N_HORIZONS_5M + 6].abs() > 1e-4);

    if args.gp_dynamic {
        let cal_pvol = extract_pred_vol_dense(&panel, &cal_indices, &cal_lrv);
        let (gp_cfg, kappa) = freeze_gp_dynamic_oof(&panel, &cal_indices, &cal_mu, Some(&cal_pvol), has_multiday);
        let cal = ReturnCalibrator5m::fit(&panel, &cal_indices, &cal_mu, kappa);
        let metrics = evaluate_predictions_5m(&panel, dec_indices, &ev_mu, Some(&ev_lrv));
        let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
        let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
        let mean_ql = metrics.iter().map(|m| m.vol_qlike_ratio.unwrap_or(1.0)).sum::<f64>() / metrics.len() as f64;

        let (bt_causal, day_ret_c) = run_gp_dynamic_backtest_5m(&panel, dec_indices, &ev_mu, None, &cal, &gp_cfg, &split_label);
        let pvol = extract_pred_vol_dense(&panel, dec_indices, &ev_lrv);
        let (bt_nvol, day_ret_n) = run_gp_dynamic_backtest_5m(&panel, dec_indices, &ev_mu, Some(&pvol), &cal, &gp_cfg, &split_label);

        println!(
            "\n=== GP-Dynamic {} ({}) | mean_RIC={mean_ric:+.5} mean_SecRIC={mean_sric:+.5} mean_QL={mean_ql:.4} | SPY: Sh={spy_sh:+.3} CAGR={spy_cagr:+.2}% DD={spy_dd:.2}% ===",
            meta.run, split_label
        );
        println!(
            "  GP-Dyn (causal vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps | NetExp={:.1e} Beta={:.1e}",
            bt_causal.net_sharpe, bt_causal.net_sharpe_se, bt_causal.gross_sharpe, bt_causal.intraday_gross_sharpe, bt_causal.overnight_gross_sharpe,
            bt_causal.net_sharpe_2x, bt_causal.net_sharpe_3x, bt_causal.net_cagr_pct, bt_causal.max_dd_pct, bt_causal.calmar,
            bt_causal.daily_turnover, bt_causal.avg_gross, bt_causal.breakeven_bps, bt_causal.avg_abs_net, bt_causal.avg_abs_beta
        );
        println!(
            "  GP-Dyn (neural vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps | NetExp={:.1e} Beta={:.1e}",
            bt_nvol.net_sharpe, bt_nvol.net_sharpe_se, bt_nvol.gross_sharpe, bt_nvol.intraday_gross_sharpe, bt_nvol.overnight_gross_sharpe,
            bt_nvol.net_sharpe_2x, bt_nvol.net_sharpe_3x, bt_nvol.net_cagr_pct, bt_nvol.max_dd_pct, bt_nvol.calmar,
            bt_nvol.daily_turnover, bt_nvol.avg_gross, bt_nvol.breakeven_bps, bt_nvol.avg_abs_net, bt_nvol.avg_abs_beta
        );
        let half = day_ret_c.len() / 2;
        if half >= 20 {
            let sh = |rs: &[f64]| -> f64 {
                let m = rs.iter().sum::<f64>() / rs.len() as f64;
                let v = rs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / rs.len() as f64;
                if v > 1e-16 { m / v.sqrt() * 252.0_f64.sqrt() } else { 0.0 }
            };
            println!(
                "  Half-split NetSharpe ({}d / {}d): causal=({:+.2} / {:+.2}) | neural=({:+.2} / {:+.2})",
                half, day_ret_c.len() - half,
                sh(&day_ret_c[..half]), sh(&day_ret_c[half..]),
                sh(&day_ret_n[..half]), sh(&day_ret_n[half..]),
            );
        }
        return Ok(());
    }

    let frozen = if let Some(ref freeze_out) = args.freeze_mpc_out {
        let cal_pvol = extract_pred_vol_dense(&panel, &cal_indices, &cal_lrv);
        let (mpc, kappa) = if args.trade_ready_mpc {
            freeze_mpc_trade_ready_oof(&panel, &cal_indices, &cal_mu, Some(&cal_pvol), !has_multiday)
        } else {
            freeze_mpc_intraday_160m_oof(&panel, &cal_mu, Some(&cal_pvol))
        };
        let f = FrozenMpcSettings { mpc, shrink_kappa: kappa };
        if let Some(p) = freeze_out.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(freeze_out, serde_json::to_string_pretty(&f)?)?;
        println!("Saved OOF-frozen pure-intraday 160m MPC -> {}", freeze_out.display());
        f
    } else {
        load_or_freeze_mpc_settings(&panel, &args.mpc_settings_path, false)?
    };
    let cal = ReturnCalibrator5m::fit(&panel, &cal_indices, &cal_mu, frozen.shrink_kappa);
    let metrics = evaluate_predictions_5m(&panel, dec_indices, &ev_mu, Some(&ev_lrv));
    let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_ql = metrics.iter().map(|m| m.vol_qlike_ratio.unwrap_or(1.0)).sum::<f64>() / metrics.len() as f64;

    let (bt_causal, day_ret_c) = run_mpc_backtest_5m(&panel, dec_indices, &ev_mu, None, &cal, &frozen.mpc, &args.split);
    let pvol = extract_pred_vol_dense(&panel, dec_indices, &ev_lrv);
    let (bt_nvol, day_ret_n) = run_mpc_backtest_5m(&panel, dec_indices, &ev_mu, Some(&pvol), &cal, &frozen.mpc, &args.split);

    println!(
        "\n=== DenseAxial {} ({}) | mean_RIC={mean_ric:+.5} mean_SecRIC={mean_sric:+.5} mean_QL={mean_ql:.4} | frozen gamma={:.1} cmult={:.2} kappa={:.1} ov_cap={:.2} ===",
        meta.run, args.split, frozen.mpc.risk_aversion, frozen.mpc.cost_mult, frozen.shrink_kappa, frozen.mpc.overnight_max_gross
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

#[derive(Clone, Debug, Args)]
pub struct DenseAxialBenchArgs {
    #[arg(long, default_value_t = 8)]
    pub n_seq: i64,
    #[arg(long, default_value_t = 32)]
    pub seg_len: i64,
    #[arg(long, default_value_t = 8)]
    pub warmup_bars: i64,
    #[arg(long, default_value_t = 256)]
    pub d_model: i64,
    #[arg(long, default_value_t = 4)]
    pub n_heads: i64,
    #[arg(long, default_value_t = 3)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 20)]
    pub iters: usize,
}

fn time_gpu_ms(warmup: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    tch::Cuda::synchronize(0);
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    tch::Cuda::synchronize(0);
    t0.elapsed().as_secs_f64() * 1e3 / iters.max(1) as f64
}

pub(super) fn set_sdpa_backends(flash: bool, mem_eff: bool, cudnn: bool, math: bool) -> Result<()> {
    use pyo3::types::PyAnyMethods;
    pyo3::Python::attach(|py| -> Result<()> {
        let backends = py.import("torch")?.getattr("backends")?.getattr("cuda")?;
        backends.call_method1("enable_flash_sdp", (flash,))?;
        backends.call_method1("enable_mem_efficient_sdp", (mem_eff,))?;
        backends.call_method1("enable_cudnn_sdp", (cudnn,))?;
        backends.call_method1("enable_math_sdp", (math,))?;
        Ok(())
    })
}

fn try_time_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    iters: usize,
    bwd: bool,
) -> Option<f64> {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        time_gpu_ms(3, iters, || {
            if bwd {
                let qg = q.detach().set_requires_grad(true);
                let kg = k.detach().set_requires_grad(true);
                let vg = v.detach().set_requires_grad(true);
                let y = Tensor::scaled_dot_product_attention::<Tensor>(
                    &qg, &kg, &vg, None, 0.0, true, None, false,
                );
                y.sum(Kind::Float).backward();
            } else {
                let _g = tch::no_grad_guard();
                let _ = Tensor::scaled_dot_product_attention::<Tensor>(
                    q, k, v, None, 0.0, true, None, false,
                );
            }
        })
    }))
    .ok();
    std::panic::set_hook(prev);
    res
}

/// Hardware-grounded GPU micro-profiler for `DenseAxialNet` (FlashAttention backend audit,
/// component-by-component latency & TFLOPS, Eager vs HIPGraph/CUDAGraph capture!).
pub fn run_benchmark_dense_axial(args: DenseAxialBenchArgs) -> Result<()> {
    let dev = gpu_device()?;
    let b = args.n_seq;
    let l = args.seg_len;
    let n = 512i64;
    let d = args.d_model;
    let nh = args.n_heads;
    let hd = d / nh;
    let iters = args.iters.max(5);

    println!("\n=== DenseAxial GPU Micro-Profiler | B_seq={b} L={l} N={n} D={d} H={nh} (hd={hd}) layers={} ===", args.n_layers);

    // 1. Measured GPU hardware ceilings (BF16 GEMM peak & D2D bandwidth)
    {
        let side = 8192i64;
        let a = Tensor::randn([side, side], (Kind::BFloat16, dev));
        let bb = Tensor::randn([side, side], (Kind::BFloat16, dev));
        let gemm_ms = time_gpu_ms(3, 10, || {
            tch::no_grad(|| {
                let _ = a.matmul(&bb);
            });
        });
        let peak_tflops = (2.0 * (side as f64).powi(3)) / (gemm_ms * 1e9);
        let src = Tensor::zeros([1 << 27], (Kind::Float, dev)); // 512 MB
        let mut dst = Tensor::zeros([1 << 27], (Kind::Float, dev));
        let copy_ms = time_gpu_ms(3, 10, || {
            tch::no_grad(|| {
                dst.copy_(&src);
            });
        });
        let bw_gbs = (2.0 * (1u64 << 27) as f64 * 4.0) / (copy_ms * 1e6);
        println!("  [Ceiling] 8192x8192 BF16 GEMM: {gemm_ms:.2} ms ({peak_tflops:.1} TFLOPS) | 512MB D2D copy: {copy_ms:.2} ms ({bw_gbs:.0} GB/s)");
    }

    // 2. FlashAttention / SDPA Backend Audit on EXACT [B*N, H, L, hd] causal shape!
    {
        let bn = b * n;
        let q_nc = Tensor::randn([bn, l, nh, hd], (Kind::BFloat16, dev)).transpose(1, 2);
        let k_nc = Tensor::randn([bn, l, nh, hd], (Kind::BFloat16, dev)).transpose(1, 2);
        let v_nc = Tensor::randn([bn, l, nh, hd], (Kind::BFloat16, dev)).transpose(1, 2);
        let q_c = q_nc.contiguous();
        let k_c = k_nc.contiguous();
        let v_c = v_nc.contiguous();
        let sdpa_fwd_flops = 4.0 * (bn as f64) * (nh as f64) * (l as f64) * (l as f64) * (hd as f64);
        println!("\n  [SDPA Backend Audit] shape=[{bn}, {nh}, {l}, {hd}] BF16 is_causal=true:");
        for (name, flags) in [
            ("default (auto)     ", [true, true, true, true]),
            ("flash ONLY         ", [true, false, false, false]),
            ("mem-efficient ONLY ", [false, true, false, false]),
            ("cuDNN ONLY         ", [false, false, true, false]),
            ("math ONLY (unfused)", [false, false, false, true]),
        ] {
            let _ = set_sdpa_backends(flags[0], flags[1], flags[2], flags[3]);
            let f_nc = try_time_sdpa(&q_nc, &k_nc, &v_nc, iters, false);
            let f_c = try_time_sdpa(&q_c, &k_c, &v_c, iters, false);
            let fb_nc = try_time_sdpa(&q_nc, &k_nc, &v_nc, iters, true);
            let fb_c = try_time_sdpa(&q_c, &k_c, &v_c, iters, true);
            let fmt = |opt: Option<f64>, mult: f64| match opt {
                Some(ms) => format!("{ms:6.2}ms ({:5.1}TF)", (sdpa_fwd_flops * mult) / (ms * 1e9)),
                None => "  INELIGIBLE     ".into(),
            };
            println!(
                "    {name} | fwd(view)={} | fwd(contig)={} | f+b(view)={} | f+b(contig)={}",
                fmt(f_nc, 1.0), fmt(f_c, 1.0), fmt(fb_nc, 3.0), fmt(fb_c, 3.0)
            );
        }
        let _ = set_sdpa_backends(true, true, true, true);
    }

    // 3. Per-Component DenseAxialNet Profiling + Eager vs HIPGraph/CUDAGraph!
    let cfg = DenseAxialConfig {
        f_in: 80,
        f_macro: 115,
        n_sectors: 11,
        seg_len: l,
        warmup_bars: args.warmup_bars,
        d_model: d,
        n_heads: nh,
        n_layers: args.n_layers,
        n_latent_factors: 24,
        dropout: 0.35,
        dual_overnight: true,
        latent_moe: false,
        n_experts: 8,
        use_cross_stock: true,
        cross_stock_attn: false,
        hybrid_cross_stock: false,
    };
    let vs = nn::VarStore::new(dev);
    let model = DenseAxialNet::new(&vs.root(), &cfg);
    let mut ema_vs = nn::VarStore::new(dev);
    let _ema_model = DenseAxialNet::new(&ema_vs.root(), &cfg);
    ema_vs.copy(&vs)?;
    ema_vs.freeze();
    let raw_vars: Vec<(String, Tensor)> = vs.variables().into_iter().collect();
    let ema_map = ema_vs.variables();
    let ema_pairs: Vec<(Tensor, Tensor)> = raw_vars
        .iter()
        .map(|(k, r)| (ema_map[k].shallow_clone(), r.shallow_clone()))
        .collect();

    let step_flops = model.est_step_flops(b, l, n);
    let sup_bars = (l - args.warmup_bars).max(1);
    let b_sup = b * sup_bars;
    let bl = b * l;

    let x_in = Tensor::randn([b, l, n, 80], (Kind::BFloat16, dev));
    let x_macro = Tensor::randn([b, l, 115], (Kind::BFloat16, dev));
    let is_ov = Tensor::zeros([b, l], (Kind::Bool, dev));
    let sec_ids = Tensor::randint(11, [b, l, n], (Kind::Int64, dev));
    let mask = Tensor::ones([b, l, n], (Kind::Bool, dev));
    let yr = Tensor::randn([b_sup, n, N_HORIZONS_5M as i64], (Kind::Float, dev));
    let ye = Tensor::randn([b_sup, n, N_HORIZONS_5M as i64], (Kind::Float, dev));
    let yv = Tensor::ones([b_sup, n, N_HORIZONS_5M as i64], (Kind::Bool, dev));
    let ylrv = Tensor::randn([b_sup, n, N_HORIZONS_5M as i64], (Kind::Float, dev)) * 0.2;
    let sec_s = sec_ids.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n]);
    let hw_vec_t = Tensor::from_slice(&LOSS_HW_INTRADAY).to_device(dev);
    let hw_norm_1d = &hw_vec_t / hw_vec_t.sum(Kind::Float).clamp_min(1e-8);
    let hw_norm_3d = hw_norm_1d.reshape([1, 1, N_HORIZONS_5M as i64]);
    let hw_norm_4d = hw_norm_3d.unsqueeze(0);

    // Component forward breakdown (no_grad)
    println!("\n  [Component Forward Breakdown] (no_grad, total_step_flops={:.2} TFLOP):", step_flops / 1e12);
    let macro_bl = x_macro.reshape([bl, 115]);
    let sec_bl = sec_ids.reshape([bl, n]);
    let mask_bl = mask.reshape([bl, n]);
    let liq_w = Tensor::full([bl, n, 1], 0.5, (Kind::Float, dev));
    let cache = CrossStockCache::new(&sec_bl, &mask_bl, &liq_w, 11, Kind::BFloat16);
    let h_dummy_4d = Tensor::randn([b, l, n, d], (Kind::BFloat16, dev));
    let h_dummy_bl = Tensor::randn([bl, n, d], (Kind::BFloat16, dev));
    let cos = model.rope_cos.narrow(0, 0, l);
    let sin = model.rope_sin.narrow(0, 0, l);

    let cache_ms = time_gpu_ms(3, iters, || {
        tch::no_grad(|| {
            let _ = CrossStockCache::new(&sec_bl, &mask_bl, &liq_w, 11, Kind::BFloat16);
        });
    });
    let cs_1l_ms = time_gpu_ms(3, iters, || {
        tch::no_grad(|| {
            if let Some(cs) = &model.blocks[0].cross_stock {
                let _ = cs.forward(&h_dummy_bl, &cache, true);
            }
        });
    });
    let mlp_1l_ms = time_gpu_ms(3, iters, || {
        tch::no_grad(|| {
            let _ = model.blocks[0].ffn.forward(&h_dummy_bl, &macro_bl, true);
        });
    });
    let blk_1l_ms = time_gpu_ms(3, iters, || {
        tch::no_grad(|| {
            let _ = model.blocks[0].forward(&h_dummy_4d, &macro_bl, &cache, &cos, &sin, None, true);
        });
    });
    let attn_1l_ms = (blk_1l_ms - cs_1l_ms - mlp_1l_ms).max(0.0);
    let full_fwd_ms = time_gpu_ms(3, iters, || {
        tch::no_grad(|| {
            let _ = model.forward(&x_in, &x_macro, &is_ov, &sec_ids, &mask, true);
        });
    });
    let out_sample = tch::no_grad(|| model.forward(&x_in, &x_macro, &is_ov, &sec_ids, &mask, true));
    let mu_s_d = out_sample.mu_z.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, N_HORIZONS_5M as i64]);
    let lrv_s_d = out_sample.pred_log_rv.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, N_HORIZONS_5M as i64]);
    let loss_fwd_ms = time_gpu_ms(3, iters, || {
        tch::no_grad(|| {
            let l1 = seg_within_sector_icir_loss(&mu_s_d, &yr, &sec_s, &yv, 11, b, sup_bars, &hw_norm_1d, 0.5, None);
            let (l2, _) = seg_cs_icir_loss(&mu_s_d, &ye, &yv, b, sup_bars, &hw_norm_1d, 0.5, None);
            let mf = yv.to_kind(Kind::Float) * &hw_norm_3d;
            let l3 = (mu_s_d.huber_loss(&yr, tch::Reduction::None, 2.0) * &mf).sum(Kind::Float) / mf.sum(Kind::Float).clamp_min(1.0);
            let l4 = hw_block_smoothness_loss(&mu_s_d, &yv, b, sup_bars, &hw_norm_4d);
            let l5 = hw_qlike_vol_loss(&lrv_s_d, &ylrv, &yv, &hw_norm_3d);
            let _ = l1 + l2 * 0.6 + l3 * 0.25 + l4 * 0.14 + l5 * 0.25;
        });
    });
    println!("    CrossStockCache setup:          {:6.2} ms", cache_ms);
    println!("    1x AxialBlock total:            {:6.2} ms  (x{} = {:6.2} ms)", blk_1l_ms, args.n_layers, blk_1l_ms * args.n_layers as f64);
    println!("      - Temporal Attn (est):        {:6.2} ms  (x{} = {:6.2} ms)", attn_1l_ms, args.n_layers, attn_1l_ms * args.n_layers as f64);
    println!("      - CrossStockBlock:            {:6.2} ms  (x{} = {:6.2} ms)", cs_1l_ms, args.n_layers, cs_1l_ms * args.n_layers as f64);
    println!("      - DenseFilmMlp (ReLU^2):      {:6.2} ms  (x{} = {:6.2} ms)", mlp_1l_ms, args.n_layers, mlp_1l_ms * args.n_layers as f64);
    println!("    Full Model Forward (train):     {:6.2} ms  ({:.1} TFLOPS fwd)", full_fwd_ms, (step_flops / 3.0) / (full_fwd_ms * 1e9));
    println!("    Loss Forward (all 5 terms):     {:6.2} ms", loss_fwd_ms);

    // Full Fwd+Loss+Bwd+Clip+Muon Eager vs Captured Graph!
    let mut opt_eager = Muon::new_named(
        &raw_vars,
        MuonConfig {
            lr: 3e-3,
            adamw_lr: 5e-4,
            orthogonalizer: Orthogonalizer::PolarExpress5,
            cautious_weight_decay: true,
            quiet: true,
            capture_step_graphs: false,
            ..Default::default()
        },
    );
    let compute_loss = || {
        let out = model.forward(&x_in, &x_macro, &is_ov, &sec_ids, &mask, true);
        let mu_s = out.mu_z.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, N_HORIZONS_5M as i64]);
        let lrv_s = out.pred_log_rv.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, N_HORIZONS_5M as i64]);
        let l_sec = seg_within_sector_icir_loss(&mu_s, &yr, &sec_s, &yv, 11, b, sup_bars, &hw_norm_1d, 0.5, None);
        let (l_cs, _) = seg_cs_icir_loss(&mu_s, &ye, &yv, b, sup_bars, &hw_norm_1d, 0.5, None);
        let mf = yv.to_kind(Kind::Float) * &hw_norm_3d;
        let l_huber = (mu_s.huber_loss(&yr, tch::Reduction::None, 2.0) * &mf).sum(Kind::Float) / mf.sum(Kind::Float).clamp_min(1.0);
        let l_smooth = hw_block_smoothness_loss(&mu_s, &yv, b, sup_bars, &hw_norm_4d);
        let l_vol = hw_qlike_vol_loss(&lrv_s, &ylrv, &yv, &hw_norm_3d);
        l_sec + l_cs * 0.6 + l_huber * 0.25 + l_smooth * 0.14 + l_vol * 0.25
    };
    let clip_grads = || {
        tch::no_grad(|| {
            let mut sq_t = Tensor::zeros([], (Kind::Float, dev));
            for (_, p) in &raw_vars {
                let g = p.grad();
                if g.defined() {
                    sq_t += g.square().sum(Kind::Float);
                }
            }
            let sc = (sq_t.sqrt().clamp_min(1e-6).reciprocal() * 1.5).clamp_max(1.0);
            for (_, p) in &raw_vars {
                let mut g = p.grad();
                if g.defined() {
                    let _ = g.g_mul_(&sc);
                }
            }
        });
    };

    let fb_eager_ms = time_gpu_ms(3, iters, || {
        opt_eager.zero_grad();
        let loss = compute_loss();
        loss.backward();
        clip_grads();
    });
    let muon_eager_ms = time_gpu_ms(3, iters, || {
        opt_eager.step(StepKind::Primary);
    });
    let ema_ms = time_gpu_ms(3, iters, || {
        tch::no_grad(|| {
            for (pe, pr) in &ema_pairs {
                let _ = pe.shallow_clone().lerp_(pr, 0.008);
            }
        });
    });
    let full_eager_ms = fb_eager_ms + muon_eager_ms + ema_ms;
    println!("\n  [End-to-End Eager Step Breakdown]");
    println!("    Fwd + Loss + Bwd + Clip (Eager): {:6.2} ms  ({:.1} TFLOPS)", fb_eager_ms, step_flops / (fb_eager_ms * 1e9));
    println!("    NorMuon Step (Eager):            {:6.2} ms", muon_eager_ms);
    println!("    EMA lerp_ loop (Eager):          {:6.2} ms", ema_ms);
    println!("    TOTAL Eager Step:                {:6.2} ms  ({:.1} TFLOPS)", full_eager_ms, step_flops / (full_eager_ms * 1e9));

    // Try HIPGraph / CUDAGraph capture of Fwd+Loss+Bwd+Clip + Muon capture_step_graphs!
    let mut opt_graph = Muon::new_named(
        &raw_vars,
        MuonConfig {
            lr: 3e-3,
            adamw_lr: 5e-4,
            orthogonalizer: Orthogonalizer::PolarExpress5,
            cautious_weight_decay: true,
            quiet: true,
            capture_step_graphs: true,
            ..Default::default()
        },
    );
    if crate::torch::cuda::graph::CudaGraph::is_available() {
        if let Ok(Some(graph)) = crate::torch::cuda::graph::CudaGraph::new(dev) {
            let cap = graph.with_stream_scope(|g| {
                for _ in 0..3 {
                    opt_graph.zero_grad();
                    let loss = compute_loss();
                    loss.backward();
                    clip_grads();
                }
                g.capture(|| {
                    opt_graph.zero_grad();
                    let loss = compute_loss();
                    loss.backward();
                    clip_grads();
                })
            });
            match cap {
                Ok(Ok(())) => {
                    let fb_graph_ms = time_gpu_ms(3, iters, || {
                        let _ = graph.with_stream_scope(|g| g.replay());
                    });
                    let muon_graph_ms = time_gpu_ms(3, iters, || {
                        opt_graph.step(StepKind::Primary);
                    });
                    let full_graph_ms = fb_graph_ms + muon_graph_ms + ema_ms;
                    println!("\n  [HIPGraph / CUDAGraph Captured Step]");
                    println!("    Fwd + Loss + Bwd + Clip (GRAPH): {:6.2} ms  ({:.1} TFLOPS)", fb_graph_ms, step_flops / (fb_graph_ms * 1e9));
                    println!("    NorMuon Step (GRAPH):            {:6.2} ms", muon_graph_ms);
                    println!("    TOTAL Graph Step (+EMA):         {:6.2} ms  ({:.1} TFLOPS | {:.2}x speedup!)",
                        full_graph_ms, step_flops / (full_graph_ms * 1e9), full_eager_ms / full_graph_ms);
                }
                Ok(Err(e)) => println!("  [HIP/CUDA Graph capture failed: {e}]"),
                Err(e) => println!("  [HIP/CUDA Graph scope error: {e}]"),
            }
        }
    }
    Ok(())
}
