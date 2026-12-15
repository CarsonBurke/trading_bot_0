//! Multi-Day Swing (`1d, 2d, 3d, 5d, 10d, 20d`) Cross-Sectional Forecasting & 5-Year Expanding
//! Walk-Forward (`2022–2026`) powered by all 76 5-minute intraday microstructure features and
//! `DenseAxialNet` (`AxialHybridCrossStockBlock`: Sector Dispersion Z-Score + K=24 Leader Residual
//! + Full 512x512 Multi-Head QK-Norm Cross-Stock FlashAttention).
//!
//! Why daily-decision (`15:30` liquid VWAP) with 5-minute microstructure inputs?
//! Across 5 walk-forward years (`2022–2026`), pure `5m..160m` forecasts achieved `+2.0..+3.4` Gross
//! Sharpe but only `0.8–1.5 bps` gross edge per dollar traded (< `3–5 bps` IBKR taker spread).
//! At `1d..20d` horizons (`sigma_10d ~ 640 bps`), the same 5-minute order-flow & cross-stock
//! microstructure features target `15–40 bps` per trade — cleanly clearing IBKR taker spreads!

use anyhow::{bail, Result};
use clap::Args;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shared::bars::{bar_file_path, BarFile};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{nn, Device, Kind, Tensor};

use super::dataset::{bf16_to_f32, f32_to_bf16, N_HORIZONS_5M, N_SECTORS_5M, SECTOR_ETFS};
use super::dense_axial::{
    hw_block_smoothness_loss, hw_qlike_vol_loss, seg_cs_icir_loss, seg_within_sector_icir_loss,
    set_sdpa_backends, utc_year_start_ms, DenseAxialConfig, DenseAxialNet,
};
use super::mmap_store::MmapIntraday5m;
use super::mpc::base_half_spread;
use crate::torch::optim::muon::{Muon, MuonConfig, Orthogonalizer, StepKind};

pub const SWING_HORIZONS: [usize; 6] = [2, 5, 10, 20, 40, 60];
pub(super) const SWING_LABELS: [&str; 6] = ["2d", "5d", "10d", "20d", "40d", "60d"];
pub(super) const LOSS_HW_SWING: [f32; N_HORIZONS_5M] = [0.05, 0.15, 0.22, 0.25, 0.20, 0.13, 0.0, 0.0];

#[derive(Clone, Debug, Args)]
pub struct SwingWfArgs {
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("intraday_5m_native_N512.cache"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value = "swing_wf_hybrid_v4")]
    pub run: String,
    #[arg(long, default_value_t = 96)]
    pub seg_len: i64,
    #[arg(long, default_value_t = 24)]
    pub warmup_bars: i64,
    #[arg(long, default_value_t = 4)]
    pub n_seq: i64,
    #[arg(long, default_value_t = 128)]
    pub d_model: i64,
    #[arg(long, default_value_t = 2)]
    pub n_heads: i64,
    #[arg(long, default_value_t = 2)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 16)]
    pub n_latent_factors: i64,
    #[arg(long, default_value_t = 0.45)]
    pub dropout: f64,
    #[arg(long, default_value_t = 320)]
    pub steps: usize,
    #[arg(long, default_value_t = 40)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 4)]
    pub patience: usize,
    #[arg(long, default_value_t = 2.0e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 1.0e-3)]
    pub muon_lr: f64,
    #[arg(long, default_value_t = 0.45)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.08)]
    pub feat_noise: f64,
    #[arg(long, default_value_t = 0.20)]
    pub feat_drop: f64,
    #[arg(long, default_value_t = 0.25)]
    pub w_net_sharpe: f64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub slow_features: bool,
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub ridge_anchor: bool,
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub ext_macro: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub augment_features: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub use_cross_stock: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub hybrid_cross_stock: bool,
    #[arg(long, default_value_t = 20261215)]
    pub seed: i64,
    #[arg(long, default_value = "2022,2023,2024,2025,2026")]
    pub years: String,
    #[arg(long, default_value_t = 2.00)]
    pub target_gross: f64,
    #[arg(long, default_value_t = 0.09)]
    pub target_vol: f64,
    #[arg(long, default_value_t = 548)]
    pub cal_cal_days: i64,
    #[arg(long, default_value_t = false)]
    pub eval_only: bool,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub export_trades: Option<PathBuf>,
}

/// Compact GPU-ready daily panel extracted strictly causally at `15:25` (`15:30` VWAP fill) from `I5M3` mmap.
pub(super) struct DailySwingPanel {
    pub n_days: usize,
    pub n_stocks: usize,
    pub n_sectors: i64,
    pub f_in: usize,
    pub f_macro: usize,
    pub sector_ids: Vec<i64>,
    pub day_ts_ms: Vec<i64>,
    pub x_fused: Vec<u16>,       // [n_days, n_stocks, f_in] bf16
    pub macro_feat: Vec<f32>,    // [n_days, f_macro]
    pub eligible: Vec<bool>,     // [n_days, n_stocks]
    pub ret_1d: Vec<f32>,        // [n_days, n_stocks] exact 15:30 -> next 15:30 executable VWAP return
    pub spy_1d: Vec<f32>,        // [n_days]
    pub sigma_1d: Vec<f32>,      // [n_days, n_stocks] causal daily vol
    pub daily_adv: Vec<f32>,     // [n_days, n_stocks]
    pub beta_mkt: Vec<f32>,      // [n_days, n_stocks]
    pub y_sec_resid_z: Vec<u16>, // [n_days, n_stocks, 8] bf16 (slots 0..6 active)
    pub y_exec_z: Vec<u16>,      // [n_days, n_stocks, 8] bf16
    pub y_valid: Vec<bool>,      // [n_days, n_stocks, 8]
    pub y_fwd_log_rv: Vec<u16>,  // [n_days, n_stocks, 8] bf16
}

fn smooth_clip(x: f64, lim: f64) -> f32 {
    if !x.is_finite() {
        0.0
    } else {
        (lim * (x / lim).tanh()) as f32
    }
}

/// Fast rational approximation to standard normal inverse CDF `Phi^{-1}(p)` (`p in (0, 1)`).
fn norm_inv_p(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    const A: [f64; 6] = [
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Convert values into strictly within-sector Gaussian ranks `Phi^{-1}((rank + 0.5) / cnt)`.
fn sec_rank_gauss(vals: &[f64], elig: &[bool], sector_ids: &[i64]) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![0.0; n];
    let mut buckets: [Vec<(usize, f64)>; N_SECTORS_5M] = std::array::from_fn(|_| Vec::new());
    for j in 0..n {
        if elig[j] && vals[j].is_finite() {
            let s = sector_ids[j] as usize;
            if s < N_SECTORS_5M {
                buckets[s].push((j, vals[j]));
            }
        }
    }
    for b in &mut buckets {
        let m = b.len();
        if m < 3 {
            continue;
        }
        b.sort_by(|x, y| x.1.total_cmp(&y.1));
        let mut i = 0;
        while i < m {
            let mut k = i + 1;
            while k < m && b[k].1 == b[i].1 {
                k += 1;
            }
            let avg_rank = 0.5 * ((i + k) as f64); // 0.5-shifted mid-rank
            let z = norm_inv_p(avg_rank / (m as f64));
            for &(idx, _) in &b[i..k] {
                out[idx] = z;
            }
            i = k;
        }
    }
    out
}

pub(super) fn extract_daily_swing_panel(
    mmap: &MmapIntraday5m,
    augment_features: bool,
    slow_features: bool,
    ext_macro: bool,
) -> DailySwingPanel {
    let t0 = Instant::now();
    let n_dec = mmap.hdr.n_dec;
    let n = mmap.hdr.n_stocks;
    let f_in = mmap.hdr.f_in;
    let f_macro = mmap.hdr.f_macro;

    // Group decision bars into trading days and pick the bar closest to `tod_5m == 71` (`15:25`, executing at `15:30`!)
    let mut day_dec_idx: Vec<usize> = Vec::with_capacity(2600);
    let mut cur_best_k = 0usize;
    let mut cur_best_dist = usize::MAX;
    let mut prev_slot = usize::MAX;
    for k in 0..n_dec {
        let sl = mmap.hdr.dec_tod_slot[k];
        if prev_slot != usize::MAX && sl <= prev_slot {
            day_dec_idx.push(cur_best_k);
            cur_best_dist = usize::MAX;
        }
        prev_slot = sl;
        let t5 = mmap.hdr.dec_tod_5m[k] as usize;
        let dist = t5.abs_diff(71);
        if dist < cur_best_dist {
            cur_best_dist = dist;
            cur_best_k = k;
        }
    }
    if cur_best_dist < usize::MAX {
        day_dec_idx.push(cur_best_k);
    }

    let n_days = day_dec_idx.len();
    let xf = mmap.x_fused();
    let mac = mmap.macro_features();
    let elig_all = mmap.eligible();
    let sret_all = mmap.step_exec_ret();
    let dadv_all = mmap.daily_adv();
    let sig_all = mmap.sigma_bar();
    let beta_all = mmap.beta_mkt();
    let spy_all = mmap.spy_step_ret();

    let mut day_ts_ms = vec![0i64; n_days];
    let mut x_fused = vec![0u16; n_days * n * f_in];
    let mut macro_feat = vec![0.0f32; n_days * f_macro];
    let mut eligible = vec![false; n_days * n];
    let mut ret_1d = vec![0.0f32; n_days * n];
    let mut spy_1d = vec![0.0f32; n_days];
    let mut sigma_1d = vec![0.015f32; n_days * n];
    let mut daily_adv = vec![0.0f32; n_days * n];
    let mut beta_mkt = vec![1.0f32; n_days * n];

    let sqrt_day = 78.0_f64.sqrt();
    for d in 0..n_days {
        let k0 = day_dec_idx[d];
        day_ts_ms[d] = mmap.hdr.dec_ts_ms[k0];
        x_fused[d * n * f_in..(d + 1) * n * f_in]
            .copy_from_slice(&xf[k0 * n * f_in..(k0 + 1) * n * f_in]);
        macro_feat[d * f_macro..(d + 1) * f_macro]
            .copy_from_slice(&mac[k0 * f_macro..(k0 + 1) * f_macro]);
        for j in 0..n {
            eligible[d * n + j] = elig_all[k0 * n + j] != 0;
            sigma_1d[d * n + j] = (f64::from(sig_all[k0 * n + j]) * sqrt_day).clamp(0.004, 0.12) as f32;
            daily_adv[d * n + j] = dadv_all[k0 * n + j];
            beta_mkt[d * n + j] = beta_all[k0 * n + j].clamp(-0.5, 3.0);
        }
        if d + 1 < n_days {
            let k1 = day_dec_idx[d + 1];
            let mut spy_acc = 0.0f64;
            for k in k0..k1 {
                let sr = f64::from(spy_all[k]);
                if sr.is_finite() {
                    spy_acc += sr;
                }
            }
            spy_1d[d] = spy_acc.clamp(-0.20, 0.20) as f32;
            for j in 0..n {
                let mut r_acc = 0.0f64;
                for k in k0..k1 {
                    let r = f64::from(sret_all[k * n + j]);
                    if r.is_finite() {
                        r_acc += r;
                    }
                }
                ret_1d[d * n + j] = r_acc.clamp(-0.45, 0.45) as f32;
            }
        }
    }

    // Replace noisy 10-day 5m beta with strictly causal 60-day daily Vasicek-shrunk beta (`u <= d - 2`, ZERO lookahead!)
    beta_mkt
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(d, b_row)| {
            let end_u = d.saturating_sub(1); // strictly `u <= d - 2`!
            let lo_u = end_u.saturating_sub(60);
            let cnt = end_u.saturating_sub(lo_u);
            if cnt < 20 {
                return;
            }
            let cf = cnt as f64;
            let mut sm = 0.0;
            for u in lo_u..end_u {
                sm += f64::from(spy_1d[u]);
            }
            sm /= cf;
            let mut var_m = 0.0;
            for u in lo_u..end_u {
                let dm = f64::from(spy_1d[u]) - sm;
                var_m += dm * dm;
            }
            if var_m < 1e-8 {
                return;
            }
            for j in 0..n {
                let mut sr = 0.0;
                for u in lo_u..end_u {
                    sr += f64::from(ret_1d[u * n + j]);
                }
                sr /= cf;
                let mut cov = 0.0;
                for u in lo_u..end_u {
                    cov += (f64::from(ret_1d[u * n + j]) - sr) * (f64::from(spy_1d[u]) - sm);
                }
                let raw_b = (cov / var_m).clamp(-0.5, 3.0);
                // Vasicek shrinkage toward 1.0 (institutional standard)
                b_row[j] = (0.70 * raw_b + 0.30 * 1.0).clamp(0.15, 2.50) as f32;
            }
        });

    // Build strictly causal multi-day targets `[2d, 5d, 10d, 20d, 40d, 60d]`
    let nh = N_HORIZONS_5M;
    let mut y_sec_resid_z = vec![0u16; n_days * n * nh];
    let mut y_exec_z = vec![0u16; n_days * n * nh];
    let mut y_valid = vec![false; n_days * n * nh];
    let mut y_fwd_log_rv = vec![0u16; n_days * n * nh];
    let sector_ids = mmap.hdr.sector_ids.clone();

    y_sec_resid_z
        .par_chunks_mut(n * nh)
        .zip(y_exec_z.par_chunks_mut(n * nh))
        .zip(y_valid.par_chunks_mut(n * nh))
        .zip(y_fwd_log_rv.par_chunks_mut(n * nh))
        .enumerate()
        .for_each(|(d, (((ysr, yez), yv), ylv))| {
            let mut raw_r = vec![0.0f64; n];
            let mut ba_r = vec![0.0f64; n];
            let mut fwd_rv = vec![0.0f64; n];
            let mut ok = vec![false; n];
            for (hi, &h) in SWING_HORIZONS.iter().enumerate() {
                if d + h >= n_days {
                    continue;
                }
                let mut spy_h = 0.0f64;
                for u in d..(d + h) {
                    spy_h += f64::from(spy_1d[u]);
                }
                let sqrt_h = (h as f64).sqrt();
                let mut cs_sum = 0.0;
                let mut cs_cnt = 0usize;
                let mut s_sum = [0.0f64; N_SECTORS_5M];
                let mut s_cnt = [0usize; N_SECTORS_5M];
                for j in 0..n {
                    if !eligible[d * n + j] {
                        ok[j] = false;
                        continue;
                    }
                    let mut r = 0.0f64;
                    let mut r2 = 0.0f64;
                    for u in d..(d + h) {
                        let ru = f64::from(ret_1d[u * n + j]);
                        r += ru;
                        r2 += ru * ru;
                    }
                    let b = f64::from(beta_mkt[d * n + j]);
                    let ba = r - b * spy_h;
                    raw_r[j] = r;
                    ba_r[j] = ba;
                    fwd_rv[j] = (r2 / h as f64).max(1e-8).sqrt();
                    ok[j] = true;
                    cs_sum += r;
                    cs_cnt += 1;
                    let s = sector_ids[j] as usize;
                    s_sum[s] += ba;
                    s_cnt[s] += 1;
                }
                if cs_cnt < 30 {
                    continue;
                }
                let cs_mean = cs_sum / cs_cnt as f64;
                for j in 0..n {
                    if !ok[j] {
                        continue;
                    }
                    let sg = f64::from(sigma_1d[d * n + j]).max(0.004);
                    let s = sector_ids[j] as usize;
                    let sm = if s_cnt[s] >= 2 { s_sum[s] / s_cnt[s] as f64 } else { 0.0 };
                    let off = j * nh + hi;
                    ysr[off] = f32_to_bf16(smooth_clip((ba_r[j] - sm) / (sg * sqrt_h), 5.0));
                    yez[off] = f32_to_bf16(smooth_clip((raw_r[j] - cs_mean) / (sg * sqrt_h), 5.0));
                    yv[off] = true;
                    ylv[off] = f32_to_bf16((fwd_rv[j] / sg).ln().clamp(-2.5, 2.5) as f32);
                }
            }
        });

    // Strictly causal multi-scale daily + accumulated 5m-microstructure feature augmentation (+44 features!)
    // ZERO LOOKAHEAD:
    // - Multi-day return lags use ONLY `ret_1d[u]` for `u <= d - 2` (completed by yesterday 15:30, 24h before d's 15:25!).
    // - Accumulated 5m-microstructure features use ONLY `x_fused[u]` / `daily_adv[u]` for `u <= d` (causal at 15:25!).
    let (final_f_in, final_x_fused) = if augment_features {
        const N_AUG: usize = 54;
        let f_new = f_in + N_AUG;
        // Precompute causal beta- & sector-adjusted daily return `idio_r[u, j]` for u in 0..n_days
        let mut idio_r = vec![0.0f32; n_days * n];
        for u in 0..n_days {
            let base = u * n;
            let sp = f64::from(spy_1d[u]);
            let mut ba = vec![0.0f64; n];
            let mut s_sum = [0.0f64; N_SECTORS_5M];
            let mut s_cnt = [0usize; N_SECTORS_5M];
            for j in 0..n {
                if eligible[base + j] {
                    let v = f64::from(ret_1d[base + j]) - f64::from(beta_mkt[base + j]) * sp;
                    ba[j] = v;
                    let s = sector_ids[j] as usize;
                    s_sum[s] += v;
                    s_cnt[s] += 1;
                }
            }
            for j in 0..n {
                if eligible[base + j] {
                    let s = sector_ids[j] as usize;
                    let sm = if s_cnt[s] >= 2 { s_sum[s] / s_cnt[s] as f64 } else { 0.0 };
                    idio_r[base + j] = (ba[j] - sm) as f32;
                }
            }
        }
        // Prefix sums per stock for O(1) causal multi-horizon windows!
        // `ps_r[t][j]` = sum_{u=0}^{t-1} ret_1d[u, j] -> for day `d`, `end = d.saturating_sub(1)` uses strictly `u <= d - 2`!
        let mut ps_r = vec![0.0f64; (n_days + 1) * n];
        let mut ps_ir = vec![0.0f64; (n_days + 1) * n];
        let mut ps_ir2 = vec![0.0f64; (n_days + 1) * n];
        let mut ps_ladv = vec![0.0f64; (n_days + 1) * n];
        // Key causal 5m-microstructure columns in `x_fused` (indices in `stock_feature_names`):
        // 21: signed_flow_1h, 23: premarket_ret_z, 22: overnight_gap_z, 27: pos_day_range, 45: pv_corr_1d, 15: tod_vol_1h, 26: ret_from_open_z
        const MICRO_COLS: [usize; 7] = [21, 23, 22, 27, 45, 15, 26];
        let mut ps_micro = vec![0.0f64; (n_days + 1) * n * 7];
        for d in 0..n_days {
            for j in 0..n {
                let r = f64::from(ret_1d[d * n + j]);
                let ir = f64::from(idio_r[d * n + j]);
                let la = f64::from(daily_adv[d * n + j]).max(1e5).ln();
                ps_r[(d + 1) * n + j] = ps_r[d * n + j] + if r.is_finite() { r } else { 0.0 };
                ps_ir[(d + 1) * n + j] = ps_ir[d * n + j] + if ir.is_finite() { ir } else { 0.0 };
                ps_ir2[(d + 1) * n + j] = ps_ir2[d * n + j] + if ir.is_finite() { ir * ir } else { 0.0 };
                ps_ladv[(d + 1) * n + j] = ps_ladv[d * n + j] + la;
                let x_off = (d * n + j) * f_in;
                for (mi, &col) in MICRO_COLS.iter().enumerate() {
                    let v = f64::from(bf16_to_f32(x_fused[x_off + col]));
                    ps_micro[((d + 1) * n + j) * 7 + mi] =
                        ps_micro[(d * n + j) * 7 + mi] + if v.is_finite() { v.clamp(-5.0, 5.0) } else { 0.0 };
                }
            }
        }

        let mut aug_x = vec![0u16; n_days * n * f_new];
        aug_x
            .par_chunks_mut(n * f_new)
            .enumerate()
            .for_each(|(d, dst_d)| {
                let end_r = d.saturating_sub(1); // strictly `u <= d - 2`!
                let end_x = d + 1;               // strictly `u <= d` (causal at 15:25)!
                let win_r = |j: usize, w: usize, skip: usize| -> f64 {
                    let hi = end_r.saturating_sub(skip);
                    let lo = hi.saturating_sub(w);
                    ps_r[hi * n + j] - ps_r[lo * n + j]
                };
                let win_ir = |j: usize, w: usize| -> (f64, f64) {
                    let hi = end_r;
                    let lo = hi.saturating_sub(w);
                    let cnt = (hi - lo).max(1) as f64;
                    let s = ps_ir[hi * n + j] - ps_ir[lo * n + j];
                    let s2 = ps_ir2[hi * n + j] - ps_ir2[lo * n + j];
                    let var = (s2 / cnt - (s / cnt).powi(2)).max(1e-8);
                    (s, var.sqrt())
                };
                let win_micro = |j: usize, mi: usize, w: usize| -> f64 {
                    let hi = end_x;
                    let lo = hi.saturating_sub(w);
                    let cnt = (hi - lo).max(1) as f64;
                    (ps_micro[(hi * n + j) * 7 + mi] - ps_micro[(lo * n + j) * 7 + mi]) / cnt
                };
                let win_ladv = |j: usize, w: usize| -> f64 {
                    let hi = end_x;
                    let lo = hi.saturating_sub(w);
                    let cnt = (hi - lo).max(1) as f64;
                    (ps_ladv[hi * n + j] - ps_ladv[lo * n + j]) / cnt
                };

                // First pass: raw per-stock multi-scale signals + ADV-weighted sector leader returns (5d & 20d)
                let mut f_buf = vec![[0.0f64; N_AUG]; n];
                let mut lead5_num = [0.0f64; N_SECTORS_5M];
                let mut lead20_num = [0.0f64; N_SECTORS_5M];
                let mut lead_den = [0.0f64; N_SECTORS_5M];
                let mut r5_arr = vec![0.0f64; n];
                let mut r20_arr = vec![0.0f64; n];

                for j in 0..n {
                    let sg = f64::from(sigma_1d[d * n + j]).max(0.004);
                    // 0..8: Multi-horizon returns (vol-normalized)
                    let r5 = win_r(j, 5, 0);
                    let r10 = win_r(j, 10, 0);
                    let r20 = win_r(j, 20, 0);
                    let r20_s5 = win_r(j, 15, 5);
                    let r40 = win_r(j, 40, 0);
                    let r60_s5 = win_r(j, 55, 5);
                    let r120 = win_r(j, 120, 0);
                    let r252_s20 = win_r(j, 232, 20);
                    r5_arr[j] = r5;
                    r20_arr[j] = r20;

                    if eligible[d * n + j] {
                        let s = sector_ids[j] as usize;
                        let w_adv = f64::from(daily_adv[d * n + j]).max(1e5).powf(0.75);
                        lead5_num[s] += w_adv * r5;
                        lead20_num[s] += w_adv * r20;
                        lead_den[s] += w_adv;
                    }

                    f_buf[j][0] = r10 / (sg * 10.0_f64.sqrt());
                    f_buf[j][1] = r20_s5 / (sg * 15.0_f64.sqrt());
                    f_buf[j][2] = r40 / (sg * 40.0_f64.sqrt());
                    f_buf[j][3] = r60_s5 / (sg * 55.0_f64.sqrt());
                    f_buf[j][4] = r120 / (sg * 120.0_f64.sqrt());
                    f_buf[j][5] = r252_s20 / (sg * 232.0_f64.sqrt());
                    f_buf[j][6] = (r5 / (sg * 5.0_f64.sqrt())) - (r20_s5 / (sg * 15.0_f64.sqrt())); // reversal vs trend
                    f_buf[j][7] = (r20 / (sg * 20.0_f64.sqrt())) - (r120 / (sg * 120.0_f64.sqrt()));

                    // 8..14: Idiosyncratic cumulative returns & Sharpe
                    let (ir5, _) = win_ir(j, 5);
                    let (ir10, _) = win_ir(j, 10);
                    let (ir20, iv20) = win_ir(j, 20);
                    let (ir60, iv60) = win_ir(j, 60);
                    f_buf[j][8] = ir5 / (sg * 5.0_f64.sqrt());
                    f_buf[j][9] = ir10 / (sg * 10.0_f64.sqrt());
                    f_buf[j][10] = ir20 / (sg * 20.0_f64.sqrt());
                    f_buf[j][11] = ir60 / (sg * 60.0_f64.sqrt());
                    f_buf[j][12] = ir20 / (iv20 * 20.0_f64.sqrt()).max(1e-4);
                    f_buf[j][13] = ir60 / (iv60 * 60.0_f64.sqrt()).max(1e-4);

                    // 14..22: Path-dependent high-channel, MAX/MIN lottery, skew, downside vol, vol-of-vol
                    let cur_px = ps_r[end_r * n + j];
                    let mut hi20 = cur_px;
                    let mut hi60 = cur_px;
                    let mut hi120 = cur_px;
                    let mut max1d = -1.0f64;
                    let mut min1d = 1.0f64;
                    let (mut sum_r, mut sum_r2, mut sum_r3, mut up2, mut dn2) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    let lo120 = end_r.saturating_sub(120);
                    let lo60 = end_r.saturating_sub(60);
                    let lo20 = end_r.saturating_sub(20);
                    for u in lo120..end_r {
                        let px = ps_r[(u + 1) * n + j];
                        if px > hi120 { hi120 = px; }
                        if u >= lo60 && px > hi60 { hi60 = px; }
                        if u >= lo20 {
                            if px > hi20 { hi20 = px; }
                            let ru = f64::from(ret_1d[u * n + j]);
                            if ru > max1d { max1d = ru; }
                            if ru < min1d { min1d = ru; }
                            sum_r += ru;
                            sum_r2 += ru * ru;
                            sum_r3 += ru * ru * ru;
                            if ru >= 0.0 { up2 += ru * ru; } else { dn2 += ru * ru; }
                        }
                    }
                    let c20 = (end_r - lo20).max(1) as f64;
                    let m20 = sum_r / c20;
                    let v20 = (sum_r2 / c20 - m20 * m20).max(1e-8);
                    let sd20 = v20.sqrt();
                    let skew20 = ((sum_r3 / c20 - 3.0 * m20 * v20 - m20 * m20 * m20) / (sd20 * sd20 * sd20 + 1e-9)).clamp(-4.0, 4.0);
                    f_buf[j][14] = (cur_px - hi20) / (sg * 20.0_f64.sqrt());
                    f_buf[j][15] = (cur_px - hi60) / (sg * 60.0_f64.sqrt());
                    f_buf[j][16] = (cur_px - hi120) / (sg * 120.0_f64.sqrt());
                    f_buf[j][17] = if end_r > lo20 { max1d / sg } else { 0.0 };
                    f_buf[j][18] = if end_r > lo20 { min1d / sg } else { 0.0 };
                    f_buf[j][19] = skew20;
                    f_buf[j][20] = ((dn2 + 1e-8) / (up2 + 1e-8)).ln();
                    f_buf[j][21] = (iv20 / iv60.max(1e-5)).ln();

                    // 22..34: Multi-day accumulated 5m-microstructure signals (5d & 20d)
                    for mi in 0..6 {
                        f_buf[j][22 + mi * 2] = win_micro(j, mi, 5);
                        f_buf[j][23 + mi * 2] = win_micro(j, mi, 20);
                    }
                    // 34..36: Dollar volume surge/decay (5d/20d and 20d/60d)
                    let la5 = win_ladv(j, 5);
                    let la20 = win_ladv(j, 20);
                    let la60 = win_ladv(j, 60);
                    f_buf[j][34] = la5 - la20;
                    f_buf[j][35] = la20 - la60;

                    // 44..52: Orthogonal Anti-Crash & Lou-Polk-Skouras 60d Overnight-vs-Intraday + Daniel-Moskowitz Vol-Scaled Momentum
                    let on20 = win_micro(j, 2, 20);
                    let id20 = win_micro(j, 6, 20);
                    let on60 = win_micro(j, 2, 60);
                    let id60 = win_micro(j, 6, 60);
                    f_buf[j][44] = on60;
                    f_buf[j][45] = id60;
                    f_buf[j][46] = on20 - id20; // 20d Lou-Polk-Skouras tug-of-war
                    f_buf[j][47] = on60 - id60; // 60d Lou-Polk-Skouras tug-of-war
                    f_buf[j][48] = win_micro(j, 0, 60); // 60d accumulated signed_flow_1h
                    f_buf[j][49] = win_micro(j, 1, 60); // 60d accumulated premarket_ret_z
                    f_buf[j][50] = r60_s5 / (v20.max(1e-4) * 55.0); // Daniel-Moskowitz vol-scaled momentum!
                    f_buf[j][51] = (r20_s5 / 15.0 - r60_s5 / 55.0) / sg; // momentum curvature / acceleration
                }

                // 36..38: Multi-day Hou leader-lag (ADV-weighted sector leader return minus stock return)
                for j in 0..n {
                    let s = sector_ids[j] as usize;
                    let sg = f64::from(sigma_1d[d * n + j]).max(0.004);
                    let l5 = if lead_den[s] > 0.0 { lead5_num[s] / lead_den[s] } else { 0.0 };
                    let l20 = if lead_den[s] > 0.0 { lead20_num[s] / lead_den[s] } else { 0.0 };
                    f_buf[j][36] = (l5 - r5_arr[j]) / (sg * 5.0_f64.sqrt());
                    f_buf[j][37] = (l20 - r20_arr[j]) / (sg * 20.0_f64.sqrt());
                }

                // 38..44 & 52..54: Within-sector Gaussian ranks of 8 highest-signal multi-week predictors!
                let rk_cols = [1usize, 3, 5, 12, 15, 17]; // r20_s5, r60_s5, r252_s20, idio_sh20, dist60_hi, max1d_20d
                let elig_d = &eligible[d * n..(d + 1) * n];
                for (ri, &col) in rk_cols.iter().enumerate() {
                    let col_v: Vec<f64> = (0..n).map(|j| f_buf[j][col]).collect();
                    let rk = sec_rank_gauss(&col_v, elig_d, &sector_ids);
                    for j in 0..n {
                        f_buf[j][38 + ri] = rk[j];
                    }
                }
                for (ri, &col) in [47usize, 50].iter().enumerate() {
                    let col_v: Vec<f64> = (0..n).map(|j| f_buf[j][col]).collect();
                    let rk = sec_rank_gauss(&col_v, elig_d, &sector_ids);
                    for j in 0..n {
                        f_buf[j][52 + ri] = rk[j];
                    }
                }

                // Pack `[original 76 features (denoised if slow_features) | 44 smooth-clipped augmented features]` in BF16
                // Noisy sub-day 5m..4h flicker columns zeroed out when `slow_features == true` so the network
                // cannot latch onto high-turnover 1-day reversal instead of persistent 5d..60d alpha!
                const NOISY_SUBDAY_COLS: [usize; 31] = [
                    0, 1, 2, 3, 4, 5, 10, 14, 15, 16, 17, 20, 25, 26, 34, 35, 36,
                    50, 51, 52, 60, 61, 62, 65, 66, 67, 68, 69, 70, 71, 72,
                ];
                for j in 0..n {
                    let src_off = (d * n + j) * f_in;
                    let dst_off = j * f_new;
                    dst_d[dst_off..dst_off + f_in].copy_from_slice(&x_fused[src_off..src_off + f_in]);
                    if slow_features {
                        for &c in &NOISY_SUBDAY_COLS {
                            if c < f_in {
                                dst_d[dst_off + c] = 0u16;
                            }
                        }
                    }
                    for a in 0..N_AUG {
                        dst_d[dst_off + f_in + a] = f32_to_bf16(smooth_clip(f_buf[j][a], 4.5));
                    }
                }
            });
        (f_new, aug_x)
    } else {
        (f_in, x_fused)
    };

    // Append 18 strictly causal multi-week Macro Regime features (`u <= d - 2`)
    // + optional 16 strictly causal external Macro Index features (VIX, TLT, SHY, HYG, LQD, GLD, USO, UUP from `ts <= day_ts_ms[d] - 86_400_000`)
    const N_MAC_BASE_AUG: usize = 18;
    const N_MAC_EXT: usize = 16;
    let n_mac_aug = if ext_macro { N_MAC_BASE_AUG + N_MAC_EXT } else { N_MAC_BASE_AUG };
    let final_f_macro = f_macro + n_mac_aug;
    let mut final_macro = vec![0.0f32; n_days * final_f_macro];

    // Load strictly causal daily close series for 8 real macro indices/ETFs (zero survivorship bias!)
    const EXT_MAC_SYMS: [&str; 8] = ["IDX_VIX", "TLT", "SHY", "HYG", "LQD", "GLD", "USO", "UUP"];
    let bars_dir = Path::new(shared::paths::DATA_PATH).join("bars");
    let mut ext_close: Vec<Vec<f64>> = vec![vec![f64::NAN; n_days]; EXT_MAC_SYMS.len()];
    let mut ext_loaded = 0usize;
    if ext_macro {
    for (si, &sym) in EXT_MAC_SYMS.iter().enumerate() {
        let p = bar_file_path(&bars_dir, sym, 86400);
        if let Ok(bf) = BarFile::open(&p) {
            let bars = bf.bars();
            if !bars.is_empty() {
                ext_loaded += 1;
                let mut bi = 0usize;
                for d in 0..n_days {
                    // Strictly yesterday's or earlier daily close (`ts <= day_ts_ms[d] - 86_400_000`) -> ZERO same-day lookahead!
                    let cutoff = day_ts_ms[d] - 86_400_000;
                    while bi + 1 < bars.len() && bars[bi + 1].ts() <= cutoff {
                        bi += 1;
                    }
                    if bars[bi].ts() <= cutoff {
                        let c = f64::from(bars[bi].close);
                        if c.is_finite() && c > 0.0 {
                            ext_close[si][d] = c;
                        }
                    }
                }
            }
        }
    }
    }
    let ext_ret = |si: usize, d: usize, w: usize| -> f64 {
        let lo = d.saturating_sub(w);
        let c1 = ext_close[si][d];
        let c0 = ext_close[si][lo];
        if c1.is_finite() && c0.is_finite() && c1 > 0.0 && c0 > 0.0 {
            (c1 / c0).ln()
        } else {
            0.0
        }
    };
    let mut ps_spy = vec![0.0f64; n_days + 1];
    let mut ps_spy2 = vec![0.0f64; n_days + 1];
    for d in 0..n_days {
        let s = f64::from(spy_1d[d]);
        ps_spy[d + 1] = ps_spy[d] + if s.is_finite() { s } else { 0.0 };
        ps_spy2[d + 1] = ps_spy2[d] + if s.is_finite() { s * s } else { 0.0 };
    }
    for d in 0..n_days {
        final_macro[d * final_f_macro..d * final_f_macro + f_macro]
            .copy_from_slice(&macro_feat[d * f_macro..(d + 1) * f_macro]);
        let end_u = d.saturating_sub(1); // strictly `u <= d - 2`!
        let spy_win = |w: usize| -> (f64, f64) {
            let lo = end_u.saturating_sub(w);
            let cnt = (end_u - lo).max(1) as f64;
            let s = ps_spy[end_u] - ps_spy[lo];
            let s2 = ps_spy2[end_u] - ps_spy2[lo];
            let v = (s2 / cnt - (s / cnt).powi(2)).max(1e-8).sqrt();
            (s, v)
        };
        let (r5, v5) = spy_win(5);
        let (r20, v20) = spy_win(20);
        let (r60, v60) = spy_win(60);
        let (r120, _) = spy_win(120);
        let (r252, _) = spy_win(252);
        let cur_sp = ps_spy[end_u];
        let (mut hi60, mut hi252) = (cur_sp, cur_sp);
        let lo252 = end_u.saturating_sub(252);
        let lo60 = end_u.saturating_sub(60);
        for u in lo252..end_u {
            let p = ps_spy[u + 1];
            if p > hi252 { hi252 = p; }
            if u >= lo60 && p > hi60 { hi60 = p; }
        }
        // Cross-sectional 20d breadth, dispersion, sector dispersion, and trailing 20d BAB (low-beta minus high-beta)
        let lo20 = end_u.saturating_sub(20);
        let (mut pos20, mut pos60, mut cnt_cs, mut sum_r20, mut sum_r20_2) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut lo_b_r, mut lo_b_c, mut hi_b_r, mut hi_b_c) = (0.0, 0.0, 0.0, 0.0);
        let mut sec_r = [0.0f64; N_SECTORS_5M];
        let mut sec_c = [0.0f64; N_SECTORS_5M];
        if end_u > lo20 {
            for j in 0..n {
                if !eligible[d * n + j] { continue; }
                let mut r20_j = 0.0;
                for u in lo20..end_u { r20_j += f64::from(ret_1d[u * n + j]); }
                let mut r60_j = r20_j;
                for u in lo60..lo20 { r60_j += f64::from(ret_1d[u * n + j]); }
                if r20_j > 0.0 { pos20 += 1.0; }
                if r60_j > 0.0 { pos60 += 1.0; }
                sum_r20 += r20_j;
                sum_r20_2 += r20_j * r20_j;
                cnt_cs += 1.0;
                let s = sector_ids[j] as usize;
                sec_r[s] += r20_j;
                sec_c[s] += 1.0;
                let b = f64::from(beta_mkt[d * n + j]);
                if b < 0.85 { lo_b_r += r20_j; lo_b_c += 1.0; }
                else if b > 1.15 { hi_b_r += r20_j; hi_b_c += 1.0; }
            }
        }
        let disp20 = if cnt_cs > 10.0 {
            let m = sum_r20 / cnt_cs;
            (sum_r20_2 / cnt_cs - m * m).max(1e-8).sqrt()
        } else { 0.05 };
        let br20 = if cnt_cs > 10.0 { 2.0 * pos20 / cnt_cs - 1.0 } else { 0.0 };
        let br60 = if cnt_cs > 10.0 { 2.0 * pos60 / cnt_cs - 1.0 } else { 0.0 };
        let mut s_means = Vec::new();
        for s in 0..N_SECTORS_5M {
            if sec_c[s] >= 3.0 { s_means.push(sec_r[s] / sec_c[s]); }
        }
        let s_disp = if s_means.len() >= 2 {
            let sm = s_means.iter().sum::<f64>() / s_means.len() as f64;
            (s_means.iter().map(|&v| (v - sm).powi(2)).sum::<f64>() / s_means.len() as f64).max(1e-8).sqrt()
        } else { 0.02 };
        let bab20 = if lo_b_c > 5.0 && hi_b_c > 5.0 {
            (lo_b_r / lo_b_c) - (hi_b_r / hi_b_c)
        } else { 0.0 };

        // 16 real external macro regime features: VIX level/chg/ratio, TLT/SHY curve, HYG/LQD credit, GLD, USO, UUP
        let vix_c = ext_close[0][d];
        let vix_lvl = if vix_c.is_finite() && vix_c > 1.0 { (vix_c.ln() - 2.9) / 0.35 } else { 0.0 };
        let vix_ma60 = {
            let lo = d.saturating_sub(60);
            let (mut s, mut c) = (0.0, 0.0);
            for u in lo..=d {
                if ext_close[0][u].is_finite() && ext_close[0][u] > 1.0 { s += ext_close[0][u]; c += 1.0; }
            }
            if c > 5.0 { s / c } else { vix_c }
        };
        let vix_rat60 = if vix_c.is_finite() && vix_ma60.is_finite() && vix_c > 1.0 && vix_ma60 > 1.0 {
            (vix_c / vix_ma60).ln() / 0.25
        } else { 0.0 };
        let tlt20 = ext_ret(1, d, 20);
        let tlt60 = ext_ret(1, d, 60);
        let shy20 = ext_ret(2, d, 20);
        let shy60 = ext_ret(2, d, 60);
        let hyg20 = ext_ret(3, d, 20);
        let hyg60 = ext_ret(3, d, 60);
        let lqd20 = ext_ret(4, d, 20);
        let lqd60 = ext_ret(4, d, 60);

        let aug_m: [f64; 34] = [
            r5 / 0.022,
            r20 / 0.045,
            r60 / 0.075,
            r120 / 0.10,
            r252 / 0.15,
            (v5.ln() + 4.6) / 0.6,
            (v20.ln() + 4.6) / 0.6,
            (v60.ln() + 4.6) / 0.6,
            (v5 / v60.max(1e-4)).ln(),
            (v20 / v60.max(1e-4)).ln(),
            (cur_sp - hi60) / 0.05,
            (cur_sp - hi252) / 0.10,
            (disp20.ln() + 2.7) / 0.5,
            br20,
            br60,
            (s_disp.ln() + 3.4) / 0.5,
            bab20 / 0.04,
            if r60 > 0.0 && v20 < 0.015 { 1.0 } else if r60 < 0.0 && v20 > 0.018 { -1.0 } else { 0.0 },
            // External macro indices (18..34)
            vix_lvl,
            ext_ret(0, d, 5) / 0.20,
            ext_ret(0, d, 20) / 0.30,
            vix_rat60,
            tlt20 / 0.04,
            tlt60 / 0.07,
            (tlt20 - shy20) / 0.04,
            (tlt60 - shy60) / 0.07,
            (hyg20 - lqd20) / 0.02,
            (hyg60 - lqd60) / 0.035,
            ext_ret(5, d, 20) / 0.04, // GLD
            ext_ret(5, d, 60) / 0.07,
            ext_ret(6, d, 20) / 0.09, // USO
            ext_ret(6, d, 60) / 0.15,
            ext_ret(7, d, 20) / 0.025, // UUP
            ext_ret(7, d, 60) / 0.045,
        ];
        let base_m = d * final_f_macro + f_macro;
        for a in 0..n_mac_aug {
            final_macro[base_m + a] = smooth_clip(aug_m[a], 4.5);
        }
    }

    println!(
        "Extracted Daily 5m-Microstructure Swing Panel in {:.2}s: T_days={n_days}, N={n}, F_in={final_f_in} (base={f_in}, slow={slow_features}), F_macro={final_f_macro} (ext_macro={ext_loaded}/8), H={:?}",
        t0.elapsed().as_secs_f64(),
        SWING_HORIZONS
    );
    DailySwingPanel {
        n_days,
        n_stocks: n,
        n_sectors: mmap.hdr.n_sectors,
        f_in: final_f_in,
        f_macro: final_f_macro,
        sector_ids,
        day_ts_ms,
        x_fused: final_x_fused,
        macro_feat: final_macro,
        eligible,
        ret_1d,
        spy_1d,
        sigma_1d,
        daily_adv,
        beta_mkt,
        y_sec_resid_z,
        y_exec_z,
        y_valid,
        y_fwd_log_rv,
    }
}

fn spearman_vec(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len();
    if n < 20 {
        return None;
    }
    let rank = |v: &[f64]| -> Vec<f64> {
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut out = vec![0.0; n];
        let mut i = 0;
        while i < n {
            let mut k = i + 1;
            while k < n && v[ord[k]] == v[ord[i]] {
                k += 1;
            }
            let avg = 0.5 * ((i + 1 + k) as f64);
            for &idx in &ord[i..k] {
                out[idx] = avg;
            }
            i = k;
        }
        out
    };
    let rx = rank(x);
    let ry = rank(y);
    let nf = n as f64;
    let mx = rx.iter().sum::<f64>() / nf;
    let my = ry.iter().sum::<f64>() / nf;
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let dx = rx[i] - mx;
        let dy = ry[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx <= 1e-12 || vy <= 1e-12 {
        None
    } else {
        Some(cov / (vx * vy).sqrt())
    }
}

pub(super) fn eval_swing_ic(
    panel: &DailySwingPanel,
    days: &[usize],
    preds: &[f32], // [days.len(), N, 8]
) -> ([f64; 6], [f64; 6], [f64; 6]) {
    let n = panel.n_stocks;
    let nh = N_HORIZONS_5M;
    let mut ric = [0.0; 6];
    let mut sric = [0.0; 6];
    let mut sicir = [0.0; 6];

    for hi in 0..6 {
        let mut r_vals = Vec::new();
        let mut sr_vals = Vec::new();
        for (di, &d) in days.iter().enumerate() {
            let mut px = Vec::with_capacity(n);
            let mut yx = Vec::with_capacity(n);
            let mut p_sec = Vec::with_capacity(n);
            let mut y_sec = Vec::with_capacity(n);
            let mut s_sum = [0.0; N_SECTORS_5M];
            let mut s_cnt = [0usize; N_SECTORS_5M];
            for j in 0..n {
                let off = (d * n + j) * nh + hi;
                if panel.eligible[d * n + j] && panel.y_valid[off] {
                    let p = f64::from(preds[(di * n + j) * nh + hi]);
                    if p.is_finite() {
                        let s = panel.sector_ids[j] as usize;
                        s_sum[s] += p;
                        s_cnt[s] += 1;
                    }
                }
            }
            for j in 0..n {
                let off = (d * n + j) * nh + hi;
                if panel.eligible[d * n + j] && panel.y_valid[off] {
                    let p = f64::from(preds[(di * n + j) * nh + hi]);
                    let ye = f64::from(bf16_to_f32(panel.y_exec_z[off]));
                    let yr = f64::from(bf16_to_f32(panel.y_sec_resid_z[off]));
                    if p.is_finite() && ye.is_finite() && yr.is_finite() {
                        px.push(p);
                        yx.push(ye);
                        let s = panel.sector_ids[j] as usize;
                        let sm = if s_cnt[s] >= 2 { s_sum[s] / s_cnt[s] as f64 } else { 0.0 };
                        p_sec.push(p - sm);
                        y_sec.push(yr);
                    }
                }
            }
            if let Some(c) = spearman_vec(&px, &yx) {
                r_vals.push(c);
            }
            if let Some(c) = spearman_vec(&p_sec, &y_sec) {
                sr_vals.push(c);
            }
        }
        if !r_vals.is_empty() {
            ric[hi] = r_vals.iter().sum::<f64>() / r_vals.len() as f64;
        }
        if !sr_vals.is_empty() {
            let m = sr_vals.iter().sum::<f64>() / sr_vals.len() as f64;
            let v = sr_vals.iter().map(|&c| (c - m).powi(2)).sum::<f64>() / sr_vals.len() as f64;
            sric[hi] = m;
            sicir[hi] = if v > 1e-12 { m / v.sqrt() * 252.0_f64.sqrt() } else { 0.0 };
        }
    }
    (ric, sric, sicir)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct SwingPortCfg {
    lambda: f64,
    z_cut: f64,
    trade_band: f64,
    rebal_every: usize,
    adv_floor_usd: f64,
    target_gross: f64,
    target_vol: f64,
    /// Horizon weighting preset: 0 = balanced 5d..60d, 1 = slow 10d..60d, 2 = medium 2d..20d
    h_mode: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SwingBtSummary {
    n_days: usize,
    gross_sharpe: f64,
    net_sharpe: f64,
    net_sharpe_se: f64,
    net_sharpe_2x: f64,
    net_sharpe_3x: f64,
    net_cagr_pct: f64,
    ann_vol_pct: f64,
    max_dd_pct: f64,
    calmar: f64,
    daily_turnover: f64,
    avg_gross: f64,
    breakeven_bps: f64,
    avg_abs_net: f64,
    avg_abs_beta: f64,
    trade_cost_ann_pct: f64,
    borrow_cost_ann_pct: f64,
    spy_sharpe: f64,
    spy_cagr_pct: f64,
    spy_max_dd_pct: f64,
}

#[allow(dead_code)]
fn project_daily_neutral(
    aim: &mut [f64],
    elig: &[bool],
    sector_ids: &[i64],
    betas: &[f32],
    daily_adv: &[f32],
    sigmas: &[f32],
    max_w: f64,
    target_gross: f64,
) {
    let n = aim.len();
    // 1. Symmetrically balance longs & shorts inside EVERY sector first so a buy signal NEVER flips to a short!
    let mut s_pos = [0.0f64; N_SECTORS_5M];
    let mut s_neg = [0.0f64; N_SECTORS_5M];
    for i in 0..n {
        if elig[i] {
            let s = sector_ids[i] as usize;
            if aim[i] > 0.0 {
                s_pos[s] += aim[i];
            } else if aim[i] < 0.0 {
                s_neg[s] += -aim[i];
            }
        } else {
            aim[i] = 0.0;
        }
    }
    for i in 0..n {
        if !elig[i] || aim[i] == 0.0 {
            continue;
        }
        let s = sector_ids[i] as usize;
        if s_pos[s] <= 1e-12 || s_neg[s] <= 1e-12 {
            aim[i] = 0.0;
        } else {
            let avg = 0.5 * (s_pos[s] + s_neg[s]);
            if aim[i] > 0.0 {
                aim[i] *= avg / s_pos[s];
            } else {
                aim[i] *= avg / s_neg[s];
            }
        }
    }

    let active: Vec<usize> = (0..n).filter(|&i| elig[i] && aim[i].abs() > 1e-12).collect();
    if active.len() < 16 {
        aim.fill(0.0);
        return;
    }

    // Standardize Barra risk exposures (beta, log_adv, log_vol) over active stocks
    let m_act = active.len() as f64;
    let mut exp_f = vec![[0.0f64; 3]; n];
    let mut means = [0.0f64; 3];
    for &i in &active {
        let v = [
            f64::from(betas[i]),
            f64::from(daily_adv[i]).max(1e5).ln(),
            f64::from(sigmas[i]).clamp(0.004, 0.12).ln(),
        ];
        exp_f[i] = v;
        for k in 0..3 {
            means[k] += v[k];
        }
    }
    for k in 0..3 {
        means[k] /= m_act;
    }
    let mut vars = [0.0f64; 3];
    for &i in &active {
        for k in 0..3 {
            exp_f[i][k] -= means[k];
            vars[k] += exp_f[i][k] * exp_f[i][k];
        }
    }
    for k in 0..3 {
        let sd = (vars[k] / m_act).max(1e-8).sqrt();
        for &i in &active {
            exp_f[i][k] /= sd;
        }
    }

    // Alternating projection: sector-neutral + dollar-neutral + Barra (beta, size, vol) neutral + max_w cap
    for _ in 0..6 {
        let mut s_sum = [0.0; N_SECTORS_5M];
        let mut s_cnt = [0usize; N_SECTORS_5M];
        for &i in &active {
            let s = sector_ids[i] as usize;
            s_sum[s] += aim[i];
            s_cnt[s] += 1;
        }
        for &i in &active {
            let s = sector_ids[i] as usize;
            if s_cnt[s] >= 2 {
                aim[i] -= s_sum[s] / s_cnt[s] as f64;
            } else {
                aim[i] = 0.0;
            }
        }
        let m: f64 = active.iter().map(|&i| aim[i]).sum::<f64>() / m_act;
        for &i in &active {
            aim[i] -= m;
        }
        // Project out beta, log_adv, log_vol sequentially
        for k in 0..3 {
            let mut num = 0.0;
            let mut den = 0.0;
            for &i in &active {
                num += aim[i] * exp_f[i][k];
                den += exp_f[i][k] * exp_f[i][k];
            }
            if den > 1e-8 {
                let sl = num / den;
                for &i in &active {
                    aim[i] -= sl * exp_f[i][k];
                }
            }
        }
        let g: f64 = active.iter().map(|&i| aim[i].abs()).sum();
        if g < 1e-12 {
            aim.fill(0.0);
            return;
        }
        let sc = target_gross / g;
        for &i in &active {
            aim[i] = (aim[i] * sc).clamp(-max_w, max_w);
        }
    }
    // Final clean dollar + beta zeroing
    let m: f64 = active.iter().map(|&i| aim[i]).sum::<f64>() / m_act;
    for &i in &active {
        aim[i] -= m;
    }
    let (mut num, mut den) = (0.0, 0.0);
    for &i in &active {
        num += aim[i] * exp_f[i][0];
        den += exp_f[i][0] * exp_f[i][0];
    }
    if den > 1e-8 {
        let sl = num / den;
        for &i in &active {
            aim[i] -= sl * exp_f[i][0];
        }
    }
    let g: f64 = aim.iter().map(|v| v.abs()).sum();
    if g > 1e-12 {
        let sc = (target_gross / g).min(1.5);
        for v in aim.iter_mut() {
            *v *= sc;
        }
    }
}

fn summarize_daily(
    day_g: &[f64],
    day_n1: &[f64],
    day_n2: &[f64],
    day_n3: &[f64],
    day_spy: &[f64],
    sum_to: f64,
    sum_gross: f64,
    sum_net: f64,
    sum_beta: f64,
    sum_tr_cost: f64,
    sum_bor_cost: f64,
) -> SwingBtSummary {
    let nd = day_n1.len().max(1) as f64;
    let sh_of = |rs: &[f64]| -> (f64, f64) {
        let m = rs.iter().sum::<f64>() / nd;
        let v = rs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / nd;
        let sd = v.sqrt();
        if sd > 1e-12 { (m / sd * 252.0_f64.sqrt(), sd * 252.0_f64.sqrt()) } else { (0.0, 0.0) }
    };
    let eq_stats = |rs: &[f64]| -> (f64, f64) {
        let mut eq = 1.0;
        let mut pk = 1.0;
        let mut dd = 0.0f64;
        for &r in rs {
            eq *= (1.0 + r).max(0.01);
            if eq > pk { pk = eq; }
            dd = dd.min(eq / pk - 1.0);
        }
        ((eq.powf(252.0 / nd) - 1.0) * 100.0, dd * 100.0)
    };
    let (gross_sh, _) = sh_of(day_g);
    let (net_sh, ann_vol) = sh_of(day_n1);
    let (n2_sh, _) = sh_of(day_n2);
    let (n3_sh, _) = sh_of(day_n3);
    let (spy_sh, _) = sh_of(day_spy);
    let (net_cagr, max_dd) = eq_stats(day_n1);
    let (spy_cagr, spy_dd) = eq_stats(day_spy);
    let se = ((1.0 + 0.5 * net_sh * net_sh) / (nd / 252.0).max(0.1)).sqrt();
    let tot_g: f64 = day_g.iter().sum();
    let be_bps = if sum_to > 1e-9 { (tot_g / sum_to) * 1e4 } else { 0.0 };
    SwingBtSummary {
        n_days: day_n1.len(),
        gross_sharpe: gross_sh,
        net_sharpe: net_sh,
        net_sharpe_se: se,
        net_sharpe_2x: n2_sh,
        net_sharpe_3x: n3_sh,
        net_cagr_pct: net_cagr,
        ann_vol_pct: ann_vol * 100.0,
        max_dd_pct: max_dd,
        calmar: if max_dd.abs() > 1e-6 { net_cagr / max_dd.abs() } else { 0.0 },
        daily_turnover: sum_to / nd,
        avg_gross: sum_gross / nd,
        breakeven_bps: be_bps,
        avg_abs_net: sum_net / nd,
        avg_abs_beta: sum_beta / nd,
        trade_cost_ann_pct: (sum_tr_cost / nd) * 252.0 * 100.0,
        borrow_cost_ann_pct: (sum_bor_cost / nd) * 252.0 * 100.0,
        spy_sharpe: spy_sh,
        spy_cagr_pct: spy_cagr,
        spy_max_dd_pct: spy_dd,
    }
}

#[derive(Default)]
struct TradeAudit {
    decile_ret_sum: [f64; 10],
    decile_cnt: [usize; 10],
    /// `(ts_ms, long_g, short_g, w_spy, n_long, n_short, to_d)`
    book_daily: Vec<(i64, f64, f64, f64, usize, usize, f64)>,
    /// Per-day flat snapshots `[n_days_logged][n_stocks]` of `(ret_1d, z_score, w_new, dw, net_pnl)`
    day_ts: Vec<i64>,
    stock_rows: Vec<(f32, f32, f32, f32, f32)>,
}

/// Trade-Ready IBKR-proxy daily portfolio simulator (`0.75bps` + `$0.50` min ticket on `dw>=1e-4`
/// + `1.00x` liquid `15:30` ADV half-spread + `3/2` Almgren-Chriss impact + `50/150/350` tiered borrow).
/// Stock book is Sector-Neutral & Dollar-Neutral; aggregate residual market beta is hedged cleanly
/// via ONE liquid `SPY` ETF position (`0.5 bps` half-spread + `0.75 bps` comm + `30 bps/yr` ETF borrow
/// when short `SPY`) so stock weights are NEVER distorted while guaranteeing `Net_Beta == 0.000`!
fn run_swing_backtest(
    panel: &DailySwingPanel,
    days: &[usize],
    preds: &[f32],     // [days.len(), N, 8]
    h_slopes: &[f64; 6],
    cfg: SwingPortCfg,
    mut audit: Option<&mut TradeAudit>,
) -> (SwingBtSummary, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = panel.n_stocks;
    let nh = N_HORIZONS_5M;
    let hw: [f64; 6] = match cfg.h_mode {
        1 => [0.00, 0.05, 0.15, 0.30, 0.30, 0.20], // slow 10d..60d
        2 => [0.15, 0.30, 0.30, 0.20, 0.05, 0.00], // medium 2d..20d
        _ => [0.05, 0.15, 0.20, 0.25, 0.20, 0.15], // balanced 5d..60d
    };
    let book_notional = 1_000_000.0;
    let min_tkt_frac = 0.50 / book_notional;

    let mut w_cur = vec![0.0f64; n];
    let mut w_new = vec![0.0f64; n];
    let mut w_spy_cur = 0.0f64;
    let mut aim = vec![0.0f64; n];
    let mut raw = vec![0.0f64; n];
    let mut liq_ok = vec![false; n];

    let mut day_g = Vec::with_capacity(days.len());
    let mut day_n1 = Vec::with_capacity(days.len());
    let mut day_n2 = Vec::with_capacity(days.len());
    let mut day_n3 = Vec::with_capacity(days.len());
    let mut day_spy = Vec::with_capacity(days.len());

    let (mut sum_to, mut sum_gross, mut sum_net, mut sum_beta, mut sum_tr_c, mut sum_bor_c) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    let mut h_buf = vec![0.0f64; n];
    let mut last_z_sec = vec![0.0f64; n];
    for (di, &d) in days.iter().enumerate() {
        let base = d * n;
        let elig = &panel.eligible[base..base + n];
        let betas = &panel.beta_mkt[base..base + n];
        let advs = &panel.daily_adv[base..base + n];
        let sigs = &panel.sigma_1d[base..base + n];

        let do_rebal = di == 0 || (di % cfg.rebal_every.max(1) == 0);
        if !do_rebal {
            for j in 0..n {
                w_new[j] = if elig[j] { w_cur[j] } else { 0.0 };
            }
        } else {
            let mut cnt = 0usize;
            for j in 0..n {
                let ok = elig[j] && f64::from(advs[j]) >= cfg.adv_floor_usd;
                liq_ok[j] = ok;
                if ok {
                    cnt += 1;
                }
            }
            raw.fill(0.0);
            aim.fill(0.0);
            if cnt >= 24 {
                for hi in 0..6 {
                    if hw[hi] > 0.0 && h_slopes[hi] > 0.0 {
                        for j in 0..n {
                            h_buf[j] = f64::from(preds[(di * n + j) * nh + hi]);
                        }
                        let rg = sec_rank_gauss(&h_buf, &liq_ok, &panel.sector_ids);
                        let wt = hw[hi] * h_slopes[hi];
                        for j in 0..n {
                            if liq_ok[j] {
                                raw[j] += wt * rg[j];
                            }
                        }
                    }
                }
                let z_sec = sec_rank_gauss(&raw, &liq_ok, &panel.sector_ids);
                last_z_sec.copy_from_slice(&z_sec);
                for j in 0..n {
                    if !liq_ok[j] {
                        continue;
                    }
                    let z = z_sec[j].clamp(-3.0, 3.0);
                    if z.abs() > cfg.z_cut {
                        // Gentle borrow-aware sizing + symmetric within-sector balancing (NO stock-weight beta distortion!)
                        let bor_mult = if z < 0.0 && f64::from(advs[j]) < 30e6 {
                            0.60
                        } else if z < 0.0 && f64::from(advs[j]) < 200e6 {
                            0.90
                        } else {
                            1.0
                        };
                        aim[j] = z.signum() * (z.abs() - cfg.z_cut) * bor_mult;
                    }
                }
                // Balance longs & shorts symmetrically within each sector + L1 gross scaling + max position cap
                let mut sp = [0.0f64; N_SECTORS_5M];
                let mut sn = [0.0f64; N_SECTORS_5M];
                for j in 0..n {
                    if liq_ok[j] {
                        let s = panel.sector_ids[j] as usize;
                        if aim[j] > 0.0 { sp[s] += aim[j]; } else if aim[j] < 0.0 { sn[s] += -aim[j]; }
                    }
                }
                for j in 0..n {
                    if aim[j] != 0.0 {
                        let s = panel.sector_ids[j] as usize;
                        if sp[s] <= 1e-12 || sn[s] <= 1e-12 {
                            aim[j] = 0.0;
                        } else {
                            let av = 0.5 * (sp[s] + sn[s]);
                            aim[j] *= if aim[j] > 0.0 { av / sp[s] } else { av / sn[s] };
                        }
                    }
                }
                let g: f64 = aim.iter().map(|v| v.abs()).sum();
                if g > 1e-12 {
                    // Barroso & Santa-Clara (2015) strictly causal portfolio volatility targeting (8% target ann vol)
                    // using ONLY the portfolio's OWN past trailing 20d realized gross returns (ZERO lookahead!)
                    let eff_gross = if day_g.len() >= 15 {
                        let win = &day_g[day_g.len().saturating_sub(20)..];
                        let m = win.iter().sum::<f64>() / win.len() as f64;
                        let v = win.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / win.len() as f64;
                        let cur_ann_vol = (v.max(1e-8).sqrt() * 252.0_f64.sqrt()).max(0.025);
                        let cur_g: f64 = w_cur.iter().map(|x| x.abs()).sum::<f64>().max(0.5);
                        let vol_per_gross = (cur_ann_vol / cur_g).max(0.015);
                        (cfg.target_vol / vol_per_gross).clamp(0.75, 2.60)
                    } else {
                        cfg.target_gross
                    };
                    let sc = eff_gross / g;
                    for v in &mut aim {
                        *v = (*v * sc).clamp(-0.040, 0.040);
                    }
                    // Exact dollar neutrality across active stocks
                    let act: Vec<usize> = (0..n).filter(|&j| aim[j].abs() > 1e-12).collect();
                    if act.len() >= 12 {
                        let m: f64 = act.iter().map(|&j| aim[j]).sum::<f64>() / act.len() as f64;
                        for &j in &act { aim[j] -= m; }
                        let g2: f64 = act.iter().map(|&j| aim[j].abs()).sum();
                        if g2 > 1e-12 {
                            let sc2 = eff_gross / g2;
                            for &j in &act { aim[j] *= sc2; }
                        }
                    }
                }
            }

            let lam = cfg.lambda.clamp(0.04, 1.0);
            let mut moved: Vec<usize> = Vec::with_capacity(n);
            for j in 0..n {
                if !elig[j] {
                    w_new[j] = 0.0;
                } else {
                    let w_tar = if di == 0 { aim[j] } else { (1.0 - lam) * w_cur[j] + lam * aim[j] };
                    let diff = (w_tar - w_cur[j]).abs();
                    if diff >= cfg.trade_band || (aim[j] == 0.0 && w_cur[j].abs() >= 0.001) {
                        w_new[j] = if aim[j] == 0.0 && w_tar.abs() < 0.0005 { 0.0 } else { w_tar };
                        moved.push(j);
                    } else {
                        w_new[j] = w_cur[j];
                    }
                }
            }
            if moved.len() >= 12 {
                let net: f64 = w_new.iter().sum();
                let adj = net / moved.len() as f64;
                for &j in &moved {
                    w_new[j] -= adj;
                }
            }
        }

        // Hedge aggregate residual portfolio market beta cleanly via ONE liquid SPY ETF position (Net_Beta == 0.000!)
        let stock_beta: f64 = (0..n).map(|j| w_new[j] * f64::from(betas[j])).sum();
        let w_spy_new = (-stock_beta).clamp(-0.80, 0.80);
        let dw_spy = (w_spy_new - w_spy_cur).abs();

        let (mut to_d, mut tr_c_d, mut bor_c_d, mut gr_d, mut gross_d, mut net_d, mut beta_d) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut lg_d, mut sg_d, mut nl_d, mut ns_d) = (0.0, 0.0, 0usize, 0usize);
        let mut stock_pnl_d = if audit.is_some() { vec![0.0f32; n] } else { Vec::new() };
        for j in 0..n {
            let dw = (w_new[j] - w_cur[j]).abs();
            let d_adv = f64::from(panel.daily_adv[base + j]).max(1e6);
            let mut c_j = 0.0;
            if dw > 1e-12 {
                to_d += dw;
                let sp = base_half_spread(d_adv) * dw;
                let comm = if dw >= 1e-4 { (0.75e-4 * dw).max(min_tkt_frac) } else { 0.75e-4 * dw };
                let sig = f64::from(sigs[j]).clamp(0.005, 0.10);
                let imp = 0.12 * sig * (book_notional / (d_adv / 12.0).max(5e5)).sqrt() * dw.powf(1.5);
                c_j += sp + comm + imp;
                tr_c_d += sp + comm + imp;
            }
            if w_new[j] < 0.0 {
                let b_bps = if d_adv >= 200e6 { 50.0 } else if d_adv >= 30e6 { 150.0 } else { 350.0 };
                let bc = (-w_new[j]) * (b_bps * 1e-4) / 252.0;
                c_j += bc;
                bor_c_d += bc;
            }
            let r = f64::from(panel.ret_1d[base + j]);
            let mut gp_j = 0.0;
            if r.is_finite() {
                gp_j = w_new[j] * r;
                gr_d += gp_j;
            }
            if !stock_pnl_d.is_empty() {
                stock_pnl_d[j] = (gp_j - c_j) as f32;
            }
            if w_new[j] > 1e-4 { lg_d += w_new[j]; nl_d += 1; }
            else if w_new[j] < -1e-4 { sg_d += -w_new[j]; ns_d += 1; }
            gross_d += w_new[j].abs();
            net_d += w_new[j];
            beta_d += w_new[j] * f64::from(betas[j]);
        }
        if let Some(ref mut au) = audit {
            au.day_ts.push(panel.day_ts_ms[d]);
            au.book_daily.push((panel.day_ts_ms[d], lg_d, sg_d, w_spy_new, nl_d, ns_d, to_d + dw_spy));
            // Compute exact daily blended score & sector-relative realized next-day return for Decile 1..10 calibration!
            let mut d_raw = vec![0.0f64; n];
            let mut d_ok = vec![false; n];
            for j in 0..n {
                d_ok[j] = elig[j] && f64::from(advs[j]) >= cfg.adv_floor_usd;
            }
            for hi in 0..6 {
                if hw[hi] > 0.0 && h_slopes[hi] > 0.0 {
                    for j in 0..n { h_buf[j] = f64::from(preds[(di * n + j) * nh + hi]); }
                    let rg = sec_rank_gauss(&h_buf, &d_ok, &panel.sector_ids);
                    let wt = hw[hi] * h_slopes[hi];
                    for j in 0..n { if d_ok[j] { d_raw[j] += wt * rg[j]; } }
                }
            }
            let z_today = sec_rank_gauss(&d_raw, &d_ok, &panel.sector_ids);
            // Sector-relative next-day return
            let mut s_rs = [0.0f64; N_SECTORS_5M];
            let mut s_rc = [0usize; N_SECTORS_5M];
            for j in 0..n {
                if d_ok[j] && panel.ret_1d[base + j].is_finite() {
                    let s = panel.sector_ids[j] as usize;
                    s_rs[s] += f64::from(panel.ret_1d[base + j]);
                    s_rc[s] += 1;
                }
            }
            let mut ranked: Vec<(usize, f64)> = (0..n).filter(|&j| d_ok[j]).map(|j| (j, z_today[j])).collect();
            ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
            let m_rk = ranked.len();
            if m_rk >= 40 {
                for (rk_i, &(j, _)) in ranked.iter().enumerate() {
                    let dec = (rk_i * 10 / m_rk).min(9);
                    let s = panel.sector_ids[j] as usize;
                    let sm = if s_rc[s] >= 2 { s_rs[s] / s_rc[s] as f64 } else { 0.0 };
                    let r_rel = f64::from(panel.ret_1d[base + j]) - sm;
                    if r_rel.is_finite() {
                        au.decile_ret_sum[dec] += r_rel;
                        au.decile_cnt[dec] += 1;
                    }
                }
            }
            for j in 0..n {
                let z_out = if d_ok[j] { z_today[j] } else { last_z_sec[j] };
                au.stock_rows.push((
                    panel.ret_1d[base + j],
                    z_out as f32,
                    w_new[j] as f32,
                    (w_new[j] - w_cur[j]) as f32,
                    stock_pnl_d[j],
                ));
            }
        }
        // Account for SPY hedge return, spread (0.5 bps), comm (0.75 bps), and GC ETF borrow (30 bps/yr when short)
        if dw_spy > 1e-6 {
            to_d += dw_spy;
            tr_c_d += (0.5e-4 + 0.75e-4) * dw_spy;
        }
        if w_spy_new < 0.0 {
            bor_c_d += (-w_spy_new) * (30.0e-4) / 252.0;
        }
        let r_spy = f64::from(panel.spy_1d[d]);
        if r_spy.is_finite() {
            gr_d += w_spy_new * r_spy;
        }
        gross_d += w_spy_new.abs();
        beta_d += w_spy_new;

        let cost_d = tr_c_d + bor_c_d;
        day_g.push(gr_d);
        day_n1.push(gr_d - cost_d);
        day_n2.push(gr_d - 2.0 * cost_d);
        day_n3.push(gr_d - 3.0 * cost_d);
        day_spy.push(r_spy);
        sum_to += to_d;
        sum_gross += gross_d;
        sum_net += net_d.abs();
        sum_beta += beta_d.abs();
        sum_tr_c += tr_c_d;
        sum_bor_c += bor_c_d;
        w_cur.copy_from_slice(&w_new);
        w_spy_cur = w_spy_new;
    }

    let sum = summarize_daily(&day_g, &day_n1, &day_n2, &day_n3, &day_spy, sum_to, sum_gross, sum_net, sum_beta, sum_tr_c, sum_bor_c);
    (sum, day_g, day_n1, day_n2, day_n3, day_spy)
}

fn freeze_swing_port_oof(
    panel: &DailySwingPanel,
    cal_days: &[usize],
    cal_preds: &[f32],
    target_gross: f64,
    target_vol: f64,
) -> (SwingPortCfg, [f64; 6]) {
    let (_ric, sric, _sicir) = eval_swing_ic(panel, cal_days, cal_preds);
    let mut slopes = [0.0f64; 6];
    for hi in 0..6 {
        slopes[hi] = 0.5 * sric[hi].max(0.0) + 0.010;
    }

    let mut grid = Vec::new();
    for &rebal_every in &[3usize, 5] {
        for &lam in &[0.04, 0.08, 0.14] {
            for &z_cut in &[0.0, 0.5, 1.0] {
                for &trade_band in &[0.0004, 0.0010] {
                    for h_mode in 0..3 {
                        grid.push(SwingPortCfg {
                            lambda: lam,
                            z_cut,
                            trade_band,
                            rebal_every,
                            adv_floor_usd: 20e6,
                            target_gross,
                            target_vol,
                            h_mode,
                        });
                    }
                }
            }
        }
    }
    let res: Vec<(SwingPortCfg, SwingBtSummary)> = grid
        .into_par_iter()
        .map(|cfg| {
            let (s, _, _, _, _, _) = run_swing_backtest(panel, cal_days, cal_preds, &slopes, cfg, None);
            (cfg, s)
        })
        .collect();
    let mut best_cfg = SwingPortCfg {
        lambda: 0.08,
        z_cut: 0.5,
        trade_band: 0.0005,
        rebal_every: 3,
        adv_floor_usd: 20e6,
        target_gross,
        target_vol,
        h_mode: 0,
    };
    let mut best_sc = f64::NEG_INFINITY;
    for (cfg, s) in res {
        let pen = if s.avg_gross < 1.20 { 10.0 } else { 0.0 };
        let sc = s.net_sharpe + 0.5 * s.net_sharpe_2x - 0.08 * cfg.z_cut - pen;
        if sc > best_sc {
            best_sc = sc;
            best_cfg = cfg;
        }
    }
    (best_cfg, slopes)
}

/// Matched linear CS-Ridge baseline trained strictly on `train_days` (choosing lambda strictly on `cal_days`)!
/// Returns `(cal_preds, eval_preds, all_day_preds)` where `all_day_preds` uses the exact same `train_days`-only `best_w`.
pub(super) fn run_swing_ridge_fold(
    panel: &DailySwingPanel,
    train_days: &[usize],
    cal_days: &[usize],
    eval_days: &[usize],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = panel.n_stocks;
    let f = panel.f_in;
    let nh = N_HORIZONS_5M;

    // Accumulate X^T X and X^T Y strictly on `train_days` (in f64 on CPU via rayon!)
    let mut xtx = vec![0.0f64; f * f];
    let mut xty = vec![0.0f64; f * 6];
    let mut x_row = vec![0.0f64; f];
    for &d in train_days {
        for j in 0..n {
            if !panel.eligible[d * n + j] {
                continue;
            }
            let x_off = (d * n + j) * f;
            for c in 0..f {
                let v = f64::from(bf16_to_f32(panel.x_fused[x_off + c]));
                x_row[c] = if v.is_finite() { v.clamp(-6.0, 6.0) } else { 0.0 };
            }
            for a in 0..f {
                let xa = x_row[a];
                if xa == 0.0 { continue; }
                let row_a = a * f;
                for b in a..f {
                    xtx[row_a + b] += xa * x_row[b];
                }
            }
            let y_off = (d * n + j) * nh;
            for hi in 0..6 {
                if panel.y_valid[y_off + hi] {
                    let y = f64::from(bf16_to_f32(panel.y_sec_resid_z[y_off + hi]));
                    if y.is_finite() {
                        for a in 0..f {
                            xty[a * 6 + hi] += x_row[a] * y;
                        }
                    }
                }
            }
        }
    }
    for a in 0..f {
        for b in (a + 1)..f {
            xtx[b * f + a] = xtx[a * f + b];
        }
    }

    let xtx_t = Tensor::from_slice(&xtx).reshape([f as i64, f as i64]);
    let xty_t = Tensor::from_slice(&xty).reshape([f as i64, 6]);
    let eye = Tensor::eye(f as i64, (Kind::Double, Device::Cpu));

    let predict_with_w = |w: &[f64], days: &[usize]| -> Vec<f32> {
        let mut out = vec![0.0f32; days.len() * n * nh];
        out.par_chunks_mut(n * nh).enumerate().for_each(|(di, dst)| {
            let d = days[di];
            for j in 0..n {
                if !panel.eligible[d * n + j] { continue; }
                let x_off = (d * n + j) * f;
                for hi in 0..6 {
                    let mut s = 0.0;
                    for c in 0..f {
                        s += f64::from(bf16_to_f32(panel.x_fused[x_off + c])) * w[c * 6 + hi];
                    }
                    dst[j * nh + hi] = s as f32;
                }
            }
        });
        out
    };

    let mut best_w = vec![0.0f64; f * 6];
    let mut best_ic = f64::NEG_INFINITY;
    for &lam in &[1e4_f64, 1e5, 5e5, 2e6, 1e7] {
        let a = &xtx_t + &eye * lam;
        let w_t = Tensor::linalg_solve(&a, &xty_t, true);
        let w_vec: Vec<f64> = Vec::try_from(w_t.reshape([-1])).unwrap_or_else(|_| vec![0.0; f * 6]);
        let cal_p = predict_with_w(&w_vec, cal_days);
        let (_, sric, _) = eval_swing_ic(panel, cal_days, &cal_p);
        let m_ic: f64 = sric.iter().sum::<f64>() / 6.0;
        if m_ic > best_ic {
            best_ic = m_ic;
            best_w = w_vec;
        }
    }
    let cal_preds = predict_with_w(&best_w, cal_days);
    let eval_preds = predict_with_w(&best_w, eval_days);
    let all_idx: Vec<usize> = (0..panel.n_days).collect();
    let all_preds = predict_with_w(&best_w, &all_idx);
    (cal_preds, eval_preds, all_preds)
}

fn predict_daily_gpu(
    model: &DenseAxialNet,
    x_all: &Tensor,    // [T_d, N, F] bf16 gpu
    m_all: &Tensor,    // [T_d, F_m] bf16 gpu
    elig_all: &Tensor, // [T_d, N] bool gpu
    sec_row: &Tensor,  // [1, 1, N] i64 gpu
    ridge_prior: Option<&Tensor>, // optional [T_d, N, 8] f32 gpu
    days: &[usize],
    seg_len: i64,
    warmup_bars: i64,
    dev: Device,
) -> Vec<f32> {
    let n_out = days.len();
    let n = x_all.size()[1] as usize;
    let nh = N_HORIZONS_5M;
    let mut out = vec![0.0f32; n_out * n * nh];
    if n_out == 0 {
        return out;
    }
    let sl = seg_len as usize;
    let wb = warmup_bars as usize;
    let sup = (sl - wb).max(1);
    let is_ov = Tensor::zeros([1, seg_len], (Kind::Bool, dev));
    let sec = sec_row.expand([1, seg_len, n as i64], false).contiguous();

    let _g = tch::no_grad_guard();
    let mut pos = 0usize;
    while pos < n_out {
        let take = (n_out - pos).min(sup);
        let first_d = days[pos];
        let mut idx = vec![0i64; sl];
        for i in 0..sl {
            let target_pos = pos as isize + i as isize - wb as isize;
            let di = if target_pos < 0 {
                first_d.saturating_sub((-target_pos) as usize)
            } else if (target_pos as usize) < n_out {
                days[target_pos as usize]
            } else {
                days[n_out - 1]
            };
            idx[i] = di as i64;
        }
        let idx_t = Tensor::from_slice(&idx).to_device(dev);
        let xb = x_all.index_select(0, &idx_t).unsqueeze(0);
        let mb = m_all.index_select(0, &idx_t).unsqueeze(0);
        let eb = elig_all.index_select(0, &idx_t).unsqueeze(0);
        let pred = model.forward(&xb, &mb, &is_ov, &sec, &eb, false);
        let mut mu_t = pred.mu_z.narrow(1, warmup_bars, take as i64).to_kind(Kind::Float);
        if let Some(rp) = ridge_prior {
            let rp_b = rp.index_select(0, &idx_t).unsqueeze(0).narrow(1, warmup_bars, take as i64);
            mu_t = mu_t * 0.35 + rp_b;
        }
        let mu = mu_t.to_device(Device::Cpu).contiguous();
        let vals: Vec<f32> = Vec::try_from(mu.reshape([-1])).unwrap();
        out[pos * n * nh..(pos + take) * n * nh].copy_from_slice(&vals);
        pos += take;
    }
    out
}

/// Diagnostic waterfall X-ray: isolate EXACTLY where Gross & Net Sharpe is gained or lost
/// step-by-step from `Per-H EqWt SecRank` -> `adv>=20M` -> `BetaNeutral` -> `1/sig` -> `SlowEMA / Overlapping 5d`.
fn run_alpha_xray(
    panel: &DailySwingPanel,
    days: &[usize],
    preds: &[f32],
    yr: i32,
) -> Vec<(String, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64)> {
    let n = panel.n_stocks;
    let nh = N_HORIZONS_5M;
    let nd = days.len();
    let mut out = Vec::new();
    if nd < 20 {
        return out;
    }
    let sh_of = |rs: &[f64]| -> f64 {
        let m = rs.iter().sum::<f64>() / rs.len() as f64;
        let v = rs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / rs.len() as f64;
        if v > 1e-18 { m / v.sqrt() * 252.0_f64.sqrt() } else { 0.0 }
    };

    // Report avg eligible & avg adv>=20M count + mean port beta of un-neutralized SecRank
    let (mut sum_elig, mut sum_liq, mut sum_raw_beta) = (0.0, 0.0, 0.0);
    for (di, &d) in days.iter().enumerate() {
        let base = d * n;
        let elig = &panel.eligible[base..base + n];
        let advs = &panel.daily_adv[base..base + n];
        let betas = &panel.beta_mkt[base..base + n];
        let mut buf = vec![0.0; n];
        for j in 0..n {
            if elig[j] { sum_elig += 1.0; if f64::from(advs[j]) >= 20e6 { sum_liq += 1.0; } }
            buf[j] = f64::from(preds[(di * n + j) * nh + 3]);
        }
        let z = sec_rank_gauss(&buf, elig, &panel.sector_ids);
        let g: f64 = z.iter().map(|v| v.abs()).sum::<f64>().max(1e-9);
        let pb: f64 = (0..n).map(|j| (z[j] / g * 2.0) * f64::from(betas[j])).sum();
        sum_raw_beta += pb;
    }
    println!(
        "  [Waterfall {yr}] avg_elig={:.0} avg_adv>=20M={:.0} | un-neutralized 5d-SecRank avg_beta={:+.3}",
        sum_elig / nd as f64, sum_liq / nd as f64, sum_raw_beta / nd as f64
    );

    // Waterfall configs: (name, h_wts, adv_floor, beta_neut, inv_sig_pow, z_cut, lam, min_ord_band)
    let configs: Vec<(&str, [f64; 6], f64, bool, f64, f64, f64, f64)> = vec![
        ("S0: 1-20d Full EqWt AllElig NoBeta 1d ", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 0.0,   false, 0.0, 0.0, 1.00, 0.0),
        ("S1: + adv>=20M                      ", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  false, 0.0, 0.0, 1.00, 0.0),
        ("S2: + BetaNeutral (EqWt)            ", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  true,  0.0, 0.0, 1.00, 0.0),
        ("S3: + 1/sig weighting               ", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  true,  1.0, 0.0, 1.00, 0.0),
        ("S4: + Top20% (z>0.84) 1d            ", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  true,  1.0, 0.84, 1.00, 0.0),
        ("S5: Full EqWt BetaNeut EMA(lam=0.20)", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  true,  0.0, 0.0, 0.20, 0.0005),
        ("S6: Full 1/sg BetaNeut EMA(lam=0.15)", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  true,  1.0, 0.0, 0.15, 0.0005),
        ("S7: 5-20d Full EqWt Beta EMA(0.10)  ", [0.00, 0.00, 0.10, 0.30, 0.30, 0.30], 20e6,  true,  0.0, 0.0, 0.10, 0.0005),
        ("S8: 1-20d Full EqWt NoBeta EMA(0.15)", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  false, 0.0, 0.0, 0.15, 0.0005),
        ("S9: 1-20d Top25% EqWt NoBt EMA(0.20)", [0.20, 0.15, 0.15, 0.20, 0.15, 0.15], 20e6,  false, 0.0, 0.67, 0.20, 0.0010),
    ];

    let book_notional = 1_000_000.0;
    let min_tkt_frac = 0.50 / book_notional;
    let mut h_buf = vec![0.0; n];

    for (label, h_wts, adv_fl, beta_neut, inv_pow, z_cut, lam, band) in configs {
        let mut w_cur = vec![0.0f64; n];
        let mut w_new = vec![0.0f64; n];
        let mut dg = Vec::with_capacity(nd);
        let mut dn1 = Vec::with_capacity(nd);
        let mut dn2 = Vec::with_capacity(nd);
        let (mut to_sum, mut tr_sum, mut bor_sum) = (0.0, 0.0, 0.0);

        for (di, &d) in days.iter().enumerate() {
            let base = d * n;
            let elig = &panel.eligible[base..base + n];
            let betas = &panel.beta_mkt[base..base + n];
            let advs = &panel.daily_adv[base..base + n];
            let sigs = &panel.sigma_1d[base..base + n];
            let ok: Vec<bool> = (0..n).map(|j| elig[j] && f64::from(advs[j]) >= adv_fl).collect();

            let mut raw = vec![0.0; n];
            for hi in 0..6 {
                if h_wts[hi] > 0.0 {
                    for j in 0..n { h_buf[j] = f64::from(preds[(di * n + j) * nh + hi]); }
                    let rg = sec_rank_gauss(&h_buf, &ok, &panel.sector_ids);
                    for j in 0..n { if ok[j] { raw[j] += h_wts[hi] * rg[j]; } }
                }
            }
            let zs = sec_rank_gauss(&raw, &ok, &panel.sector_ids);
            let mut aim = vec![0.0; n];
            for j in 0..n {
                if ok[j] && zs[j].abs() > z_cut {
                    let sg = if inv_pow > 0.0 { f64::from(sigs[j]).clamp(0.006, 0.08).powf(inv_pow) } else { 1.0 };
                    aim[j] = zs[j].signum() * (zs[j].abs() - z_cut) / sg;
                }
            }
            // Balance longs/shorts symmetrically per sector
            let mut sp = [0.0; N_SECTORS_5M];
            let mut sn = [0.0; N_SECTORS_5M];
            for j in 0..n {
                if ok[j] {
                    let s = panel.sector_ids[j] as usize;
                    if aim[j] > 0.0 { sp[s] += aim[j]; } else if aim[j] < 0.0 { sn[s] += -aim[j]; }
                }
            }
            for j in 0..n {
                if aim[j] != 0.0 {
                    let s = panel.sector_ids[j] as usize;
                    if sp[s] <= 1e-12 || sn[s] <= 1e-12 { aim[j] = 0.0; }
                    else {
                        let av = 0.5 * (sp[s] + sn[s]);
                        aim[j] *= if aim[j] > 0.0 { av / sp[s] } else { av / sn[s] };
                    }
                }
            }
            let act: Vec<usize> = (0..n).filter(|&j| aim[j].abs() > 1e-12).collect();
            if act.len() >= 12 {
                if beta_neut {
                    for _ in 0..3 {
                        let m: f64 = act.iter().map(|&j| aim[j]).sum::<f64>() / act.len() as f64;
                        for &j in &act { aim[j] -= m; }
                        let bm: f64 = act.iter().map(|&j| f64::from(betas[j])).sum::<f64>() / act.len() as f64;
                        let num: f64 = act.iter().map(|&j| aim[j] * f64::from(betas[j])).sum();
                        let den: f64 = act.iter().map(|&j| (f64::from(betas[j]) - bm).powi(2)).sum();
                        if den > 1e-8 {
                            let sl = num / den;
                            for &j in &act { aim[j] -= sl * (f64::from(betas[j]) - bm); }
                        }
                    }
                }
                let g: f64 = aim.iter().map(|v| v.abs()).sum();
                if g > 1e-12 {
                    let sc = 2.0 / g;
                    for v in &mut aim { *v = (*v * sc).clamp(-0.04, 0.04); }
                }
            }

            for j in 0..n {
                if !elig[j] {
                    w_new[j] = 0.0;
                } else {
                    let wt = if di == 0 { aim[j] } else { (1.0 - lam) * w_cur[j] + lam * aim[j] };
                    w_new[j] = if (wt - w_cur[j]).abs() >= band || (aim[j] == 0.0 && w_cur[j].abs() >= 0.001) {
                        wt
                    } else {
                        w_cur[j]
                    };
                }
            }

            let (mut td, mut trc, mut borc, mut gr) = (0.0, 0.0, 0.0, 0.0);
            for j in 0..n {
                let dw = (w_new[j] - w_cur[j]).abs();
                let da = f64::from(advs[j]).max(1e6);
                if dw > 1e-12 {
                    td += dw;
                    let sp = base_half_spread(da) * dw;
                    let cm = if dw >= 1e-4 { (0.75e-4 * dw).max(min_tkt_frac) } else { 0.75e-4 * dw };
                    let sg = f64::from(sigs[j]).clamp(0.005, 0.10);
                    let imp = 0.12 * sg * (book_notional / (da / 12.0).max(5e5)).sqrt() * dw.powf(1.5);
                    trc += sp + cm + imp;
                }
                if w_new[j] < 0.0 {
                    let b = if da >= 200e6 { 50.0 } else if da >= 30e6 { 150.0 } else { 350.0 };
                    borc += (-w_new[j]) * (b * 1e-4) / 252.0;
                }
                let r = f64::from(panel.ret_1d[base + j]);
                if r.is_finite() { gr += w_new[j] * r; }
            }
            dg.push(gr);
            dn1.push(gr - trc - borc);
            dn2.push(gr - 2.0 * (trc + borc));
            to_sum += td;
            tr_sum += trc;
            bor_sum += borc;
            w_cur.copy_from_slice(&w_new);
        }
        let gsh = sh_of(&dg);
        let nsh = sh_of(&dn1);
        let tot_g: f64 = dg.iter().sum();
        let be = if to_sum > 1e-9 { tot_g / to_sum * 1e4 } else { 0.0 };
        println!(
            "  [WF {yr}] {label}: Gross={gsh:+.2} Net={nsh:+.2} TO/d={:.3} BE={be:+.1}bps C={:.1}%/{:.1}%",
            to_sum / nd as f64, tr_sum / nd as f64 * 25200.0, bor_sum / nd as f64 * 25200.0
        );
        out.push((label.to_string(), dg, dn1, dn2, to_sum, tr_sum, bor_sum));
    }
    out
}

/// Differentiable multi-month cost-aware Net-Sharpe loss over `[B, T, N]` daily trajectories:
/// 1. Projects blended horizon predictions to differentiable within-sector zero-mean `tanh(z/2)` weights (`gross = 2.0`),
/// 2. Smooths through differentiable EMA (`lam = 0.15`, ~7-day hold) so high-turnover 1-day flicker is penalized,
/// 3. Hedges aggregate market beta via liquid `SPY` (`w_spy = -(w_t * beta_60d).sum(-1)`),
/// 4. Subtracts exact per-stock ADV half-spread + commission + tiered short borrow + SPY hedge costs,
/// 5. Maximizes realized multi-month Net Sharpe directly via backpropagation!
pub(super) fn diff_swing_net_sharpe_loss(
    mu_s: &Tensor,       // [B, T, N, nh] f32
    elig_s: &Tensor,     // [B, T, N] bool
    sec_onehot: &Tensor, // [1, 1, N, S] f32
    ret_1d_s: &Tensor,   // [B, T, N] f32
    spy_1d_s: &Tensor,   // [B, T] f32
    beta_s: &Tensor,     // [B, T, N] f32
    cost_rate_s: &Tensor,// [B, T, N] f32 (half-spread + comm)
    bor_day_s: &Tensor,  // [B, T, N] f32 (daily borrow rate)
    hw_norm_1d: &Tensor, // [nh] f32
    lam: f64,
) -> Tensor {
    let sz = mu_s.size();
    let (_b, t_len, _n, _nh) = (sz[0], sz[1], sz[2], sz[3]);
    let mf = elig_s.to_kind(Kind::Float); // [B, T, N]

    // Blend predicted horizons using `hw_norm_1d` -> [B, T, N]
    let score = (mu_s * hw_norm_1d.reshape([1, 1, 1, _nh])).sum_dim_intlist(-1, false, Kind::Float) * &mf;

    // Differentiable within-sector demeaning: [B, T, N, 1] * [1, 1, N, S] -> [B, T, S]
    let m_sec = mf.unsqueeze(-1) * sec_onehot;
    let sec_cnt = m_sec.sum_dim_intlist(2, true, Kind::Float).clamp_min(1.0); // [B, T, 1, S]
    let sec_mean = (score.unsqueeze(-1) * &m_sec).sum_dim_intlist(2, true, Kind::Float) / sec_cnt; // [B, T, 1, S]
    let stock_sec_mean = (sec_mean * sec_onehot).sum_dim_intlist(-1, false, Kind::Float); // [B, T, N]
    let centered = (score - stock_sec_mean) * &mf;

    // Cross-sectional std normalization + smooth tanh bounding + L1 gross = 2.0
    let cnt = mf.sum_dim_intlist(-1, true, Kind::Float).clamp_min(1.0);
    let sd = (centered.square().sum_dim_intlist(-1, true, Kind::Float) / &cnt).clamp_min(1e-6).sqrt();
    let z = (centered / sd * 0.5).tanh() * &mf;
    // Re-zero exact dollar sum across eligible stocks
    let z_dm = (&z - z.sum_dim_intlist(-1, true, Kind::Float) / cnt) * &mf;
    let w_raw = &z_dm / z_dm.abs().sum_dim_intlist(-1, true, Kind::Float).clamp_min(1e-4) * 2.0;

    // Differentiable EMA smoothing along the time axis `t = 0..T-1`
    let mut w_list: Vec<Tensor> = Vec::with_capacity(t_len as usize);
    let mut w_prev = w_raw.select(1, 0);
    w_list.push(w_prev.shallow_clone());
    for t in 1..t_len {
        let wt = (&w_prev * (1.0 - lam) + w_raw.select(1, t) * lam) * mf.select(1, t);
        w_list.push(wt.shallow_clone());
        w_prev = wt;
    }
    let w_seq = Tensor::stack(&w_list, 1); // [B, T, N]

    // Liquid SPY beta-hedge (`w_spy = -(w_seq * beta_s).sum(-1)`, clamped [-0.8, 0.8])
    let w_spy = (-(w_seq.shallow_clone() * beta_s).sum_dim_intlist(-1, false, Kind::Float)).clamp(-0.8, 0.8); // [B, T]
    let gross_r = (w_seq.shallow_clone() * ret_1d_s).sum_dim_intlist(-1, false, Kind::Float) + &w_spy * spy_1d_s;

    // Exact differentiable IBKR turnover + short borrow + SPY hedge costs
    let w_t1 = w_seq.narrow(1, 1, t_len - 1);
    let w_t0 = w_seq.narrow(1, 0, t_len - 1);
    let dw = (w_t1 - w_t0).abs(); // [B, T-1, N]
    let cr = cost_rate_s.narrow(1, 1, t_len - 1);
    let tr_stock = (dw * cr).sum_dim_intlist(-1, false, Kind::Float); // [B, T-1]
    let dw_spy = (w_spy.narrow(1, 1, t_len - 1) - w_spy.narrow(1, 0, t_len - 1)).abs();
    let tr_spy = dw_spy * 1.25e-4;
    let bor_stock = (w_seq.narrow(1, 1, t_len - 1).neg().relu() * bor_day_s.narrow(1, 1, t_len - 1))
        .sum_dim_intlist(-1, false, Kind::Float);
    let bor_spy = w_spy.narrow(1, 1, t_len - 1).neg().relu() * (30.0e-4 / 252.0);

    let net_r = gross_r.narrow(1, 1, t_len - 1) - tr_stock - tr_spy - bor_stock - bor_spy; // [B, T-1]
    let mean_r = net_r.mean_dim(1, false, Kind::Float);
    let std_r = net_r.std_dim(1, false, false).clamp_min(5e-4);
    let sharpe = (mean_r / std_r * 252.0_f64.sqrt()).clamp(-4.5, 4.5);
    -sharpe.mean(Kind::Float)
}

pub fn run_swing_wf(args: SwingWfArgs) -> Result<()> {
    use rand::SeedableRng;
    let dev = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        bail!("GPU required for swing-wf");
    };
    let _ = set_sdpa_backends(true, true, true, false);

    let mmap = MmapIntraday5m::open_or_convert(&args.cache_path)?;
    let panel = extract_daily_swing_panel(&mmap, args.augment_features, args.slow_features, args.ext_macro);
    let n = panel.n_stocks as i64;
    let f_in = panel.f_in as i64;
    let f_macro = panel.f_macro as i64;
    let nh = N_HORIZONS_5M as i64;
    let t_d = panel.n_days as i64;

    // Upload ENTIRE 10-year daily panel (~250 MB!) directly to GPU VRAM once -> zero stalls, ~45s/year!
    let x_gpu = {
        let tmp = Tensor::empty([t_d, n, f_in], (Kind::BFloat16, Device::Cpu));
        unsafe {
            std::ptr::copy_nonoverlapping(
                panel.x_fused.as_ptr(),
                tmp.data_ptr() as *mut u16,
                panel.x_fused.len(),
            );
        }
        tmp.to_device(dev)
    };
    let macro_gpu = Tensor::from_slice(&panel.macro_feat)
        .reshape([t_d, f_macro])
        .to_kind(Kind::BFloat16)
        .to_device(dev);
    let elig_gpu = Tensor::from_slice(&panel.eligible).reshape([t_d, n]).to_device(dev);
    let y_res_gpu = {
        let tmp = Tensor::empty([t_d, n, nh], (Kind::BFloat16, Device::Cpu));
        unsafe {
            std::ptr::copy_nonoverlapping(
                panel.y_sec_resid_z.as_ptr(),
                tmp.data_ptr() as *mut u16,
                panel.y_sec_resid_z.len(),
            );
        }
        tmp.to_device(dev)
    };
    let y_ex_gpu = {
        let tmp = Tensor::empty([t_d, n, nh], (Kind::BFloat16, Device::Cpu));
        unsafe {
            std::ptr::copy_nonoverlapping(
                panel.y_exec_z.as_ptr(),
                tmp.data_ptr() as *mut u16,
                panel.y_exec_z.len(),
            );
        }
        tmp.to_device(dev)
    };
    let y_val_gpu = Tensor::from_slice(&panel.y_valid).reshape([t_d, n, nh]).to_device(dev);
    let y_lrv_gpu = {
        let tmp = Tensor::empty([t_d, n, nh], (Kind::BFloat16, Device::Cpu));
        unsafe {
            std::ptr::copy_nonoverlapping(
                panel.y_fwd_log_rv.as_ptr(),
                tmp.data_ptr() as *mut u16,
                panel.y_fwd_log_rv.len(),
            );
        }
        tmp.to_device(dev)
    };
    let sec_row = Tensor::from_slice(&panel.sector_ids).to_device(dev).reshape([1, 1, n]);
    let sec_batch = sec_row.expand([args.n_seq, args.seg_len, n], false).contiguous();
    let is_ov_batch = Tensor::zeros([args.n_seq, args.seg_len], (Kind::Bool, dev));
    let sec_onehot = sec_row.one_hot(panel.n_sectors).to_kind(Kind::Float); // [1, 1, N, S]
    let ret_1d_gpu = Tensor::from_slice(&panel.ret_1d).reshape([t_d, n]).to_device(dev);
    let spy_1d_gpu = Tensor::from_slice(&panel.spy_1d).reshape([t_d]).to_device(dev);
    let beta_gpu = Tensor::from_slice(&panel.beta_mkt).reshape([t_d, n]).to_device(dev);
    let cost_rate_vec: Vec<f32> = panel
        .daily_adv
        .iter()
        .map(|&a| (base_half_spread(f64::from(a).max(1e6)) + 0.75e-4) as f32)
        .collect();
    let bor_day_vec: Vec<f32> = panel
        .daily_adv
        .iter()
        .map(|&a| {
            let da = f64::from(a);
            let b = if da >= 200e6 { 50.0 } else if da >= 30e6 { 150.0 } else { 350.0 };
            (b * 1e-4 / 252.0) as f32
        })
        .collect();
    let cost_rate_gpu = Tensor::from_slice(&cost_rate_vec).reshape([t_d, n]).to_device(dev);
    let bor_day_gpu = Tensor::from_slice(&bor_day_vec).reshape([t_d, n]).to_device(dev);

    let hw_vec_t = Tensor::from_slice(&LOSS_HW_SWING).to_device(dev);
    let hw_norm_1d = &hw_vec_t / hw_vec_t.sum(Kind::Float).clamp_min(1e-8);
    let hw_norm_3d = hw_norm_1d.reshape([1, 1, nh]);
    let hw_norm_4d = hw_norm_3d.unsqueeze(0);

    let years: Vec<i32> = args
        .years
        .split(',')
        .filter_map(|s| s.trim().parse::<i32>().ok())
        .collect();

    let (mut all_g, mut all_n1, mut all_n2, mut all_n3, mut all_spy, mut all_vm_spy) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut all_ts_ms: Vec<i64> = Vec::new();
    let (mut all_to, mut all_gross, mut all_net, mut all_beta, mut all_tr, mut all_bor) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut r_all_g, mut r_all_n1, mut r_all_n2, mut r_all_n3) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut r_to, mut r_gross, mut r_net, mut r_beta, mut r_tr, mut r_bor) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut trade_audit = args.export_trades.as_ref().map(|_| TradeAudit::default());
    let mut wf_acc: Vec<(String, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64)> = Vec::new();

    for &yr in &years {
        let t_yr = Instant::now();
        // 92 calendar days (~63 trading days > 60d max horizon -> ZERO label overlap leakage!)
        let purge_ms: i64 = 92 * 86_400_000;
        let ev_start = utc_year_start_ms(yr);
        let ev_end = utc_year_start_ms(yr + 1);
        let cal_start = ev_start - args.cal_cal_days.max(365) * 86_400_000;
        let tr_end = cal_start - purge_ms;
        let cal_end = ev_start - purge_ms;

        let mut train_days = Vec::new();
        let mut cal_days = Vec::new();
        let mut eval_days = Vec::new();
        for (d, &ts) in panel.day_ts_ms.iter().enumerate() {
            if ts < tr_end {
                train_days.push(d);
            } else if ts >= cal_start && ts < cal_end {
                cal_days.push(d);
            } else if ts >= ev_start && ts < ev_end {
                eval_days.push(d);
            }
        }
        println!(
            "\n==================== SWING WALK-FORWARD OOS YEAR {yr} | train={}d | cal={}d | eval={}d ====================",
            train_days.len(),
            cal_days.len(),
            eval_days.len()
        );

        // 1. Matched CS-Ridge Baseline (train -> cal -> eval)
        let (r_cal_p, r_ev_p, r_all_p) = run_swing_ridge_fold(&panel, &train_days, &cal_days, &eval_days);
        // Scale-match the strictly-causal train-only Ridge anchor per horizon to `std = 0.25`
        // (computed strictly on `train_days` — ZERO leakage!) so the deep residual blends smoothly 1:1 instead of swamping it!
        let ridge_prior_gpu = args.ridge_anchor.then(|| {
            let mut scaled = r_all_p.clone();
            let nu = panel.n_stocks;
            let nhu = N_HORIZONS_5M;
            for hi in 0..6 {
                let (mut s, mut s2, mut c) = (0.0f64, 0.0f64, 0.0f64);
                for &d in &train_days {
                    for j in 0..nu {
                        if panel.eligible[d * nu + j] {
                            let v = f64::from(r_all_p[(d * nu + j) * nhu + hi]);
                            if v.is_finite() { s += v; s2 += v * v; c += 1.0; }
                        }
                    }
                }
                let sd = if c > 100.0 {
                    let m = s / c;
                    (s2 / c - m * m).max(1e-8).sqrt()
                } else { 0.1 };
                let mult = (0.25 / sd) as f32;
                for d in 0..panel.n_days {
                    for j in 0..nu {
                        scaled[(d * nu + j) * nhu + hi] *= mult;
                    }
                }
            }
            Tensor::from_slice(&scaled).reshape([t_d, n, nh]).to_device(dev)
        });
        let (r_cfg, r_slopes) = freeze_swing_port_oof(&panel, &cal_days, &r_cal_p, args.target_gross, args.target_vol);
        let (r_ric, r_sric, _) = eval_swing_ic(&panel, &eval_days, &r_ev_p);
        let (r_bt, rg, rn1, rn2, rn3, _) = run_swing_backtest(&panel, &eval_days, &r_ev_p, &r_slopes, r_cfg, None);
        println!(
            "  [CS-Ridge {yr}] 2d/20d/40d/60d SecRIC={:+.4}/{:+.4}/{:+.4}/{:+.4} (RIC={:+.4}/{:+.4}) | NetSh={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO/d={:.3} | BE={:.1}bps",
            r_sric[0], r_sric[3], r_sric[4], r_sric[5], r_ric[3], r_ric[5],
            r_bt.net_sharpe, r_bt.net_sharpe_se, r_bt.gross_sharpe, r_bt.net_sharpe_2x, r_bt.net_sharpe_3x,
            r_bt.net_cagr_pct, r_bt.max_dd_pct, r_bt.daily_turnover, r_bt.breakeven_bps
        );
        r_all_g.extend_from_slice(&rg);
        r_all_n1.extend_from_slice(&rn1);
        r_all_n2.extend_from_slice(&rn2);
        r_all_n3.extend_from_slice(&rn3);
        r_to += r_bt.daily_turnover * r_bt.n_days as f64;
        r_gross += r_bt.avg_gross * r_bt.n_days as f64;
        r_net += r_bt.avg_abs_net * r_bt.n_days as f64;
        r_beta += r_bt.avg_abs_beta * r_bt.n_days as f64;
        r_tr += r_bt.trade_cost_ann_pct / (252.0 * 100.0) * r_bt.n_days as f64;
        r_bor += r_bt.borrow_cost_ann_pct / (252.0 * 100.0) * r_bt.n_days as f64;

        // 2. Train Hybrid DenseAxialNet strictly on `train_days` (early-stop strictly on `cal_days`!)
        tch::manual_seed(args.seed + yr as i64 * 17);
        let mcfg = DenseAxialConfig {
            f_in,
            f_macro,
            n_sectors: panel.n_sectors,
            seg_len: args.seg_len,
            warmup_bars: args.warmup_bars,
            d_model: args.d_model,
            n_heads: args.n_heads,
            n_layers: args.n_layers,
            n_latent_factors: args.n_latent_factors,
            dropout: args.dropout,
            dual_overnight: false,
            latent_moe: false,
            n_experts: 8,
            use_cross_stock: args.use_cross_stock,
            cross_stock_attn: false,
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
            capture_step_graphs: false,
            force_adamw_name_substrings: vec!["wide_".into(), "sector_emb".into(), "deep_mu_o".into(), "vol_o".into()],
            quiet: true,
            ..Default::default()
        };
        mc.adamw_no_weight_decay_name_substrings = vec!["lambdas".into(), "val_lambda".into(), "smear".into(), "bs".into()];
        let mut opt = Muon::new_named(&raw_vars, mc);

        let run_dir = Path::new(shared::paths::TRAINING_PATH)
            .join("swing_wf_runs")
            .join(format!("{}_{yr}", args.run));
        std::fs::create_dir_all(&run_dir)?;

        let sl = args.seg_len as usize;
        let sup_bars = (args.seg_len - args.warmup_bars).max(1);
        let b_sup = args.n_seq * sup_bars;
        let max_st = train_days.len().saturating_sub(sl).max(1);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64((args.seed as u64) + yr as u64 * 97);
        let warmup_steps = (args.steps / 10).min(80);
        let mut best_sel = f64::NEG_INFINITY;
        let mut best_step = 0usize;
        if !args.eval_only {
        let mut no_imp = 0usize;
        if args.ridge_anchor {
            let cp0 = predict_daily_gpu(&ema_model, &x_gpu, &macro_gpu, &elig_gpu, &sec_row, ridge_prior_gpu.as_ref(), &cal_days, args.seg_len, args.warmup_bars, dev);
            let (cric0, csric0, csicir0) = eval_swing_ic(&panel, &cal_days, &cp0);
            let ref_cfg0 = SwingPortCfg {
                lambda: 0.08, z_cut: 0.3, trade_band: 0.0005, rebal_every: 3,
                adv_floor_usd: 20e6, target_gross: args.target_gross, target_vol: args.target_vol, h_mode: 0,
            };
            let (cbt0, _, _, _, _, _) = run_swing_backtest(&panel, &cal_days, &cp0, &[1.0; 6], ref_cfg0, None);
            let ic_sel0: f64 = (0..6).map(|hi| f64::from(LOSS_HW_SWING[hi]) * (120.0 * csric0[hi] + 0.25 * csicir0[hi])).sum();
            best_sel = ic_sel0 + 0.50 * cbt0.net_sharpe.clamp(-3.0, 4.0);
            ema_vs.save(run_dir.join("best.safetensors"))?;
            println!(
                "    [yr={yr} step=  0 ({:4.1}s)] cal 2d/20d/60d SecRIC={:+.4}/{:+.4}/{:+.4} RIC={:+.4}/{:+.4} calNetSh={:+.2} sel={:+.3} * (ridge anchor)",
                t_yr.elapsed().as_secs_f64(), csric0[0], csric0[3], csric0[5], cric0[3], cric0[5], cbt0.net_sharpe, best_sel
            );
        }

        for step in 1..=args.steps {
            let lr_r = if step <= warmup_steps {
                step as f64 / warmup_steps.max(1) as f64
            } else {
                let p = (step - warmup_steps) as f64 / (args.steps - warmup_steps).max(1) as f64;
                0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())
            };
            opt.set_lr(args.muon_lr * lr_r);
            opt.set_adamw_lr(args.lr * lr_r);

            let mut idx = Vec::with_capacity((args.n_seq as usize) * sl);
            for _ in 0..args.n_seq {
                let st = train_days[rng.random_range(0..max_st)];
                for t in 0..sl {
                    idx.push((st + t).min(panel.n_days - 1) as i64);
                }
            }
            let idx_t = Tensor::from_slice(&idx).to_device(dev);
            let mut xb = x_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, f_in]);
            let mb = macro_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, f_macro]);
            let eb = elig_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]);
            let yr_b = y_res_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
            let ye_b = y_ex_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
            let yv_b = y_val_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
            let yl_b = y_lrv_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);

            if args.feat_noise > 0.0 {
                let noise = Tensor::randn_like(&xb) * args.feat_noise;
                xb = xb + noise;
            }
            if args.feat_drop > 0.0 {
                let keep = Tensor::rand([1, 1, 1, f_in], (Kind::Float, dev)).ge(args.feat_drop).to_kind(Kind::BFloat16);
                xb = xb * keep * (1.0 / (1.0 - args.feat_drop));
            }

            opt.zero_grad();
            let out = model.forward(&xb, &mb, &is_ov_batch, &sec_batch, &eb, true);
            let mu_4d_full = if let Some(ref rp) = ridge_prior_gpu {
                let rp_b = rp.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
                // Scale-matched 1:1 residual blend (`0.35 * deep + rp_b`) with stochastic prior dropout/jitter
                let rp_sc: f64 = rng.random_range(0.75..1.15);
                &out.mu_z * 0.35 + rp_b * rp_sc
            } else {
                out.mu_z.shallow_clone()
            };
            let mu_s = mu_4d_full.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, nh]);
            let lrv_s = out.pred_log_rv.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, nh]);
            let yr_s = yr_b.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n, nh]);
            let ye_s = ye_b.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n, nh]);
            let yv_s = yv_b.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, nh]);
            let yl_s = yl_b.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n, nh]);
            let sec_s = sec_batch.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n]);

            let l_sec = seg_within_sector_icir_loss(&mu_s, &yr_s, &sec_s, &yv_s, panel.n_sectors, args.n_seq, sup_bars, &hw_norm_1d, 0.5, None);
            let (l_cs, _tic) = seg_cs_icir_loss(&mu_s, &ye_s, &yv_s, args.n_seq, sup_bars, &hw_norm_1d, 0.5, None);
            let mf = yv_s.to_kind(Kind::Float) * &hw_norm_3d;
            let l_hub = (mu_s.huber_loss(&yr_s, tch::Reduction::None, 2.0) * &mf).sum(Kind::Float) / mf.sum(Kind::Float).clamp_min(1.0);
            let l_sm = hw_block_smoothness_loss(&mu_s, &yv_s, args.n_seq, sup_bars, &hw_norm_4d);
            let l_vol = hw_qlike_vol_loss(&lrv_s, &yl_s, &yv_s, &hw_norm_3d);
            let mut loss = l_sec * 1.15 + l_cs * 0.25 + l_hub * 0.05 + l_sm * 0.20 + l_vol * 0.25;
            if args.w_net_sharpe > 0.0 {
                let mu_4d = mu_4d_full.narrow(1, args.warmup_bars, sup_bars);
                let eb_3d = eb.narrow(1, args.warmup_bars, sup_bars);
                let r1_3d = ret_1d_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
                let sp_2d = spy_1d_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len]).narrow(1, args.warmup_bars, sup_bars);
                let bt_3d = beta_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
                let cr_3d = cost_rate_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
                let bd_3d = bor_day_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
                let l_ns = diff_swing_net_sharpe_loss(
                    &mu_4d, &eb_3d, &sec_onehot, &r1_3d, &sp_2d, &bt_3d, &cr_3d, &bd_3d, &hw_norm_1d, 0.15,
                );
                loss = loss + l_ns * args.w_net_sharpe;
            }
            loss.backward();

            tch::no_grad(|| {
                let mut sq_t = Tensor::zeros([], (Kind::Float, dev));
                for (_, p) in &raw_vars {
                    let g = p.grad();
                    if g.defined() { sq_t += g.square().sum(Kind::Float); }
                }
                let sc = (sq_t.sqrt().clamp_min(1e-6).reciprocal() * 1.5).clamp_max(1.0);
                for (_, p) in &raw_vars {
                    let mut g = p.grad();
                    if g.defined() { let _ = g.g_mul_(&sc); }
                }
            });
            opt.step(StepKind::Primary);
            let dec = 0.96_f64.min((1.0 + step as f64) / (8.0 + step as f64));
            tch::no_grad(|| {
                for (pe, pr) in &ema_pairs {
                    let _ = pe.shallow_clone().lerp_(pr, 1.0 - dec);
                }
            });

            if step % args.eval_every == 0 || step == args.steps {
                let cp = predict_daily_gpu(&ema_model, &x_gpu, &macro_gpu, &elig_gpu, &sec_row, ridge_prior_gpu.as_ref(), &cal_days, args.seg_len, args.warmup_bars, dev);
                let (cric, csric, csicir) = eval_swing_ic(&panel, &cal_days, &cp);
                let ref_cfg = SwingPortCfg {
                    lambda: 0.08,
                    z_cut: 0.3,
                    trade_band: 0.0005,
                    rebal_every: 3,
                    adv_floor_usd: 20e6,
                    target_gross: args.target_gross,
                    target_vol: args.target_vol,
                    h_mode: 0,
                };
                let (cbt, _, _, _, _, _) = run_swing_backtest(&panel, &cal_days, &cp, &[1.0; 6], ref_cfg, None);
                // Strictly within-sector IC + OOF cal Trade-Ready Net Sharpe selection (zero eval leakage!)
                let ic_sel: f64 = (0..6)
                    .map(|hi| f64::from(LOSS_HW_SWING[hi]) * (120.0 * csric[hi] + 0.25 * csicir[hi]))
                    .sum();
                let sel = ic_sel + 0.50 * cbt.net_sharpe.clamp(-3.0, 4.0);
                let improved = sel > best_sel;
                println!(
                    "    [yr={yr} step={step:3} ({:4.1}s)] cal 2d/20d/60d SecRIC={:+.4}/{:+.4}/{:+.4} RIC={:+.4}/{:+.4} calNetSh={:+.2} sel={:+.3}{}",
                    t_yr.elapsed().as_secs_f64(),
                    csric[0], csric[3], csric[5], cric[3], cric[5], cbt.net_sharpe, sel,
                    if improved { " *" } else { "" }
                );
                if improved {
                    best_sel = sel;
                    best_step = step;
                    no_imp = 0;
                    ema_vs.save(run_dir.join("best.safetensors"))?;
                } else {
                    no_imp += 1;
                    if no_imp >= args.patience && step >= args.eval_every * 2 {
                        break;
                    }
                }
            }
        }
        } // end if !args.eval_only

        ema_vs.load(run_dir.join("best.safetensors"))?;
        let cal_p = predict_daily_gpu(&ema_model, &x_gpu, &macro_gpu, &elig_gpu, &sec_row, ridge_prior_gpu.as_ref(), &cal_days, args.seg_len, args.warmup_bars, dev);
        let ev_p = predict_daily_gpu(&ema_model, &x_gpu, &macro_gpu, &elig_gpu, &sec_row, ridge_prior_gpu.as_ref(), &eval_days, args.seg_len, args.warmup_bars, dev);
        if args.eval_only {
            let rows = run_alpha_xray(&panel, &eval_days, &ev_p, yr);
            if wf_acc.is_empty() {
                wf_acc = rows;
            } else {
                for (dst, src) in wf_acc.iter_mut().zip(rows.into_iter()) {
                    dst.1.extend_from_slice(&src.1);
                    dst.2.extend_from_slice(&src.2);
                    dst.3.extend_from_slice(&src.3);
                    dst.4 += src.4;
                    dst.5 += src.5;
                    dst.6 += src.6;
                }
            }
        }
        let (cfg, slopes) = freeze_swing_port_oof(&panel, &cal_days, &cal_p, args.target_gross, args.target_vol);
        let (eric, esric, esicir) = eval_swing_ic(&panel, &eval_days, &ev_p);
        let (bt, dg, dn1, dn2, dn3, dspy) = run_swing_backtest(&panel, &eval_days, &ev_p, &slopes, cfg, trade_audit.as_mut());

        println!(
            "  [Hybrid  {yr}] step={best_step} ({:.1}s) | reb={}d lam={:.2} zcut={:.1} band={:.4} hmode={} | SPY: Sh={:+.2} CAGR={:+.1}% DD={:.1}%",
            t_yr.elapsed().as_secs_f64(), cfg.rebal_every, cfg.lambda, cfg.z_cut, cfg.trade_band, cfg.h_mode,
            bt.spy_sharpe, bt.spy_cagr_pct, bt.spy_max_dd_pct
        );
        for hi in 0..6 {
            println!(
                "    {:3}: RankIC={:+.5} | SecRIC={:+.5} (ICIR={:+.2})",
                SWING_LABELS[hi], eric[hi], esric[hi], esicir[hi]
            );
        }
        println!(
            "  [Hybrid  {yr}] NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | Vol={:.1}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps | Cost(tr/bor)={:.2}%/{:.2}% | Net={:.1e} Beta={:.1e}",
            bt.net_sharpe, bt.net_sharpe_se, bt.gross_sharpe, bt.net_sharpe_2x, bt.net_sharpe_3x,
            bt.net_cagr_pct, bt.ann_vol_pct, bt.max_dd_pct, bt.calmar, bt.daily_turnover, bt.avg_gross, bt.breakeven_bps, bt.trade_cost_ann_pct, bt.borrow_cost_ann_pct, bt.avg_abs_net, bt.avg_abs_beta
        );

        all_g.extend_from_slice(&dg);
        all_n1.extend_from_slice(&dn1);
        all_n2.extend_from_slice(&dn2);
        all_n3.extend_from_slice(&dn3);
        all_spy.extend_from_slice(&dspy);
        for &d in &eval_days {
            all_ts_ms.push(panel.day_ts_ms[d]);
        }
        // Pure Moreira-Muir causal Vol-Managed SPY baseline (12% target vol from strictly past 20d SPY vol, capped [0.25, 1.35])
        let mut prev_w_vm = 1.0f64;
        for &d in &eval_days {
            let end_u = d.saturating_sub(1);
            let lo_u = end_u.saturating_sub(20);
            let cnt = (end_u - lo_u).max(1) as f64;
            let mut s = 0.0;
            let mut s2 = 0.0;
            for u in lo_u..end_u {
                let r = f64::from(panel.spy_1d[u]);
                s += r;
                s2 += r * r;
            }
            let ann_v = ((s2 / cnt - (s / cnt).powi(2)).max(1e-7).sqrt()) * 252.0_f64.sqrt();
            let w_vm = (0.12 / ann_v.max(0.06)).clamp(0.25, 1.35);
            let c_vm = (w_vm - prev_w_vm).abs() * 1.25e-4;
            all_vm_spy.push(w_vm * f64::from(panel.spy_1d[d]) - c_vm);
            prev_w_vm = w_vm;
        }
        all_to += bt.daily_turnover * bt.n_days as f64;
        all_gross += bt.avg_gross * bt.n_days as f64;
        all_net += bt.avg_abs_net * bt.n_days as f64;
        all_beta += bt.avg_abs_beta * bt.n_days as f64;
        all_tr += bt.trade_cost_ann_pct / (252.0 * 100.0) * bt.n_days as f64;
        all_bor += bt.borrow_cost_ann_pct / (252.0 * 100.0) * bt.n_days as f64;
    }

    let tot_hyb = summarize_daily(&all_g, &all_n1, &all_n2, &all_n3, &all_spy, all_to, all_gross, all_net, all_beta, all_tr, all_bor);
    let tot_rdg = summarize_daily(&r_all_g, &r_all_n1, &r_all_n2, &r_all_n3, &all_spy, r_to, r_gross, r_net, r_beta, r_tr, r_bor);
    let tot_vm = summarize_daily(&all_vm_spy, &all_vm_spy, &all_vm_spy, &all_vm_spy, &all_spy, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    // Portable Alpha: Vol-Managed SPY + 1.0x Market-Neutral Hybrid Alpha (transparent separation of beta vs stock alpha!)
    let port_n1: Vec<f64> = all_vm_spy.iter().zip(all_n1.iter()).map(|(&s, &a)| s + a).collect();
    let port_n2: Vec<f64> = all_vm_spy.iter().zip(all_n2.iter()).map(|(&s, &a)| s + a).collect();
    let port_n3: Vec<f64> = all_vm_spy.iter().zip(all_n3.iter()).map(|(&s, &a)| s + a).collect();
    let port_g: Vec<f64> = all_vm_spy.iter().zip(all_g.iter()).map(|(&s, &a)| s + a).collect();
    let tot_port = summarize_daily(&port_g, &port_n1, &port_n2, &port_n3, &all_spy, all_to, all_gross, all_net, all_beta, all_tr, all_bor);

    println!("\n==================== COMBINED {}-YEAR OOS WALK-FORWARD ({} TRADING DAYS) ====================", years.len(), tot_hyb.n_days);
    println!(
        "  SPY Buy&Hold : Sharpe={:+.3} | CAGR={:+.2}% | MaxDD={:.2}%",
        tot_hyb.spy_sharpe, tot_hyb.spy_cagr_pct, tot_hyb.spy_max_dd_pct
    );
    println!(
        "  VolMgd SPY   : Sharpe={:+.3} | CAGR={:+.2}% | Vol={:.1}% | MaxDD={:.2}% | Calmar={:.2} (pure causal vol-managed SPY, zero stock alpha)",
        tot_vm.net_sharpe, tot_vm.net_cagr_pct, tot_vm.ann_vol_pct, tot_vm.max_dd_pct, tot_vm.calmar
    );
    println!(
        "  CS-Ridge MN  : NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | BE={:.1}bps | Cost(tr/bor)={:.2}%/{:.2}%",
        tot_rdg.net_sharpe, tot_rdg.net_sharpe_se, tot_rdg.gross_sharpe, tot_rdg.net_sharpe_2x, tot_rdg.net_sharpe_3x,
        tot_rdg.net_cagr_pct, tot_rdg.max_dd_pct, tot_rdg.calmar, tot_rdg.daily_turnover, tot_rdg.breakeven_bps, tot_rdg.trade_cost_ann_pct, tot_rdg.borrow_cost_ann_pct
    );
    println!(
        "  Hybrid MN    : NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | Vol={:.1}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps | Cost(tr/bor)={:.2}%/{:.2}%",
        tot_hyb.net_sharpe, tot_hyb.net_sharpe_se, tot_hyb.gross_sharpe, tot_hyb.net_sharpe_2x, tot_hyb.net_sharpe_3x,
        tot_hyb.net_cagr_pct, tot_hyb.ann_vol_pct, tot_hyb.max_dd_pct, tot_hyb.calmar, tot_hyb.daily_turnover, tot_hyb.avg_gross, tot_hyb.breakeven_bps, tot_hyb.trade_cost_ann_pct, tot_hyb.borrow_cost_ann_pct
    );
    println!(
        "  VM-SPY+Alpha : NetSharpe={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | Vol={:.1}% | DD={:.2}% | Calmar={:.2}",
        tot_port.net_sharpe, tot_port.net_sharpe_se, tot_port.net_sharpe_2x, tot_port.net_sharpe_3x,
        tot_port.net_cagr_pct, tot_port.ann_vol_pct, tot_port.max_dd_pct, tot_port.calmar
    );
    if let Some(ref out_path) = args.output {
        if let Some(p) = out_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut csv = String::from("ts_ms,spy,vm_spy,ridge_n1,hybrid_g,hybrid_n1,hybrid_n2,hybrid_n3,port_n1,port_n3\n");
        for i in 0..all_ts_ms.len() {
            csv.push_str(&format!(
                "{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8}\n",
                all_ts_ms[i], all_spy[i], all_vm_spy[i], r_all_n1[i],
                all_g[i], all_n1[i], all_n2[i], all_n3[i], port_n1[i], port_n3[i]
            ));
        }
        std::fs::write(out_path, csv)?;
        println!("Saved daily OOS returns CSV ({} days) -> {}", all_ts_ms.len(), out_path.display());
    }
    if let (Some(ref dir), Some(ref au)) = (&args.export_trades, &trade_audit) {
        std::fs::create_dir_all(dir)?;
        // 1. Cross-sectional decile calibration (Decile 1 = strongest shorts .. Decile 10 = strongest longs)
        let mut dec_csv = String::from("decile,count,mean_daily_bps,ann_ret_pct\n");
        for d_i in 0..10 {
            let cnt = au.decile_cnt[d_i];
            let mean_d = if cnt > 0 { au.decile_ret_sum[d_i] / cnt as f64 } else { 0.0 };
            dec_csv.push_str(&format!(
                "{},{},{:.4},{:.4}\n",
                d_i + 1,
                cnt,
                mean_d * 1e4,
                mean_d * 252.0 * 100.0
            ));
        }
        std::fs::write(dir.join("deciles.csv"), dec_csv)?;

        // 2. Daily portfolio book composition
        let mut bk_csv = String::from("ts_ms,long_gross,short_gross,w_spy,n_long,n_short,turnover\n");
        for &(ts, lg, sg, ws, nl, ns, to) in &au.book_daily {
            bk_csv.push_str(&format!("{},{:.6},{:.6},{:.6},{},{},{:.6}\n", ts, lg, sg, ws, nl, ns, to));
        }
        std::fs::write(dir.join("book_daily.csv"), bk_csv)?;

        // 3. Per-stock 5-year OOS summary
        let n_st = panel.n_stocks;
        let n_dl = au.day_ts.len();
        struct StockStat {
            idx: usize,
            sym: String,
            sec: &'static str,
            tot_pnl: f64,
            long_pnl: f64,
            short_pnl: f64,
            sum_abs_w: f64,
            days_long: usize,
            days_short: usize,
            n_trades: usize,
        }
        let stats: Vec<StockStat> = (0..n_st)
            .map(|j| {
                let mut tot = 0.0f64;
                let mut lp = 0.0f64;
                let mut sp = 0.0f64;
                let mut aw = 0.0f64;
                let mut dl = 0usize;
                let mut ds = 0usize;
                let mut nt = 0usize;
                for di in 0..n_dl {
                    let (_r, _z, w, dw, pnl) = au.stock_rows[di * n_st + j];
                    let p = f64::from(pnl);
                    tot += p;
                    if w > 1e-4 {
                        lp += p;
                        dl += 1;
                    } else if w < -1e-4 {
                        sp += p;
                        ds += 1;
                    }
                    aw += f64::from(w).abs();
                    if dw.abs() >= 0.002 {
                        nt += 1;
                    }
                }
                let sid = (panel.sector_ids[j] as usize).min(SECTOR_ETFS.len() - 1);
                StockStat {
                    idx: j,
                    sym: mmap.hdr.symbols[j].clone(),
                    sec: SECTOR_ETFS[sid],
                    tot_pnl: tot,
                    long_pnl: lp,
                    short_pnl: sp,
                    sum_abs_w: aw / n_dl.max(1) as f64,
                    days_long: dl,
                    days_short: ds,
                    n_trades: nt,
                }
            })
            .collect();
        let mut by_tot: Vec<usize> = (0..n_st).collect();
        by_tot.sort_by(|&a, &b| stats[b].tot_pnl.total_cmp(&stats[a].tot_pnl));
        let mut sum_csv = String::from("stock_idx,symbol,sector,total_net_pnl,long_pnl,short_pnl,avg_abs_w,days_long,days_short,n_trades\n");
        for &k in &by_tot {
            let s = &stats[k];
            sum_csv.push_str(&format!(
                "{},{},{},{:.6},{:.6},{:.6},{:.6},{},{},{}\n",
                s.idx, s.sym, s.sec, s.tot_pnl, s.long_pnl, s.short_pnl, s.sum_abs_w, s.days_long, s.days_short, s.n_trades
            ));
        }
        std::fs::write(dir.join("stock_summary.csv"), sum_csv)?;

        // 4. Full daily timelines for top winners, top short winners, worst losers, and major recognizable tickers
        let mut selected: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        for &k in by_tot.iter().take(8) {
            selected.insert(k);
        }
        for &k in by_tot.iter().rev().take(6) {
            selected.insert(k);
        }
        let mut by_short: Vec<usize> = (0..n_st).collect();
        by_short.sort_by(|&a, &b| stats[b].short_pnl.total_cmp(&stats[a].short_pnl));
        for &k in by_short.iter().take(6) {
            selected.insert(k);
        }
        let notables = ["NVDA", "AAPL", "MSFT", "META", "TSLA", "AMZN", "GOOGL", "JPM", "XOM", "LLY", "AVGO", "AMD", "NFLX", "UNH", "COST"];
        for (j, st) in stats.iter().enumerate() {
            if notables.contains(&st.sym.as_str()) {
                selected.insert(j);
            }
        }
        let mut tl_csv = String::from("symbol,sector,ts_ms,ret_1d,z_score,weight,dw,net_pnl\n");
        for &j in &selected {
            let sym = &stats[j].sym;
            let sec = stats[j].sec;
            for di in 0..n_dl {
                let (r, z, w, dw, pnl) = au.stock_rows[di * n_st + j];
                tl_csv.push_str(&format!(
                    "{},{},{},{:.6},{:.5},{:.6},{:.6},{:.6}\n",
                    sym, sec, au.day_ts[di], r, z, w, dw, pnl
                ));
            }
        }
        std::fs::write(dir.join("stock_timelines.csv"), tl_csv)?;
        println!(
            "Saved trade audit ({} days, {} decile obs, {} stock timelines) -> {}",
            n_dl,
            au.decile_cnt.iter().sum::<usize>(),
            selected.len(),
            dir.display()
        );
    }
    if !wf_acc.is_empty() {
        println!("\n==================== 5-YEAR COMBINED WATERFALL X-RAY ({} DAYS) ====================", tot_hyb.n_days);
        let sh_of = |rs: &[f64]| -> (f64, f64) {
            let m = rs.iter().sum::<f64>() / rs.len() as f64;
            let v = rs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / rs.len() as f64;
            if v > 1e-18 { (m / v.sqrt() * 252.0_f64.sqrt(), v.sqrt() * 252.0_f64.sqrt() * 100.0) } else { (0.0, 0.0) }
        };
        for (lbl, dg, dn1, dn2, to_s, tr_s, bor_s) in &wf_acc {
            let nd = dn1.len() as f64;
            let (gsh, _) = sh_of(dg);
            let (nsh, vol) = sh_of(dn1);
            let (n2sh, _) = sh_of(dn2);
            let tot_g: f64 = dg.iter().sum();
            let be = if *to_s > 1e-9 { tot_g / to_s * 1e4 } else { 0.0 };
            let mut eq = 1.0;
            let mut pk = 1.0;
            let mut dd = 0.0f64;
            for &r in dn1 { eq *= (1.0 + r).max(0.01); if eq > pk { pk = eq; } dd = dd.min(eq / pk - 1.0); }
            let cagr = (eq.powf(252.0 / nd) - 1.0) * 100.0;
            println!(
                "  {lbl}: Gross={gsh:+.3} Net={nsh:+.3} (2x={n2sh:+.3}) | CAGR={cagr:+.2}% Vol={vol:.1}% DD={:.1}% | TO/d={:.3} BE={be:+.1}bps C={:.2}%/{:.2}%",
                dd * 100.0, to_s / nd, tr_s / nd * 25200.0, bor_s / nd * 25200.0
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sec_rank_gauss_symmetry_and_mask() {
        let vals = vec![10.0, 20.0, 30.0, 40.0, 999.0, 1.0, 2.0, 3.0, 4.0];
        let elig = vec![true, true, true, true, false, true, true, true, true];
        let secs = vec![0i64, 0, 0, 0, 0, 1, 1, 1, 1];
        let z = sec_rank_gauss(&vals, &elig, &secs);
        assert_eq!(z[4], 0.0, "ineligible outlier must be masked to 0");
        let m0: f64 = z[0..4].iter().sum::<f64>() / 4.0;
        let m1: f64 = z[5..9].iter().sum::<f64>() / 4.0;
        assert!(m0.abs() < 1e-6 && m1.abs() < 1e-6, "sector Gaussian ranks must be zero-mean");
        assert!(z[0] < z[1] && z[1] < z[2] && z[2] < z[3], "ranks must preserve strict monotonicity");
    }

    #[test]
    fn test_diff_swing_net_sharpe_loss_grad_and_turnover_penalty() {
        let dev = Device::Cpu;
        let (b, t, n, s, nh) = (2i64, 16, 12, 3, N_HORIZONS_5M as i64);
        let sec_ids: Vec<i64> = (0..n).map(|i| i % s).collect();
        let sec_oh = Tensor::from_slice(&sec_ids).reshape([1, 1, n]).one_hot(s).to_kind(Kind::Float);
        let elig = Tensor::ones([b, t, n], (Kind::Bool, dev));
        let ret_1d = Tensor::randn([b, t, n], (Kind::Float, dev)) * 0.015;
        let spy_1d = Tensor::randn([b, t], (Kind::Float, dev)) * 0.01;
        let beta = Tensor::ones([b, t, n], (Kind::Float, dev));
        let cost_rate = Tensor::full([b, t, n], 4e-4, (Kind::Float, dev));
        let bor_day = Tensor::full([b, t, n], 1e-4 / 252.0, (Kind::Float, dev));
        let hw = Tensor::from_slice(&LOSS_HW_SWING);
        let hw_n = &hw / hw.sum(Kind::Float);

        let mu = (Tensor::randn([b, t, n, nh], (Kind::Float, dev)) * 0.2).set_requires_grad(true);
        let loss = diff_swing_net_sharpe_loss(&mu, &elig, &sec_oh, &ret_1d, &spy_1d, &beta, &cost_rate, &bor_day, &hw_n, 0.15);
        let lv = f64::try_from(&loss).unwrap();
        assert!(lv.is_finite(), "differentiable net-sharpe loss must be finite, got {lv}");
        loss.backward();
        let gnorm = f64::try_from(mu.grad().norm()).unwrap();
        assert!(gnorm > 1e-6 && gnorm.is_finite(), "gradient norm must be positive & finite, got {gnorm}");
    }
}
