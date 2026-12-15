//! 2-Level Hierarchical 5-Minute -> Daily Cross-Sectional NTP + MTP Foundation Model
//! and Exact Gârleanu–Pedersen Multi-Period Convex Cost MPC (`ntp_mtp` v5).
//!
//! Scientific Design (Zero Crutches, Zero Hand-Crafted Factors, Zero Post-Hoc EMA Smoothing):
//!   1. **Level 1 — Native 5-Minute Bar NTP + Intraday MTP (`Bar5mNet`, `L = 78` 5m bars = 1 full day)**:
//!      - Trained strictly on raw scale-invariant 5-minute bar streams (`97.2M` bars across `1,469`
//!        survivorship-free stocks, ZERO static `(log_sig, log_adv, beta)` identity inputs).
//!      - Predicts next-5m bar 5-DOF distributions (`r_idio, s_rng, u_loc, w_vol, vwap`) and zero-bounce
//!        MTP (`5m, 20m, 1h, 1d, 5d`, strictly from `open[g+1]`) + forward realized log-volatility.
//!      - Emits `8` strictly-causal (`<= d 15:25 ET`) daily learned 5m microstructure tokens `z_5m[d, j]`:
//!        `(mu_20m, mu_1d, mu_5d, log_rv_20m, log_rv_1d, log_rv_5d, ntp_surp_ret, ntp_surp_vol)`.
//!   2. **Level 2 — Cross-Sectionally Standardized Daily + 5m-Token Macro NTP + MTP (`MacroDailyNet`, `L = 256` days)**:
//!      - 1 token = 1 real trading day (`256` consecutive days = 1 full year; ZERO 4-day phase-shift jitter!).
//!      - EVERY daily bar and Level-1 5m token channel is strictly causally cross-sectionally standardized
//!        across all 500 PIT peers on day `d` (`mean=0, std=1`) so the trunk CANNOT memorize `2017–2021`
//!        ZIRP absolute volatility/volume regimes.
//!      - Same-day cross-sectional mini-batches (`K = 4` days × `S = 64` PIT stocks = `256` sequences) trained
//!        densely across all `256` days with:
//!          (a) Next-Day NTP (`5` daily DOFs × `64` bins),
//!          (b) Multi-Day MTP (`5d, 20d, 60d, 120d` × `64` bins + forward `log_rv` with detached `vol_ctx`),
//!          (c) Within-Day Cross-Sectional Pearson IC loss on distributional expectations `(mu_20d, mu_60d, mu_120d)`,
//!          (d) Exact Martingale / Overlap Physics Consistency (`Var(Δmu_h) / Var(mu_h)` on `60d/120d`).
//!      - Trains BOTH an exact `Daily-Only` ablation (`z_5m = 0`) and `Daily + 5m-NTP` side-by-side!
//!   3. **Stage 2 — Exact Gârleanu–Pedersen (2013) Multi-Period Convex Cost MPC (`eval_truth.rs`)**:
//!      - Measures causal signal daily persistence `rho_1` strictly on `train_days` (`< eval_year - 92d`)
//!        and sets exact discounted persistence horizon `H_eff = (1 - rho_1^H) / (1 - rho_1)` inside the
//!        exact parameter-free IBKR cost-aware QP (`solve_exact_factor_cost_qp`) with learned 60d forward
//!        volatility `sigma_pred = sigma_1d * exp(log_rv_60d)`. ZERO EMA crutches!

use anyhow::{bail, Context, Result};
use clap::Args;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shared::bars::{bar_file_path, BarFile};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use super::dataset::{bf16_to_f32, f32_to_bf16, BARS_PER_DAY_5M};
use super::dense_axial::utc_year_start_ms;
use super::eval_truth::{
    run_truth_backtest, solve_exact_soft_factor_cost_qp, summarize_truth, CausalSoftRiskModel,
    PitDailyCorpus, TruthDayLog, TruthSummary, N_RAW_FEAT,
};
use super::mpc::base_half_spread;

pub const N_BAR_OBS: usize = 8;
pub const N_MODEL_IN: usize = 16;
/// Level-2 MacroDailyNet input width (`16` = exact `v10` checkpoint-compatible layout):
/// `[0..6] daily_cs, [6] lp_idio_cs, [7] window_pos_t (slope anchor for lp0), [8..16] 8x unsigned 5m tokens`.
pub const N_MACRO_IN: usize = 16;
pub const N_NTP_DOF: usize = 5;
const NTP_OBS_COLS: [usize; N_NTP_DOF] = [1, 2, 3, 5, 6];
const NTP_DOF_NAMES: [&str; N_NTP_DOF] = ["r_idio", "s_rng", "u_loc", "w_vol", "vwap"];

pub const MTP_BAR_HORIZONS: [usize; 5] = [1, 4, 12, 78, 390];
pub const N_MTP_BAR: usize = MTP_BAR_HORIZONS.len();
const MTP_BAR_NAMES: [&str; N_MTP_BAR] = ["5m", "20m", "1h", "1d", "5d"];

pub const L_5M_CTX: usize = 78; // 1 full trading day (6 prev-close + 72 today up to 15:25 ET)
pub const N_Z5M_FEAT: usize = 8;
pub const L_DAY_CTX: usize = 256; // 1 full trading year (1 token = 1 real trading day!)
pub const N_DAY_RAW_IN: usize = 6;
pub const N_DAY_NTP_DOF: usize = 5;
pub const MTP_DAY_HORIZONS: [usize; 4] = [5, 20, 60, 120];
pub const N_MTP_DAY: usize = MTP_DAY_HORIZONS.len();
const MTP_DAY_NAMES: [&str; N_MTP_DAY] = ["5d", "20d", "60d", "120d"];

pub const N_QUANT_BINS: usize = 64;
pub const SLOT_1525: usize = 71;

const CACHE_MAGIC: &[u8; 8] = b"PIT5M001";
const CACHE_VERSION: u32 = 1;
const RANGE_TO_SIGMA: f64 = 1.665_109_222_315_395_2;

#[derive(Clone, Debug, Args)]
pub struct NtpMtpArgs {
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("bars"))]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_json: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_daily_corpus_N1469.bin"))]
    pub corpus_cache: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_5m_stream_N1469.bin"))]
    pub stream_cache: PathBuf,
    #[arg(long, default_value_t = 500)]
    pub pit_top_k: usize,
    #[arg(long, default_value = "ntp_mtp_v13_axial")]
    pub run: String,
    /// Use high-frequency 15m realized beta (`beta_15m`) in the QP neutrality constraint (`false` = `beta_60d`).
    #[arg(long, default_value_t = false)]
    pub use_beta15m_qp: bool,
    /// Enable strictly-causal Axial Cross-Stock Latent-Factor Attention (`M=16`) inside `MacroDailyNet`.
    #[arg(long, default_value_t = false)]
    pub cross_stock: bool,
    /// Number of soft Markowitz PCA risk factors in the exact Cholesky-Newton covariance QP (`0` = Dollar+Beta only).
    #[arg(long, default_value_t = 0)]
    pub soft_pca_k: usize,
    /// Enable GP-2013 per-stock liquidity-horizon attenuation (`tau_j`) inside Stage 2 MPC.
    #[arg(long, default_value_t = false)]
    pub liq_atten: bool,
    /// Normalize Stage 2 MPC horizon weights and `H_eff` strictly over active (`cal_slope > 0`) horizons.
    #[arg(long, default_value_t = false)]
    pub active_h_norm: bool,
    /// Compute L1 5m surprise tokens strictly on today's intraday session (`t = 6..77`) instead of full `0..76`.
    #[arg(long, default_value_t = false)]
    pub intraday_surp_only: bool,
    /// Warmup start step for `l_pers` (0 = exact v10 constant `1.0` from step 1; e.g. 120 = linear ramp 120..280).
    #[arg(long, default_value_t = 0)]
    pub pers_warmup: usize,
    /// Dev years ONLY by default (`2026` is LOCKED per GEMINI.md!).
    #[arg(long, default_value = "2022,2023,2024,2025")]
    pub years: String,
    /// Explicit safety lock: must be `true` to evaluate locked `2026` holdout.
    #[arg(long, default_value_t = false)]
    pub unlock_2026: bool,
    /// Comma-separated independent seeds (`101` during dev; multi-seed for final verification).
    #[arg(long, default_value = "101")]
    pub seeds: String,
    /// Level-1 5m transformer width (`128`).
    #[arg(long, default_value_t = 128)]
    pub d_model: i64,
    #[arg(long, default_value_t = 4)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 4)]
    pub n_heads: i64,
    #[arg(long, default_value_t = 0.10)]
    pub dropout: f64,
    #[arg(long, default_value_t = 192)]
    pub batch_size: usize,
    /// Level-1 5m pretraining steps per fold (`1200` ~ 19s/yr).
    #[arg(long, default_value_t = 1200)]
    pub steps: usize,
    /// Level-2 daily cross-sectional macro pretraining steps per fold (`700` ~ 22s/yr, pure generative!).
    #[arg(long, default_value_t = 700)]
    pub macro_steps: usize,
    /// Level-2 daily transformer width (`64` -> `2` heads of `32`, ~145k params, 32-aligned RDNA4 BF16).
    #[arg(long, default_value_t = 64)]
    pub macro_d_model: i64,
    #[arg(long, default_value_t = 2)]
    pub macro_layers: usize,
    #[arg(long, default_value_t = 0.25)]
    pub macro_dropout: f64,
    /// Soft-minimax Group-DRO temperature across distinct training years.
    #[arg(long, default_value_t = 20.0)]
    pub dro_tau: f64,
    /// Weight on auxiliary within-day CS-IC loss (`0.0` = pure proper-scoring-rule generative NTP+MTP!).
    #[arg(long, default_value_t = 0.0)]
    pub ic_weight: f64,
    #[arg(long, default_value_t = 1.5e-3)]
    pub lr: f64,
    #[arg(long, default_value_t = 0.08)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 20.0)]
    pub gamma: f64,
    #[arg(long, default_value_t = 0.50)]
    pub alpha_shrink: f64,
    #[arg(long, default_value_t = 1.8)]
    pub max_gross: f64,
    #[arg(long, default_value_t = 0.025)]
    pub max_single_w: f64,
    #[arg(long, default_value_t = 4)]
    pub readout_train_stride: usize,
    #[arg(long, default_value_t = 1)]
    pub n_trials: usize,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    pub build_cache_only: bool,
    /// Load frozen checkpoints (`training/ntp_mtp_runs/{run}_{yr}/`) instead of training (fast reproducible replay).
    #[arg(long, default_value_t = false)]
    pub eval_only: bool,
    /// Optional path to export full day-by-day holdings, trades, signals, and stock-level PnL JSON for interactive viewing.
    #[arg(long)]
    pub dump_portfolio_json: Option<PathBuf>,
    /// Evaluate all 7 Stage-2 QP risk-model ablations in ONE inference pass (reuses L1+L2 panels, <2s CPU overhead).
    #[arg(long, default_value_t = false)]
    pub sweep_qp: bool,
}

// =================================================================================================
// Compact Strictly-PIT 5-Minute Bar Stream Cache (`Pit5mCache`, byte-compatible with v1..v4 cache!)
// =================================================================================================

pub struct Pit5mCache {
    pub n_days: usize,
    pub n_stocks: usize,
    pub spy_r: Vec<f32>,
    pub spy_s: Vec<f32>,
    pub spy_open: Vec<f32>,
    pub spy_close: Vec<f32>,
    pub day_block: Vec<u32>,
    pub n_blocks: usize,
    pub obs_bf16: Vec<u16>,
    pub open_px: Vec<f32>,
    pub close_px: Vec<f32>,
    pub valid_mask: Vec<u8>,
}

#[inline]
fn ny_ymd_and_slot(ts_ms: i64) -> Option<((i32, u32, u32), usize)> {
    use chrono::{Datelike, TimeZone, Timelike, Utc};
    use chrono_tz::America::New_York;
    let dt = Utc.timestamp_millis_opt(ts_ms).single()?.with_timezone(&New_York);
    let min = (dt.hour() * 60 + dt.minute()) as i32;
    if !(570..=955).contains(&min) || (min - 570) % 5 != 0 {
        return None;
    }
    Some(((dt.year(), dt.month(), dt.day()), ((min - 570) / 5) as usize))
}

impl Pit5mCache {
    pub fn load_or_build(
        bars_dir: &Path,
        corpus: &PitDailyCorpus,
        cache_path: &Path,
    ) -> Result<Self> {
        if cache_path.exists() {
            match Self::load(cache_path, corpus.n_days, corpus.n_stocks) {
                Ok(c) => return Ok(c),
                Err(e) => {
                    eprintln!("  [Pit5mCache] cache {} unusable ({e}); rebuilding...", cache_path.display());
                }
            }
        }
        let built = Self::build(bars_dir, corpus)?;
        if let Some(p) = cache_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        built.save(cache_path)?;
        Ok(built)
    }

    fn build(bars_dir: &Path, corpus: &PitDailyCorpus) -> Result<Self> {
        let t0 = Instant::now();
        let n_days = corpus.n_days;
        let n_stocks = corpus.n_stocks;
        let mut date_to_day: HashMap<(i32, u32, u32), usize> = HashMap::with_capacity(n_days * 2);
        for (d, &ymd) in corpus.day_ymd.iter().enumerate() {
            date_to_day.insert(ymd, d);
        }

        let n_grid = n_days * BARS_PER_DAY_5M;
        let mut spy_open = vec![0.0f32; n_grid];
        let mut spy_close = vec![0.0f32; n_grid];
        let mut spy_r = vec![0.0f32; n_grid];
        let mut spy_s = vec![0.0f32; n_grid];
        {
            let spy_path = bar_file_path(bars_dir, "SPY", 300);
            let bf = BarFile::open(&spy_path).with_context(|| format!("open {}", spy_path.display()))?;
            let mut spy_hi = vec![0.0f32; n_grid];
            let mut spy_lo = vec![0.0f32; n_grid];
            for b in bf.bars() {
                if let Some((ymd, slot)) = ny_ymd_and_slot(b.ts()) {
                    if let Some(&d) = date_to_day.get(&ymd) {
                        let g = d * BARS_PER_DAY_5M + slot;
                        let o = b.open;
                        let c = b.close;
                        if o.is_finite() && c.is_finite() && o > 0.0 && c > 0.0 {
                            spy_open[g] = o;
                            spy_close[g] = c;
                            spy_hi[g] = b.high.max(o).max(c);
                            spy_lo[g] = b.low.min(o).min(c).max(1e-4);
                        }
                    }
                }
            }
            let mut prev_c = 0.0f64;
            for g in 0..n_grid {
                if spy_close[g] > 0.0 {
                    let c = f64::from(spy_close[g]);
                    if prev_c > 0.0 {
                        let lr = (c / prev_c).ln();
                        spy_r[g] = (lr / 0.0012).clamp(-15.0, 15.0) as f32;
                    }
                    let rng = (f64::from(spy_hi[g]) / f64::from(spy_lo[g])).max(1.0).ln();
                    spy_s[g] = (rng / (RANGE_TO_SIGMA * 0.0012)).clamp(0.0, 15.0) as f32;
                    prev_c = c;
                } else if prev_c > 0.0 {
                    spy_open[g] = prev_c as f32;
                    spy_close[g] = prev_c as f32;
                }
            }
        }

        let mut keep_day = vec![false; n_stocks * n_days];
        for j in 0..n_stocks {
            for d in 0..n_days {
                if corpus.pit_eligible[d * n_stocks + j] {
                    let lo = d.saturating_sub(8);
                    let hi = (d + 8).min(n_days - 1);
                    for u in lo..=hi {
                        if corpus.active[u * n_stocks + j] {
                            keep_day[j * n_days + u] = true;
                        }
                    }
                }
            }
        }

        struct StockPacked {
            days: Vec<usize>,
            obs: Vec<u16>,
            open: Vec<f32>,
            close: Vec<f32>,
            valid: Vec<u8>,
        }
        let spy_close_ref = &spy_close;
        let per_stock: Vec<StockPacked> = (0..n_stocks)
            .into_par_iter()
            .map(|j| {
                let mut needed_days: Vec<usize> = Vec::new();
                for d in 0..n_days {
                    if keep_day[j * n_days + d] {
                        needed_days.push(d);
                    }
                }
                if needed_days.is_empty() {
                    return StockPacked {
                        days: Vec::new(),
                        obs: Vec::new(),
                        open: Vec::new(),
                        close: Vec::new(),
                        valid: Vec::new(),
                    };
                }
                let mut day_pos: HashMap<usize, usize> = HashMap::with_capacity(needed_days.len() * 2);
                for (bi, &d) in needed_days.iter().enumerate() {
                    day_pos.insert(d, bi);
                }
                let nb = needed_days.len();
                let mut obs = vec![0u16; nb * BARS_PER_DAY_5M * N_BAR_OBS];
                let mut open = vec![0.0f32; nb * BARS_PER_DAY_5M];
                let mut close = vec![0.0f32; nb * BARS_PER_DAY_5M];
                let mut valid = vec![0u8; nb * BARS_PER_DAY_5M];

                let path = bar_file_path(bars_dir, &corpus.symbols[j], 300);
                if let Ok(bf) = BarFile::open(&path) {
                    let mut raw_hi = vec![0.0f32; nb * BARS_PER_DAY_5M];
                    let mut raw_lo = vec![0.0f32; nb * BARS_PER_DAY_5M];
                    let mut raw_vol = vec![0.0f32; nb * BARS_PER_DAY_5M];
                    let mut raw_vw = vec![0.0f32; nb * BARS_PER_DAY_5M];
                    let mut raw_tr = vec![0u32; nb * BARS_PER_DAY_5M];
                    let mut prev_close_by_day = vec![0.0f64; n_days];
                    let mut last_c_global = 0.0f64;
                    let mut last_d_seen = usize::MAX;

                    for b in bf.bars() {
                        if let Some((ymd, slot)) = ny_ymd_and_slot(b.ts()) {
                            if let Some(&d) = date_to_day.get(&ymd) {
                                let o = b.open;
                                let c = b.close;
                                if !o.is_finite() || !c.is_finite() || o <= 0.0 || c <= 0.0 {
                                    continue;
                                }
                                if d != last_d_seen {
                                    prev_close_by_day[d] = last_c_global;
                                    last_d_seen = d;
                                }
                                last_c_global = f64::from(c);
                                if let Some(&bi) = day_pos.get(&d) {
                                    let idx = bi * BARS_PER_DAY_5M + slot;
                                    open[idx] = o;
                                    close[idx] = c;
                                    raw_hi[idx] = b.high.max(o).max(c);
                                    raw_lo[idx] = b.low.min(o).min(c).max(1e-4);
                                    raw_vol[idx] = b.volume.max(0.0);
                                    raw_vw[idx] = if b.vwap.is_finite() && b.vwap > 0.0 { b.vwap } else { c };
                                    raw_tr[idx] = b.trades;
                                    valid[idx] = 1;
                                }
                            }
                        }
                    }

                    for (bi, &d) in needed_days.iter().enumerate() {
                        let c_idx = d * n_stocks + j;
                        let sig_1d = f64::from(corpus.sigma_1d[c_idx]).clamp(0.005, 0.15);
                        let sig_bar = sig_1d / (BARS_PER_DAY_5M as f64).sqrt();
                        let beta = f64::from(corpus.beta_60d[c_idx]).clamp(-0.5, 3.0);
                        let bar_adv = (f64::from(corpus.daily_adv[c_idx]).max(1e6)) / (BARS_PER_DAY_5M as f64);
                        let bar_tr_base = (bar_adv / 15_000.0).clamp(5.0, 5000.0);
                        let mut prev_c = prev_close_by_day[d];
                        let mut prev_spy_c = if d > 0 {
                            f64::from(spy_close_ref[(d - 1) * BARS_PER_DAY_5M + (BARS_PER_DAY_5M - 1)])
                        } else {
                            0.0
                        };

                        for s in 0..BARS_PER_DAY_5M {
                            let idx = bi * BARS_PER_DAY_5M + s;
                            let g_spy = d * BARS_PER_DAY_5M + s;
                            let cur_spy_c = f64::from(spy_close_ref[g_spy]);
                            let spy_lr = if cur_spy_c > 0.0 && prev_spy_c > 0.0 {
                                (cur_spy_c / prev_spy_c).ln()
                            } else {
                                0.0
                            };
                            if cur_spy_c > 0.0 {
                                prev_spy_c = cur_spy_c;
                            }

                            let dst = idx * N_BAR_OBS;
                            if valid[idx] == 1 {
                                let o = f64::from(open[idx]);
                                let c = f64::from(close[idx]);
                                let h = f64::from(raw_hi[idx]);
                                let l = f64::from(raw_lo[idx]);
                                let dv = f64::from(raw_vol[idx]) * c;
                                let vw = f64::from(raw_vw[idx]);
                                let tr = f64::from(raw_tr[idx]);

                                let lr = if prev_c > 0.0 { (c / prev_c).ln() } else { (c / o).ln() };
                                let r_norm = (lr / sig_bar).clamp(-15.0, 15.0);
                                let r_idio = ((lr - beta * spy_lr) / sig_bar).clamp(-15.0, 15.0);
                                let s_rng = ((h / l).max(1.0).ln() / (RANGE_TO_SIGMA * sig_bar)).clamp(0.0, 15.0);
                                let span = (h - l).max(1e-6 * c);
                                let u_loc = (2.0 * (c - l) / span - 1.0).clamp(-1.0, 1.0);
                                let v_loc = (2.0 * (o - l) / span - 1.0).clamp(-1.0, 1.0);
                                let w_vol = ((dv + 1.0) / (bar_adv + 1.0)).ln().clamp(-6.0, 6.0);
                                let vw_dev = ((c - vw) / (c * sig_bar)).clamp(-8.0, 8.0);
                                let l_tr = ((tr + 1.0) / (bar_tr_base + 1.0)).ln().clamp(-6.0, 6.0);

                                obs[dst] = f32_to_bf16(r_norm as f32);
                                obs[dst + 1] = f32_to_bf16(r_idio as f32);
                                obs[dst + 2] = f32_to_bf16(s_rng as f32);
                                obs[dst + 3] = f32_to_bf16(u_loc as f32);
                                obs[dst + 4] = f32_to_bf16(v_loc as f32);
                                obs[dst + 5] = f32_to_bf16(w_vol as f32);
                                obs[dst + 6] = f32_to_bf16(vw_dev as f32);
                                obs[dst + 7] = f32_to_bf16(l_tr as f32);
                                prev_c = c;
                            } else {
                                if prev_c > 0.0 {
                                    open[idx] = prev_c as f32;
                                    close[idx] = prev_c as f32;
                                }
                                obs[dst + 5] = f32_to_bf16(-4.0);
                                obs[dst + 7] = f32_to_bf16(-4.0);
                            }
                        }
                    }
                }
                StockPacked { days: needed_days, obs, open, close, valid }
            })
            .collect();

        let n_blocks: usize = per_stock.iter().map(|s| s.days.len()).sum();
        let mut day_block = vec![u32::MAX; n_stocks * n_days];
        let mut obs_bf16 = Vec::with_capacity(n_blocks * BARS_PER_DAY_5M * N_BAR_OBS);
        let mut open_px = Vec::with_capacity(n_blocks * BARS_PER_DAY_5M);
        let mut close_px = Vec::with_capacity(n_blocks * BARS_PER_DAY_5M);
        let mut valid_mask = Vec::with_capacity(n_blocks * BARS_PER_DAY_5M);

        let mut cur_blk = 0u32;
        for (j, sp) in per_stock.into_iter().enumerate() {
            for &d in &sp.days {
                day_block[j * n_days + d] = cur_blk;
                cur_blk += 1;
            }
            obs_bf16.extend_from_slice(&sp.obs);
            open_px.extend_from_slice(&sp.open);
            close_px.extend_from_slice(&sp.close);
            valid_mask.extend_from_slice(&sp.valid);
        }

        println!(
            "Built Pit5mCache in {:.2}s: {} stock-day blocks ({:.1}M 5m bars)",
            t0.elapsed().as_secs_f64(),
            n_blocks,
            (n_blocks * BARS_PER_DAY_5M) as f64 / 1e6
        );
        Ok(Self {
            n_days,
            n_stocks,
            spy_r,
            spy_s,
            spy_open,
            spy_close,
            day_block,
            n_blocks,
            obs_bf16,
            open_px,
            close_px,
            valid_mask,
        })
    }

    fn save(&self, path: &Path) -> Result<()> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
        w.write_all(CACHE_MAGIC)?;
        w.write_all(&CACHE_VERSION.to_le_bytes())?;
        w.write_all(&(self.n_days as u32).to_le_bytes())?;
        w.write_all(&(self.n_stocks as u32).to_le_bytes())?;
        w.write_all(&(self.n_blocks as u64).to_le_bytes())?;
        w.write_all(bytemuck::cast_slice(&self.spy_r))?;
        w.write_all(bytemuck::cast_slice(&self.spy_s))?;
        w.write_all(bytemuck::cast_slice(&self.spy_open))?;
        w.write_all(bytemuck::cast_slice(&self.spy_close))?;
        w.write_all(bytemuck::cast_slice(&self.day_block))?;
        w.write_all(bytemuck::cast_slice(&self.obs_bf16))?;
        w.write_all(bytemuck::cast_slice(&self.open_px))?;
        w.write_all(bytemuck::cast_slice(&self.close_px))?;
        w.write_all(&self.valid_mask)?;
        w.flush()?;
        Ok(())
    }

    fn load(path: &Path, exp_days: usize, exp_stocks: usize) -> Result<Self> {
        let t0 = Instant::now();
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            bail!("bad Pit5mCache magic");
        }
        let mut u4 = [0u8; 4];
        r.read_exact(&mut u4)?;
        let ver = u32::from_le_bytes(u4);
        if ver != CACHE_VERSION {
            bail!("unsupported Pit5mCache version {ver}");
        }
        r.read_exact(&mut u4)?;
        let n_days = u32::from_le_bytes(u4) as usize;
        r.read_exact(&mut u4)?;
        let n_stocks = u32::from_le_bytes(u4) as usize;
        if n_days != exp_days || n_stocks != exp_stocks {
            bail!("Pit5mCache shape mismatch ({n_days}x{n_stocks} vs {exp_days}x{exp_stocks})");
        }
        let mut u8b = [0u8; 8];
        r.read_exact(&mut u8b)?;
        let n_blocks = u64::from_le_bytes(u8b) as usize;

        let n_grid = n_days * BARS_PER_DAY_5M;
        let mut spy_r = vec![0.0f32; n_grid];
        let mut spy_s = vec![0.0f32; n_grid];
        let mut spy_open = vec![0.0f32; n_grid];
        let mut spy_close = vec![0.0f32; n_grid];
        let mut day_block = vec![0u32; n_stocks * n_days];
        let mut obs_bf16 = vec![0u16; n_blocks * BARS_PER_DAY_5M * N_BAR_OBS];
        let mut open_px = vec![0.0f32; n_blocks * BARS_PER_DAY_5M];
        let mut close_px = vec![0.0f32; n_blocks * BARS_PER_DAY_5M];
        let mut valid_mask = vec![0u8; n_blocks * BARS_PER_DAY_5M];

        r.read_exact(bytemuck::cast_slice_mut(&mut spy_r))?;
        r.read_exact(bytemuck::cast_slice_mut(&mut spy_s))?;
        r.read_exact(bytemuck::cast_slice_mut(&mut spy_open))?;
        r.read_exact(bytemuck::cast_slice_mut(&mut spy_close))?;
        r.read_exact(bytemuck::cast_slice_mut(&mut day_block))?;
        r.read_exact(bytemuck::cast_slice_mut(&mut obs_bf16))?;
        r.read_exact(bytemuck::cast_slice_mut(&mut open_px))?;
        r.read_exact(bytemuck::cast_slice_mut(&mut close_px))?;
        r.read_exact(&mut valid_mask)?;

        println!(
            "Loaded Pit5mCache in {:.2}s: {} stock-day blocks ({:.1}M 5m bars)",
            t0.elapsed().as_secs_f64(),
            n_blocks,
            (n_blocks * BARS_PER_DAY_5M) as f64 / 1e6
        );
        Ok(Self {
            n_days,
            n_stocks,
            spy_r,
            spy_s,
            spy_open,
            spy_close,
            day_block,
            n_blocks,
            obs_bf16,
            open_px,
            close_px,
            valid_mask,
        })
    }

    #[inline]
    fn bar_idx(&self, j: usize, g: usize) -> Option<usize> {
        let d = g / BARS_PER_DAY_5M;
        if d >= self.n_days {
            return None;
        }
        let blk = self.day_block[j * self.n_days + d];
        if blk == u32::MAX {
            None
        } else {
            Some((blk as usize) * BARS_PER_DAY_5M + (g % BARS_PER_DAY_5M))
        }
    }

    /// Extract pure scale-invariant 5-minute bar sequence (`L_5M_CTX = 78` consecutive 5m bars ending at `g_end`).
    /// ZERO static `(log_sig, log_adv, beta)` identity inputs!
    fn extract_5m_window(&self, j: usize, g_end: usize, out: &mut [f32]) -> bool {
        if g_end + 1 < L_5M_CTX {
            return false;
        }
        let Some(end_bi) = self.bar_idx(j, g_end) else {
            return false;
        };
        if self.valid_mask[end_bi] == 0 || self.close_px[end_bi] <= 0.0 {
            return false;
        }
        let g_start = g_end + 1 - L_5M_CTX;
        let mut r4_ring = [0.0f32; 4];
        let mut s4_ring = [0.0f32; 4];
        let mut w4_ring = [0.0f32; 4];
        for t in 0..L_5M_CTX {
            let g = g_start + t;
            let slot = g % BARS_PER_DAY_5M;
            let dst = t * N_MODEL_IN;
            if let Some(bi) = self.bar_idx(j, g) {
                let src = bi * N_BAR_OBS;
                for c in 0..N_BAR_OBS {
                    out[dst + c] = bf16_to_f32(self.obs_bf16[src + c]);
                }
            } else {
                for c in 0..N_BAR_OBS {
                    out[dst + c] = 0.0;
                }
                out[dst + 5] = -4.0;
                out[dst + 7] = -4.0;
            }
            out[dst + 8] = self.spy_r[g];
            out[dst + 9] = self.spy_s[g];
            let ang = 2.0 * std::f32::consts::PI * (slot as f32) / (BARS_PER_DAY_5M as f32);
            out[dst + 10] = ang.sin();
            out[dst + 11] = ang.cos();
            out[dst + 12] = if slot == 0 { 1.0 } else { 0.0 };

            r4_ring[t & 3] = out[dst + 1];
            s4_ring[t & 3] = out[dst + 2];
            w4_ring[t & 3] = out[dst + 5];
            let k_cnt = (t + 1).min(4) as f32;
            out[dst + 13] = (r4_ring.iter().take((t + 1).min(4)).sum::<f32>() / k_cnt.sqrt()).clamp(-6.0, 6.0);
            out[dst + 14] = (s4_ring.iter().take((t + 1).min(4)).sum::<f32>() / k_cnt - 1.0).clamp(-4.0, 6.0);
            out[dst + 15] = (w4_ring.iter().take((t + 1).min(4)).sum::<f32>() / k_cnt).clamp(-6.0, 6.0);
        }
        true
    }

    #[inline]
    fn mtp_bar_target(
        &self,
        corpus: &PitDailyCorpus,
        j: usize,
        g: usize,
        h: usize,
        max_g_excl: usize,
    ) -> Option<(f32, f32)> {
        let g_entry = g + 1;
        let g_exit = if h == 1 { g_entry } else { g_entry + h };
        if g_exit >= max_g_excl {
            return None;
        }
        let b1 = self.bar_idx(j, g_entry)?;
        let b2 = self.bar_idx(j, g_exit)?;
        if self.valid_mask[b1] == 0 || self.valid_mask[b2] == 0 {
            return None;
        }
        let p1 = f64::from(self.open_px[b1]);
        let p2 = if h == 1 { f64::from(self.close_px[b2]) } else { f64::from(self.open_px[b2]) };
        let sp1 = f64::from(self.spy_open[g_entry]);
        let sp2 = if h == 1 { f64::from(self.spy_close[g_exit]) } else { f64::from(self.spy_open[g_exit]) };
        if p1 <= 0.0 || p2 <= 0.0 || sp1 <= 0.0 || sp2 <= 0.0 {
            return None;
        }
        let d = g / BARS_PER_DAY_5M;
        let c_idx = d * self.n_stocks + j;
        let sig_bar = f64::from(corpus.sigma_1d[c_idx]).clamp(0.005, 0.15) / (BARS_PER_DAY_5M as f64).sqrt();
        let beta = f64::from(corpus.beta_60d[c_idx]).clamp(-0.5, 3.0);
        let r_simple = p2 / p1 - 1.0;
        let spy_simple = sp2 / sp1 - 1.0;
        let z_ret = ((r_simple - beta * spy_simple) / (sig_bar * (h as f64).sqrt())).clamp(-15.0, 15.0);

        let step = if h <= 12 { 1 } else if h <= 78 { 2 } else { 5 };
        let mut sum_r2 = 0.0f64;
        let mut cnt = 0.0f64;
        let mut u = g_entry;
        while u <= g_exit {
            if let Some(bu) = self.bar_idx(j, u) {
                if self.valid_mask[bu] == 1 {
                    let rb = f64::from(bf16_to_f32(self.obs_bf16[bu * N_BAR_OBS]));
                    sum_r2 += rb * rb;
                    cnt += 1.0;
                }
            }
            u += step;
        }
        let mean_r2 = if cnt > 0.0 { (sum_r2 / cnt).max(0.02) } else { 1.0 };
        let log_rv = (0.5 * mean_r2.ln()).clamp(-3.0, 3.0);
        Some((z_ret as f32, log_rv as f32))
    }
}

/// Compute strictly-causal trailing 30-day **15-minute realized beta** (`beta_15m[d, j]`, `[T * N]`)
/// directly from `Pit5mCache` (`u < d`, completed past trading days only, ZERO lookahead!).
/// Uses 25 non-overlapping 15m intraday returns/day (~750 obs/30d -> 12.5x higher precision than 60d daily,
/// only 5% shrinkage toward 1.0 -> eliminates the +0.25..+0.28 Vasicek beta-leakage bug!).
pub fn compute_causal_beta_15m(cache: &Pit5mCache, corpus: &PitDailyCorpus) -> Vec<f32> {
    let t0 = Instant::now();
    let t_d = corpus.n_days;
    let n = corpus.n_stocks;
    let win = 30usize;

    let per_j: Vec<Vec<f32>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut s_xy = vec![0.0f64; t_d];
            let mut s_xx = vec![0.0f64; t_d];
            let mut cnt = vec![0u32; t_d];
            for u in 0..t_d {
                let blk = cache.day_block[j * t_d + u];
                if blk == u32::MAX {
                    continue;
                }
                let b0 = (blk as usize) * BARS_PER_DAY_5M;
                let g0 = u * BARS_PER_DAY_5M;
                // 25 non-overlapping 15m intraday intervals: slots [1..4], [4..7], ..., [73..76] (skipping overnight gap!)
                for k in 0..25 {
                    let s0 = 1 + k * 3;
                    let s1 = s0 + 3;
                    if cache.valid_mask[b0 + s0] == 1 && cache.valid_mask[b0 + s1] == 1 {
                        let p0 = f64::from(cache.close_px[b0 + s0]);
                        let p1 = f64::from(cache.close_px[b0 + s1]);
                        let sp0 = f64::from(cache.spy_close[g0 + s0]);
                        let sp1 = f64::from(cache.spy_close[g0 + s1]);
                        if p0 > 0.0 && p1 > 0.0 && sp0 > 0.0 && sp1 > 0.0 {
                            let rj = (p1 / p0 - 1.0).clamp(-0.15, 0.15);
                            let rs = (sp1 / sp0 - 1.0).clamp(-0.08, 0.08);
                            s_xy[u] += rj * rs;
                            s_xx[u] += rs * rs;
                            cnt[u] += 1;
                        }
                    }
                }
            }
            let mut out_j = vec![1.0f32; t_d];
            let (mut run_xy, mut run_xx, mut run_c) = (0.0f64, 0.0f64, 0u32);
            for d in 0..t_d {
                // Strictly causal: day `d` uses ONLY `u in [d-win .. d-1]`!
                if d >= 1 {
                    run_xy += s_xy[d - 1];
                    run_xx += s_xx[d - 1];
                    run_c += cnt[d - 1];
                }
                if d > win {
                    run_xy -= s_xy[d - 1 - win];
                    run_xx -= s_xx[d - 1 - win];
                    run_c -= cnt[d - 1 - win];
                }
                let b_prior = f64::from(corpus.beta_60d[d * n + j]).clamp(0.2, 2.5);
                if run_c >= 100 && run_xx > 1e-7 {
                    let b_raw = (run_xy / run_xx).clamp(0.0, 3.2);
                    // Only 5% shrinkage toward 1.0 (precision ~750 15m obs!)
                    out_j[d] = (0.95 * b_raw + 0.05 * 1.0).clamp(0.15, 3.0) as f32;
                } else {
                    out_j[d] = b_prior as f32;
                }
            }
            out_j
        })
        .collect();

    let mut out = vec![1.0f32; t_d * n];
    for j in 0..n {
        for d in 0..t_d {
            out[d * n + j] = per_j[j][d];
        }
    }
    println!("Computed strictly-causal 30d 15m Realized Beta (`beta_15m`) in {:.2}s", t0.elapsed().as_secs_f64());
    out
}

// =================================================================================================
// Strictly-Causal Cross-Sectionally Standardized Daily Table (`DailyTokenTable`, exact v10 parity!)
// =================================================================================================

pub struct DailyTokenTable {
    pub n_days: usize,
    pub n_stocks: usize,
    /// Cross-sectionally standardized daily raw bar DOFs `[T * N * 6]`:
    /// `[r_1d_idio, gap_1d, hl_range_1d, close_pos_1d, rel_dv_1d, vwap_dev_1d]` (strictly `<= d`).
    pub daily_cs: Vec<f32>,
    /// Cumulative cross-sectionally demeaned idiosyncratic log-price `[T * N]`.
    pub lp_idio_cs: Vec<f32>,
    /// Detached risk-state context `[T * N * 2]`: `[log_sig_cs, log_adv_cs]` (ONLY fed to vol head!).
    pub vol_ctx: Vec<f32>,
    /// Strictly forward `beta_60d`-neutral vol-scaled simple returns `[T * N * 4]` for `[5d, 20d, 60d, 120d]`.
    pub y_macro_z: Vec<f32>,
    /// Forward realized log-vol ratios `[T * N * 4]` for `[5d, 20d, 60d, 120d]`.
    pub rv_macro: Vec<f32>,
}

impl DailyTokenTable {
    pub fn build(corpus: &PitDailyCorpus, fac_basis: &[f32]) -> Self {
        let t0 = Instant::now();
        let t_d = corpus.n_days;
        let n = corpus.n_stocks;

        // Forward beta-neutral vol-scaled simple returns (exact v10 cross-sectional OLS orthogonalization!)
        let ys: Vec<Vec<f32>> = MTP_DAY_HORIZONS
            .iter()
            .map(|&h| corpus.forward_idio_simple_return(fac_basis, 2, h))
            .collect();
        let mut y_macro_z = vec![f32::NAN; t_d * n * N_MTP_DAY];
        let mut rv_macro = vec![0.0f32; t_d * n * N_MTP_DAY];

        for d in 0..t_d {
            let base = d * n;
            for j in 0..n {
                let idx = base + j;
                if !corpus.pit_eligible[idx] {
                    continue;
                }
                let sig = f64::from(corpus.sigma_1d[idx]).clamp(0.005, 0.15);
                for hi in 0..N_MTP_DAY {
                    let yv = ys[hi][idx];
                    if yv.is_finite() {
                        y_macro_z[idx * N_MTP_DAY + hi] = yv.clamp(-5.0, 5.0);
                    }
                    let h_len = MTP_DAY_HORIZONS[hi];
                    if d + h_len < t_d {
                        let mut s2 = 0.0f64;
                        let mut c = 0.0f64;
                        for u in (d + 1)..=(d + h_len) {
                            let r = corpus.ret_1d_simple[(u - 1) * n + j];
                            if r.is_finite() {
                                let rn = (f64::from(r) / sig).clamp(-10.0, 10.0);
                                s2 += rn * rn;
                                c += 1.0;
                            }
                        }
                        let mr2 = if c > 0.0 { (s2 / c).max(0.02) } else { 1.0 };
                        rv_macro[idx * N_MTP_DAY + hi] = (0.5 * mr2.ln()).clamp(-3.0, 3.0) as f32;
                    }
                }
            }
        }

        // Cross-sectionally standardize the 6 raw daily bar DOFs + 2 detached risk-context channels on EVERY day `d`
        // strictly across active/PIT stocks using ONLY info `<= d` (exact v10 layout!).
        const RAW_COLS: [usize; N_DAY_RAW_IN] = [15, 1, 3, 4, 12, 5];
        let mut daily_cs = vec![0.0f32; t_d * n * N_DAY_RAW_IN];
        let mut vol_ctx = vec![0.0f32; t_d * n * 2];

        for d in 0..t_d {
            let base = d * n;
            let use_pit = (0..n).filter(|&j| corpus.pit_eligible[base + j]).count() >= 20;
            for (ci, &rcol) in RAW_COLS.iter().enumerate() {
                let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..n {
                    let ok = if use_pit { corpus.pit_eligible[base + j] } else { corpus.active[base + j] };
                    if ok {
                        let v = f64::from(corpus.raw_feat[(base + j) * N_RAW_FEAT + rcol]).clamp(-8.0, 8.0);
                        if v.is_finite() {
                            s += v;
                            s2 += v * v;
                            cnt += 1.0;
                        }
                    }
                }
                if cnt >= 10.0 {
                    let m = s / cnt;
                    let sd = (s2 / cnt - m * m).max(1e-6).sqrt();
                    for j in 0..n {
                        if corpus.active[base + j] {
                            let v = f64::from(corpus.raw_feat[(base + j) * N_RAW_FEAT + rcol]).clamp(-8.0, 8.0);
                            if v.is_finite() {
                                daily_cs[(base + j) * N_DAY_RAW_IN + ci] = ((v - m) / sd).clamp(-4.0, 4.0) as f32;
                            }
                        }
                    }
                }
            }
            for k in 0..2 {
                let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..n {
                    let ok = if use_pit { corpus.pit_eligible[base + j] } else { corpus.active[base + j] };
                    if ok {
                        let v = if k == 0 {
                            f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15).ln()
                        } else {
                            f64::from(corpus.daily_adv[base + j]).max(1e6).ln()
                        };
                        s += v;
                        s2 += v * v;
                        cnt += 1.0;
                    }
                }
                if cnt >= 10.0 {
                    let m = s / cnt;
                    let sd = (s2 / cnt - m * m).max(1e-6).sqrt();
                    for j in 0..n {
                        if corpus.active[base + j] {
                            let v = if k == 0 {
                                f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15).ln()
                            } else {
                                f64::from(corpus.daily_adv[base + j]).max(1e6).ln()
                            };
                            vol_ctx[(base + j) * 2 + k] = ((v - m) / sd).clamp(-4.0, 4.0) as f32;
                        }
                    }
                }
            }
        }

        let mut lp_idio_cs = vec![0.0f32; t_d * n];
        for j in 0..n {
            let mut acc = 0.0f64;
            for d in 0..t_d {
                let idx = d * n + j;
                if corpus.active[idx] {
                    acc += f64::from(daily_cs[idx * N_DAY_RAW_IN]);
                }
                lp_idio_cs[idx] = acc as f32;
            }
        }

        println!(
            "Built strictly-causal cross-sectional DailyTokenTable (4 horizons, v10-compatible) in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Self { n_days: t_d, n_stocks: n, daily_cs, lp_idio_cs, vol_ctx, y_macro_z, rv_macro }
    }
}

/// Cross-sectionally standardize Level-1 learned 5m tokens `[T * N * 8]` strictly per day `d` across PIT stocks!
fn standardize_z5m_cs(corpus: &PitDailyCorpus, raw_z5m: &[f32], max_day_excl: usize) -> Vec<f32> {
    let t_d = corpus.n_days;
    let n = corpus.n_stocks;
    let mut out = vec![0.0f32; t_d * n * N_Z5M_FEAT];
    for d in 0..max_day_excl.min(t_d) {
        let base = d * n;
        for c in 0..N_Z5M_FEAT {
            let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..n {
                if corpus.pit_eligible[base + j] {
                    let v = f64::from(raw_z5m[(base + j) * N_Z5M_FEAT + c]);
                    if v.is_finite() && v != 0.0 {
                        s += v;
                        s2 += v * v;
                        cnt += 1.0;
                    }
                }
            }
            if cnt >= 10.0 {
                let m = s / cnt;
                let sd = (s2 / cnt - m * m).max(1e-6).sqrt();
                for j in 0..n {
                    let v = f64::from(raw_z5m[(base + j) * N_Z5M_FEAT + c]);
                    if corpus.active[base + j] && v.is_finite() && v != 0.0 {
                        out[(base + j) * N_Z5M_FEAT + c] = ((v - m) / sd).clamp(-4.0, 4.0) as f32;
                    }
                }
            }
        }
    }
    out
}

// =================================================================================================
// Strictly-Causal Equal-Mass Quantile Supports (`QuantileSupport`)
// =================================================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuantileSupport {
    pub edges: Vec<f32>,
    pub centers: Vec<f32>,
    pub prior_probs: Vec<f32>,
}

impl QuantileSupport {
    pub fn fit(samples: &mut Vec<f32>, n_bins: usize) -> Self {
        assert!(n_bins >= 4);
        samples.retain(|x| x.is_finite());
        if samples.len() < n_bins * 4 {
            let edges: Vec<f32> = (1..n_bins).map(|i| -3.0 + 6.0 * (i as f32) / (n_bins as f32)).collect();
            let centers: Vec<f32> = (0..n_bins).map(|i| -3.0 + 6.0 * ((i as f32 + 0.5) / n_bins as f32)).collect();
            let prior_probs = vec![1.0 / n_bins as f32; n_bins];
            return Self { edges, centers, prior_probs };
        }
        samples.sort_unstable_by(|a, b| a.total_cmp(b));
        let m = samples.len();
        let mut edges = Vec::with_capacity(n_bins - 1);
        for k in 1..n_bins {
            let idx = (k * m) / n_bins;
            edges.push(samples[idx.min(m - 1)]);
        }
        let mut sums = vec![0.0f64; n_bins];
        let mut cnts = vec![0usize; n_bins];
        for &v in samples.iter() {
            let b = edges.partition_point(|&e| e < v).min(n_bins - 1);
            sums[b] += f64::from(v);
            cnts[b] += 1;
        }
        let mut centers = vec![0.0f32; n_bins];
        let mut prior_probs = vec![0.0f32; n_bins];
        let tot = m as f64;
        for b in 0..n_bins {
            centers[b] = if cnts[b] > 0 {
                (sums[b] / cnts[b] as f64) as f32
            } else if b == 0 {
                edges[0]
            } else {
                edges[(b - 1).min(edges.len() - 1)]
            };
            prior_probs[b] = ((cnts[b] as f64 + 1e-3) / (tot + n_bins as f64 * 1e-3)) as f32;
        }
        Self { edges, centers, prior_probs }
    }

    #[inline]
    pub fn bin_of(&self, x: f32) -> i64 {
        self.edges.partition_point(|&e| e < x).min(self.centers.len() - 1) as i64
    }

    pub fn crps(&self, probs: &[f32], y: f32) -> f64 {
        let mut cdf = 0.0f64;
        let mut acc = 0.0f64;
        for b in 0..self.centers.len() - 1 {
            cdf += f64::from(probs[b]);
            let ind = if y <= self.centers[b] { 1.0 } else { 0.0 };
            let dc = f64::from(self.centers[b + 1] - self.centers[b]).max(0.0);
            acc += dc * (cdf - ind) * (cdf - ind);
        }
        acc
    }

    #[inline]
    pub fn mean_var(&self, probs: &[f32]) -> (f64, f64) {
        let mut mu = 0.0f64;
        for (p, c) in probs.iter().zip(self.centers.iter()) {
            mu += f64::from(*p) * f64::from(*c);
        }
        let mut var = 0.0f64;
        for (p, c) in probs.iter().zip(self.centers.iter()) {
            let d = f64::from(*c) - mu;
            var += f64::from(*p) * d * d;
        }
        (mu, var.max(1e-6))
    }
}

struct Bar5mSupports {
    ntp: Vec<QuantileSupport>, // 5
    mtp: Vec<QuantileSupport>, // 5
}

impl Bar5mSupports {
    fn fit_strict_train(
        cache: &Pit5mCache,
        corpus: &PitDailyCorpus,
        train_days: &[usize],
        max_g_excl: usize,
        seed: u64,
    ) -> Self {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut ntp_buf: Vec<Vec<f32>> = vec![Vec::with_capacity(140_000); N_NTP_DOF];
        let mut mtp_buf: Vec<Vec<f32>> = vec![Vec::with_capacity(140_000); N_MTP_BAR];
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for &d in train_days {
            if d < 3 {
                continue;
            }
            for j in 0..corpus.n_stocks {
                if corpus.pit_eligible[d * corpus.n_stocks + j]
                    && cache.day_block[j * corpus.n_days + d] != u32::MAX
                {
                    pairs.push((j, d));
                }
            }
        }
        let n_draws = 130_000usize.min(pairs.len() * 4);
        for _ in 0..n_draws {
            let (j, d) = pairs[rng.random_range(0..pairs.len())];
            let slot = rng.random_range(0..BARS_PER_DAY_5M);
            let g = d * BARS_PER_DAY_5M + slot;
            if g + 1 < max_g_excl {
                if let Some(b_next) = cache.bar_idx(j, g + 1) {
                    if cache.valid_mask[b_next] == 1 {
                        let off = b_next * N_BAR_OBS;
                        for (di, &col) in NTP_OBS_COLS.iter().enumerate() {
                            ntp_buf[di].push(bf16_to_f32(cache.obs_bf16[off + col]));
                        }
                    }
                }
            }
            for hi in 0..N_MTP_BAR {
                if let Some((z_ret, _)) = cache.mtp_bar_target(corpus, j, g, MTP_BAR_HORIZONS[hi], max_g_excl) {
                    mtp_buf[hi].push(z_ret);
                }
            }
        }
        Self {
            ntp: ntp_buf.into_iter().map(|mut v| QuantileSupport::fit(&mut v, N_QUANT_BINS)).collect(),
            mtp: mtp_buf.into_iter().map(|mut v| QuantileSupport::fit(&mut v, N_QUANT_BINS)).collect(),
        }
    }
}

struct MacroDaySupports {
    ntp: Vec<QuantileSupport>, // 5 (`r_id, gap, hl_rng, rel_dv, vwap`)
    mtp: Vec<QuantileSupport>, // 4 (`5d, 20d, 60d, 120d`)
}

const DAY_NTP_COLS: [usize; N_DAY_NTP_DOF] = [0, 1, 2, 4, 5];

impl MacroDaySupports {
    fn fit_strict_train(
        corpus: &PitDailyCorpus,
        tbl: &DailyTokenTable,
        train_days: &[usize],
        eval_start_day: usize,
    ) -> Self {
        let mut ntp_buf: Vec<Vec<f32>> = vec![Vec::with_capacity(200_000); N_DAY_NTP_DOF];
        let mut mtp_buf: Vec<Vec<f32>> = vec![Vec::with_capacity(200_000); N_MTP_DAY];
        let n = corpus.n_stocks;
        for &d in train_days {
            let base = d * n;
            for j in 0..n {
                if !corpus.pit_eligible[base + j] {
                    continue;
                }
                if d + 1 < eval_start_day && corpus.active[(d + 1) * n + j] {
                    let next_off = ((d + 1) * n + j) * N_DAY_RAW_IN;
                    for (ci, &col) in DAY_NTP_COLS.iter().enumerate() {
                        ntp_buf[ci].push(tbl.daily_cs[next_off + col]);
                    }
                }
                for hi in 0..N_MTP_DAY {
                    if d + MTP_DAY_HORIZONS[hi] < eval_start_day {
                        let yv = tbl.y_macro_z[(base + j) * N_MTP_DAY + hi];
                        if yv.is_finite() {
                            mtp_buf[hi].push(yv);
                        }
                    }
                }
            }
        }
        Self {
            ntp: ntp_buf.into_iter().map(|mut v| QuantileSupport::fit(&mut v, N_QUANT_BINS)).collect(),
            mtp: mtp_buf.into_iter().map(|mut v| QuantileSupport::fit(&mut v, N_QUANT_BINS)).collect(),
        }
    }
}

// =================================================================================================
// Shared RDNA4-Friendly Causal Transformer Building Blocks (`RmsNorm`, `SwiGlu`, `RoPE`, `CausalBlock`)
// =================================================================================================

#[inline]
fn linear_cast(x: &Tensor, lin: &nn::Linear) -> Tensor {
    let k = x.kind();
    let w = if lin.ws.kind() == k { lin.ws.shallow_clone() } else { lin.ws.to_kind(k) };
    let b = lin.bs.as_ref().map(|t| if t.kind() == k { t.shallow_clone() } else { t.to_kind(k) });
    Tensor::linear(x, &w, b.as_ref())
}

struct RmsNorm {
    w: Tensor,
    d: i64,
}

impl RmsNorm {
    fn new(p: &nn::Path, d: i64) -> Self {
        Self { w: p.ones("w", &[d]), d }
    }
    #[inline]
    fn forward(&self, x: &Tensor) -> Tensor {
        let k = x.kind();
        let w = if self.w.kind() == k { self.w.shallow_clone() } else { self.w.to_kind(k) };
        Tensor::rms_norm(x, &[self.d], Some(&w), Some(1e-5))
    }
}

struct SwiGlu {
    wg: nn::Linear,
    wu: nn::Linear,
    wd: nn::Linear,
    drop: f64,
}

impl SwiGlu {
    fn new(p: &nn::Path, d: i64, hidden: i64, drop: f64) -> Self {
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        Self {
            wg: nn::linear(p / "wg", d, hidden, cfg),
            wu: nn::linear(p / "wu", d, hidden, cfg),
            wd: nn::linear(p / "wd", hidden, d, cfg),
            drop,
        }
    }
    #[inline]
    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let h = linear_cast(x, &self.wg).silu() * linear_cast(x, &self.wu);
        linear_cast(&h.dropout(self.drop, train), &self.wd)
    }
}

fn apply_rope(x: &Tensor, base_theta: f64) -> Tensor {
    let sz = x.size();
    let (l, dh) = (sz[2], sz[3]);
    let half = dh / 2;
    let dev = x.device();
    let k = x.kind();
    let pos = Tensor::arange(l, (Kind::Float, dev)).unsqueeze(1);
    let idx = Tensor::arange(half, (Kind::Float, dev));
    let freqs = (&idx * (-2.0 * base_theta.ln() / dh as f64)).exp().unsqueeze(0);
    let ang = pos * freqs;
    let cos = ang.cos().unsqueeze(0).unsqueeze(0).to_kind(k);
    let sin = ang.sin().unsqueeze(0).unsqueeze(0).to_kind(k);
    let x1 = x.narrow(-1, 0, half);
    let x2 = x.narrow(-1, half, half);
    Tensor::cat(&[&x1 * &cos - &x2 * &sin, &x1 * &sin + &x2 * &cos], -1)
}

struct CausalBlock {
    n1: RmsNorm,
    qkv: nn::Linear,
    o: nn::Linear,
    n2: RmsNorm,
    ffn: SwiGlu,
    n_heads: i64,
    d_head: i64,
    drop: f64,
}

impl CausalBlock {
    fn new(p: &nn::Path, d: i64, n_heads: i64, drop: f64) -> Self {
        assert_eq!(d % n_heads, 0);
        let cfg = nn::LinearConfig { bias: false, ..Default::default() };
        let hidden = ((d * 8 / 3 + 31) / 32) * 32;
        Self {
            n1: RmsNorm::new(&(p / "n1"), d),
            qkv: nn::linear(p / "qkv", d, 3 * d, cfg),
            o: nn::linear(p / "o", d, d, cfg),
            n2: RmsNorm::new(&(p / "n2"), d),
            ffn: SwiGlu::new(&(p / "ffn"), d, hidden, drop),
            n_heads,
            d_head: d / n_heads,
            drop,
        }
    }

    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let sz = x.size();
        let (b, l, d) = (sz[0], sz[1], sz[2]);
        let h = self.n1.forward(x);
        let qkv = linear_cast(&h, &self.qkv).reshape([b, l, 3, self.n_heads, self.d_head]);
        let q = apply_rope(&qkv.select(2, 0).permute([0, 2, 1, 3]), 10_000.0);
        let k = apply_rope(&qkv.select(2, 1).permute([0, 2, 1, 3]), 10_000.0);
        let v = qkv.select(2, 2).permute([0, 2, 1, 3]);
        let ctx = Tensor::scaled_dot_product_attention::<Tensor>(
            &q,
            &k,
            &v,
            None,
            if train { self.drop } else { 0.0 },
            true,
            None,
            false,
        )
        .permute([0, 2, 1, 3])
        .reshape([b, l, d]);
        let x1 = x + linear_cast(&ctx, &self.o).dropout(self.drop, train);
        &x1 + self.ffn.forward(&self.n2.forward(&x1), train).dropout(self.drop, train)
    }
}

// =================================================================================================
// Level-1 Model: Native 5-Minute Bar NTP + Intraday MTP (`Bar5mNet`)
// =================================================================================================

pub struct Bar5mNet {
    in_proj: nn::Linear,
    blocks: Vec<CausalBlock>,
    out_norm: RmsNorm,
    ntp_head: nn::Linear,
    mtp_fc1: Vec<nn::Linear>,
    mtp_head: Vec<nn::Linear>,
    mtp_vol: nn::Linear,
    drop: f64,
}

pub struct Bar5mOut {
    pub ntp_logits: Tensor, // [B, L, 5, 64] FP32
    pub mtp_logits: Tensor, // [B, L, 5, 64] FP32
    pub mtp_rv: Tensor,     // [B, L, 5] FP32
}

impl Bar5mNet {
    pub fn new(p: &nn::Path, d: i64, n_layers: usize, n_heads: i64, drop: f64) -> Self {
        let blocks = (0..n_layers)
            .map(|li| CausalBlock::new(&(p / format!("blk_{li}")), d, n_heads, drop))
            .collect();
        let mtp_fc1 = (0..N_MTP_BAR)
            .map(|hi| nn::linear(p / format!("mtp_fc1_{hi}"), d, d, Default::default()))
            .collect();
        let mtp_head = (0..N_MTP_BAR)
            .map(|hi| nn::linear(p / format!("mtp_head_{hi}"), d, N_QUANT_BINS as i64, Default::default()))
            .collect();
        Self {
            in_proj: nn::linear(p / "in_proj", N_MODEL_IN as i64, d, Default::default()),
            blocks,
            out_norm: RmsNorm::new(&(p / "out_norm"), d),
            ntp_head: nn::linear(p / "ntp_head", d, (N_NTP_DOF * N_QUANT_BINS) as i64, Default::default()),
            mtp_fc1,
            mtp_head,
            mtp_vol: nn::linear(p / "mtp_vol", d, N_MTP_BAR as i64, Default::default()),
            drop,
        }
    }

    pub fn encode(&self, x: &Tensor, train: bool) -> Tensor {
        let comp_kind = if x.device().is_cuda() { Kind::BFloat16 } else { Kind::Float };
        let mut h = linear_cast(&x.to_kind(comp_kind), &self.in_proj);
        for blk in &self.blocks {
            h = blk.forward(&h, train);
        }
        self.out_norm.forward(&h)
    }

    pub fn forward(&self, x: &Tensor, train: bool) -> Bar5mOut {
        let h = self.encode(x, train);
        let sz = h.size();
        let (b, l) = (sz[0], sz[1]);
        let ntp_logits = linear_cast(&h, &self.ntp_head)
            .to_kind(Kind::Float)
            .reshape([b, l, N_NTP_DOF as i64, N_QUANT_BINS as i64]);
        let mut ml = Vec::with_capacity(N_MTP_BAR);
        for hi in 0..N_MTP_BAR {
            let hm = &h + linear_cast(&h, &self.mtp_fc1[hi]).silu().dropout(self.drop, train);
            ml.push(linear_cast(&hm, &self.mtp_head[hi]).to_kind(Kind::Float));
        }
        let mtp_logits = Tensor::stack(&ml, 2);
        let mtp_rv = linear_cast(&h, &self.mtp_vol).to_kind(Kind::Float);
        Bar5mOut { ntp_logits, mtp_logits, mtp_rv }
    }

    /// Fast inference returning full-sequence `ntp_logits` (for exact daily surprise!) + last-step `mtp_logits/rv`.
    pub fn forward_day_token(&self, x: &Tensor) -> (Tensor, Tensor, Tensor) {
        let h = self.encode(x, false);
        let sz = h.size();
        let (b, l) = (sz[0], sz[1]);
        let ntp_logits = linear_cast(&h, &self.ntp_head)
            .to_kind(Kind::Float)
            .reshape([b, l, N_NTP_DOF as i64, N_QUANT_BINS as i64]);
        let h_last = h.select(1, l - 1); // [B, D]
        let mut ml = Vec::with_capacity(N_MTP_BAR);
        for hi in 0..N_MTP_BAR {
            let hm = &h_last + linear_cast(&h_last, &self.mtp_fc1[hi]).silu();
            ml.push(linear_cast(&hm, &self.mtp_head[hi]).to_kind(Kind::Float));
        }
        let mtp_last = Tensor::stack(&ml, 1); // [B, 5, 64]
        let rv_last = linear_cast(&h_last, &self.mtp_vol).to_kind(Kind::Float); // [B, 5]
        (ntp_logits, mtp_last, rv_last)
    }
}

// =================================================================================================
// Level-2 Model: Cross-Sectional Daily + 5m + PIT-SEC Macro NTP + MTP (`MacroDailyNet`)
// =================================================================================================

const M_CS_LATENT: i64 = 16;

/// Strictly-causal single-day Cross-Stock Latent-Factor Attention (`O(S * M * D)`, M = 16).
/// Operates strictly across the `S` active peers on each calendar day `t` independently:
///   - ZERO cross-time mixing (100% causal!),
///   - Exact stock permutation equivariance & set-size invariance (train S=64 <-> eval S≈500!).
struct CrossStockLatentBlock {
    norm_in: RmsNorm,
    lat_q: Tensor,        // [M_CS_LATENT, D] learnable global factor queries
    kv_proj: nn::Linear,  // D -> 2*D
    q_proj: nn::Linear,   // D -> D
    out_proj: nn::Linear, // D -> D (zero-init for smooth residual entry)
    drop: f64,
}

impl CrossStockLatentBlock {
    fn new(p: &nn::Path, d: i64, drop: f64) -> Self {
        let lat_q = p.randn("lat_q", &[M_CS_LATENT, d], 0.0, (d as f64).sqrt().recip());
        let mut out_cfg = nn::LinearConfig::default();
        out_cfg.ws_init = nn::Init::Const(0.0);
        out_cfg.bs_init = Some(nn::Init::Const(0.0));
        Self {
            norm_in: RmsNorm::new(&(p / "cs_norm"), d),
            lat_q,
            kv_proj: nn::linear(p / "cs_kv", d, 2 * d, Default::default()),
            q_proj: nn::linear(p / "cs_q", d, d, Default::default()),
            out_proj: nn::linear(p / "cs_out", d, d, out_cfg),
            drop,
        }
    }

    /// `h`: `[K*S, L, D]`, `active_mask`: `[K*S, L]` (`1.0` active, `0.0` padded).
    fn forward(&self, h: &Tensor, active_mask: &Tensor, k_days: i64, s_stocks: i64, train: bool) -> Tensor {
        let sz = h.size();
        let (l, d) = (sz[1], sz[2]);
        let bt = k_days * l;
        let orig_kind = h.kind();
        // Reshape to `[K*L, S, D]` strictly within each calendar day!
        let h_day = h
            .reshape([k_days, s_stocks, l, d])
            .transpose(1, 2)
            .contiguous()
            .reshape([bt, s_stocks, d]);
        let m_day = active_mask
            .reshape([k_days, s_stocks, l])
            .transpose(1, 2)
            .contiguous()
            .reshape([bt, s_stocks])
            .to_kind(Kind::Float);

        let hn = self.norm_in.forward(&h_day).to_kind(Kind::Float); // FP32 for exact RDNA4 BMM stability
        let kv = linear_cast(&hn, &self.kv_proj).to_kind(Kind::Float);
        let k_s = kv.narrow(-1, 0, d);
        let v_s = kv.narrow(-1, d, d);
        let q_s = linear_cast(&hn, &self.q_proj).to_kind(Kind::Float);

        let inv_sd = (d as f64).sqrt();
        let l2_norm = |t: &Tensor| -> Tensor {
            t / (t.pow_tensor_scalar(2.0).sum_dim_intlist([-1].as_slice(), true, Kind::Float) + 1e-6).sqrt()
        };

        // 1. Stocks -> M_CS_LATENT global factor states (masked to active stocks only!)
        let lq_n = l2_norm(&self.lat_q.to_kind(Kind::Float)).unsqueeze(0).expand([bt, M_CS_LATENT, d], false);
        let ks_n = l2_norm(&k_s);
        let logits_1 = lq_n.bmm(&ks_n.transpose(1, 2)) * inv_sd; // [bt, M, S]
        let mask_bias = (m_day.unsqueeze(1) - 1.0) * 1e4; // [bt, 1, S] (0.0 for active, -1e4 for padded)
        let p_1 = (&logits_1 + &mask_bias).softmax(-1, Kind::Float);
        let lat = p_1.bmm(&v_s); // [bt, M, D]

        // 2. Latent factors -> Stock contextualized residual
        let qs_n = l2_norm(&q_s);
        let lat_n = l2_norm(&lat);
        let p_2 = (qs_n.bmm(&lat_n.transpose(1, 2)) * inv_sd).softmax(-1, Kind::Float); // [bt, S, M]
        let ctx = p_2.bmm(&lat) * m_day.unsqueeze(-1);
        let delta = linear_cast(&ctx, &self.out_proj).to_kind(Kind::Float).dropout(self.drop, train);
        let out_day = (h_day.to_kind(Kind::Float) + delta).to_kind(orig_kind);
        out_day
            .reshape([k_days, l, s_stocks, d])
            .transpose(1, 2)
            .contiguous()
            .reshape([k_days * s_stocks, l, d])
    }
}

pub struct MacroDailyNet {
    in_proj: nn::Linear,
    blocks: Vec<CausalBlock>,
    cs_block: Option<CrossStockLatentBlock>,
    out_norm: RmsNorm,
    ntp_head: nn::Linear,
    mtp_head: Vec<nn::Linear>,
    /// Volatility head takes `[h_day, detached vol_ctx (2)]` -> `[log_rv_5d, 20d, 60d, 120d]`!
    /// Return heads & trunk NEVER see static `vol_ctx`!
    mtp_vol: nn::Linear,
    drop: f64,
}

pub struct MacroDailyOut {
    pub h_day: Tensor,      // [B, L, D] FP32/BF16
    pub ntp_logits: Tensor, // [B, L, 5, 64] FP32
    pub mtp_logits: Tensor, // [B, L, 4, 64] FP32
    pub mtp_rv: Tensor,     // [B, L, 4] FP32
}

impl MacroDailyNet {
    pub fn new(p: &nn::Path, d: i64, n_layers: usize, n_heads: i64, drop: f64, use_cross_stock: bool) -> Self {
        let blocks = (0..n_layers)
            .map(|li| CausalBlock::new(&(p / format!("mblk_{li}")), d, n_heads, drop))
            .collect();
        let cs_block = if use_cross_stock {
            Some(CrossStockLatentBlock::new(&(p / "mcs_0"), d, drop))
        } else {
            None
        };
        let mtp_head = (0..N_MTP_DAY)
            .map(|hi| nn::linear(p / format!("m_mtp_{hi}"), d, N_QUANT_BINS as i64, Default::default()))
            .collect();
        Self {
            in_proj: nn::linear(p / "m_in_proj", N_MACRO_IN as i64, d, Default::default()),
            blocks,
            cs_block,
            out_norm: RmsNorm::new(&(p / "m_out_norm"), d),
            ntp_head: nn::linear(p / "m_ntp", d, (N_DAY_NTP_DOF * N_QUANT_BINS) as i64, Default::default()),
            mtp_head,
            mtp_vol: nn::linear(p / "m_vol", d + 2, N_MTP_DAY as i64, Default::default()),
            drop,
        }
    }

    pub fn forward(
        &self,
        x: &Tensor,
        vol_ctx: &Tensor,
        active_mask: &Tensor,
        k_days: i64,
        s_stocks: i64,
        train: bool,
    ) -> MacroDailyOut {
        let comp_kind = if x.device().is_cuda() { Kind::BFloat16 } else { Kind::Float };
        let mut h = linear_cast(&x.to_kind(comp_kind), &self.in_proj);
        for (li, blk) in self.blocks.iter().enumerate() {
            h = blk.forward(&h, train);
            if li == 0 {
                if let Some(ref cs) = self.cs_block {
                    h = cs.forward(&h, active_mask, k_days, s_stocks, train);
                }
            }
        }
        let h_day = self.out_norm.forward(&h);
        let sz = h_day.size();
        let (b, l) = (sz[0], sz[1]);
        let h_d = h_day.dropout(self.drop, train);
        let ntp_logits = linear_cast(&h_d, &self.ntp_head)
            .to_kind(Kind::Float)
            .reshape([b, l, N_DAY_NTP_DOF as i64, N_QUANT_BINS as i64]);
        let mut ml = Vec::with_capacity(N_MTP_DAY);
        for hi in 0..N_MTP_DAY {
            ml.push(linear_cast(&h_d, &self.mtp_head[hi]).to_kind(Kind::Float));
        }
        let mtp_logits = Tensor::stack(&ml, 2); // [B, L, 4, 64]
        let v_in = Tensor::cat(&[h_day.to_kind(Kind::Float), vol_ctx.to_kind(Kind::Float)], -1);
        let mtp_rv = linear_cast(&v_in, &self.mtp_vol).to_kind(Kind::Float);
        MacroDailyOut { h_day, ntp_logits, mtp_logits, mtp_rv }
    }

    /// Day-aligned last-step inference returning `(h_last [S, D], mtp_logits [S, 4, 64], mtp_rv [S, 4])`.
    pub fn forward_last(&self, x: &Tensor, vol_ctx_last: &Tensor, active_mask: &Tensor) -> (Tensor, Tensor, Tensor) {
        let comp_kind = if x.device().is_cuda() { Kind::BFloat16 } else { Kind::Float };
        let s_stocks = x.size()[0];
        let mut h = linear_cast(&x.to_kind(comp_kind), &self.in_proj);
        for (li, blk) in self.blocks.iter().enumerate() {
            h = blk.forward(&h, false);
            if li == 0 {
                if let Some(ref cs) = self.cs_block {
                    h = cs.forward(&h, active_mask, 1, s_stocks, false);
                }
            }
        }
        let h_day = self.out_norm.forward(&h);
        let l = h_day.size()[1];
        let h_last = h_day.select(1, l - 1).to_kind(Kind::Float);
        let mut ml = Vec::with_capacity(N_MTP_DAY);
        for hi in 0..N_MTP_DAY {
            ml.push(linear_cast(&h_last, &self.mtp_head[hi]).to_kind(Kind::Float));
        }
        let mtp_logits = Tensor::stack(&ml, 1); // [S, 4, 64]
        let v_in = Tensor::cat(&[&h_last, &vol_ctx_last.to_kind(Kind::Float)], -1);
        let mtp_rv = linear_cast(&v_in, &self.mtp_vol).to_kind(Kind::Float);
        (h_last, mtp_logits, mtp_rv)
    }
}

// =================================================================================================
// Loss Functions (Level-1 5m NTP+MTP & Level-2 Strictly Proper CRPS + Excess-Risk DRO + QLIKE)
// =================================================================================================

#[inline]
fn masked_ce(logits: &Tensor, targets: &Tensor) -> Tensor {
    let valid = targets.ge(0);
    let n_val = valid.to_kind(Kind::Float).sum(Kind::Float);
    let safe_t = targets.clamp_min(0);
    let ce = logits.cross_entropy_loss::<Tensor>(&safe_t, None, tch::Reduction::None, -100, 0.0);
    (&ce * valid.to_kind(Kind::Float)).sum(Kind::Float) / n_val.clamp_min(1.0)
}

#[inline]
fn masked_huber(pred: &Tensor, tgt: &Tensor, mask: &Tensor) -> Tensor {
    let diff = (pred - tgt).abs();
    let hub = (&diff * &diff * 0.5).where_self(&diff.le(1.0), &(&diff - 0.5));
    (&hub * mask).sum(Kind::Float) / mask.sum(Kind::Float).clamp_min(1.0)
}

fn bar5m_loss(
    out: &Bar5mOut,
    y_ntp: &Tensor,
    y_mtp: &Tensor,
    y_rv: &Tensor,
    m_rv: &Tensor,
) -> (Tensor, f64, f64) {
    let q = N_QUANT_BINS as i64;
    let l_ntp = masked_ce(&out.ntp_logits.reshape([-1, q]), &y_ntp.reshape([-1]));
    let l_mtp = masked_ce(&out.mtp_logits.reshape([-1, q]), &y_mtp.reshape([-1]));
    let l_rv = masked_huber(&out.mtp_rv, y_rv, m_rv);
    let tot = &l_ntp + 1.5 * &l_mtp + 0.35 * &l_rv;
    (tot, f64::try_from(&l_ntp).unwrap_or(0.0), f64::try_from(&l_mtp).unwrap_or(0.0))
}

/// Level-2 Strictly Proper Tail-Bounded Generative Loss (`v11` — restores `v10`'s proven bounded 64-bin CE +
/// Group-DRO + Huber vol + **warmed-up** scale-invariant overlap physics `l_pers`!):
///   - Bounded 64-bin CE prevents 2020-2021 COVID squeezes from hijacking gradients (unlike unbounded CRPS/L2!).
///   - `pers_scale` ramps smoothly `0.0 -> 1.0` after step 120 so `l_mtp` locks the true positive sign FIRST
///     before `l_pers` enforces `rho1 ≈ 0.995` low-turnover martingale smoothness (eliminating `s=303` sign flips!).
#[allow(clippy::too_many_arguments)]
fn macro_daily_loss(
    out: &MacroDailyOut,
    centers: &Tensor,      // [4, 64] FP32
    y_ntp: &Tensor,        // [K*S, L, 5] Int64
    y_mtp: &Tensor,        // [K*S, L, 4] Int64
    y_cont: &Tensor,       // [K, S, L, 4] FP32
    m_cont: &Tensor,       // [K, S, L, 4] FP32 (0/1)
    y_rv: &Tensor,         // [K*S, L, 4] FP32
    m_rv: &Tensor,         // [K*S, L, 4] FP32
    k_days: i64,
    s_stocks: i64,
    pers_scale: f64,
) -> (Tensor, f64, f64, f64, f64) {
    let q = N_QUANT_BINS as i64;
    let l = out.mtp_logits.size()[1];

    let l_ntp = masked_ce(&out.ntp_logits.reshape([-1, q]), &y_ntp.reshape([-1]));

    // Tail-bounded Group-DRO Soft-Minimax on per-year 64-bin MTP CE `[K]`
    let mtp_valid = y_mtp.ge(0);
    let mtp_ce_el = out
        .mtp_logits
        .reshape([-1, q])
        .cross_entropy_loss::<Tensor>(&y_mtp.reshape([-1]).clamp_min(0), None, tch::Reduction::None, -100, 0.0)
        .reshape([k_days, s_stocks, l, N_MTP_DAY as i64]);
    let mtp_vm = mtp_valid.reshape([k_days, s_stocks, l, N_MTP_DAY as i64]).to_kind(Kind::Float);
    let mtp_k_cnt = mtp_vm.sum_dim_intlist([1, 2, 3].as_slice(), false, Kind::Float); // [K]
    let mtp_k_ok = mtp_k_cnt.ge(1.0);
    let mtp_k = (&mtp_ce_el * &mtp_vm).sum_dim_intlist([1, 2, 3].as_slice(), false, Kind::Float)
        / mtp_k_cnt.clamp_min(1.0);
    let tau_mtp = 5.0f64;
    let mtp_scaled = (&mtp_k * tau_mtp).where_self(&mtp_k_ok, &Tensor::from(-30.0f32).to_device(mtp_k.device()));
    let n_mk = mtp_k_ok.to_kind(Kind::Float).sum(Kind::Float).clamp_min(1.0);
    let l_mtp = ((mtp_scaled.logsumexp([0].as_slice(), false) - n_mk.log()) / tau_mtp)
        * mtp_k_ok.any().to_kind(Kind::Float);

    let l_rv = masked_huber(&out.mtp_rv, y_rv, m_rv);

    let probs = out.mtp_logits.softmax(-1, Kind::Float); // [K*S, L, 4, 64]
    let mu_all = (&probs * centers.reshape([1, 1, N_MTP_DAY as i64, q]))
        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
        .reshape([k_days, s_stocks, l, N_MTP_DAY as i64]);

    // Diagnostic within-day CS-IC (purely logged, zero gradient)
    let mut avg_ic_acc = 0.0f64;
    {
        let _ng = tch::no_grad_guard();
        let t_tail = 64i64.min(l);
        let mu_tail = mu_all.narrow(2, l - t_tail, t_tail);
        let y_tail = y_cont.narrow(2, l - t_tail, t_tail);
        let m_tail = m_cont.narrow(2, l - t_tail, t_tail);
        let min_peers = ((s_stocks / 3).max(2)) as f64;
        for (wi, hi) in [1i64, 2i64, 3i64].iter().enumerate() {
            let hw = if wi == 0 { 0.5 } else { 1.0 };
            let mh = mu_tail.select(3, *hi);
            let yh = y_tail.select(3, *hi);
            let mk = m_tail.select(3, *hi);
            let cnt = mk.sum_dim_intlist([1].as_slice(), true, Kind::Float);
            let valid_kt = cnt.squeeze_dim(1).ge(min_peers).to_kind(Kind::Float);
            let safe_cnt = cnt.clamp_min(1.0);
            let mx = (&mh * &mk).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &safe_cnt;
            let my = (&yh * &mk).sum_dim_intlist([1].as_slice(), true, Kind::Float) / &safe_cnt;
            let dx = (&mh - &mx) * &mk;
            let dy = (&yh - &my) * &mk;
            let cov = (&dx * &dy).sum_dim_intlist([1].as_slice(), false, Kind::Float);
            let vx = (&dx * &dx).sum_dim_intlist([1].as_slice(), false, Kind::Float);
            let vy = (&dy * &dy).sum_dim_intlist([1].as_slice(), false, Kind::Float);
            let corr = cov / ((&vx + 1e-6).sqrt() * (&vy + 1e-6).sqrt());
            let k_c = valid_kt.sum_dim_intlist([1].as_slice(), false, Kind::Float);
            let kv = k_c.ge(1.0);
            let ic_k = (&corr * &valid_kt).sum_dim_intlist([1].as_slice(), false, Kind::Float) / k_c.clamp_min(1.0);
            let m_ic = (&ic_k * kv.to_kind(Kind::Float)).sum(Kind::Float)
                / kv.to_kind(Kind::Float).sum(Kind::Float).clamp_min(1.0);
            avg_ic_acc += hw * f64::try_from(&m_ic).unwrap_or(0.0);
        }
    }

    // Scale-invariant Martingale / Overlap Physics Consistency on `60d (2)` and `120d (3)` (warmed up after step 120!)
    let mut l_pers = Tensor::from(0.0f32).to_device(out.mtp_logits.device());
    if l >= 4 && pers_scale > 0.0 {
        for (hi, w_p) in [(2i64, 0.12f64), (3i64, 0.22f64)] {
            let mh = mu_all.select(3, hi); // [K, S, L]
            let m_mean = mh.mean_dim([1].as_slice(), true, Kind::Float);
            let var_t = ((&mh - &m_mean).pow_tensor_scalar(2.0)).mean_dim([1].as_slice(), true, Kind::Float);
            let mh_n = (&mh - &m_mean) / (var_t + 1e-8).sqrt();
            let diff = mh_n.narrow(2, 1, l - 1) - mh_n.narrow(2, 0, l - 1);
            l_pers = l_pers + (w_p * pers_scale) * (&diff * &diff).mean(Kind::Float);
        }
    }

    let tot = 0.50 * &l_ntp + 1.00 * &l_mtp + 0.35 * &l_rv + 0.35 * &l_pers;
    (
        tot,
        f64::try_from(&l_ntp).unwrap_or(0.0),
        f64::try_from(&l_mtp).unwrap_or(0.0),
        avg_ic_acc / 2.5,
        f64::try_from(&l_pers).unwrap_or(0.0),
    )
}

// =================================================================================================
// Batch Samplers (Level-1 5m & Level-2 Same-Day Cross-Sectional Daily+5m)
// =================================================================================================

struct Bar5mBatch {
    x: Tensor,
    y_ntp: Tensor,
    y_mtp: Tensor,
    y_rv: Tensor,
    m_rv: Tensor,
}

fn sample_bar5m_batch(
    cache: &Pit5mCache,
    corpus: &PitDailyCorpus,
    supports: &Bar5mSupports,
    valid_pairs: &[(usize, usize)],
    max_g_excl: usize,
    batch_size: usize,
    seed: u64,
    dev: Device,
) -> Bar5mBatch {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut x_v = vec![0.0f32; batch_size * L_5M_CTX * N_MODEL_IN];
    let mut y_ntp = vec![-100i64; batch_size * L_5M_CTX * N_NTP_DOF];
    let mut y_mtp = vec![-100i64; batch_size * L_5M_CTX * N_MTP_BAR];
    let mut y_rv = vec![0.0f32; batch_size * L_5M_CTX * N_MTP_BAR];
    let mut m_rv = vec![0.0f32; batch_size * L_5M_CTX * N_MTP_BAR];

    let mut b_filled = 0usize;
    let mut tries = 0usize;
    while b_filled < batch_size && tries < batch_size * 12 {
        tries += 1;
        let (j, d) = valid_pairs[rng.random_range(0..valid_pairs.len())];
        let slot = rng.random_range(0..BARS_PER_DAY_5M);
        let g_end = d * BARS_PER_DAY_5M + slot;
        let x_dst = &mut x_v[b_filled * L_5M_CTX * N_MODEL_IN..(b_filled + 1) * L_5M_CTX * N_MODEL_IN];
        if !cache.extract_5m_window(j, g_end, x_dst) {
            continue;
        }
        let g_start = g_end + 1 - L_5M_CTX;
        for t in 0..L_5M_CTX {
            let g = g_start + t;
            if g + 1 < max_g_excl {
                if let Some(b_next) = cache.bar_idx(j, g + 1) {
                    if cache.valid_mask[b_next] == 1 {
                        let off = b_next * N_BAR_OBS;
                        let base = (b_filled * L_5M_CTX + t) * N_NTP_DOF;
                        for (di, &col) in NTP_OBS_COLS.iter().enumerate() {
                            y_ntp[base + di] = supports.ntp[di].bin_of(bf16_to_f32(cache.obs_bf16[off + col]));
                        }
                    }
                }
            }
            if t % 4 == 3 || t + 1 == L_5M_CTX {
                let m_base = (b_filled * L_5M_CTX + t) * N_MTP_BAR;
                for hi in 0..N_MTP_BAR {
                    if let Some((zr, lrv)) = cache.mtp_bar_target(corpus, j, g, MTP_BAR_HORIZONS[hi], max_g_excl) {
                        y_mtp[m_base + hi] = supports.mtp[hi].bin_of(zr);
                        y_rv[m_base + hi] = lrv;
                        m_rv[m_base + hi] = 1.0;
                    }
                }
            }
        }
        b_filled += 1;
    }

    let b = batch_size as i64;
    let l = L_5M_CTX as i64;
    Bar5mBatch {
        x: Tensor::from_slice(&x_v).reshape([b, l, N_MODEL_IN as i64]).to_device(dev),
        y_ntp: Tensor::from_slice(&y_ntp).reshape([b, l, N_NTP_DOF as i64]).to_device(dev),
        y_mtp: Tensor::from_slice(&y_mtp).reshape([b, l, N_MTP_BAR as i64]).to_device(dev),
        y_rv: Tensor::from_slice(&y_rv).reshape([b, l, N_MTP_BAR as i64]).to_device(dev),
        m_rv: Tensor::from_slice(&m_rv).reshape([b, l, N_MTP_BAR as i64]).to_device(dev),
    }
}

/// Fill one `L_DAY_CTX = 256` consecutive daily token sequence (`N_MACRO_IN = 16`) ending at `d_end` for stock `j`.
/// Exact `v10` checkpoint-compatible 16-channel layout:
///   `[0..6]`:  `daily_cs` (`r_1d_idio, gap, hl_rng, close_pos, rel_dv, vwap`)
///   `[6]`:     `lp_idio_cs` (relative to window start `lp0`, scaled by `1/sqrt(256)`)
///   `[7]`:     window time position `2*t/255 - 1` (slope anchor for `lp0`)
///   `[8..16]`: `8` unsigned L1 5m risk/surprise tokens (when `z5m_mode == 2`, else `0.0`)
#[allow(clippy::too_many_arguments)]
fn fill_daily_sequence(
    corpus: &PitDailyCorpus,
    tbl: &DailyTokenTable,
    z5m_cs: &[f32],
    j: usize,
    d_end: usize,
    z5m_mode: u8,
    x_out: &mut [f32],
    vctx_out: &mut [f32],
    act_out: &mut [f32],
) {
    let n = tbl.n_stocks;
    let d_start = d_end.saturating_sub(L_DAY_CTX - 1);
    let lp0 = f64::from(tbl.lp_idio_cs[d_start * n + j]);
    let inv_sqrt_l = (L_DAY_CTX as f64).sqrt().recip();

    for t in 0..L_DAY_CTX {
        let back = L_DAY_CTX - 1 - t;
        let dst = t * N_MACRO_IN;
        for c in 0..N_MACRO_IN {
            x_out[dst + c] = 0.0;
        }
        x_out[dst + 7] = 2.0 * (t as f32) / ((L_DAY_CTX - 1) as f32) - 1.0;
        if back > d_end {
            vctx_out[t * 2] = 0.0;
            vctx_out[t * 2 + 1] = 0.0;
            act_out[t] = 0.0;
            continue;
        }
        let d = d_end - back;
        let idx = d * n + j;
        act_out[t] = if corpus.active[idx] { 1.0 } else { 0.0 };
        let raw_off = idx * N_DAY_RAW_IN;
        for c in 0..N_DAY_RAW_IN {
            x_out[dst + c] = tbl.daily_cs[raw_off + c];
        }
        x_out[dst + 6] = ((f64::from(tbl.lp_idio_cs[idx]) - lp0) * inv_sqrt_l).clamp(-5.0, 5.0) as f32;
        if z5m_mode == 2 {
            let z_off = idx * N_Z5M_FEAT;
            for c in 0..N_Z5M_FEAT {
                x_out[dst + 8 + c] = z5m_cs[z_off + c];
            }
        }
        vctx_out[t * 2] = tbl.vol_ctx[idx * 2];
        vctx_out[t * 2 + 1] = tbl.vol_ctx[idx * 2 + 1];
    }
}

struct MacroDayBatch {
    x: Tensor,      // [K*S, L, 16]
    vctx: Tensor,   // [K*S, L, 2]
    act: Tensor,    // [K*S, L]
    y_ntp: Tensor,  // [K*S, L, 5]
    y_mtp: Tensor,  // [K*S, L, 4]
    y_cont: Tensor, // [K, S, L, 4]
    m_cont: Tensor, // [K, S, L, 4]
    y_rv: Tensor,   // [K*S, L, 4]
    m_rv: Tensor,   // [K*S, L, 4]
}

#[allow(clippy::too_many_arguments)]
fn sample_macro_day_batch(
    corpus: &PitDailyCorpus,
    tbl: &DailyTokenTable,
    z5m_cs: &[f32],
    supports: &MacroDaySupports,
    year_buckets: &[Vec<(usize, Vec<usize>)>],
    eval_start_day: usize,
    z5m_mode: u8,
    k_days: usize,
    s_stocks: usize,
    seed: u64,
    dev: Device,
) -> MacroDayBatch {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let b_tot = k_days * s_stocks;
    let n = corpus.n_stocks;

    let mut x_v = vec![0.0f32; b_tot * L_DAY_CTX * N_MACRO_IN];
    let mut vctx_v = vec![0.0f32; b_tot * L_DAY_CTX * 2];
    let mut act_v = vec![0.0f32; b_tot * L_DAY_CTX];
    let mut y_ntp = vec![-100i64; b_tot * L_DAY_CTX * N_DAY_NTP_DOF];
    let mut y_mtp = vec![-100i64; b_tot * L_DAY_CTX * N_MTP_DAY];
    let mut y_cont = vec![0.0f32; b_tot * L_DAY_CTX * N_MTP_DAY];
    let mut m_cont = vec![0.0f32; b_tot * L_DAY_CTX * N_MTP_DAY];
    let mut y_rv = vec![0.0f32; b_tot * L_DAY_CTX * N_MTP_DAY];
    let mut m_rv = vec![0.0f32; b_tot * L_DAY_CTX * N_MTP_DAY];

    let n_yr = year_buckets.len().max(1);
    let mut yr_order: Vec<usize> = (0..n_yr).collect();
    for i in (1..n_yr).rev() {
        let sw = rng.random_range(0..=i);
        yr_order.swap(i, sw);
    }

    let mut perm_buf: Vec<usize> = Vec::with_capacity(512);
    for ki in 0..k_days {
        let bucket = &year_buckets[yr_order[ki % n_yr]];
        let (d_end, ref elig_js) = bucket[rng.random_range(0..bucket.len())];
        let m_e = elig_js.len();
        perm_buf.clear();
        perm_buf.extend_from_slice(elig_js);
        let take_s = s_stocks.min(m_e);
        for i in 0..take_s {
            let sw = rng.random_range(i..m_e);
            perm_buf.swap(i, sw);
        }
        for si in 0..s_stocks {
            let j = perm_buf[si % take_s];
            let bi = ki * s_stocks + si;
            fill_daily_sequence(
                corpus,
                tbl,
                z5m_cs,
                j,
                d_end,
                z5m_mode,
                &mut x_v[bi * L_DAY_CTX * N_MACRO_IN..(bi + 1) * L_DAY_CTX * N_MACRO_IN],
                &mut vctx_v[bi * L_DAY_CTX * 2..(bi + 1) * L_DAY_CTX * 2],
                &mut act_v[bi * L_DAY_CTX..(bi + 1) * L_DAY_CTX],
            );
            for t in 0..L_DAY_CTX {
                let back = L_DAY_CTX - 1 - t;
                if back > d_end {
                    continue;
                }
                let d = d_end - back;
                let idx = d * n + j;
                if d + 1 < eval_start_day && corpus.active[(d + 1) * n + j] {
                    let n_off = ((d + 1) * n + j) * N_DAY_RAW_IN;
                    let dst = (bi * L_DAY_CTX + t) * N_DAY_NTP_DOF;
                    for (ci, &col) in DAY_NTP_COLS.iter().enumerate() {
                        y_ntp[dst + ci] = supports.ntp[ci].bin_of(tbl.daily_cs[n_off + col]);
                    }
                }
                if corpus.pit_eligible[idx] {
                    let m_dst = (bi * L_DAY_CTX + t) * N_MTP_DAY;
                    for hi in 0..N_MTP_DAY {
                        if d + MTP_DAY_HORIZONS[hi] < eval_start_day {
                            let yv = tbl.y_macro_z[idx * N_MTP_DAY + hi];
                            if yv.is_finite() {
                                y_mtp[m_dst + hi] = supports.mtp[hi].bin_of(yv);
                                y_cont[m_dst + hi] = yv;
                                m_cont[m_dst + hi] = 1.0;
                                y_rv[m_dst + hi] = tbl.rv_macro[idx * N_MTP_DAY + hi];
                                m_rv[m_dst + hi] = 1.0;
                            }
                        }
                    }
                }
            }
        }
    }

    let b = b_tot as i64;
    let l = L_DAY_CTX as i64;
    MacroDayBatch {
        x: Tensor::from_slice(&x_v).reshape([b, l, N_MACRO_IN as i64]).to_device(dev),
        vctx: Tensor::from_slice(&vctx_v).reshape([b, l, 2]).to_device(dev),
        act: Tensor::from_slice(&act_v).reshape([b, l]).to_device(dev),
        y_ntp: Tensor::from_slice(&y_ntp).reshape([b, l, N_DAY_NTP_DOF as i64]).to_device(dev),
        y_mtp: Tensor::from_slice(&y_mtp).reshape([b, l, N_MTP_DAY as i64]).to_device(dev),
        y_cont: Tensor::from_slice(&y_cont)
            .reshape([k_days as i64, s_stocks as i64, l, N_MTP_DAY as i64])
            .to_device(dev),
        m_cont: Tensor::from_slice(&m_cont)
            .reshape([k_days as i64, s_stocks as i64, l, N_MTP_DAY as i64])
            .to_device(dev),
        y_rv: Tensor::from_slice(&y_rv).reshape([b, l, N_MTP_DAY as i64]).to_device(dev),
        m_rv: Tensor::from_slice(&m_rv).reshape([b, l, N_MTP_DAY as i64]).to_device(dev),
    }
}

// =================================================================================================
// Stage 1.5A: Level-1 5m Forecast Audit & Full-Corpus Strictly-Causal 5m Token Extraction
// =================================================================================================

#[allow(clippy::too_many_arguments)]
fn audit_and_extract_5m_tokens(
    net: &Bar5mNet,
    cache: &Pit5mCache,
    corpus: &PitDailyCorpus,
    supports: &Bar5mSupports,
    eval_days: &[usize],
    eval_max_g: usize,
    max_day_excl: usize,
    intraday_surp_only: bool,
    yr: i32,
    dev: Device,
) -> Vec<f32> {
    let t0 = Instant::now();
    let n = corpus.n_stocks;
    let t_d = corpus.n_days;
    let mut raw_z5m = vec![0.0f32; t_d * n * N_Z5M_FEAT];

    let mut is_eval_day = vec![false; t_d];
    let mut eval_day_pos = vec![usize::MAX; t_d];
    for (di, &d) in eval_days.iter().enumerate() {
        is_eval_day[d] = true;
        eval_day_pos[d] = di;
    }

    // Build list of all causal `(d, j)` pairs to extract (`0..max_day_excl`)
    let mut items: Vec<(usize, usize)> = Vec::with_capacity(max_day_excl * 520);
    for d in 1..max_day_excl.min(t_d) {
        let base = d * n;
        for j in 0..n {
            if corpus.pit_eligible[base + j] && cache.day_block[j * t_d + d] != u32::MAX {
                items.push((d, j));
            }
        }
    }

    // Audit accumulators on `eval_days`
    let mut ntp_nll = [0.0f64; N_NTP_DOF];
    let mut ntp_pnll = [0.0f64; N_NTP_DOF];
    let mut ntp_crps = [0.0f64; N_NTP_DOF];
    let mut ntp_pcrps = [0.0f64; N_NTP_DOF];
    let mut ntp_cnt = [0usize; N_NTP_DOF];

    let mut mtp_nll = [0.0f64; N_MTP_BAR];
    let mut mtp_pnll = [0.0f64; N_MTP_BAR];
    let mut mtp_crps = [0.0f64; N_MTP_BAR];
    let mut mtp_pcrps = [0.0f64; N_MTP_BAR];
    let mut mtp_sz = [0.0f64; N_MTP_BAR];
    let mut mtp_sz2 = [0.0f64; N_MTP_BAR];
    let mut mtp_slp = [0.0f64; N_MTP_BAR];
    let mut mtp_slt = [0.0f64; N_MTP_BAR];
    let mut mtp_slpp = [0.0f64; N_MTP_BAR];
    let mut mtp_sltt = [0.0f64; N_MTP_BAR];
    let mut mtp_slpt = [0.0f64; N_MTP_BAR];
    let mut mtp_n = [0usize; N_MTP_BAR];
    let mut day_ic: Vec<Vec<(f64, f64, f64, f64, f64, f64)>> =
        vec![vec![(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); eval_days.len()]; N_MTP_BAR];

    // Precompute centers tensor on GPU for fast vectorized `mu_z` extraction!
    let mut c_flat = vec![0.0f32; N_MTP_BAR * N_QUANT_BINS];
    for hi in 0..N_MTP_BAR {
        c_flat[hi * N_QUANT_BINS..(hi + 1) * N_QUANT_BINS].copy_from_slice(&supports.mtp[hi].centers);
    }
    let c_gpu = Tensor::from_slice(&c_flat).reshape([1, N_MTP_BAR as i64, N_QUANT_BINS as i64]).to_device(dev);

    let chunk = 1024usize;
    let mut x_buf = vec![0.0f32; chunk * L_5M_CTX * N_MODEL_IN];
    let mut ntp_t_buf = vec![-100i64; chunk * (L_5M_CTX - 1) * N_NTP_DOF];
    let mut valid_idx: Vec<(usize, usize, usize)> = Vec::with_capacity(chunk);

    let _no_grad = tch::no_grad_guard();
    let mut pos = 0usize;
    while pos < items.len() {
        let take = (items.len() - pos).min(chunk);
        valid_idx.clear();
        for k in 0..take {
            let (d, j) = items[pos + k];
            let g_end = d * BARS_PER_DAY_5M + SLOT_1525;
            let vi = valid_idx.len();
            let dst = &mut x_buf[vi * L_5M_CTX * N_MODEL_IN..(vi + 1) * L_5M_CTX * N_MODEL_IN];
            if cache.extract_5m_window(j, g_end, dst) {
                // Record exact causal next-bar bin targets for `t = 0..76` (predicting bars `<= 15:25 ET` on day `d`!)
                let g_start = g_end + 1 - L_5M_CTX;
                for t in 0..(L_5M_CTX - 1) {
                    let g_next = g_start + t + 1;
                    let base = (vi * (L_5M_CTX - 1) + t) * N_NTP_DOF;
                    if let Some(bn) = cache.bar_idx(j, g_next) {
                        if cache.valid_mask[bn] == 1 {
                            let off = bn * N_BAR_OBS;
                            for (di, &col) in NTP_OBS_COLS.iter().enumerate() {
                                ntp_t_buf[base + di] =
                                    supports.ntp[di].bin_of(bf16_to_f32(cache.obs_bf16[off + col]));
                            }
                        } else {
                            for di in 0..N_NTP_DOF {
                                ntp_t_buf[base + di] = -100;
                            }
                        }
                    } else {
                        for di in 0..N_NTP_DOF {
                            ntp_t_buf[base + di] = -100;
                        }
                    }
                }
                valid_idx.push((d, j, vi));
            }
        }
        let b_cur = valid_idx.len();
        if b_cur == 0 {
            pos += take;
            continue;
        }
        let x_t = Tensor::from_slice(&x_buf[..b_cur * L_5M_CTX * N_MODEL_IN])
            .reshape([b_cur as i64, L_5M_CTX as i64, N_MODEL_IN as i64])
            .to_device(dev);
        let (ntp_l, mtp_l, rv_l) = net.forward_day_token(&x_t);
        let (surp_start, surp_len) = if intraday_surp_only {
            (6i64, (L_5M_CTX - 7) as i64)
        } else {
            (0i64, (L_5M_CTX - 1) as i64)
        };
        let ntp_intra = ntp_l.narrow(1, surp_start, surp_len);
        let ntp_logp = ntp_intra.log_softmax(-1, Kind::Float);
        let t_gpu_full = Tensor::from_slice(&ntp_t_buf[..b_cur * (L_5M_CTX - 1) * N_NTP_DOF])
            .reshape([b_cur as i64, (L_5M_CTX - 1) as i64, N_NTP_DOF as i64])
            .to_device(dev);
        let t_gpu = t_gpu_full.narrow(1, surp_start, surp_len);
        let t_val = t_gpu.ge(0).to_kind(Kind::Float);
        let nll_el = -ntp_logp
            .gather(-1, &t_gpu.clamp_min(0).unsqueeze(-1), false)
            .squeeze_dim(-1)
            * &t_val; // [B, 71, 5]
        let r_cnt = t_val.select(2, 0).sum_dim_intlist([1].as_slice(), false, Kind::Float).clamp_min(1.0);
        let surp_r = nll_el.select(2, 0).sum_dim_intlist([1].as_slice(), false, Kind::Float) / &r_cnt;
        let surp_s = nll_el.select(2, 1).sum_dim_intlist([1].as_slice(), false, Kind::Float)
            / t_val.select(2, 1).sum_dim_intlist([1].as_slice(), false, Kind::Float).clamp_min(1.0);
        let surp_w = nll_el.select(2, 3).sum_dim_intlist([1].as_slice(), false, Kind::Float)
            / t_val.select(2, 3).sum_dim_intlist([1].as_slice(), false, Kind::Float).clamp_min(1.0);
        let surp_vol = (&surp_s + &surp_w) * 0.5;

        let mtp_p = mtp_l.softmax(-1, Kind::Float); // [B, 5, 64]
        let mtp_mu = (&mtp_p * &c_gpu).sum_dim_intlist([-1].as_slice(), false, Kind::Float); // [B, 5]
        let diff_c = &c_gpu - mtp_mu.unsqueeze(-1);
        let mtp_var = (&mtp_p * &diff_c * &diff_c)
            .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
            .clamp_min(1e-4);
        let mtp_lstd = mtp_var.log() * 0.5; // [B, 5] exact distributional log-uncertainty!

        let lstd_cpu: Vec<f32> = Vec::try_from(mtp_lstd.to_device(Device::Cpu).reshape([-1])).unwrap();
        let rv_cpu: Vec<f32> = Vec::try_from(rv_l.to_device(Device::Cpu).reshape([-1])).unwrap();
        let sr_cpu: Vec<f32> = Vec::try_from(surp_r.to_device(Device::Cpu).reshape([-1])).unwrap();
        let sv_cpu: Vec<f32> = Vec::try_from(surp_vol.to_device(Device::Cpu).reshape([-1])).unwrap();

        // Check if this chunk contains any eval days for the held-out Forecast Audit
        let has_eval = valid_idx.iter().any(|&(d, _, _)| is_eval_day[d]);
        let (ntp_last_p_cpu, mtp_p_cpu) = if has_eval {
            let np = ntp_l.select(1, (L_5M_CTX - 1) as i64).softmax(-1, Kind::Float).to_device(Device::Cpu);
            let mp = mtp_p.to_device(Device::Cpu);
            (
                Vec::<f32>::try_from(np.reshape([-1])).unwrap(),
                Vec::<f32>::try_from(mp.reshape([-1])).unwrap(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        for &(d, j, vi) in &valid_idx {
            let dst = (d * n + j) * N_Z5M_FEAT;
            let mb = vi * N_MTP_BAR;
            // 8 strictly-stationary unsigned 5m distributional risk/surprise tokens (ZERO in-sample directional leakage!)
            // with fixed today-only intraday surprise window `t = 6..77`:
            // [log_rv_20m, log_rv_1d, log_rv_5d, log_std_20m, log_std_1d, log_std_5d, surp_ret_6_77, surp_vol_6_77]
            raw_z5m[dst] = rv_cpu[mb + 1];
            raw_z5m[dst + 1] = rv_cpu[mb + 3];
            raw_z5m[dst + 2] = rv_cpu[mb + 4];
            raw_z5m[dst + 3] = lstd_cpu[mb + 1];
            raw_z5m[dst + 4] = lstd_cpu[mb + 3];
            raw_z5m[dst + 5] = lstd_cpu[mb + 4];
            raw_z5m[dst + 6] = sr_cpu[vi];
            raw_z5m[dst + 7] = sv_cpu[vi];

            if is_eval_day[d] {
                let di_ev = eval_day_pos[d];
                let g_end = d * BARS_PER_DAY_5M + SLOT_1525;
                if g_end + 1 < eval_max_g {
                    if let Some(bn) = cache.bar_idx(j, g_end + 1) {
                        if cache.valid_mask[bn] == 1 {
                            let obs_o = bn * N_BAR_OBS;
                            for (c, &col) in NTP_OBS_COLS.iter().enumerate() {
                                let yv = bf16_to_f32(cache.obs_bf16[obs_o + col]);
                                let b_true = supports.ntp[c].bin_of(yv) as usize;
                                let p_off = (vi * N_NTP_DOF + c) * N_QUANT_BINS;
                                let p_sl = &ntp_last_p_cpu[p_off..p_off + N_QUANT_BINS];
                                ntp_nll[c] -= f64::from(p_sl[b_true]).max(1e-7).ln();
                                ntp_pnll[c] -= f64::from(supports.ntp[c].prior_probs[b_true]).max(1e-7).ln();
                                ntp_crps[c] += supports.ntp[c].crps(p_sl, yv);
                                ntp_pcrps[c] += supports.ntp[c].crps(&supports.ntp[c].prior_probs, yv);
                                ntp_cnt[c] += 1;
                            }
                        }
                    }
                }
                for hi in 0..N_MTP_BAR {
                    if let Some((zv, lrv_true)) =
                        cache.mtp_bar_target(corpus, j, g_end, MTP_BAR_HORIZONS[hi], eval_max_g)
                    {
                        let p_off = (vi * N_MTP_BAR + hi) * N_QUANT_BINS;
                        let p_sl = &mtp_p_cpu[p_off..p_off + N_QUANT_BINS];
                        let (mv, vv) = supports.mtp[hi].mean_var(p_sl);
                        let b_true = supports.mtp[hi].bin_of(zv) as usize;
                        mtp_nll[hi] -= f64::from(p_sl[b_true]).max(1e-7).ln();
                        mtp_pnll[hi] -= f64::from(supports.mtp[hi].prior_probs[b_true]).max(1e-7).ln();
                        mtp_crps[hi] += supports.mtp[hi].crps(p_sl, zv);
                        mtp_pcrps[hi] += supports.mtp[hi].crps(&supports.mtp[hi].prior_probs, zv);
                        let zs = (f64::from(zv) - mv) / vv.sqrt();
                        mtp_sz[hi] += zs;
                        mtp_sz2[hi] += zs * zs;
                        let lp = f64::from(rv_cpu[mb + hi]);
                        let lt = f64::from(lrv_true);
                        mtp_slp[hi] += lp;
                        mtp_slt[hi] += lt;
                        mtp_slpp[hi] += lp * lp;
                        mtp_sltt[hi] += lt * lt;
                        mtp_slpt[hi] += lp * lt;
                        let da = &mut day_ic[hi][di_ev];
                        let yv = f64::from(zv);
                        da.0 += mv;
                        da.1 += yv;
                        da.2 += mv * mv;
                        da.3 += yv * yv;
                        da.4 += mv * yv;
                        da.5 += 1.0;
                        mtp_n[hi] += 1;
                    }
                }
            }
        }
        pos += take;
    }

    print!("  [L1 5m Audit EVAL {yr} ({:.1}s)] NTP NLL(vsPrior):", t0.elapsed().as_secs_f64());
    for c in 0..N_NTP_DOF {
        let d = ntp_cnt[c].max(1) as f64;
        print!(" {}={:.3}({:+.3})", NTP_DOF_NAMES[c], ntp_nll[c] / d, (ntp_nll[c] - ntp_pnll[c]) / d);
    }
    println!();
    for hi in 0..N_MTP_BAR {
        let nf = mtp_n[hi].max(1) as f64;
        let vlp = (mtp_slpp[hi] / nf - (mtp_slp[hi] / nf).powi(2)).max(1e-12);
        let vlt = (mtp_sltt[hi] / nf - (mtp_slt[hi] / nf).powi(2)).max(1e-12);
        let vc = (mtp_slpt[hi] / nf - (mtp_slp[hi] / nf) * (mtp_slt[hi] / nf)) / (vlp * vlt).sqrt();
        let vsz = (mtp_sz2[hi] / nf - (mtp_sz[hi] / nf).powi(2)).max(0.0).sqrt();
        let (mut ics, mut icc) = (0.0, 0.0);
        for &(sx, sy, sxx, syy, sxy, c) in &day_ic[hi] {
            if c >= 20.0 {
                let vx = sxx - sx * sx / c;
                let vy = syy - sy * sy / c;
                if vx > 1e-12 && vy > 1e-12 {
                    ics += (sxy - sx * sy / c) / (vx * vy).sqrt();
                    icc += 1.0;
                }
            }
        }
        println!(
            "    L1 MTP {:>3} (n={:6}): NLL={:.3}({:+.3}) | CRPS={:.4}({:+.4}) | VolStdZ={:.3} VolCorr={:+.3} | CS_IC={:+.4}",
            MTP_BAR_NAMES[hi],
            mtp_n[hi],
            mtp_nll[hi] / nf,
            (mtp_nll[hi] - mtp_pnll[hi]) / nf,
            mtp_crps[hi] / nf,
            (mtp_crps[hi] - mtp_pcrps[hi]) / nf,
            vsz,
            vc,
            if icc > 0.0 { ics / icc } else { 0.0 }
        );
    }
    raw_z5m
}

// =================================================================================================
// Stage 1.5B: Level-2 MacroDailyNet Inference, Audit, & Causal Persistence Measurement
// =================================================================================================

struct MacroPanel {
    days: Vec<usize>,
    day_ranges: Vec<(usize, usize)>,
    stock_j: Vec<usize>,
    mu_z: Vec<[f32; N_MTP_DAY]>,
    log_rv: Vec<[f32; N_MTP_DAY]>,
}

#[allow(clippy::too_many_arguments)]
fn extract_macro_panel(
    net: &MacroDailyNet,
    corpus: &PitDailyCorpus,
    tbl: &DailyTokenTable,
    z5m_cs: &[f32],
    supports: &MacroDaySupports,
    days: &[usize],
    z5m_mode: u8,
    audit_tag: Option<(&str, i32, usize)>,
    dev: Device,
) -> MacroPanel {
    let n = corpus.n_stocks;
    let mut day_ranges = Vec::with_capacity(days.len());
    let mut stock_j: Vec<usize> = Vec::new();
    let mut max_day_n = 1usize;

    for &d in days {
        let st = stock_j.len();
        for j in 0..n {
            if corpus.pit_eligible[d * n + j] {
                stock_j.push(j);
            }
        }
        let en = stock_j.len();
        max_day_n = max_day_n.max(en - st);
        day_ranges.push((st, en));
    }
    let m_tot = stock_j.len();
    let mut mu_z = vec![[0.0f32; N_MTP_DAY]; m_tot];
    let mut log_rv = vec![[0.0f32; N_MTP_DAY]; m_tot];

    let mut mtp_nll = [0.0f64; N_MTP_DAY];
    let mut mtp_pnll = [0.0f64; N_MTP_DAY];
    let mut mtp_crps = [0.0f64; N_MTP_DAY];
    let mut mtp_pcrps = [0.0f64; N_MTP_DAY];
    let mut mtp_sz = [0.0f64; N_MTP_DAY];
    let mut mtp_sz2 = [0.0f64; N_MTP_DAY];
    let mut mtp_slp = [0.0f64; N_MTP_DAY];
    let mut mtp_slt = [0.0f64; N_MTP_DAY];
    let mut mtp_slpp = [0.0f64; N_MTP_DAY];
    let mut mtp_sltt = [0.0f64; N_MTP_DAY];
    let mut mtp_slpt = [0.0f64; N_MTP_DAY];
    let mut mtp_n = [0usize; N_MTP_DAY];
    let mut day_ic: Vec<Vec<(f64, f64, f64, f64, f64, f64)>> =
        vec![vec![(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); days.len()]; N_MTP_DAY];

    let mut x_buf = vec![0.0f32; max_day_n * L_DAY_CTX * N_MACRO_IN];
    let mut a_buf = vec![0.0f32; max_day_n * L_DAY_CTX];
    let mut v_tmp = vec![0.0f32; L_DAY_CTX * 2];
    let mut v_last = vec![0.0f32; max_day_n * 2];

    // Day-aligned inference (`1 full calendar day = 1 batch` of all ~500 PIT peers -> exact cross-stock parity!)
    let _no_grad = tch::no_grad_guard();
    for (di, &d) in days.iter().enumerate() {
        let (st, en) = day_ranges[di];
        let take = en - st;
        if take == 0 {
            continue;
        }
        for k in 0..take {
            let pi = st + k;
            let j = stock_j[pi];
            fill_daily_sequence(
                corpus,
                tbl,
                z5m_cs,
                j,
                d,
                z5m_mode,
                &mut x_buf[k * L_DAY_CTX * N_MACRO_IN..(k + 1) * L_DAY_CTX * N_MACRO_IN],
                &mut v_tmp,
                &mut a_buf[k * L_DAY_CTX..(k + 1) * L_DAY_CTX],
            );
            v_last[k * 2] = tbl.vol_ctx[(d * n + j) * 2];
            v_last[k * 2 + 1] = tbl.vol_ctx[(d * n + j) * 2 + 1];
        }
        let x_t = Tensor::from_slice(&x_buf[..take * L_DAY_CTX * N_MACRO_IN])
            .reshape([take as i64, L_DAY_CTX as i64, N_MACRO_IN as i64])
            .to_device(dev);
        let a_t = Tensor::from_slice(&a_buf[..take * L_DAY_CTX])
            .reshape([take as i64, L_DAY_CTX as i64])
            .to_device(dev);
        let vl_t = Tensor::from_slice(&v_last[..take * 2]).reshape([take as i64, 2]).to_device(dev);
        let (_, mtp_l, rv_l) = net.forward_last(&x_t, &vl_t, &a_t);
        let mp_cpu: Vec<f32> =
            Vec::try_from(mtp_l.softmax(-1, Kind::Float).to_device(Device::Cpu).reshape([-1])).unwrap();
        let rv_cpu: Vec<f32> = Vec::try_from(rv_l.to_device(Device::Cpu).reshape([-1])).unwrap();

        for k in 0..take {
            let pi = st + k;
            let j = stock_j[pi];
            for hi in 0..N_MTP_DAY {
                let p_off = (k * N_MTP_DAY + hi) * N_QUANT_BINS;
                let p_sl = &mp_cpu[p_off..p_off + N_QUANT_BINS];
                let (mv, vv) = supports.mtp[hi].mean_var(p_sl);
                mu_z[pi][hi] = mv as f32;
                log_rv[pi][hi] = rv_cpu[k * N_MTP_DAY + hi];

                if let Some((_, _, max_day)) = audit_tag {
                    let h_len = MTP_DAY_HORIZONS[hi];
                    if d + h_len < max_day {
                        let yv = tbl.y_macro_z[(d * n + j) * N_MTP_DAY + hi];
                        if yv.is_finite() {
                            let b_t = supports.mtp[hi].bin_of(yv) as usize;
                            mtp_nll[hi] -= f64::from(p_sl[b_t]).max(1e-7).ln();
                            mtp_pnll[hi] -= f64::from(supports.mtp[hi].prior_probs[b_t]).max(1e-7).ln();
                            mtp_crps[hi] += supports.mtp[hi].crps(p_sl, yv);
                            mtp_pcrps[hi] += supports.mtp[hi].crps(&supports.mtp[hi].prior_probs, yv);
                            let zs = (f64::from(yv) - mv) / vv.sqrt();
                            mtp_sz[hi] += zs;
                            mtp_sz2[hi] += zs * zs;
                            let lp = f64::from(log_rv[pi][hi]);
                            let lt = f64::from(tbl.rv_macro[(d * n + j) * N_MTP_DAY + hi]);
                            mtp_slp[hi] += lp;
                            mtp_slt[hi] += lt;
                            mtp_slpp[hi] += lp * lp;
                            mtp_sltt[hi] += lt * lt;
                            mtp_slpt[hi] += lp * lt;
                            let da = &mut day_ic[hi][di];
                            let yf = f64::from(yv);
                            da.0 += mv;
                            da.1 += yf;
                            da.2 += mv * mv;
                            da.3 += yf * yf;
                            da.4 += mv * yf;
                            da.5 += 1.0;
                            mtp_n[hi] += 1;
                        }
                    }
                }
            }
        }
    }

    let panel = MacroPanel { days: days.to_vec(), day_ranges, stock_j, mu_z, log_rv };

    if let Some((tag, yr, _)) = audit_tag {
        println!("  [L2 Macro Audit {tag} {yr}]");
        for hi in 0..N_MTP_DAY {
            let nf = mtp_n[hi].max(1) as f64;
            let vlp = (mtp_slpp[hi] / nf - (mtp_slp[hi] / nf).powi(2)).max(1e-12);
            let vlt = (mtp_sltt[hi] / nf - (mtp_slt[hi] / nf).powi(2)).max(1e-12);
            let vc = (mtp_slpt[hi] / nf - (mtp_slp[hi] / nf) * (mtp_slt[hi] / nf)) / (vlp * vlt).sqrt();
            let vsz = (mtp_sz2[hi] / nf - (mtp_sz[hi] / nf).powi(2)).max(0.0).sqrt();
            let (mut ics, mut icc) = (0.0, 0.0);
            for &(sx, sy, sxx, syy, sxy, c) in &day_ic[hi] {
                if c >= 20.0 {
                    let vx = sxx - sx * sx / c;
                    let vy = syy - sy * sy / c;
                    if vx > 1e-12 && vy > 1e-12 {
                        ics += (sxy - sx * sy / c) / (vx * vy).sqrt();
                        icc += 1.0;
                    }
                }
            }
            // Measure cross-sectional daily autocorrelation `rho_1` on `eval_days`!
            let sc_h = direct_horizon_scores(&panel, n, &[hi]);
            let rho1 = measure_panel_rho1(&panel.days, &sc_h, &corpus.pit_eligible, n);
            println!(
                "    L2 MTP {:>4} (n={:6}): NLL={:.3}({:+.3}) | CRPS={:.4}({:+.4}) | VolStdZ={:.3} VolCorr={:+.3} | CS_IC={:+.4} | rho1={:.3}",
                MTP_DAY_NAMES[hi],
                mtp_n[hi],
                mtp_nll[hi] / nf,
                (mtp_nll[hi] - mtp_pnll[hi]) / nf,
                mtp_crps[hi] / nf,
                (mtp_crps[hi] - mtp_pcrps[hi]) / nf,
                vsz,
                vc,
                if icc > 0.0 { ics / icc } else { 0.0 },
                rho1
            );
        }
    }
    panel
}

/// Extract cross-sectionally standardized composite score from direct distributional expectations `mu_z[hi]`.
fn direct_horizon_scores(panel: &MacroPanel, n_stocks: usize, horizons: &[usize]) -> Vec<f64> {
    let nd = panel.days.len();
    let mut out = vec![0.0f64; nd * n_stocks];
    for di in 0..nd {
        let (st, en) = panel.day_ranges[di];
        if en <= st + 5 {
            continue;
        }
        for &hi in horizons {
            let (mut s, mut s2, mut cnt) = (0.0, 0.0, 0.0);
            for pi in st..en {
                let v = f64::from(panel.mu_z[pi][hi]);
                s += v;
                s2 += v * v;
                cnt += 1.0;
            }
            let m = s / cnt;
            let sd = (s2 / cnt - m * m).max(1e-8).sqrt();
            let w = 1.0 / horizons.len() as f64;
            for pi in st..en {
                let j = panel.stock_j[pi];
                out[di * n_stocks + j] += w * ((f64::from(panel.mu_z[pi][hi]) - m) / sd).clamp(-3.5, 3.5);
            }
        }
    }
    out
}

/// Measure exact cross-sectional lag-1 daily autocorrelation `rho_1` (converted to 1-day rate if `days` has stride `k > 1`!).
pub fn measure_panel_rho1(days: &[usize], scores: &[f64], pit_eligible: &[bool], n_stocks: usize) -> f64 {
    let nd = days.len();
    if nd < 3 {
        return 0.95;
    }
    let mut rho_sum = 0.0f64;
    let mut rho_cnt = 0.0f64;
    for di in 1..nd {
        let dt = days[di].saturating_sub(days[di - 1]);
        if dt == 0 || dt > 10 {
            continue;
        }
        let d0 = days[di - 1];
        let d1 = days[di];
        let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut c) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for j in 0..n_stocks {
            if pit_eligible[d0 * n_stocks + j] && pit_eligible[d1 * n_stocks + j] {
                let x = scores[(di - 1) * n_stocks + j];
                let y = scores[di * n_stocks + j];
                if x.is_finite() && y.is_finite() {
                    sx += x;
                    sy += y;
                    sxx += x * x;
                    syy += y * y;
                    sxy += x * y;
                    c += 1.0;
                }
            }
        }
        if c >= 20.0 {
            let vx = sxx - sx * sx / c;
            let vy = syy - sy * sy / c;
            if vx > 1e-12 && vy > 1e-12 {
                let r_dt = ((sxy - sx * sy / c) / (vx * vy).sqrt()).clamp(0.05, 0.999);
                let r_1d = r_dt.powf(1.0 / dt as f64);
                rho_sum += r_1d;
                rho_cnt += 1.0;
            }
        }
    }
    if rho_cnt > 0.0 { (rho_sum / rho_cnt).clamp(0.50, 0.996) } else { 0.95 }
}

/// Exact Gârleanu–Pedersen (2013) discounted persistence horizon `H_eff = (1 - rho^H) / (1 - rho)`.
#[inline]
pub fn gp_effective_horizon(rho_1d: f64, max_h: f64) -> f64 {
    let r = rho_1d.clamp(0.0, 0.999);
    if (1.0 - r) < 1e-4 {
        max_h
    } else {
        ((1.0 - r.powf(max_h)) / (1.0 - r)).clamp(1.0, max_h)
    }
}

// =================================================================================================
// Stage 2: Pure Proper-Scoring-Rule Calibrated 4-Horizon Gârleanu–Pedersen MPC (ZERO Ridge/EMA!)
// =================================================================================================

struct TraceDay {
    d: usize,
    port_beta_est: f64,
    cal_slopes: [f64; N_MTP_DAY],
    /// Compact active/traded stock rows: `[j, w_bp, dw_bp, mu_60_120_milli, vol_ann_x10, ret_bp, pnl_01bp, tc_01bp]`
    rows: Vec<[i32; 8]>,
}

/// Pure Proper-Scoring-Rule Calibrated 4-Horizon (`5d, 20d, 60d, 120d`) Gârleanu–Pedersen MPC
/// with Soft Low-Rank PCA-K Covariance Newton QP (`Sigma_d = B_d Omega_d B_d^T + D_idio_d`) &
/// GP-2013 Per-Stock Liquidity-Horizon Attenuation (ZERO Ridge, ZERO EMA!).
#[allow(clippy::too_many_arguments)]
fn eval_multihorizon_calibrated_mpc(
    corpus: &PitDailyCorpus,
    tbl: &DailyTokenTable,
    beta_qp: &[f32],
    risk_model: &CausalSoftRiskModel,
    tr_panel: &MacroPanel,
    ev_panel: &MacroPanel,
    vol_panel_opt: Option<&MacroPanel>,
    eval_start_day: usize,
    alpha_shrink: f64,
    gamma: f64,
    max_single_w: f64,
    max_gross: f64,
    spy_core: f64,
    liq_atten: bool,
    active_h_norm: bool,
    mut trace_out: Option<&mut Vec<TraceDay>>,
) -> (Vec<TruthDayLog>, [f64; N_MTP_DAY], [f64; N_MTP_DAY]) {
    let n = corpus.n_stocks;
    let book = 1_000_000.0;
    let mut cal_slopes = [0.0f64; N_MTP_DAY];
    let mut rhos = [0.90f64; N_MTP_DAY];
    let mut h_effs = [1.0f64; N_MTP_DAY];

    for hi in 0..N_MTP_DAY {
        let h_len = MTP_DAY_HORIZONS[hi];
        let sc_tr = direct_horizon_scores(tr_panel, n, &[hi]);
        let rho = measure_panel_rho1(&tr_panel.days, &sc_tr, &corpus.pit_eligible, n);
        rhos[hi] = rho;
        h_effs[hi] = gp_effective_horizon(rho, (h_len as f64).min(60.0));

        let (mut sm, mut sy, mut smm, mut smy, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (di, &d) in tr_panel.days.iter().enumerate() {
            if d + h_len >= eval_start_day {
                continue;
            }
            let (st, en) = tr_panel.day_ranges[di];
            for pi in st..en {
                let j = tr_panel.stock_j[pi];
                let yv = tbl.y_macro_z[(d * n + j) * N_MTP_DAY + hi];
                if !yv.is_finite() {
                    continue;
                }
                let mv = f64::from(tr_panel.mu_z[pi][hi]);
                let yf = f64::from(yv);
                sm += mv; sy += yf; smm += mv * mv; smy += mv * yf; cnt += 1.0;
            }
        }
        if cnt >= 100.0 {
            let vm = (smm / cnt - (sm / cnt).powi(2)).max(1e-10);
            let cov = smy / cnt - (sm / cnt) * (sy / cnt);
            cal_slopes[hi] = ((cov / vm) * alpha_shrink).clamp(0.0, 5.0);
        }
    }

    let h_eff_scale = if active_h_norm {
        let mut h_eff_act_sum = 0.0f64;
        let mut act_cnt = 0.0f64;
        for hi in 0..N_MTP_DAY {
            if cal_slopes[hi] > 0.0 {
                h_eff_act_sum += h_effs[hi];
                act_cnt += 1.0;
            }
        }
        if act_cnt > 0.0 { h_eff_act_sum / act_cnt } else { 30.0 }
    } else {
        // Exact v10: mean H_eff across all 4 horizons
        h_effs.iter().sum::<f64>() / N_MTP_DAY as f64
    };

    let nd = ev_panel.days.len();
    let mut mu_grid = vec![[0.0f32; N_MTP_DAY]; nd * n];
    let mut lrv_grid = vec![0.0f32; nd * n];
    for di in 0..nd {
        let (st, en) = ev_panel.day_ranges[di];
        for pi in st..en {
            let j = ev_panel.stock_j[pi];
            mu_grid[di * n + j] = ev_panel.mu_z[pi];
        }
    }
    if let Some(vp) = vol_panel_opt {
        for di in 0..nd {
            let (st, en) = vp.day_ranges[di];
            for pi in st..en {
                let j = vp.stock_j[pi];
                lrv_grid[di * n + j] = 0.5 * (vp.log_rv[pi][2] + vp.log_rv[pi][3]);
            }
        }
    }

    let use_learned_vol = vol_panel_opt.is_some();
    let m_tot = risk_model.m_tot;
    let k_pca = risk_model.k_pca;
    let mut mu_buf = vec![0.0f64; n];
    let mut q_buf = vec![1.0f64; n];
    let mut bor_buf = vec![0.0f64; n];
    let mut c1_buf = vec![0.0f32; n];
    let mut c32_buf = vec![0.0f32; n];
    let mut soft_alpha = vec![0.0f64; k_pca];

    let logs = run_truth_backtest(corpus, &ev_panel.days, book, |di, d, w_pre, _| {
        let base = d * n;
        let elig = &corpus.pit_eligible[base..base + n];
        let mut h_mean = [0.0f64; N_MTP_DAY];
        let mut cnt = 0.0f64;
        for j in 0..n {
            if elig[j] {
                for hi in 0..N_MTP_DAY {
                    h_mean[hi] += f64::from(mu_grid[di * n + j][hi]);
                }
                cnt += 1.0;
            }
        }
        if cnt > 1.0 {
            for hi in 0..N_MTP_DAY {
                h_mean[hi] /= cnt;
            }
        }
        for j in 0..n {
            if elig[j] {
                let sg_naive = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                let sg = if use_learned_vol {
                    let mult = f64::from(lrv_grid[di * n + j]).clamp(-0.7, 0.7).exp();
                    (sg_naive * mult).clamp(0.005, 0.18)
                } else {
                    sg_naive
                };
                let a = f64::from(corpus.daily_adv[base + j]).max(1e6);
                let c1_j = base_half_spread(a) + 0.75e-4;
                let tau_j = if liq_atten { c1_j / (gamma * sg * sg * 0.01).max(1e-6) } else { 0.0 };
                let mut mu_acc = 0.0f64;
                let mut w_sum = 0.0f64;
                for hi in 0..N_MTP_DAY {
                    let w_jh = if liq_atten { 1.0 / (1.0 + (1.0 - rhos[hi]) * tau_j) } else { 1.0 };
                    if cal_slopes[hi] > 0.0 {
                        let h_f = MTP_DAY_HORIZONS[hi] as f64;
                        let dm = (f64::from(mu_grid[di * n + j][hi]) - h_mean[hi]).clamp(-2.5, 2.5);
                        let r_1d_h = cal_slopes[hi] * dm * sg / h_f.sqrt();
                        mu_acc += w_jh * r_1d_h * h_effs[hi];
                        w_sum += w_jh;
                    } else if !active_h_norm {
                        w_sum += w_jh;
                    }
                }
                mu_buf[j] = if w_sum > 1e-9 { mu_acc / w_sum } else { 0.0 };
                // Non-double-counted idiosyncratic diagonal variance: `D_idio_j = max(sg^2 - fac_var_j, 0.35 * sg^2)`
                let fv_j = if k_pca > 0 { f64::from(risk_model.fac_var_j[base + j]) } else { 0.0 };
                let d_idio = (sg * sg - fv_j).max(0.35 * sg * sg);
                q_buf[j] = (gamma * h_eff_scale * d_idio).max(1e-5);
                let b_bps = if a >= 200e6 { 50.0 } else if a >= 30e6 { 150.0 } else { 350.0 };
                bor_buf[j] = h_eff_scale * (b_bps * 1e-4) / 252.0;
                c1_buf[j] = c1_j as f32;
                c32_buf[j] = (0.12 * sg_naive * (book / (a / 12.0).max(5e5)).sqrt()) as f32;
            } else {
                mu_buf[j] = 0.0;
                q_buf[j] = 1.0;
                bor_buf[j] = 0.0;
                c1_buf[j] = 0.0;
                c32_buf[j] = 0.0;
            }
        }
        for k in 0..k_pca {
            soft_alpha[k] = gamma * h_eff_scale * risk_model.eig_var[d * k_pca + k];
        }
        let f_off = d * n * m_tot;
        let w_new = solve_exact_soft_factor_cost_qp(
            &mu_buf,
            &q_buf,
            &bor_buf,
            &c1_buf,
            &c32_buf,
            elig,
            &risk_model.f_all[f_off..f_off + n * m_tot],
            risk_model.m_hard,
            &soft_alpha,
            w_pre,
            max_single_w,
            max_gross,
        );
        if let Some(ref mut tr) = trace_out {
            let mut rows = Vec::with_capacity(160);
            let mut p_beta = 0.0f64;
            for j in 0..n {
                let wn = w_new[j];
                let wp = w_pre[j];
                let dw = wn - wp;
                p_beta += wn * f64::from(beta_qp[base + j]);
                if wn.abs() >= 1e-4 || dw.abs() >= 5e-4 {
                    let sg_naive = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                    let sg = if use_learned_vol {
                        let mult = f64::from(lrv_grid[di * n + j]).clamp(-0.9, 0.9).exp();
                        (sg_naive * mult).clamp(0.005, 0.20)
                    } else {
                        sg_naive
                    };
                    let mu_l = 0.5
                        * ((f64::from(mu_grid[di * n + j][2]) - h_mean[2])
                            + (f64::from(mu_grid[di * n + j][3]) - h_mean[3]));
                    let r_raw = corpus.ret_1d_simple[base + j];
                    let r_term = f64::from(corpus.delist_term_ret[base + j]);
                    let r_real = if r_raw.is_finite() { f64::from(r_raw) } else { r_term };
                    let adw = dw.abs();
                    let tc = if adw >= 1e-4 {
                        f64::from(c1_buf[j]) * adw + f64::from(c32_buf[j]) * adw.powf(1.5) + 0.50 / book
                    } else {
                        0.0
                    };
                    rows.push([
                        j as i32,
                        (wn * 10_000.0).round() as i32,
                        (dw * 10_000.0).round() as i32,
                        (mu_l * 1_000.0).round() as i32,
                        (sg * 252.0f64.sqrt() * 1_000.0).round() as i32,
                        (r_real * 10_000.0).round() as i32,
                        (wn * r_real * 100_000.0).round() as i32,
                        (tc * 100_000.0).round() as i32,
                    ]);
                }
            }
            tr.push(TraceDay { d, port_beta_est: p_beta, cal_slopes, rows });
        }
        (w_new, spy_core)
    });
    (logs, cal_slopes, h_effs)
}

fn write_portfolio_trace_json(
    path: &Path,
    corpus: &PitDailyCorpus,
    trace: &[TraceDay],
    logs: &[TruthDayLog],
    run_name: &str,
    seed: i64,
) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = BufWriter::new(File::create(path)?);
    write!(f, "{{\"run\":\"{}\",\"seed\":{},\"book\":1000000,\"symbols\":[", run_name, seed)?;
    for (i, sym) in corpus.symbols.iter().enumerate() {
        if i > 0 { write!(f, ",")?; }
        write!(f, "\"{}\"", sym)?;
    }
    write!(f, "],\"delisted\":[")?;
    for (i, &del) in corpus.delisted.iter().enumerate() {
        if i > 0 { write!(f, ",")?; }
        write!(f, "{}", if del { 1 } else { 0 })?;
    }
    write!(f, "],\"days\":[")?;
    for (i, (td, lg)) in trace.iter().zip(logs.iter()).enumerate() {
        if i > 0 { write!(f, ",")?; }
        let (yy, mm, dd) = corpus.day_ymd[td.d];
        write!(
            f,
            "{{\"ymd\":\"{:04}-{:02}-{:02}\",\"ts\":{},\"spy\":{:.6},\"rf\":{:.6},\"rg\":{:.6},\"r1\":{:.6},\"r2\":{:.6},\"lg\":{:.4},\"sg\":{:.4},\"cash\":{:.4},\"to\":{:.4},\"beta\":{:.3},\"cal\":[{:.2},{:.2},{:.2},{:.2}],\"pos\":[",
            yy, mm, dd, lg.ts_ms, lg.spy_tr, lg.rf, lg.r_gross, lg.r_net_1x, lg.r_net_2x,
            lg.long_g, lg.short_g, lg.net_cash, lg.turnover, td.port_beta_est,
            td.cal_slopes[0], td.cal_slopes[1], td.cal_slopes[2], td.cal_slopes[3]
        )?;
        for (ri, r) in td.rows.iter().enumerate() {
            if ri > 0 { write!(f, ",")?; }
            write!(f, "[{},{},{},{},{},{},{},{}]", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])?;
        }
        write!(f, "]}}")?;
    }
    writeln!(f, "]}}")?;
    Ok(())
}

fn write_truth_csv(path: &Path, logs: &[TruthDayLog]) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "ts_ms,spy_tr,rf,r_gross,r_net_1x,r_net_2x,r_net_3x,long_g,short_g,w_spy,net_cash,turnover")?;
    for l in logs {
        writeln!(
            f,
            "{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.6},{:.6},{:.6},{:.6},{:.6}",
            l.ts_ms, l.spy_tr, l.rf, l.r_gross, l.r_net_1x, l.r_net_2x, l.r_net_3x,
            l.long_g, l.short_g, l.w_spy, l.net_cash, l.turnover
        )?;
    }
    Ok(())
}

// =================================================================================================
// Walk-Forward Runner (`run_ntp_mtp`, v5 Hierarchical 5m -> Cross-Sectional Daily NTP+MTP)
// =================================================================================================

pub fn run_ntp_mtp(args: NtpMtpArgs) -> Result<()> {
    let years: Vec<i32> = args.years.split(',').filter_map(|s| s.trim().parse::<i32>().ok()).collect();
    if years.contains(&2026) && !args.unlock_2026 {
        bail!("2026 is LOCKED as final holdout! Pass `--unlock-2026` ONLY at final freeze.");
    }
    let seeds: Vec<i64> = args.seeds.split(',').filter_map(|s| s.trim().parse::<i64>().ok()).collect();
    if seeds.is_empty() {
        bail!("at least one seed required");
    }

    let corpus = PitDailyCorpus::load_or_build(
        &args.bars_dir,
        &args.universe_json,
        &args.corpus_cache,
        args.pit_top_k,
    )?;
    let cache = Pit5mCache::load_or_build(&args.bars_dir, &corpus, &args.stream_cache)?;
    if args.build_cache_only {
        println!("Built/verified Pit5mCache cleanly (`--build-cache-only`).");
        return Ok(());
    }

    let dev = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        bail!("GPU required for ntp-mtp training/inference")
    };
    let fac_basis_60d = corpus.build_beta_neutral_basis();
    let beta_15m = if args.use_beta15m_qp || args.sweep_qp {
        Some(compute_causal_beta_15m(&cache, &corpus))
    } else {
        None
    };
    let beta_qp: &[f32] = if args.use_beta15m_qp {
        beta_15m.as_deref().unwrap()
    } else {
        &corpus.beta_60d
    };
    let risk_model = corpus.build_causal_soft_risk_model(beta_qp, args.soft_pca_k, 126);
    let sweep_models: Vec<(&'static str, CausalSoftRiskModel, bool, bool, bool)> = if args.sweep_qp {
        let b15 = beta_15m.as_deref().unwrap();
        vec![
            ("Arm0_v10_Exact   ", corpus.build_causal_soft_risk_model(&corpus.beta_60d, 0, 126), false, false, false),
            ("Arm1_Beta15mQP   ", corpus.build_causal_soft_risk_model(b15, 0, 126), true, false, false),
            ("Arm2_ActiveH     ", corpus.build_causal_soft_risk_model(&corpus.beta_60d, 0, 126), false, false, true),
            ("Arm3_B15m_ActH   ", corpus.build_causal_soft_risk_model(b15, 0, 126), true, false, true),
            ("Arm4_B15m_AH_LA  ", corpus.build_causal_soft_risk_model(b15, 0, 126), true, true, true),
        ]
    } else {
        Vec::new()
    };
    let mut sweep_logs_f5: Vec<Vec<Vec<TruthDayLog>>> = vec![vec![Vec::new(); seeds.len()]; sweep_models.len()];
    let mut sweep_logs_d1: Vec<Vec<Vec<TruthDayLog>>> = vec![vec![Vec::new(); seeds.len()]; sweep_models.len()];
    let mut sweep_logs_pa: Vec<Vec<Vec<TruthDayLog>>> = vec![vec![Vec::new(); seeds.len()]; sweep_models.len()];
    let day_tbl = DailyTokenTable::build(&corpus, &fac_basis_60d);
    let ms_day: i64 = 86_400 * 1000;

    let mut logs_d1_dir: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];
    let mut logs_d5_dir: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];
    let mut logs_d5_pv: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];
    let mut logs_d1_ro: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];
    let mut logs_d5_ro: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];
    let mut logs_pa: Vec<Vec<TruthDayLog>> = vec![Vec::new(); seeds.len()];
    let mut full5m_trace: Vec<TraceDay> = Vec::new();

    for &yr in &years {
        let eval_start = utc_year_start_ms(yr);
        let eval_end = utc_year_start_ms(yr + 1);
        let train_end = eval_start - 92 * ms_day;

        let train_days: Vec<usize> = (0..corpus.n_days)
            .filter(|&d| corpus.day_ts_ms[d] < train_end)
            .collect();
        let eval_days: Vec<usize> = (0..corpus.n_days)
            .filter(|&d| corpus.day_ts_ms[d] >= eval_start && corpus.day_ts_ms[d] < eval_end)
            .collect();
        if train_days.len() < 260 || eval_days.len() < 40 {
            continue;
        }
        let eval_start_day = eval_days[0];
        let train_max_g = (train_days.last().unwrap() + 1) * BARS_PER_DAY_5M;
        let eval_max_g = (eval_days.last().unwrap() + 1) * BARS_PER_DAY_5M;
        let eval_max_day = eval_days.last().unwrap() + 1;

        println!(
            "\n==================== HIERARCHICAL 5m->DAILY NTP+MTP v5 ({} | L1:78x5m D={} -> L2:256d D={}x{}) YEAR {} | train={}d (<{}-92d) | eval={}d ====================",
            args.run, args.d_model, args.macro_d_model, args.macro_layers, yr, train_days.len(), yr, eval_days.len()
        );

        let bar_sup = Bar5mSupports::fit_strict_train(&cache, &corpus, &train_days, train_max_g, 77 + yr as u64);
        let day_sup = MacroDaySupports::fit_strict_train(&corpus, &day_tbl, &train_days, eval_start_day);

        let mut valid_5m_pairs: Vec<(usize, usize)> = Vec::new();
        for &d in &train_days {
            if d < 3 {
                continue;
            }
            for j in 0..corpus.n_stocks {
                if corpus.pit_eligible[d * corpus.n_stocks + j]
                    && cache.day_block[j * corpus.n_days + d] != u32::MAX
                {
                    valid_5m_pairs.push((j, d));
                }
            }
        }

        // Group valid Level-2 anchor days by calendar year strictly `< eval_year - 92d` for Group-DRO!
        // Include `d >= 64` (clean zero-padding before day 0) so 2017 is preserved in the 2022 training years!
        let mut by_yr: std::collections::BTreeMap<i32, Vec<(usize, Vec<usize>)>> = std::collections::BTreeMap::new();
        for &d in &train_days {
            if d < 64 {
                continue;
            }
            let elig: Vec<usize> = (0..corpus.n_stocks)
                .filter(|&j| corpus.pit_eligible[d * corpus.n_stocks + j])
                .collect();
            if elig.len() >= 64 {
                let cal_yr = corpus.day_ymd[d].0;
                by_yr.entry(cal_yr).or_default().push((d, elig));
            }
        }
        let year_buckets: Vec<Vec<(usize, Vec<usize>)>> = by_yr.into_values().filter(|v| !v.is_empty()).collect();
        let readout_tr_days: Vec<usize> = train_days
            .iter()
            .copied()
            .enumerate()
            .filter(|&(i, d)| d >= 64 && i % args.readout_train_stride.max(1) == 0)
            .map(|(_, d)| d)
            .collect();

        let mut c_day_flat = vec![0.0f32; N_MTP_DAY * N_QUANT_BINS];
        for hi in 0..N_MTP_DAY {
            c_day_flat[hi * N_QUANT_BINS..(hi + 1) * N_QUANT_BINS].copy_from_slice(&day_sup.mtp[hi].centers);
        }
        let centers_day_gpu = Tensor::from_slice(&c_day_flat)
            .reshape([N_MTP_DAY as i64, N_QUANT_BINS as i64])
            .to_device(dev);

        let run_dir = PathBuf::from(shared::paths::TRAINING_PATH)
            .join("ntp_mtp_runs")
            .join(format!("{}_{yr}", args.run));
        std::fs::create_dir_all(&run_dir)?;

        for (si, &seed) in seeds.iter().enumerate() {
            let t_s = Instant::now();
            // --- LEVEL 1: Native 5m Bar NTP + Intraday MTP ---
            tch::manual_seed(seed + yr as i64 * 37);
            let mut vs1 = nn::VarStore::new(dev);
            let net1 = Bar5mNet::new(&vs1.root(), args.d_model, args.n_layers, args.n_heads, args.dropout);
            if yr == years[0] && si == 0 {
                let p1: i64 = vs1.variables().values().map(|t| t.numel() as i64).sum();
                println!("  [Level 1 Bar5mNet] Trainable parameters = {} ({:.1}k)", p1, p1 as f64 / 1e3);
            }
            let l1_ckpt = run_dir.join(format!("l1_seed_{seed}.safetensors"));
            if args.eval_only {
                vs1.load(&l1_ckpt)?;
                println!("    [L1 eval-only] Loaded frozen checkpoint {}", l1_ckpt.display());
            } else {
                let mut opt1 = nn::AdamW { beta1: 0.9, beta2: 0.95, wd: args.weight_decay, ..Default::default() }
                    .build(&vs1, args.lr)?;
                let (mut a_ntp, mut a_mtp, mut a_c) = (0.0, 0.0, 0usize);
                for step in 1..=args.steps {
                    let p = step as f64 / args.steps.max(1) as f64;
                    let warm = (step as f64 / 40.0).min(1.0);
                    let cos_d = 0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
                    opt1.set_lr(args.lr * warm * cos_d);
                    opt1.zero_grad();
                    let batch = sample_bar5m_batch(
                        &cache,
                        &corpus,
                        &bar_sup,
                        &valid_5m_pairs,
                        train_max_g,
                        args.batch_size,
                        (seed as u64).wrapping_mul(1_000_003) ^ (yr as u64 * 9973) ^ (step as u64 * 31337),
                        dev,
                    );
                    let out = net1.forward(&batch.x, true);
                    let (loss, nv, mv) = bar5m_loss(&out, &batch.y_ntp, &batch.y_mtp, &batch.y_rv, &batch.m_rv);
                    loss.backward();
                    opt1.clip_grad_norm(1.0);
                    opt1.step();
                    a_ntp += nv;
                    a_mtp += mv;
                    a_c += 1;
                    if step == 1 || step % 400 == 0 || step == args.steps {
                        println!(
                            "    [L1 step {:4}/{} ({:5.1}s)] ntpNLL={:.3} mtpNLL={:.3}",
                            step, args.steps, t_s.elapsed().as_secs_f64(), a_ntp / a_c as f64, a_mtp / a_c as f64
                        );
                        a_ntp = 0.0;
                        a_mtp = 0.0;
                        a_c = 0;
                    }
                }
                vs1.save(&l1_ckpt)?;
            }

            // Strictly-causal full-corpus extraction of 8 learned 5m daily microstructure tokens + held-out audit!
            let raw_z5m = audit_and_extract_5m_tokens(
                &net1,
                &cache,
                &corpus,
                &bar_sup,
                &eval_days,
                eval_max_g,
                eval_max_day,
                args.intraday_surp_only,
                yr,
                dev,
            );
            let z5m_cs = standardize_z5m_cs(&corpus, &raw_z5m, eval_max_day);

            // --- LEVEL 2: Apples-to-Apples Ablation (`0=DailyOnly`, `2=Full8ch5mRisk`) ---
            let train_l2 = |z5m_mode: u8, tag: &str| -> Result<(MacroPanel, MacroPanel)> {
                let t2 = Instant::now();
                tch::manual_seed(seed + yr as i64 * 97 + z5m_mode as i64);
                let mut vs2 = nn::VarStore::new(dev);
                let m_heads = (args.macro_d_model / 32).max(1);
                let net2 = MacroDailyNet::new(
                    &vs2.root(),
                    args.macro_d_model,
                    args.macro_layers,
                    m_heads,
                    args.macro_dropout,
                    args.cross_stock,
                );
                if yr == years[0] && si == 0 && z5m_mode == 0 {
                    let p2: i64 = vs2.variables().values().map(|t| t.numel() as i64).sum();
                    println!(
                        "  [Level 2 MacroDailyNet (CrossStock={}, Beta15mQP={}, SoftPCA={}, LiqAtten={}, ActH={}, IntraSurp={}, PersWarm={})] Trainable parameters = {} ({:.1}k)",
                        args.cross_stock, args.use_beta15m_qp, args.soft_pca_k, args.liq_atten,
                        args.active_h_norm, args.intraday_surp_only, args.pers_warmup, p2, p2 as f64 / 1e3
                    );
                }
                let l2_ckpt = run_dir.join(format!("l2_{tag}_seed_{seed}.safetensors"));
                if args.eval_only {
                    vs2.load(&l2_ckpt)?;
                    println!("    [L2 {tag} eval-only] Loaded frozen checkpoint {}", l2_ckpt.display());
                } else {
                    let mut opt2 = nn::AdamW { beta1: 0.9, beta2: 0.95, wd: 0.15, ..Default::default() }
                        .build(&vs2, args.lr)?;
                    let (k_days, s_stocks) = (4usize, 64usize);
                    let (mut an, mut am, mut aic, mut aq, mut ac) = (0.0, 0.0, 0.0, 0.0, 0usize);
                    for step in 1..=args.macro_steps {
                        let p = step as f64 / args.macro_steps.max(1) as f64;
                        let warm = (step as f64 / 40.0).min(1.0);
                        let cos_d = 0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
                        opt2.set_lr(args.lr * warm * cos_d);
                        opt2.zero_grad();
                        let batch = sample_macro_day_batch(
                            &corpus,
                            &day_tbl,
                            &z5m_cs,
                            &day_sup,
                            &year_buckets,
                            eval_start_day,
                            z5m_mode,
                            k_days,
                            s_stocks,
                            (seed as u64).wrapping_mul(7_000_003) ^ (yr as u64 * 4999) ^ (step as u64 * 17111),
                            dev,
                        );
                        let out = net2.forward(&batch.x, &batch.vctx, &batch.act, k_days as i64, s_stocks as i64, true);
                        let pers_scale = if args.pers_warmup == 0 {
                            1.0
                        } else {
                            ((step as f64 - args.pers_warmup as f64) / 160.0).clamp(0.0, 1.0)
                        };
                        let (loss, nv, mv, icv, pv) = macro_daily_loss(
                            &out,
                            &centers_day_gpu,
                            &batch.y_ntp,
                            &batch.y_mtp,
                            &batch.y_cont,
                            &batch.m_cont,
                            &batch.y_rv,
                            &batch.m_rv,
                            k_days as i64,
                            s_stocks as i64,
                            pers_scale,
                        );
                        loss.backward();
                        opt2.clip_grad_norm(1.0);
                        opt2.step();
                        an += nv;
                        am += mv;
                        aic += icv;
                        aq += pv;
                        ac += 1;
                        if step == 1 || step % 350 == 0 || step == args.macro_steps {
                            println!(
                                "    [L2 {tag} step {:4}/{} ({:5.1}s)] ntp={:.3} mtp={:.3} trIC={:+.4} pers={:.4}",
                                step, args.macro_steps, t2.elapsed().as_secs_f64(),
                                an / ac as f64, am / ac as f64, aic / ac as f64, aq / ac as f64
                            );
                            an = 0.0;
                            am = 0.0;
                            aic = 0.0;
                            aq = 0.0;
                            ac = 0;
                        }
                    }
                    vs2.save(&l2_ckpt)?;
                }
                let tr_p = extract_macro_panel(
                    &net2, &corpus, &day_tbl, &z5m_cs, &day_sup, &readout_tr_days, z5m_mode, None, dev,
                );
                let ev_p = extract_macro_panel(
                    &net2, &corpus, &day_tbl, &z5m_cs, &day_sup, &eval_days, z5m_mode,
                    Some((tag, yr, eval_max_day)), dev,
                );
                Ok((tr_p, ev_p))
            };

            let (tr_d1, ev_d1) = train_l2(0, "DailyOnly")?;
            let (tr_f5, ev_f5) = train_l2(2, "Full5mRisk")?;

            // --- STAGE 2: Pure Generative 4-Horizon Calibrated GP-MPC (ZERO Ridge, ZERO EMA!) ---
            let (l_d1_nv, cs1, he1) = eval_multihorizon_calibrated_mpc(
                &corpus, &day_tbl, beta_qp, &risk_model, &tr_d1, &ev_d1, None, eval_start_day,
                args.alpha_shrink, args.gamma, args.max_single_w, args.max_gross, 0.0,
                args.liq_atten, args.active_h_norm, None,
            );
            let (l_fac_5r, _, _) = eval_multihorizon_calibrated_mpc(
                &corpus, &day_tbl, beta_qp, &risk_model, &tr_d1, &ev_d1, Some(&ev_f5), eval_start_day,
                args.alpha_shrink, args.gamma, args.max_single_w, args.max_gross, 0.0,
                args.liq_atten, args.active_h_norm, None,
            );
            let (l_full_nv, _, _) = eval_multihorizon_calibrated_mpc(
                &corpus, &day_tbl, beta_qp, &risk_model, &tr_f5, &ev_f5, None, eval_start_day,
                args.alpha_shrink, args.gamma, args.max_single_w, args.max_gross, 0.0,
                args.liq_atten, args.active_h_norm, None,
            );
            let (l_full_5r, csf, hef) = eval_multihorizon_calibrated_mpc(
                &corpus, &day_tbl, beta_qp, &risk_model, &tr_f5, &ev_f5, Some(&ev_f5), eval_start_day,
                args.alpha_shrink, args.gamma, args.max_single_w, args.max_gross, 0.0,
                args.liq_atten, args.active_h_norm,
                if si == 0 && args.dump_portfolio_json.is_some() { Some(&mut full5m_trace) } else { None },
            );
            let (l_pa_d1, _, _) = eval_multihorizon_calibrated_mpc(
                &corpus, &day_tbl, beta_qp, &risk_model, &tr_d1, &ev_d1, None, eval_start_day,
                args.alpha_shrink, args.gamma, args.max_single_w, 1.0, 1.0,
                args.liq_atten, args.active_h_norm, None,
            );
            let (l_pa_full, _, _) = eval_multihorizon_calibrated_mpc(
                &corpus, &day_tbl, beta_qp, &risk_model, &tr_f5, &ev_f5, Some(&ev_f5), eval_start_day,
                args.alpha_shrink, args.gamma, args.max_single_w, 1.0, 1.0,
                args.liq_atten, args.active_h_norm, None,
            );

            println!(
                "  [Stage 2 4H-MPC {yr} s={seed} ({:5.1}s)] D1 Cal=[{:.2},{:.2},{:.2},{:.2}] Heff=[{:.1},{:.1},{:.1},{:.1}] | Full5m Cal=[{:.2},{:.2},{:.2},{:.2}] Heff=[{:.1},{:.1},{:.1},{:.1}]",
                t_s.elapsed().as_secs_f64(),
                cs1[0], cs1[1], cs1[2], cs1[3], he1[0], he1[1], he1[2], he1[3],
                csf[0], csf[1], csf[2], csf[3], hef[0], hef[1], hef[2], hef[3]
            );
            for (lbl, logs) in [
                ("DailyOnly  NaiveVol", &l_d1_nv),
                ("Factorized 5mRisk  ", &l_fac_5r),
                ("Full5m     NaiveVol", &l_full_nv),
                ("Full5m     5mRisk  ", &l_full_5r),
            ] {
                let s = summarize_truth(logs, args.n_trials);
                println!(
                    "    [{lbl} {yr} s={seed}] ExSh={:+.3}±{:.3} (2x={:+.3}) | CAGR={:+.2}% | Vol={:.1}% | DD={:.2}% | G={:.2} | TO/d={:.3} | Cost={:.2}%",
                    s.excess_sharpe, s.nw_se, s.excess_sharpe_2x, s.cagr_pct, s.ann_vol_pct, s.max_dd_pct,
                    s.avg_long_g + s.avg_short_g, s.daily_turnover, s.trade_cost_ann_pct
                );
            }
            for (lbl, logs) in [
                ("1.0 SPY+DailyOnly ", &l_pa_d1),
                ("1.0 SPY+Full5mRisk", &l_pa_full),
            ] {
                let spa = summarize_truth(logs, args.n_trials);
                println!(
                    "    [{lbl} {yr} s={seed}] ExSh={:+.3} (2x={:+.3}) vs SPY={:+.3} | CAGR={:+.2}% vs SPY={:+.2}% | DD={:.2}% (SPY={:.2}%)",
                    spa.excess_sharpe, spa.excess_sharpe_2x, spa.spy_tr_excess_sharpe,
                    spa.cagr_pct, spa.spy_tr_cagr_pct, spa.max_dd_pct, spa.spy_tr_max_dd_pct
                );
            }

            logs_d1_dir[si].extend(l_d1_nv);
            logs_d5_dir[si].extend(l_fac_5r);
            logs_d5_pv[si].extend(l_full_nv);
            logs_d1_ro[si].extend(l_full_5r);
            logs_d5_ro[si].extend(l_pa_d1);
            logs_pa[si].extend(l_pa_full);

            if !sweep_models.is_empty() {
                for (ai, (_nm, rm, use_b15, la, ah)) in sweep_models.iter().enumerate() {
                    let bq: &[f32] = if *use_b15 { beta_15m.as_deref().unwrap() } else { &corpus.beta_60d };
                    let (ld1, _, _) = eval_multihorizon_calibrated_mpc(
                        &corpus, &day_tbl, bq, rm, &tr_d1, &ev_d1, None, eval_start_day,
                        args.alpha_shrink, args.gamma, args.max_single_w, args.max_gross, 0.0, *la, *ah, None,
                    );
                    let (lf5, _, _) = eval_multihorizon_calibrated_mpc(
                        &corpus, &day_tbl, bq, rm, &tr_f5, &ev_f5, Some(&ev_f5), eval_start_day,
                        args.alpha_shrink, args.gamma, args.max_single_w, args.max_gross, 0.0, *la, *ah, None,
                    );
                    let (lpa, _, _) = eval_multihorizon_calibrated_mpc(
                        &corpus, &day_tbl, bq, rm, &tr_f5, &ev_f5, Some(&ev_f5), eval_start_day,
                        args.alpha_shrink, args.gamma, args.max_single_w, 1.0, 1.0, *la, *ah, None,
                    );
                    sweep_logs_d1[ai][si].extend(ld1);
                    sweep_logs_f5[ai][si].extend(lf5);
                    sweep_logs_pa[ai][si].extend(lpa);
                }
            }
        }
    }

    let sum_of = |v: &[Vec<TruthDayLog>]| -> Vec<TruthSummary> {
        v.iter().map(|l| summarize_truth(l, args.n_trials)).collect()
    };
    let s_d1_nv = sum_of(&logs_d1_dir);
    let s_fac_5r = sum_of(&logs_d5_dir);
    let s_full_nv = sum_of(&logs_d5_pv);
    let s_full_5r = sum_of(&logs_d1_ro);
    let s_pa_d1 = sum_of(&logs_d5_ro);
    let s_pa_full = sum_of(&logs_pa);
    let ref_s = &s_full_5r[0];

    println!(
        "\n==================== COMBINED {}-YEAR AUDITED PURE GENERATIVE NTP+MTP v10 ({}, {} DAYS) ====================",
        years.len(), args.run, ref_s.n_days
    );
    println!(
        "  SPY Total Return          | ExSh={:+.3} | CAGR={:+.2}% | MaxDD={:.2}%",
        ref_s.spy_tr_excess_sharpe, ref_s.spy_tr_cagr_pct, ref_s.spy_tr_max_dd_pct
    );
    let all_strats: [(&str, &[TruthSummary], &[Vec<TruthDayLog>], &str); 6] = [
        ("DailyOnly  NaiveVol", &s_d1_nv, &logs_d1_dir, "daily_only"),
        ("Factorized 5mRisk  ", &s_fac_5r, &logs_d5_dir, "fac5m_risk"),
        ("Full5m     NaiveVol", &s_full_nv, &logs_d5_pv, "full5m_nv"),
        ("Full5m     5mRisk  ", &s_full_5r, &logs_d1_ro, "full5m_5mrisk"),
        ("1.0 SPY+DailyOnly  ", &s_pa_d1, &logs_d5_ro, "pa_daily"),
        ("1.0 SPY+Full5mRisk ", &s_pa_full, &logs_pa, "pa_full5m"),
    ];
    for si in 0..seeds.len() {
        for &(lbl, sums, _, _) in &all_strats {
            let s = &sums[si];
            println!(
                "  {:<22} s={:<3}| ExSh={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) DSR(M={})={:.2} | CAGR={:+.2}% (Ex={:+.2}%) | Vol={:.1}% | DD={:.2}% | Beta={:+.2} | G={:.2} | TO/d={:.3} | Cost={:.2}%/{:.2}%",
                lbl, seeds[si], s.excess_sharpe, s.nw_se, s.excess_sharpe_2x, s.excess_sharpe_3x,
                args.n_trials, s.dsr, s.cagr_pct, s.excess_cagr_pct, s.ann_vol_pct, s.max_dd_pct,
                s.realized_beta, s.avg_long_g + s.avg_short_g, s.daily_turnover,
                s.trade_cost_ann_pct, s.borrow_cost_ann_pct
            );
        }
    }
    if seeds.len() >= 2 {
        println!("\n  --- Multi-Seed Single-Model Summary (mean ± std across {} independent seeds, ZERO ensembling) ---", seeds.len());
        let nf = seeds.len() as f64;
        for &(lbl, sums, _, _) in &all_strats {
            let m1 = sums.iter().map(|s| s.excess_sharpe).sum::<f64>() / nf;
            let sd1 = (sums.iter().map(|s| (s.excess_sharpe - m1).powi(2)).sum::<f64>() / nf).sqrt();
            let m2 = sums.iter().map(|s| s.excess_sharpe_2x).sum::<f64>() / nf;
            let sd2 = (sums.iter().map(|s| (s.excess_sharpe_2x - m2).powi(2)).sum::<f64>() / nf).sqrt();
            let mc = sums.iter().map(|s| s.cagr_pct).sum::<f64>() / nf;
            let mdd = sums.iter().map(|s| s.max_dd_pct).sum::<f64>() / nf;
            let mg = sums.iter().map(|s| s.avg_long_g + s.avg_short_g).sum::<f64>() / nf;
            let mto = sums.iter().map(|s| s.daily_turnover).sum::<f64>() / nf;
            println!(
                "  {:<22} | ExSh={:+.3} ± {:.3} (2x={:+.3} ± {:.3}) | CAGR={:+.2}% | AvgDD={:.2}% | G={:.2} | TO/d={:.3}",
                lbl, m1, sd1, m2, sd2, mc, mdd, mg, mto
            );
        }
    }

    if !sweep_models.is_empty() {
        println!("\n==================== STAGE-2 QP RISK-MODEL ABLATION SWEEP ({} SEEDS, {} DAYS) ====================", seeds.len(), ref_s.n_days);
        let nf = seeds.len() as f64;
        for (ai, (nm, _, _, _, _)) in sweep_models.iter().enumerate() {
            let sd1: Vec<TruthSummary> = sweep_logs_d1[ai].iter().map(|l| summarize_truth(l, args.n_trials + ai)).collect();
            let sf5: Vec<TruthSummary> = sweep_logs_f5[ai].iter().map(|l| summarize_truth(l, args.n_trials + ai)).collect();
            let spa: Vec<TruthSummary> = sweep_logs_pa[ai].iter().map(|l| summarize_truth(l, args.n_trials + ai)).collect();
            for (tag, sv) in [("Full5m5mR", &sf5), ("DailyOnly", &sd1), ("1.0SPY+F5", &spa)] {
                let m1 = sv.iter().map(|s| s.excess_sharpe).sum::<f64>() / nf;
                let sd = (sv.iter().map(|s| (s.excess_sharpe - m1).powi(2)).sum::<f64>() / nf).sqrt();
                let m2 = sv.iter().map(|s| s.excess_sharpe_2x).sum::<f64>() / nf;
                let mc = sv.iter().map(|s| s.cagr_pct).sum::<f64>() / nf;
                let mdd = sv.iter().map(|s| s.max_dd_pct).sum::<f64>() / nf;
                let mb = sv.iter().map(|s| s.realized_beta).sum::<f64>() / nf;
                let mg = sv.iter().map(|s| s.avg_long_g + s.avg_short_g).sum::<f64>() / nf;
                let mto = sv.iter().map(|s| s.daily_turnover).sum::<f64>() / nf;
                let per_s: Vec<String> = sv.iter().zip(seeds.iter()).map(|(s, sd_i)| format!("s{}={:+.3}", sd_i, s.excess_sharpe)).collect();
                println!(
                    "  {} | {:<9} | ExSh={:+.3}±{:.3} (2x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Beta={:+.2} | G={:.2} | TO/d={:.3} | [{}]",
                    nm, tag, m1, sd, m2, mc, mdd, mb, mg, mto, per_s.join(" ")
                );
            }
        }
    }
    if let Some(ref out_path) = args.output {
        // Select median seed index by `Full5m 5mRisk` ExSh for canonical single-seed CSVs, AND save every individual seed!
        let mut ord: Vec<usize> = (0..seeds.len()).collect();
        ord.sort_by(|&a, &b| s_full_5r[a].excess_sharpe.total_cmp(&s_full_5r[b].excess_sharpe));
        let med_si = ord[ord.len() / 2];
        write_truth_csv(out_path, &logs_d1_ro[med_si])?;
        write_truth_csv(&out_path.with_extension("daily_only.csv"), &logs_d1_dir[med_si])?;
        write_truth_csv(&out_path.with_extension("fac5m_risk.csv"), &logs_d5_dir[med_si])?;
        write_truth_csv(&out_path.with_extension("full5m_nv.csv"), &logs_d5_pv[med_si])?;
        write_truth_csv(&out_path.with_extension("pa_daily.csv"), &logs_d5_ro[med_si])?;
        write_truth_csv(&out_path.with_extension("pa_full5m.csv"), &logs_pa[med_si])?;
        for si in 0..seeds.len() {
            for &(_, _, logs_v, tag) in &all_strats {
                write_truth_csv(&out_path.with_extension(format!("{tag}_s{}.csv", seeds[si])), &logs_v[si])?;
            }
        }
        println!(
            "Saved audited NTP+MTP v10 CSVs (canonical median seed s={}) -> {}",
            seeds[med_si], out_path.display()
        );
    }
    if let Some(ref json_path) = args.dump_portfolio_json {
        write_portfolio_trace_json(json_path, &corpus, &full5m_trace, &logs_d1_ro[0], &args.run, seeds[0])?;
        println!(
            "Exported full holdings & trade trace JSON ({} days, seed={}) -> {}",
            full5m_trace.len(), seeds[0], json_path.display()
        );
    }
    Ok(())
}

// =================================================================================================
// Unit Tests (Strict Causality L1 & L2, Detached Vol Context, GP Horizon Monotonicity, Grad Flow!)
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hier_ntp_mtp_causality_vol_detachment_gp_and_grad_flow() {
        tch::manual_seed(42);
        let dev = Device::Cpu;

        // 1. Level-1 Bar5mNet strict causal invariance & forward_day_token parity!
        let vs1 = nn::VarStore::new(dev);
        let net1 = Bar5mNet::new(&vs1.root(), 32, 2, 2, 0.0);
        let x1 = Tensor::randn([2, 16, N_MODEL_IN as i64], (Kind::Float, dev));
        let x1_mut = Tensor::cat(&[x1.narrow(1, 0, 10), &x1.narrow(1, 10, 6) + 25.0], 1);
        let o1 = net1.forward(&x1, false);
        let o1_m = net1.forward(&x1_mut, false);
        let diff_l1: f64 = (&o1.ntp_logits.narrow(1, 0, 10) - &o1_m.ntp_logits.narrow(1, 0, 10))
            .abs()
            .max()
            .try_into()
            .unwrap();
        assert!(diff_l1 < 1e-5, "Level-1 Bar5mNet leaked future tokens: {diff_l1}");
        let (_, m_last, rv_last) = net1.forward_day_token(&x1);
        let par_m: f64 = (&o1.mtp_logits.select(1, 15) - &m_last).abs().max().try_into().unwrap();
        let par_v: f64 = (&o1.mtp_rv.select(1, 15) - &rv_last).abs().max().try_into().unwrap();
        assert!(par_m < 1e-5 && par_v < 1e-5, "forward_day_token parity broken");

        // 2. Level-2 MacroDailyNet (with CrossStockLatentBlock!) strict causality, vol detachment & stock permutation equivariance!
        let vs2 = nn::VarStore::new(dev);
        let mut net2 = MacroDailyNet::new(&vs2.root(), 32, 2, 2, 0.0, true);
        // Set non-zero weights on `cs_block.out_proj` so cross-stock interaction is actively verified in causality & permutation tests!
        if let Some(ref mut cs) = net2.cs_block {
            let _ng = tch::no_grad_guard();
            let _ = cs.out_proj.ws.normal_(0.0, 0.1);
        }
        let x2 = Tensor::randn([8, 24, N_MACRO_IN as i64], (Kind::Float, dev));
        let v2 = Tensor::randn([8, 24, 2], (Kind::Float, dev));
        let a2 = Tensor::ones([8, 24], (Kind::Float, dev));
        let v2_mut = &v2 + 10.0;
        let o2 = net2.forward(&x2, &v2, &a2, 2, 4, false);
        let o2_v = net2.forward(&x2, &v2_mut, &a2, 2, 4, false);
        let ret_v_diff: f64 = (&o2.mtp_logits - &o2_v.mtp_logits).abs().max().try_into().unwrap();
        assert!(ret_v_diff < 1e-6, "Return heads must be 100% invariant to vol_ctx: {ret_v_diff}");
        let rv_v_diff: f64 = (&o2.mtp_rv - &o2_v.mtp_rv).abs().max().try_into().unwrap();
        assert!(rv_v_diff > 1e-3, "Vol head should respond to vol_ctx: {rv_v_diff}");

        // Strict temporal causality WITH cross-stock enabled: corrupting days 12..24 must NOT leak into days 0..12!
        let x2_fut = Tensor::cat(&[x2.narrow(1, 0, 12), &x2.narrow(1, 12, 12) + 25.0], 1);
        let o2_f = net2.forward(&x2_fut, &v2, &a2, 2, 4, false);
        let diff_l2: f64 = (&o2.mtp_logits.narrow(1, 0, 12) - &o2_f.mtp_logits.narrow(1, 0, 12))
            .abs()
            .max()
            .try_into()
            .unwrap();
        assert!(diff_l2 < 1e-5, "Level-2 MacroDailyNet (+CrossStock) leaked future days: {diff_l2}");

        // Exact stock permutation equivariance within each day slice!
        let perm = Tensor::from_slice(&[2i64, 0, 3, 1, 5, 7, 4, 6]).to_device(dev);
        let o2_perm = net2.forward(&x2.index_select(0, &perm), &v2.index_select(0, &perm), &a2.index_select(0, &perm), 2, 4, false);
        let eq_diff: f64 = (&o2.mtp_logits.index_select(0, &perm) - &o2_perm.mtp_logits)
            .abs()
            .max()
            .try_into()
            .unwrap();
        assert!(eq_diff < 1e-5, "CrossStockLatentBlock violated stock permutation equivariance: {eq_diff}");

        // 3. Level-2 full strictly-proper bounded CE + Group-DRO + Huber + warmed-up `l_pers` gradient flow!
        let centers = Tensor::linspace(-2.0, 2.0, N_QUANT_BINS as i64, (Kind::Float, dev))
            .unsqueeze(0)
            .expand([N_MTP_DAY as i64, N_QUANT_BINS as i64], false)
            .contiguous();
        let y_ntp = Tensor::randint(N_QUANT_BINS as i64, [8, 24, N_DAY_NTP_DOF as i64], (Kind::Int64, dev));
        let y_mtp = Tensor::randint(N_QUANT_BINS as i64, [8, 24, N_MTP_DAY as i64], (Kind::Int64, dev));
        let y_cont = Tensor::randn([2, 4, 24, N_MTP_DAY as i64], (Kind::Float, dev));
        let m_cont = Tensor::ones([2, 4, 24, N_MTP_DAY as i64], (Kind::Float, dev));
        let m_cont = Tensor::cat(
            &[
                Tensor::zeros([1, 4, 24, N_MTP_DAY as i64], (Kind::Float, dev)),
                m_cont.narrow(0, 1, 1),
            ],
            0,
        );
        let y_rv = Tensor::randn([8, 24, N_MTP_DAY as i64], (Kind::Float, dev));
        let m_rv = Tensor::ones([8, 24, N_MTP_DAY as i64], (Kind::Float, dev));
        let o2_tr = net2.forward(&x2, &v2, &a2, 2, 4, true);
        let (loss, _, mtp_v, _, p_v) =
            macro_daily_loss(&o2_tr, &centers, &y_ntp, &y_mtp, &y_cont, &m_cont, &y_rv, &m_rv, 2, 4, 1.0);
        assert!(mtp_v.is_finite() && mtp_v > 0.0 && p_v.is_finite() && p_v >= 0.0);
        loss.backward();
        let gnorm: f64 = vs2
            .variables()
            .values()
            .map(|t| f64::try_from(t.grad().norm()).unwrap_or(0.0))
            .sum();
        assert!(gnorm.is_finite() && gnorm > 1e-3, "Level-2 grad norm failed: {gnorm}");

        // 4. Exact Gârleanu–Pedersen effective horizon monotonicity!
        let h_fast = gp_effective_horizon(0.70, 60.0);
        let h_med = gp_effective_horizon(0.90, 60.0);
        let h_slow = gp_effective_horizon(0.992, 60.0);
        assert!(h_fast < h_med && h_med < h_slow && h_slow <= 60.0);
        assert!((h_fast - 3.3333).abs() < 0.05);

        // 5. QuantileSupport CRPS sharpness verification!
        let mut samp: Vec<f32> = (0..4000).map(|i| (i as f32 - 2000.0) / 800.0).collect();
        let sup = QuantileSupport::fit(&mut samp, N_QUANT_BINS);
        let mut sharp = vec![0.0f32; N_QUANT_BINS];
        sharp[sup.bin_of(0.0) as usize] = 1.0;
        assert!(sup.crps(&sharp, 0.0) < sup.crps(&sup.prior_probs, 0.0));
    }
}
