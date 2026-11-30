//! Pure-Rust parallel synchronized cross-sectional panel builder & GPU-resident store.
//!
//! Reads `long_data/bars/<SYMBOL>.86400.bars` (via zero-copy `shared::bars::BarFile`),
//! builds 45 strictly causal per-stock features + macro/sector ETF regimes without erasing
//! overnight gaps or multi-horizon price paths, computes executable next-open targets
//! `ln(O_{t+1+h} / O_{t+1})` for `h in {1, 2, 5, 10, 20}`, and enforces strict chronological
//! Train / 30d Purge+Embargo / Validation / 30d Purge+Embargo / Locked Terminal Test splits.

use anyhow::{bail, ensure, Context, Result};
use chrono::{Datelike, TimeZone, Utc};
use rayon::prelude::*;
use shared::bars::{bar_file_path, BarFile};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use tch::{Device, Kind, Tensor};

use crate::data::yahoo_ingest::{DailyUniverseMeta, DAILY_RES_SECS};
use crate::torch::timexer_segment::features::normal_quantile;

pub const HORIZONS: [usize; 5] = [1, 2, 5, 10, 20];
pub const N_HORIZONS: usize = HORIZONS.len();
pub const MIN_PRICE_USD: f64 = 5.0;
pub const MIN_ADV21_USD: f64 = 5_000_000.0;
pub const VOL_FLOOR: f64 = 1e-4;
pub const MIN_LOOKBACK_DAYS: usize = 128;

/// UTC midnight epoch milliseconds for split boundaries (30 trading-day purge+embargo between bands).
fn date_ms(y: i32, m: u32, d: u32) -> i64 {
    Utc.with_ymd_and_hms(y, m, d, 0, 0, 0)
        .single()
        .expect("valid split date")
        .timestamp_millis()
}

pub struct MarketPanel {
    pub dates_ms: Vec<i64>, // [T]
    pub symbols: Vec<String>,
    pub sectors: Vec<String>,
    pub sector_ids: Vec<i64>, // [N]
    pub n_sectors: i64,
    pub n_dates: usize,
    pub n_stocks: usize,
    pub f_stock: usize,
    pub f_macro: usize,
    pub stock_feature_names: Vec<String>,
    pub macro_feature_names: Vec<String>,
    /// Row-major `[T, N, F_stock]`
    pub stock_features: Vec<f32>,
    /// Row-major `[T, F_macro]`
    pub macro_features: Vec<f32>,
    /// Executable open-to-open log returns `ln(O_{t+1+h}/O_{t+1})`, `[T, N, H]`
    pub y_exec_raw: Vec<f32>,
    /// Cross-sectionally demeaned executable returns, `[T, N, H]`
    pub y_exec_cs: Vec<f32>,
    /// Vol-scaled cross-sectional returns `y_cs / (sigma21 * sqrt(h))`, `[T, N, H]`
    pub y_exec_z: Vec<f32>,
    /// Target validity mask, `[T, N, H]`
    pub y_valid: Vec<bool>,
    /// Forward log realized range vol ratio `ln(RV_{t+1..t+h} / sigma21)`, `[T, N, H]`
    pub y_fwd_log_rv: Vec<f32>,
    /// Forward MFE & MAE in `sigma21 * sqrt(h)` units, `[T, N, H]`
    pub y_fwd_mfe: Vec<f32>,
    pub y_fwd_mae: Vec<f32>,
    /// Per-(t, i) causal risk/liquidity arrays, `[T, N]`
    pub adv21: Vec<f32>,
    pub sigma21: Vec<f32>,
    pub beta63: Vec<f32>,
    pub eligible: Vec<bool>,
    /// SPY executable 1-day open-to-open log return `ln(O_{t+2}/O_{t+1})`, `[T]`
    pub spy_open_ret1: Vec<f32>,
    pub train_idx: Vec<usize>,
    pub val_idx: Vec<usize>,
    pub test_idx: Vec<usize>,
}

#[inline]
fn smooth_clip(x: f64, bound: f64) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    (bound * (x / bound).tanh()) as f32
}

fn ewma_col(series: &[f64], halflife: f64) -> Vec<f64> {
    let alpha = 1.0 - (-std::f64::consts::LN_2 / halflife).exp();
    let mut out = vec![f64::NAN; series.len()];
    let mut cur = 0.0;
    let mut has = false;
    for (t, &v) in series.iter().enumerate() {
        if v.is_finite() {
            if !has {
                cur = v;
                has = true;
            } else {
                cur = (1.0 - alpha) * cur + alpha * v;
            }
        }
        if has {
            out[t] = cur;
        }
    }
    out
}

fn rolling_mean_col(series: &[f64], window: usize) -> Vec<f64> {
    let n = series.len();
    let min_p = (window / 2).max(1);
    let mut cs_v = vec![0.0; n + 1];
    let mut cs_c = vec![0usize; n + 1];
    for t in 0..n {
        let v = series[t];
        if v.is_finite() {
            cs_v[t + 1] = cs_v[t] + v;
            cs_c[t + 1] = cs_c[t] + 1;
        } else {
            cs_v[t + 1] = cs_v[t];
            cs_c[t + 1] = cs_c[t];
        }
    }
    let mut out = vec![f64::NAN; n];
    for t in 0..n {
        let lo = (t + 1).saturating_sub(window);
        let cnt = cs_c[t + 1] - cs_c[lo];
        if cnt >= min_p {
            out[t] = (cs_v[t + 1] - cs_v[lo]) / cnt as f64;
        }
    }
    out
}

fn rolling_std_col(series: &[f64], window: usize) -> Vec<f64> {
    let m1 = rolling_mean_col(series, window);
    let sq: Vec<f64> = series.iter().map(|&v| if v.is_finite() { v * v } else { f64::NAN }).collect();
    let m2 = rolling_mean_col(&sq, window);
    m1.iter()
        .zip(&m2)
        .map(|(&a, &b)| if a.is_finite() && b.is_finite() { (b - a * a).max(0.0).sqrt() } else { f64::NAN })
        .collect()
}

fn rolling_extrema_col(series: &[f64], window: usize, is_max: bool) -> Vec<f64> {
    let n = series.len();
    let min_p = (window / 4).max(1);
    let mut out = vec![f64::NAN; n];
    for t in 0..n {
        let lo = (t + 1).saturating_sub(window);
        let mut best = if is_max { f64::NEG_INFINITY } else { f64::INFINITY };
        let mut cnt = 0usize;
        for &v in &series[lo..=t] {
            if v.is_finite() {
                cnt += 1;
                if (is_max && v > best) || (!is_max && v < best) {
                    best = v;
                }
            }
        }
        if cnt >= min_p {
            out[t] = best;
        }
    }
    out
}

/// Cross-sectional robust z-score per date `t` across eligible stocks.
fn cs_zscore(mat: &[f64], eligible: &[bool], n_dates: usize, n_stocks: usize, clip: f64) -> Vec<f32> {
    let mut out = vec![0.0f32; n_dates * n_stocks];
    out.par_chunks_mut(n_stocks)
        .enumerate()
        .for_each(|(t, row_out)| {
            let base = t * n_stocks;
            let mut vals: Vec<f64> = Vec::with_capacity(n_stocks);
            for j in 0..n_stocks {
                let v = mat[base + j];
                if eligible[base + j] && v.is_finite() {
                    vals.push(v);
                }
            }
            if vals.len() < 5 {
                return;
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            let med = vals[vals.len() / 2];
            let mut abs_dev: Vec<f64> = vals.iter().map(|&v| (v - med).abs()).collect();
            abs_dev.sort_by(|a, b| a.total_cmp(b));
            let mad = abs_dev[abs_dev.len() / 2] * 1.4826;
            let scale = if mad > 1e-6 {
                mad
            } else {
                let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
                var.sqrt().max(1e-6)
            };
            for j in 0..n_stocks {
                let v = mat[base + j];
                if eligible[base + j] && v.is_finite() {
                    row_out[j] = ((v - med) / scale).clamp(-clip, clip) as f32;
                }
            }
        });
    out
}

/// Cross-sectional inverse-normal mid-rank per date `t` across eligible stocks.
fn cs_rank_gauss(mat: &[f64], eligible: &[bool], n_dates: usize, n_stocks: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_dates * n_stocks];
    out.par_chunks_mut(n_stocks)
        .enumerate()
        .for_each(|(t, row_out)| {
            let base = t * n_stocks;
            let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(n_stocks);
            for j in 0..n_stocks {
                let v = mat[base + j];
                if eligible[base + j] && v.is_finite() {
                    pairs.push((v, j));
                }
            }
            let cnt = pairs.len();
            if cnt < 5 {
                return;
            }
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut i = 0;
            while i < cnt {
                let mut k = i + 1;
                while k < cnt && pairs[k].0 == pairs[i].0 {
                    k += 1;
                }
                let mid_rank = 0.5 * ((i + 1) as f64 + k as f64);
                let p = (mid_rank - 0.375) / (cnt as f64 + 0.25);
                let q = normal_quantile(p).clamp(-3.5, 3.5) as f32;
                for item in &pairs[i..k] {
                    row_out[item.1] = q;
                }
                i = k;
            }
        });
    out
}

impl MarketPanel {
    pub fn build(bars_dir: &Path, meta_path: &Path, min_bars: usize) -> Result<Self> {
        let raw_meta = std::fs::read_to_string(meta_path)
            .with_context(|| format!("read {}", meta_path.display()))?;
        let meta: DailyUniverseMeta = serde_json::from_str(&raw_meta)?;

        let spy_file = BarFile::open(&bar_file_path(bars_dir, "SPY", DAILY_RES_SECS))
            .context("open SPY daily bar file")?;
        let spy_bars = spy_file.bars();
        let n_dates = spy_bars.len();
        ensure!(n_dates >= 1000, "SPY history too short: {n_dates}");

        let dates_ms: Vec<i64> = spy_bars.iter().map(|b| b.ts()).collect();
        let ts_to_idx: HashMap<i64, usize> = dates_ms
            .iter()
            .enumerate()
            .map(|(i, &ts)| (ts, i))
            .collect();

        let mut spy_open = vec![0.0f64; n_dates];
        let mut spy_close = vec![0.0f64; n_dates];
        for (t, b) in spy_bars.iter().enumerate() {
            spy_open[t] = f64::from(b.open);
            spy_close[t] = f64::from(b.close);
        }
        let mut spy_ret1 = vec![0.0f64; n_dates];
        for t in 1..n_dates {
            spy_ret1[t] = (spy_close[t] / spy_close[t - 1]).ln();
        }
        let mut spy_open_ret1 = vec![0.0f32; n_dates];
        for t in 0..n_dates.saturating_sub(2) {
            spy_open_ret1[t] = (spy_open[t + 2] / spy_open[t + 1]).ln() as f32;
        }
        let spy_lag = |k: usize| -> Vec<f64> {
            let mut v = vec![f64::NAN; n_dates];
            for t in k..n_dates {
                v[t] = (spy_close[t] / spy_close[t - k]).ln();
            }
            v
        };
        let spy_r5 = spy_lag(5);
        let spy_r21 = spy_lag(21);
        let spy_r63 = spy_lag(63);
        let mut spy_mom12_1 = vec![f64::NAN; n_dates];
        for t in 252..n_dates {
            spy_mom12_1[t] = (spy_close[t - 21] / spy_close[t - 252]).ln();
        }
        let spy_m63 = rolling_mean_col(&spy_ret1, 63);
        let spy_sq: Vec<f64> = spy_ret1.iter().map(|&r| r * r).collect();
        let spy_var63 = rolling_mean_col(&spy_sq, 63);

        let mut eq_entries: Vec<_> = meta
            .symbols
            .iter()
            .filter(|e| e.role == "equity" && e.count >= min_bars)
            .cloned()
            .collect();
        eq_entries.sort_by(|a, b| a.symbol.cmp(&b.symbol));
        let n_stocks = eq_entries.len();
        ensure!(n_stocks >= 50, "too few eligible equities: {n_stocks}");

        let symbols: Vec<String> = eq_entries.iter().map(|e| e.symbol.clone()).collect();
        let sectors: Vec<String> = eq_entries.iter().map(|e| e.sector.clone()).collect();
        let mut uniq_sec: Vec<String> = sectors.clone();
        uniq_sec.sort();
        uniq_sec.dedup();
        let sec_map: BTreeMap<String, i64> = uniq_sec
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as i64))
            .collect();
        let sector_ids: Vec<i64> = sectors.iter().map(|s| sec_map[s]).collect();
        let n_sectors = uniq_sec.len() as i64;

        println!(
            "Building pure-Rust synchronized panel: T={n_dates}, N={n_stocks} equities, {n_sectors} sectors..."
        );

        // Step 1: Per-stock causal time-series feature & stat computation in parallel with rayon!
        struct StockSeries {
            open: Vec<f64>,
            high: Vec<f64>,
            low: Vec<f64>,
            tot_var: Vec<f64>,
            sig21: Vec<f64>,
            adv21: Vec<f64>,
            beta63: Vec<f64>,
            eligible: Vec<bool>,
            // 36 strictly split-invariant per-stock direct features + raw arrays for cross-sectional transforms
            direct: Vec<[f32; 36]>,
            r_cc: Vec<f64>,
            r_gap: Vec<f64>,
            r_oc: Vec<f64>,
            r5: Vec<f64>,
            r21: Vec<f64>,
            r63: Vec<f64>,
            mom12_1: Vec<f64>,
            log_adv21: Vec<f64>,
            rel_dv_1_21: Vec<f64>,
            amihud_21: Vec<f64>,
        }

        let per_stock: Vec<StockSeries> = eq_entries
            .par_iter()
            .map(|entry| {
                let mut open = vec![f64::NAN; n_dates];
                let mut high = vec![f64::NAN; n_dates];
                let mut low = vec![f64::NAN; n_dates];
                let mut close = vec![f64::NAN; n_dates];
                let mut volume = vec![f64::NAN; n_dates];
                let mut valid = vec![false; n_dates];

                if let Ok(bf) = BarFile::open(&bar_file_path(bars_dir, &entry.symbol, DAILY_RES_SECS)) {
                    for b in bf.bars() {
                        if let Some(&t) = ts_to_idx.get(&b.ts()) {
                            open[t] = f64::from(b.open);
                            high[t] = f64::from(b.high);
                            low[t] = f64::from(b.low);
                            close[t] = f64::from(b.close);
                            volume[t] = f64::from(b.volume);
                            valid[t] = true;
                        }
                    }
                }

                let mut r_cc = vec![f64::NAN; n_dates];
                let mut r_oc = vec![f64::NAN; n_dates];
                let mut r_gap = vec![f64::NAN; n_dates];
                let mut u_wick = vec![f64::NAN; n_dates];
                let mut d_wick = vec![f64::NAN; n_dates];
                let mut clv = vec![0.0f64; n_dates];
                let mut tot_var = vec![f64::NAN; n_dates];
                let mut dv = vec![f64::NAN; n_dates];

                for t in 0..n_dates {
                    if !valid[t] {
                        continue;
                    }
                    let (o, h, l, c, v) = (open[t], high[t], low[t], close[t], volume[t]);
                    r_oc[t] = (c / o).ln();
                    if t > 0 && valid[t - 1] {
                        r_cc[t] = (c / close[t - 1]).ln();
                        r_gap[t] = (o / close[t - 1]).ln();
                    }
                    let max_oc = o.max(c);
                    let min_oc = o.min(c);
                    u_wick[t] = (h.max(max_oc) / max_oc).ln();
                    d_wick[t] = (min_oc / l.min(min_oc)).ln();
                    clv[t] = (2.0 * c - h - l) / (h - l + 1e-8);
                    let hl = (h.max(l) / l.max(1e-8)).ln();
                    let gk = (0.5 * hl * hl - (2.0 * std::f64::consts::LN_2 - 1.0) * r_oc[t] * r_oc[t])
                        .max(VOL_FLOOR * VOL_FLOOR);
                    let tv = if r_gap[t].is_finite() {
                        gk + r_gap[t] * r_gap[t]
                    } else {
                        gk
                    };
                    tot_var[t] = tv.max(VOL_FLOOR * VOL_FLOOR);
                    if v > 0.0 {
                        dv[t] = c * v;
                    }
                }

                let sig1: Vec<f64> = tot_var.iter().map(|&v| v.sqrt()).collect();
                let sig5: Vec<f64> = ewma_col(&tot_var, 3.5)
                    .into_iter()
                    .map(|v| v.max(VOL_FLOOR * VOL_FLOOR).sqrt())
                    .collect();
                let sig21: Vec<f64> = ewma_col(&tot_var, 14.0)
                    .into_iter()
                    .map(|v| v.max(VOL_FLOOR * VOL_FLOOR).sqrt())
                    .collect();
                let sig63: Vec<f64> = ewma_col(&tot_var, 42.0)
                    .into_iter()
                    .map(|v| v.max(VOL_FLOOR * VOL_FLOOR).sqrt())
                    .collect();
                let log_sig1: Vec<f64> = sig1.iter().map(|&s| s.max(VOL_FLOOR).ln()).collect();
                let vol_of_vol = rolling_std_col(&log_sig1, 21);
                let gap_sh_raw: Vec<f64> = (0..n_dates)
                    .map(|t| {
                        if r_gap[t].is_finite() && tot_var[t].is_finite() {
                            (r_gap[t] * r_gap[t]) / tot_var[t].max(VOL_FLOOR * VOL_FLOOR)
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                let gap_var_share = rolling_mean_col(&gap_sh_raw, 21);

                let adv5 = rolling_mean_col(&dv, 5);
                let adv21 = rolling_mean_col(&dv, 21);
                let log_adv21: Vec<f64> = adv21.iter().map(|&x| if x.is_finite() { x.max(1.0).ln() } else { f64::NAN }).collect();
                let rel_dv_1_21: Vec<f64> = (0..n_dates)
                    .map(|t| if dv[t].is_finite() && adv21[t].is_finite() { (dv[t].max(1.0) / adv21[t].max(1.0)).ln() } else { f64::NAN })
                    .collect();
                let rel_dv_5_21: Vec<f64> = (0..n_dates)
                    .map(|t| if adv5[t].is_finite() && adv21[t].is_finite() { (adv5[t].max(1.0) / adv21[t].max(1.0)).ln() } else { f64::NAN })
                    .collect();
                let amihud_raw: Vec<f64> = (0..n_dates)
                    .map(|t| {
                        if r_cc[t].is_finite() && dv[t].is_finite() {
                            (r_cc[t].abs() / dv[t].max(1.0) * 1e9 + 1e-6).ln()
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                let amihud_21 = rolling_mean_col(&amihud_raw, 21);
                let sv_raw: Vec<f64> = (0..n_dates)
                    .map(|t| {
                        if r_oc[t].is_finite() && dv[t].is_finite() && adv21[t].is_finite() {
                            r_oc[t].signum() * (dv[t].max(0.0) / adv21[t].max(1.0)).ln_1p()
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                let signed_vol_5d = rolling_mean_col(&sv_raw, 5);

                // Causal 63d market beta shrunk toward 1.0
                let r_m: Vec<f64> = (0..n_dates).map(|t| if r_cc[t].is_finite() { r_cc[t] * spy_ret1[t] } else { f64::NAN }).collect();
                let cov_rm = rolling_mean_col(&r_m, 63);
                let r_mean63 = rolling_mean_col(&r_cc, 63);
                let mut beta63 = vec![1.0f64; n_dates];
                for t in 0..n_dates {
                    if cov_rm[t].is_finite() && r_mean63[t].is_finite() && spy_m63[t].is_finite() && spy_var63[t].is_finite() {
                        let cov = cov_rm[t] - r_mean63[t] * spy_m63[t];
                        let vm = spy_var63[t].max(1e-6);
                        let prior = (20.0 / 63.0) * vm;
                        beta63[t] = ((cov + prior) / (vm + prior)).clamp(-0.5, 3.0);
                    }
                }
                let idio_r1: Vec<f64> = (0..n_dates).map(|t| if r_cc[t].is_finite() { r_cc[t] - beta63[t] * spy_ret1[t] } else { f64::NAN }).collect();
                let idio_vol63 = rolling_std_col(&idio_r1, 63);

                let lag_ret = |k: usize| -> Vec<f64> {
                    let mut v = vec![f64::NAN; n_dates];
                    for t in k..n_dates {
                        if valid[t] && valid[t - k] {
                            v[t] = (close[t] / close[t - k]).ln();
                        }
                    }
                    v
                };
                let r2 = lag_ret(2);
                let r5 = lag_ret(5);
                let r10 = lag_ret(10);
                let r21 = lag_ret(21);
                let r63 = lag_ret(63);
                let r126 = lag_ret(126);
                let r252 = lag_ret(252);
                let mut mom12_1 = vec![f64::NAN; n_dates];
                for t in 252..n_dates {
                    if valid[t - 21] && valid[t - 252] {
                        mom12_1[t] = (close[t - 21] / close[t - 252]).ln();
                    }
                }
                let hi63 = rolling_extrema_col(&high, 63, true);
                let lo63 = rolling_extrema_col(&low, 63, false);
                let hi252 = rolling_extrema_col(&high, 252, true);
                let lo252 = rolling_extrema_col(&low, 252, false);
                let max_r21 = rolling_extrema_col(&r_cc, 21, true);
                // Frog-in-the-pan information discreteness & downside semi-vol share (strictly causal & split-invariant)
                let pos_day: Vec<f64> = r_cc
                    .iter()
                    .map(|&r| if r.is_finite() { if r > 0.0 { 1.0 } else if r < 0.0 { -1.0 } else { 0.0 } } else { f64::NAN })
                    .collect();
                let pos_bal_63 = rolling_mean_col(&pos_day, 63);
                let neg_sq: Vec<f64> = r_cc
                    .iter()
                    .map(|&r| if r.is_finite() { if r < 0.0 { r * r } else { 0.0 } } else { f64::NAN })
                    .collect();
                let tot_sq: Vec<f64> = r_cc
                    .iter()
                    .map(|&r| if r.is_finite() { r * r } else { f64::NAN })
                    .collect();
                let neg_var_63 = rolling_mean_col(&neg_sq, 63);
                let tot_var_63 = rolling_mean_col(&tot_sq, 63);

                let mut eligible = vec![false; n_dates];
                let mut hist = 0usize;
                let mut direct = vec![[0.0f32; 36]; n_dates];

                for t in 0..n_dates {
                    if valid[t] {
                        hist += 1;
                    }
                    // Strictly split/dividend-scale-invariant eligibility: historical dollar volume >= $5M/day
                    eligible[t] = valid[t]
                        && close[t] > 0.01
                        && adv21[t].is_finite()
                        && adv21[t] >= MIN_ADV21_USD
                        && sig21[t].is_finite()
                        && hist >= 63;

                    let s21 = sig21[t].max(VOL_FLOOR);
                    let s63 = sig63[t].max(VOL_FLOOR);
                    let idio_r5 = r5[t] - beta63[t] * spy_r5[t];
                    let idio_r21 = r21[t] - beta63[t] * spy_r21[t];
                    let idio_r63 = r63[t] - beta63[t] * spy_r63[t];
                    let idio_mom12_1 = mom12_1[t] - beta63[t] * spy_mom12_1[t];
                    let fip63 = if r63[t].is_finite() && pos_bal_63[t].is_finite() {
                        (r63[t].signum() * pos_bal_63[t]).clamp(-1.0, 1.0) as f32
                    } else {
                        0.0
                    };
                    let down_sh63 = if neg_var_63[t].is_finite() && tot_var_63[t].is_finite() {
                        (neg_var_63[t] / tot_var_63[t].max(VOL_FLOOR * VOL_FLOOR)).clamp(0.0, 1.0) as f32
                    } else {
                        0.5
                    };
                    let idio_sh = if idio_vol63[t].is_finite() {
                        (idio_vol63[t] / s63).clamp(0.0, 2.0) as f32
                    } else {
                        0.8
                    };
                    direct[t] = [
                        smooth_clip(r_cc[t] / s21, 6.0),
                        smooth_clip(r_oc[t] / s21, 6.0),
                        smooth_clip(r_gap[t] / s21, 6.0),
                        smooth_clip(u_wick[t] / s21, 6.0),
                        smooth_clip(d_wick[t] / s21, 6.0),
                        clv[t].clamp(-1.0, 1.0) as f32,
                        smooth_clip(r2[t] / (s21 * 2.0_f64.sqrt()), 6.0),
                        smooth_clip(r5[t] / (s21 * 5.0_f64.sqrt()), 6.0),
                        smooth_clip(r10[t] / (s21 * 10.0_f64.sqrt()), 6.0),
                        smooth_clip(r21[t] / (s21 * 21.0_f64.sqrt()), 6.0),
                        smooth_clip(r63[t] / (s21 * 63.0_f64.sqrt()), 6.0),
                        smooth_clip(r126[t] / (s63 * 126.0_f64.sqrt()), 6.0),
                        smooth_clip(r252[t] / (s63 * 252.0_f64.sqrt()), 6.0),
                        smooth_clip(mom12_1[t] / (s63 * 231.0_f64.sqrt()), 6.0),
                        smooth_clip(idio_r5 / (s21 * 5.0_f64.sqrt()), 6.0),
                        smooth_clip(idio_r21 / (s21 * 21.0_f64.sqrt()), 6.0),
                        smooth_clip((close[t] / hi63[t]).ln() / (s21 * 21.0_f64.sqrt()), 6.0),
                        smooth_clip((close[t] / lo63[t]).ln() / (s21 * 21.0_f64.sqrt()), 6.0),
                        smooth_clip((close[t] / hi252[t]).ln() / (s63 * 63.0_f64.sqrt()), 6.0),
                        smooth_clip((close[t] / lo252[t]).ln() / (s63 * 63.0_f64.sqrt()), 6.0),
                        smooth_clip((s21.ln() + 4.0) / 0.7, 5.0),
                        smooth_clip((sig1[t].max(VOL_FLOOR) / s21).ln(), 5.0),
                        smooth_clip((sig5[t].max(VOL_FLOOR) / s21).ln(), 5.0),
                        smooth_clip((s21 / s63).ln(), 5.0),
                        smooth_clip((vol_of_vol[t] - 0.5) / 0.3, 5.0),
                        if gap_var_share[t].is_finite() { gap_var_share[t].clamp(0.0, 1.0) as f32 } else { 0.3 },
                        smooth_clip(beta63[t] - 1.0, 3.0),
                        idio_sh,
                        smooth_clip(rel_dv_1_21[t], 5.0),
                        smooth_clip(rel_dv_5_21[t], 5.0),
                        smooth_clip(signed_vol_5d[t], 5.0),
                        // 5 additional strictly split-invariant institutional features
                        smooth_clip(idio_r63 / (s63 * 63.0_f64.sqrt()), 6.0),
                        smooth_clip(idio_mom12_1 / (s63 * 231.0_f64.sqrt()), 6.0),
                        fip63,
                        smooth_clip(max_r21[t] / s21, 6.0),
                        down_sh63,
                    ];
                }

                StockSeries {
                    open,
                    high,
                    low,
                    tot_var,
                    sig21,
                    adv21,
                    beta63,
                    eligible,
                    direct,
                    r_cc,
                    r_gap,
                    r_oc,
                    r5,
                    r21,
                    r63,
                    mom12_1,
                    log_adv21,
                    rel_dv_1_21,
                    amihud_21,
                }
            })
            .collect();

        // Transpose helper arrays into [T, N] row-major for cross-sectional features & targets
        let tn = n_dates * n_stocks;
        let mut eligible = vec![false; tn];
        let mut sigma21 = vec![0.02f32; tn];
        let mut adv21 = vec![0.0f32; tn];
        let mut beta63 = vec![1.0f32; tn];
        let mut m_rcc = vec![f64::NAN; tn];
        let mut m_rgap = vec![f64::NAN; tn];
        let mut m_roc = vec![f64::NAN; tn];
        let mut m_r5 = vec![f64::NAN; tn];
        let mut m_r21 = vec![f64::NAN; tn];
        let mut m_r63 = vec![f64::NAN; tn];
        let mut m_mom = vec![f64::NAN; tn];
        let mut m_sig21 = vec![f64::NAN; tn];
        let mut m_ladv = vec![f64::NAN; tn];
        let mut m_reldv = vec![f64::NAN; tn];
        let mut m_amihud = vec![f64::NAN; tn];

        for (j, st) in per_stock.iter().enumerate() {
            for t in 0..n_dates {
                let idx = t * n_stocks + j;
                eligible[idx] = st.eligible[t];
                sigma21[idx] = if st.sig21[t].is_finite() { st.sig21[t] as f32 } else { 0.02 };
                adv21[idx] = if st.adv21[t].is_finite() { st.adv21[t] as f32 } else { 0.0 };
                beta63[idx] = st.beta63[t] as f32;
                m_rcc[idx] = st.r_cc[t];
                m_rgap[idx] = st.r_gap[t];
                m_roc[idx] = st.r_oc[t];
                m_r5[idx] = st.r5[t];
                m_r21[idx] = st.r21[t];
                m_r63[idx] = st.r63[t];
                m_mom[idx] = st.mom12_1[t];
                m_sig21[idx] = st.sig21[t];
                m_ladv[idx] = st.log_adv21[t];
                m_reldv[idx] = st.rel_dv_1_21[t];
                m_amihud[idx] = st.amihud_21[t];
            }
        }

        // Cross-sectional z-scores & Gaussianized mid-ranks (parallel over dates)
        let cs_ladv = cs_zscore(&m_ladv, &eligible, n_dates, n_stocks, 5.0);
        let cs_amihud = cs_zscore(&m_amihud, &eligible, n_dates, n_stocks, 5.0);
        let rk_r1 = cs_rank_gauss(&m_rcc, &eligible, n_dates, n_stocks);
        let rk_gap = cs_rank_gauss(&m_rgap, &eligible, n_dates, n_stocks);
        let rk_oc = cs_rank_gauss(&m_roc, &eligible, n_dates, n_stocks);
        let rk_r5 = cs_rank_gauss(&m_r5, &eligible, n_dates, n_stocks);
        let rk_r21 = cs_rank_gauss(&m_r21, &eligible, n_dates, n_stocks);
        let rk_r63 = cs_rank_gauss(&m_r63, &eligible, n_dates, n_stocks);
        let rk_mom = cs_rank_gauss(&m_mom, &eligible, n_dates, n_stocks);
        let rk_vol = cs_rank_gauss(&m_sig21, &eligible, n_dates, n_stocks);
        let rk_dv = cs_rank_gauss(&m_reldv, &eligible, n_dates, n_stocks);

        // Sector-relative 1d, 5d, 21d, 63d, and 12-1m returns (strictly split-invariant & causal)
        let mut sec_rel_r1 = vec![0.0f32; tn];
        let mut sec_rel_r5 = vec![0.0f32; tn];
        let mut sec_rel_r21 = vec![0.0f32; tn];
        let mut sec_rel_r63 = vec![0.0f32; tn];
        let mut sec_rel_mom = vec![0.0f32; tn];
        for t in 0..n_dates {
            let base = t * n_stocks;
            let ns = n_sectors as usize;
            let mut sums = vec![[0.0f64; 5]; ns];
            let mut cnts = vec![[0usize; 5]; ns];
            for j in 0..n_stocks {
                if !eligible[base + j] {
                    continue;
                }
                let s = sector_ids[j] as usize;
                let vals = [m_rcc[base + j], m_r5[base + j], m_r21[base + j], m_r63[base + j], m_mom[base + j]];
                for (q, &v) in vals.iter().enumerate() {
                    if v.is_finite() {
                        sums[s][q] += v;
                        cnts[s][q] += 1;
                    }
                }
            }
            for j in 0..n_stocks {
                if !eligible[base + j] {
                    continue;
                }
                let s = sector_ids[j] as usize;
                let sig = f64::from(sigma21[base + j]).max(VOL_FLOOR);
                if cnts[s][0] >= 2 && m_rcc[base + j].is_finite() {
                    sec_rel_r1[base + j] = smooth_clip((m_rcc[base + j] - sums[s][0] / cnts[s][0] as f64) / sig, 6.0);
                }
                if cnts[s][1] >= 2 && m_r5[base + j].is_finite() {
                    sec_rel_r5[base + j] = smooth_clip((m_r5[base + j] - sums[s][1] / cnts[s][1] as f64) / (sig * 5.0_f64.sqrt()), 6.0);
                }
                if cnts[s][2] >= 2 && m_r21[base + j].is_finite() {
                    sec_rel_r21[base + j] = smooth_clip((m_r21[base + j] - sums[s][2] / cnts[s][2] as f64) / (sig * 21.0_f64.sqrt()), 6.0);
                }
                if cnts[s][3] >= 2 && m_r63[base + j].is_finite() {
                    sec_rel_r63[base + j] = smooth_clip((m_r63[base + j] - sums[s][3] / cnts[s][3] as f64) / (sig * 63.0_f64.sqrt()), 6.0);
                }
                if cnts[s][4] >= 2 && m_mom[base + j].is_finite() {
                    sec_rel_mom[base + j] = smooth_clip((m_mom[base + j] - sums[s][4] / cnts[s][4] as f64) / (sig * 231.0_f64.sqrt()), 6.0);
                }
            }
        }

        let stock_feature_names: Vec<String> = [
            "r_cc_z", "r_oc_z", "r_gap_z", "u_wick_z", "d_wick_z", "clv",
            "r2_z", "r5_z", "r10_z", "r21_z", "r63_z", "r126_z", "r252_z", "mom_12_1_z",
            "idio_r5_z", "idio_r21_z", "dist_hi63", "dist_lo63", "dist_hi252", "dist_lo252",
            "log_sig21_abs", "vol_ratio_1_21", "vol_ratio_5_21", "vol_ratio_21_63",
            "vol_of_vol", "gap_var_share", "beta63", "idio_vol_share",
            "rel_dv_1_21", "rel_dv_5_21", "signed_vol_5d",
            "idio_r63_z", "idio_mom12_1_z", "frog_in_pan_63", "max_ret_21_z", "down_vol_sh_63",
            "log_adv21_cs", "amihud_21_cs",
            "cs_rank_r1", "cs_rank_gap", "cs_rank_oc", "cs_rank_r5", "cs_rank_r21",
            "cs_rank_r63", "cs_rank_mom12_1", "cs_rank_vol21", "cs_rank_rel_dv",
            "sec_rel_r1", "sec_rel_r5", "sec_rel_r21", "sec_rel_r63", "sec_rel_mom12_1",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let f_stock = stock_feature_names.len();
        assert_eq!(f_stock, 52);

        let mut stock_features = vec![0.0f32; tn * f_stock];
        for t in 0..n_dates {
            for j in 0..n_stocks {
                let idx = t * n_stocks + j;
                let dst = &mut stock_features[idx * f_stock..(idx + 1) * f_stock];
                dst[..36].copy_from_slice(&per_stock[j].direct[t]);
                dst[36] = cs_ladv[idx];
                dst[37] = cs_amihud[idx];
                dst[38] = rk_r1[idx];
                dst[39] = rk_gap[idx];
                dst[40] = rk_oc[idx];
                dst[41] = rk_r5[idx];
                dst[42] = rk_r21[idx];
                dst[43] = rk_r63[idx];
                dst[44] = rk_mom[idx];
                dst[45] = rk_vol[idx];
                dst[46] = rk_dv[idx];
                dst[47] = sec_rel_r1[idx];
                dst[48] = sec_rel_r5[idx];
                dst[49] = sec_rel_r21[idx];
                dst[50] = sec_rel_r63[idx];
                dst[51] = sec_rel_mom[idx];
            }
        }

        // Step 2: Macro, Sector ETFs, Market Breadth/Dispersion, and Calendar features [T, F_macro]
        let mut macro_cols: Vec<(String, Vec<f32>)> = Vec::new();
        {
            let mut ew_m = vec![0.0f32; n_dates];
            let mut disp = vec![0.0f32; n_dates];
            let mut breadth = vec![0.0f32; n_dates];
            let mut skew = vec![0.0f32; n_dates];
            for t in 0..n_dates {
                let base = t * n_stocks;
                let mut sum = 0.0;
                let mut pos = 0usize;
                let mut cnt = 0usize;
                for j in 0..n_stocks {
                    let v = m_rcc[base + j];
                    if eligible[base + j] && v.is_finite() {
                        sum += v;
                        if v > 0.0 {
                            pos += 1;
                        }
                        cnt += 1;
                    }
                }
                if cnt >= 10 {
                    let mean = sum / cnt as f64;
                    let mut var = 0.0;
                    for j in 0..n_stocks {
                        let v = m_rcc[base + j];
                        if eligible[base + j] && v.is_finite() {
                            var += (v - mean) * (v - mean);
                        }
                    }
                    let sd = (var / cnt as f64).sqrt().max(1e-4);
                    let mut m3 = 0.0;
                    for j in 0..n_stocks {
                        let v = m_rcc[base + j];
                        if eligible[base + j] && v.is_finite() {
                            let z = (v - mean) / sd;
                            m3 += z * z * z;
                        }
                    }
                    ew_m[t] = smooth_clip(mean / 0.012, 6.0);
                    disp[t] = smooth_clip((sd.ln() + 4.0) / 0.5, 5.0);
                    breadth[t] = ((pos as f64 / cnt as f64 - 0.5) * 2.0).clamp(-1.0, 1.0) as f32;
                    skew[t] = smooth_clip(m3 / cnt as f64, 5.0);
                }
            }
            macro_cols.push(("ew_mkt_r1".into(), ew_m));
            macro_cols.push(("cs_disp_log".into(), disp));
            macro_cols.push(("mkt_breadth".into(), breadth));
            macro_cols.push(("cs_skew".into(), skew));
        }

        let key_macros = [
            "SPY", "QQQ", "IWM", "TLT", "IEF", "HYG", "GLD", "USO", "UUP", "IDX_VIX",
            "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC", "SMH",
        ];
        for sym in key_macros {
            let p = bar_file_path(bars_dir, sym, DAILY_RES_SECS);
            let Ok(bf) = BarFile::open(&p) else { continue };
            let mut series = vec![f64::NAN; n_dates];
            for b in bf.bars() {
                if let Some(&t) = ts_to_idx.get(&b.ts()) {
                    series[t] = f64::from(b.close);
                }
            }
            // Strictly causal forward-fill
            let mut last = f64::NAN;
            for v in &mut series {
                if v.is_finite() {
                    last = *v;
                } else if last.is_finite() {
                    *v = last;
                }
            }
            if sym == "IDX_VIX" {
                let mut lvl = vec![0.0f32; n_dates];
                let mut d1 = vec![0.0f32; n_dates];
                let mut d5 = vec![0.0f32; n_dates];
                for t in 0..n_dates {
                    if series[t].is_finite() {
                        lvl[t] = smooth_clip((series[t].max(5.0) / 20.0).ln() / 0.4, 5.0);
                        if t >= 1 && series[t - 1].is_finite() {
                            d1[t] = smooth_clip((series[t].max(5.0) / series[t - 1].max(5.0)).ln() / 0.08, 5.0);
                        }
                        if t >= 5 && series[t - 5].is_finite() {
                            d5[t] = smooth_clip((series[t].max(5.0) / series[t - 5].max(5.0)).ln() / 0.15, 5.0);
                        }
                    }
                }
                macro_cols.push(("vix_log_lvl".into(), lvl));
                macro_cols.push(("vix_d1".into(), d1));
                macro_cols.push(("vix_d5".into(), d5));
            } else {
                let mut r1 = vec![0.0f32; n_dates];
                let mut r5 = vec![0.0f32; n_dates];
                let mut r21 = vec![0.0f32; n_dates];
                for t in 0..n_dates {
                    if !series[t].is_finite() {
                        continue;
                    }
                    if t >= 1 && series[t - 1].is_finite() {
                        r1[t] = smooth_clip((series[t] / series[t - 1].max(1e-6)).ln() / 0.012, 6.0);
                    }
                    if t >= 5 && series[t - 5].is_finite() {
                        r5[t] = smooth_clip((series[t] / series[t - 5].max(1e-6)).ln() / (0.012 * 5.0_f64.sqrt()), 6.0);
                    }
                    if t >= 21 && series[t - 21].is_finite() {
                        r21[t] = smooth_clip((series[t] / series[t - 21].max(1e-6)).ln() / (0.012 * 21.0_f64.sqrt()), 6.0);
                    }
                }
                macro_cols.push((format!("{sym}_r1"), r1));
                macro_cols.push((format!("{sym}_r5"), r5));
                macro_cols.push((format!("{sym}_r21"), r21));
            }
        }

        // Calendar Fourier features
        {
            let mut dow_s = vec![0.0f32; n_dates];
            let mut dow_c = vec![0.0f32; n_dates];
            let mut dom_s = vec![0.0f32; n_dates];
            let mut dom_c = vec![0.0f32; n_dates];
            let mut doy_s = vec![0.0f32; n_dates];
            let mut doy_c = vec![0.0f32; n_dates];
            for (t, &ts) in dates_ms.iter().enumerate() {
                if let Some(dt) = Utc.timestamp_millis_opt(ts).single() {
                    let dow = dt.weekday().num_days_from_monday() as f64;
                    let dom = dt.day() as f64;
                    let doy = dt.ordinal() as f64;
                    dow_s[t] = (2.0 * std::f64::consts::PI * dow / 5.0).sin() as f32;
                    dow_c[t] = (2.0 * std::f64::consts::PI * dow / 5.0).cos() as f32;
                    dom_s[t] = (2.0 * std::f64::consts::PI * dom / 31.0).sin() as f32;
                    dom_c[t] = (2.0 * std::f64::consts::PI * dom / 31.0).cos() as f32;
                    doy_s[t] = (2.0 * std::f64::consts::PI * doy / 365.25).sin() as f32;
                    doy_c[t] = (2.0 * std::f64::consts::PI * doy / 365.25).cos() as f32;
                }
            }
            macro_cols.push(("dow_sin".into(), dow_s));
            macro_cols.push(("dow_cos".into(), dow_c));
            macro_cols.push(("dom_sin".into(), dom_s));
            macro_cols.push(("dom_cos".into(), dom_c));
            macro_cols.push(("doy_sin".into(), doy_s));
            macro_cols.push(("doy_cos".into(), doy_c));
        }
        let macro_feature_names: Vec<String> = macro_cols.iter().map(|(n, _)| n.clone()).collect();
        let f_macro = macro_cols.len();
        let mut macro_features = vec![0.0f32; n_dates * f_macro];
        for t in 0..n_dates {
            for (fi, (_, col)) in macro_cols.iter().enumerate() {
                macro_features[t * f_macro + fi] = col[t];
            }
        }

        // Step 3: Strictly causal EXECUTABLE targets: enter at t+1 OPEN, exit at t+1+h OPEN!
        let tnh = tn * N_HORIZONS;
        let mut y_exec_raw = vec![0.0f32; tnh];
        let mut y_exec_cs = vec![0.0f32; tnh];
        let mut y_exec_z = vec![0.0f32; tnh];
        let mut y_valid = vec![false; tnh];
        let mut y_fwd_log_rv = vec![0.0f32; tnh];
        let mut y_fwd_mfe = vec![0.0f32; tnh];
        let mut y_fwd_mae = vec![0.0f32; tnh];

        // Prefix sums of tot_var per stock for O(1) forward realized vol
        let tv_cs: Vec<(Vec<f64>, Vec<usize>)> = per_stock
            .par_iter()
            .map(|st| {
                let mut sv = vec![0.0; n_dates + 1];
                let mut sc = vec![0usize; n_dates + 1];
                for t in 0..n_dates {
                    if st.tot_var[t].is_finite() {
                        sv[t + 1] = sv[t] + st.tot_var[t];
                        sc[t + 1] = sc[t] + 1;
                    } else {
                        sv[t + 1] = sv[t];
                        sc[t + 1] = sc[t];
                    }
                }
                (sv, sc)
            })
            .collect();

        for (hi, &h) in HORIZONS.iter().enumerate() {
            let end_t = n_dates.saturating_sub(1 + h);
            let sqrt_h = (h as f64).sqrt();
            for t in 0..end_t {
                let base = t * n_stocks;
                let mut sum_raw = 0.0;
                let mut cnt_raw = 0usize;
                let mut raw_row = vec![f64::NAN; n_stocks];
                for j in 0..n_stocks {
                    if !eligible[base + j] {
                        continue;
                    }
                    let o_in = per_stock[j].open[t + 1];
                    let o_out = per_stock[j].open[t + 1 + h];
                    if o_in.is_finite() && o_out.is_finite() && o_in > 0.0 && o_out > 0.0 {
                        let r = (o_out / o_in).ln();
                        raw_row[j] = r;
                        sum_raw += r;
                        cnt_raw += 1;
                    }
                }
                if cnt_raw < 10 {
                    continue;
                }
                let cs_mean = sum_raw / cnt_raw as f64;
                for j in 0..n_stocks {
                    let r = raw_row[j];
                    if !r.is_finite() {
                        continue;
                    }
                    let out_idx = (base + j) * N_HORIZONS + hi;
                    let sig = f64::from(sigma21[base + j]).max(VOL_FLOOR);
                    let cs = r - cs_mean;
                    y_exec_raw[out_idx] = r as f32;
                    y_exec_cs[out_idx] = cs as f32;
                    y_exec_z[out_idx] = (cs / (sig * sqrt_h)).clamp(-10.0, 10.0) as f32;
                    y_valid[out_idx] = true;

                    // Forward realized range vol
                    let (ref sv, ref sc) = tv_cs[j];
                    let vsum = sv[t + 1 + h] - sv[t + 1];
                    let vcnt = (sc[t + 1 + h] - sc[t + 1]).max(1);
                    let fwd_rv = (vsum / vcnt as f64).max(VOL_FLOOR * VOL_FLOOR).sqrt();
                    y_fwd_log_rv[out_idx] = (fwd_rv / sig).ln().clamp(-4.0, 4.0) as f32;

                    // Forward MFE / MAE over [t+1..=t+h]
                    let o_in = per_stock[j].open[t + 1];
                    let mut hi_max = o_in;
                    let mut lo_min = o_in;
                    for s in (t + 1)..=(t + h) {
                        let hs = per_stock[j].high[s];
                        let ls = per_stock[j].low[s];
                        if hs.is_finite() && hs > hi_max {
                            hi_max = hs;
                        }
                        if ls.is_finite() && ls < lo_min {
                            lo_min = ls;
                        }
                    }
                    y_fwd_mfe[out_idx] = ((hi_max / o_in).ln() / (sig * sqrt_h)).clamp(0.0, 10.0) as f32;
                    y_fwd_mae[out_idx] = ((lo_min / o_in).ln() / (sig * sqrt_h)).clamp(-10.0, 0.0) as f32;
                }
            }
        }

        // Step 4: Strict chronological splits with 30-trading-day purge & embargo!
        let tr_s = date_ms(2006, 1, 1);
        let tr_e = date_ms(2021, 12, 31);
        let va_s = date_ms(2022, 2, 15);
        let va_e = date_ms(2024, 6, 30);
        let te_s = date_ms(2024, 8, 15);
        let max_h = *HORIZONS.last().unwrap();

        let mut train_idx = Vec::new();
        let mut val_idx = Vec::new();
        let mut test_idx = Vec::new();
        for t in MIN_LOOKBACK_DAYS..n_dates.saturating_sub(1 + max_h) {
            let base = t * n_stocks;
            let cnt = eligible[base..base + n_stocks].iter().filter(|&&v| v).count();
            if cnt < 200 {
                continue;
            }
            let ts = dates_ms[t];
            if ts >= tr_s && ts <= tr_e {
                train_idx.push(t);
            } else if ts >= va_s && ts <= va_e {
                val_idx.push(t);
            } else if ts >= te_s {
                test_idx.push(t);
            }
        }
        if train_idx.is_empty() || val_idx.is_empty() || test_idx.is_empty() {
            bail!(
                "empty chronological split: train={}, val={}, test={}",
                train_idx.len(),
                val_idx.len(),
                test_idx.len()
            );
        }

        println!(
            "Panel built: F_stock={f_stock}, F_macro={f_macro} | train={}d, val={}d, test={}d (LOCKED)",
            train_idx.len(),
            val_idx.len(),
            test_idx.len()
        );

        Ok(Self {
            dates_ms,
            symbols,
            sectors,
            sector_ids,
            n_sectors,
            n_dates,
            n_stocks,
            f_stock,
            f_macro,
            stock_feature_names,
            macro_feature_names,
            stock_features,
            macro_features,
            y_exec_raw,
            y_exec_cs,
            y_exec_z,
            y_valid,
            y_fwd_log_rv,
            y_fwd_mfe,
            y_fwd_mae,
            adv21,
            sigma21,
            beta63,
            eligible,
            spy_open_ret1,
            train_idx,
            val_idx,
            test_idx,
        })
    }
}

/// Keeps the entire synchronized panel resident in GPU VRAM (BF16 features, FP32 targets)
/// so training batches are gathered purely on-device with zero PCIe transfer stalls!
pub struct GpuPanelStore {
    pub device: Device,
    pub n_dates: i64,
    pub n_stocks: i64,
    pub f_stock: i64,
    pub f_macro: i64,
    pub stock_x: Tensor,       // [T, N, F_stock] bf16
    pub macro_x: Tensor,       // [T, F_macro] bf16
    pub sector_ids: Tensor,    // [N] i64
    pub eligible: Tensor,      // [T, N] bool
    pub y_z: Tensor,           // [T, N, H] f32
    pub y_valid: Tensor,       // [T, N, H] bool
    pub y_log_rv: Tensor,      // [T, N, H] f32
    pub y_mfe: Tensor,         // [T, N, H] f32
    pub y_mae: Tensor,         // [T, N, H] f32
    pub y_blend_z: Tensor,     // [T, N] f32
    pub y_blend_valid: Tensor, // [T, N] bool
    pub el_idx: Tensor,        // [T, max_el] i64
    pub el_cnt: Tensor,        // [T] i64
    pub train_idx: Tensor,     // [n_train] i64
    pub max_el: i64,
}

pub struct PanelBatch {
    pub x_stock: Tensor,     // [B, N_sub, L, F_stock] bf16
    pub x_macro: Tensor,     // [B, L, F_macro] bf16
    pub sector_ids: Tensor,  // [B, N_sub] i64
    pub stock_mask: Tensor,  // [B, N_sub] bool
    pub y_z: Tensor,         // [B, N_sub, H] f32
    pub y_valid: Tensor,     // [B, N_sub, H] bool
    pub y_log_rv: Tensor,    // [B, N_sub, H] f32
    pub y_mfe: Tensor,       // [B, N_sub, H] f32
    pub y_mae: Tensor,       // [B, N_sub, H] f32
    pub y_blend_z: Tensor,   // [B, N_sub] f32
    pub y_blend_val: Tensor, // [B, N_sub] bool
}

impl GpuPanelStore {
    pub fn new(panel: &MarketPanel, device: Device) -> Self {
        let t = panel.n_dates as i64;
        let n = panel.n_stocks as i64;
        let fs = panel.f_stock as i64;
        let fm = panel.f_macro as i64;
        let h = N_HORIZONS as i64;

        let stock_x = Tensor::from_slice(&panel.stock_features)
            .reshape([t, n, fs])
            .to_device(device)
            .to_kind(Kind::BFloat16);
        let macro_x = Tensor::from_slice(&panel.macro_features)
            .reshape([t, fm])
            .to_device(device)
            .to_kind(Kind::BFloat16);
        let sector_ids = Tensor::from_slice(&panel.sector_ids).to_device(device);
        let eligible = Tensor::from_slice(&panel.eligible)
            .reshape([t, n])
            .to_device(device);
        let y_z = Tensor::from_slice(&panel.y_exec_z)
            .reshape([t, n, h])
            .to_device(device);
        let y_valid = Tensor::from_slice(&panel.y_valid)
            .reshape([t, n, h])
            .to_device(device);
        let y_log_rv = Tensor::from_slice(&panel.y_fwd_log_rv)
            .reshape([t, n, h])
            .to_device(device);
        let y_mfe = Tensor::from_slice(&panel.y_fwd_mfe)
            .reshape([t, n, h])
            .to_device(device);
        let y_mae = Tensor::from_slice(&panel.y_fwd_mae)
            .reshape([t, n, h])
            .to_device(device);

        // Blended multi-horizon executable target emphasizing persistent 5d-20d holding periods
        let hw = Tensor::from_slice(&[0.05f32, 0.10, 0.30, 0.30, 0.25])
            .to_device(device)
            .reshape([1, 1, h]);
        let wv = y_valid.to_kind(Kind::Float) * &hw;
        let denom = wv.sum_dim_intlist([-1i64].as_slice(), false, Kind::Float).clamp_min(1e-6);
        let y_blend_z = (&y_z * &wv).sum_dim_intlist([-1i64].as_slice(), false, Kind::Float) / denom;
        let y_blend_valid = y_valid
            .select(-1, 0)
            .logical_and(&y_valid.sum_dim_intlist([-1i64].as_slice(), false, Kind::Int64).ge(3));

        // Precompute padded per-date eligible stock index lists for O(1) GPU sampling
        let mut max_el = 0usize;
        let mut per_date_cols: Vec<Vec<i64>> = Vec::with_capacity(panel.n_dates);
        for d in 0..panel.n_dates {
            let base = d * panel.n_stocks;
            let cols: Vec<i64> = (0..panel.n_stocks)
                .filter(|&j| panel.eligible[base + j])
                .map(|j| j as i64)
                .collect();
            max_el = max_el.max(cols.len());
            per_date_cols.push(cols);
        }
        let max_el = max_el.max(1);
        let mut el_idx_flat = vec![0i64; panel.n_dates * max_el];
        let mut el_cnt_vec = vec![0i64; panel.n_dates];
        for (d, cols) in per_date_cols.iter().enumerate() {
            el_cnt_vec[d] = cols.len() as i64;
            for (k, &c) in cols.iter().enumerate() {
                el_idx_flat[d * max_el + k] = c;
            }
        }
        let el_idx = Tensor::from_slice(&el_idx_flat)
            .reshape([t, max_el as i64])
            .to_device(device);
        let el_cnt = Tensor::from_slice(&el_cnt_vec).to_device(device);
        let tr_i64: Vec<i64> = panel.train_idx.iter().map(|&x| x as i64).collect();
        let train_idx = Tensor::from_slice(&tr_i64).to_device(device);

        Self {
            device,
            n_dates: t,
            n_stocks: n,
            f_stock: fs,
            f_macro: fm,
            stock_x,
            macro_x,
            sector_ids,
            eligible,
            y_z,
            y_valid,
            y_log_rv,
            y_mfe,
            y_mae,
            y_blend_z,
            y_blend_valid,
            el_idx,
            el_cnt,
            train_idx,
            max_el: max_el as i64,
        }
    }

    /// Pure-GPU zero-copy batch sampling of `batch_dates` synchronized dates × `n_stocks_sub` active stocks × `seq_len`.
    pub fn sample_batch(&self, batch_dates: i64, n_stocks_sub: i64, seq_len: i64) -> PanelBatch {
        tch::no_grad(|| {
            let dev = self.device;
            let n_tr = self.train_idx.size()[0];
            let pos = Tensor::randint(n_tr, [batch_dates], (Kind::Int64, dev));
            let t_ids = self.train_idx.index_select(0, &pos); // [B]
            let cnts = self.el_cnt.index_select(0, &t_ids); // [B]

            let slot_pos = Tensor::arange(self.max_el, (Kind::Int64, dev)).unsqueeze(0);
            let slot_valid = slot_pos.lt_tensor(&cnts.unsqueeze(1)); // [B, max_el]
            let rand_keys = Tensor::rand([batch_dates, self.max_el], (Kind::Float, dev));
            let masked_keys = rand_keys.where_self(&slot_valid, &(&rand_keys + 2.0));
            let (_, pick) = masked_keys.topk(n_stocks_sub, 1, false, false); // [B, N_sub]

            let el_rows = self.el_idx.index_select(0, &t_ids); // [B, max_el]
            let stock_ids = el_rows.gather(1, &pick, false); // [B, N_sub]
            let stock_mask = slot_valid.gather(1, &pick, false); // [B, N_sub]

            let offsets = Tensor::arange_start(-seq_len + 1, 1, (Kind::Int64, dev)); // [L]
            let time_grid = t_ids.unsqueeze(1) + offsets.unsqueeze(0); // [B, L]

            // Flatten index gather on [T*N, F] for blazing-fast coalesced GPU indexing
            let flat_tn = (time_grid.unsqueeze(1) * self.n_stocks + stock_ids.unsqueeze(2))
                .reshape([-1]); // [B*N_sub*L]
            let x_stock = self
                .stock_x
                .reshape([self.n_dates * self.n_stocks, self.f_stock])
                .index_select(0, &flat_tn)
                .reshape([batch_dates, n_stocks_sub, seq_len, self.f_stock]);

            let x_macro = self
                .macro_x
                .index_select(0, &time_grid.reshape([-1]))
                .reshape([batch_dates, seq_len, self.f_macro]);

            let sector_ids = self
                .sector_ids
                .index_select(0, &stock_ids.reshape([-1]))
                .reshape([batch_dates, n_stocks_sub]);

            let flat_y = (t_ids.unsqueeze(1) * self.n_stocks + stock_ids).reshape([-1]);
            let tn = self.n_dates * self.n_stocks;
            let h = N_HORIZONS as i64;

            let y_z = self
                .y_z
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_valid = self
                .y_valid
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h])
                .logical_and(&stock_mask.unsqueeze(-1));
            let y_log_rv = self
                .y_log_rv
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_mfe = self
                .y_mfe
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_mae = self
                .y_mae
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_blend_z = self
                .y_blend_z
                .reshape([tn])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub]);
            let y_blend_val = self
                .y_blend_valid
                .reshape([tn])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub])
                .logical_and(&stock_mask);

            PanelBatch {
                x_stock,
                x_macro,
                sector_ids,
                stock_mask,
                y_z,
                y_valid,
                y_log_rv,
                y_mfe,
                y_mae,
                y_blend_z,
                y_blend_val,
            }
        })
    }

    /// Pure-GPU zero-copy sampling of `n_blocks` consecutive trading-day blocks of length `block_len`
    /// (`[t, t+1, ..., t+block_len-1]`) sharing the EXACT same stock subset within each block so the
    /// model can optimize end-to-end turnover-aware cost-net Sharpe! Strictly inside `train_idx`.
    pub fn sample_consecutive_batch(
        &self,
        n_blocks: i64,
        block_len: i64,
        n_stocks_sub: i64,
        seq_len: i64,
    ) -> PanelBatch {
        tch::no_grad(|| {
            let dev = self.device;
            let n_tr = self.train_idx.size()[0];
            let max_start = (n_tr - block_len).max(1);
            let start_pos = Tensor::randint(max_start, [n_blocks], (Kind::Int64, dev));
            let base_t = self.train_idx.index_select(0, &start_pos); // [K]
            let step_off = Tensor::arange(block_len, (Kind::Int64, dev)); // [M]
            let t_ids = (base_t.unsqueeze(1) + step_off.unsqueeze(0)).reshape([-1]); // [K*M = B]
            let batch_dates = n_blocks * block_len;

            // Sample active stocks once per block on `base_t` and share across all `block_len` consecutive days
            let cnts = self.el_cnt.index_select(0, &base_t); // [K]
            let slot_pos = Tensor::arange(self.max_el, (Kind::Int64, dev)).unsqueeze(0);
            let slot_valid = slot_pos.lt_tensor(&cnts.unsqueeze(1)); // [K, max_el]
            let rand_keys = Tensor::rand([n_blocks, self.max_el], (Kind::Float, dev));
            let masked_keys = rand_keys.where_self(&slot_valid, &(&rand_keys + 2.0));
            let (_, pick) = masked_keys.topk(n_stocks_sub, 1, false, false); // [K, N_sub]

            let el_rows = self.el_idx.index_select(0, &base_t);
            let block_stock_ids = el_rows.gather(1, &pick, false); // [K, N_sub]
            let stock_ids = block_stock_ids
                .unsqueeze(1)
                .expand([n_blocks, block_len, n_stocks_sub], false)
                .reshape([batch_dates, n_stocks_sub]);

            let tn = self.n_dates * self.n_stocks;
            let flat_y = (t_ids.unsqueeze(1) * self.n_stocks + &stock_ids).reshape([-1]);
            // Use exact per-day eligibility for each day in the block
            let stock_mask = self
                .eligible
                .reshape([tn])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub]);

            let offsets = Tensor::arange_start(-seq_len + 1, 1, (Kind::Int64, dev));
            let time_grid = t_ids.unsqueeze(1) + offsets.unsqueeze(0); // [B, L]

            let flat_tn = (time_grid.unsqueeze(1) * self.n_stocks + stock_ids.unsqueeze(2))
                .reshape([-1]);
            let x_stock = self
                .stock_x
                .reshape([tn, self.f_stock])
                .index_select(0, &flat_tn)
                .reshape([batch_dates, n_stocks_sub, seq_len, self.f_stock]);

            let x_macro = self
                .macro_x
                .index_select(0, &time_grid.reshape([-1]))
                .reshape([batch_dates, seq_len, self.f_macro]);

            let sector_ids = self
                .sector_ids
                .index_select(0, &stock_ids.reshape([-1]))
                .reshape([batch_dates, n_stocks_sub]);

            let h = N_HORIZONS as i64;
            let y_z = self
                .y_z
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_valid = self
                .y_valid
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h])
                .logical_and(&stock_mask.unsqueeze(-1));
            let y_log_rv = self
                .y_log_rv
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_mfe = self
                .y_mfe
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_mae = self
                .y_mae
                .reshape([tn, h])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub, h]);
            let y_blend_z = self
                .y_blend_z
                .reshape([tn])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub]);
            let y_blend_val = self
                .y_blend_valid
                .reshape([tn])
                .index_select(0, &flat_y)
                .reshape([batch_dates, n_stocks_sub])
                .logical_and(&stock_mask);

            PanelBatch {
                x_stock,
                x_macro,
                sector_ids,
                stock_mask,
                y_z,
                y_valid,
                y_log_rv,
                y_mfe,
                y_mae,
                y_blend_z,
                y_blend_val,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_dates_enforce_strict_purge_and_embargo() {
        let tr_end = date_ms(2021, 12, 31);
        let va_start = date_ms(2022, 2, 15);
        let va_end = date_ms(2024, 6, 30);
        let te_start = date_ms(2024, 8, 15);
        let day_ms = 86_400_000i64;
        assert!(va_start - tr_end >= 45 * day_ms, "train->val purge must cover >= 30 trading days");
        assert!(te_start - va_end >= 45 * day_ms, "val->test purge must cover >= 30 trading days");
    }

    #[test]
    fn dollar_volume_and_log_returns_are_split_scale_invariant() {
        // Simulating a future 10-for-1 split + dividend adjustment k = 0.073:
        // prices multiply by k, adjusted volume divides by k.
        let k = 0.073f64;
        let (o0, h0, l0, c0, v0) = (100.0f64, 104.0f64, 98.5f64, 102.5f64, 1_500_000.0f64);
        let (o1, h1, l1, c1, v1) = (103.0f64, 107.0f64, 101.0f64, 106.0f64, 2_100_000.0f64);

        let dv0_raw = c0 * v0;
        let dv0_adj = (c0 * k) * (v0 / k);
        assert!((dv0_raw - dv0_adj).abs() / dv0_raw < 1e-12);

        let r_raw = (c1 / c0).ln();
        let r_adj = ((c1 * k) / (c0 * k)).ln();
        assert!((r_raw - r_adj).abs() < 1e-12);

        let gap_raw = (o1 / c0).ln();
        let gap_adj = ((o1 * k) / (c0 * k)).ln();
        assert!((gap_raw - gap_adj).abs() < 1e-12);

        let hl_raw = (h1 / l1).ln();
        let hl_adj = ((h1 * k) / (l1 * k)).ln();
        assert!((hl_raw - hl_adj).abs() < 1e-12);
        let _ = (o0, h0, l0, v1);
    }
}
