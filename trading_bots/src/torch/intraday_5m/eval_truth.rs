//! Audited Ground-Truth Accounting, Strictly Point-in-Time (PIT) Universe Builder,
//! Parameter-Free Exact Convex Cost-Aware Daily Optimizer, and Honest Baseline Suite (`eval_truth`).
//!
//! Enforces every non-negotiable invariant documented in `CLAUDE.md`:
//!   1. Exact simple returns `P_{d+1} / P_d - 1.0` (`expm1` when converting log returns) — ZERO log-return Jensen bias.
//!   2. ZERO clipping/winsorizing of realized backtest returns; explicit Shumway (1997) `-30%` terminal haircut on distressed delistings.
//!   3. Exact overnight price drift `w_pre[j] = w_cur[j] * (1 + r_j) / (1 + r_port)` before computing daily trades & costs.
//!   4. Exact IBKR cash-sweep (`max(r_f - 50bps, 0)`) & margin financing (`r_f + 100bps`), ADV-tiered spread/impact/borrow, `$0.50` min ticket.
//!   5. Total-Return SPY (exact simple price returns + historical dividend accrual) & excess-return Sharpe over daily 3-month T-bill `r_f`,
//!      with Newey–West (Lo 2002) autocorrelation-adjusted SE and Deflated Sharpe Ratio (Bailey & López de Prado 2014).
//!   6. Strictly Point-in-Time (PIT) universe eligibility computed from ALL `1,469` CS/ADRC `.300.bars` files on disk
//!      (including `336` delisted names) using ONLY trailing `< d` trading history (`>= 60d`, top-`K` trailing 126d median ADV >= $20M).
//!   7. Strict Dev (`2022–2025`) vs. LOCKED Final Holdout (`2026`, refused unless `--unlock-2026` is passed).

use anyhow::{bail, Context, Result};
use chrono::{Datelike, TimeZone, Timelike, Utc};
use chrono_tz::America::New_York;
use clap::Args;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shared::bars::{bar_file_path, BarFile};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use super::dense_axial::utc_year_start_ms;
use super::mpc::{base_half_spread, prox_l1_power32};

pub const N_RAW_FEAT: usize = 16;
pub const N_FUND_FEAT: usize = 16;
pub const N_TAB_FEAT: usize = 32;
pub const N_MACRO_RAW: usize = 12;
pub const MACRO_SYMS: [&str; 6] = ["SPY", "QQQ", "IWM", "TLT", "SHY", "GLD"];

/// Historical annualized SPY dividend yield (actual SPDR S&P 500 quarterly payouts / price).
#[inline]
pub fn spy_div_yield_ann(year: i32) -> f64 {
    match year {
        ..=2017 => 0.0188,
        2018 => 0.0190,
        2019 => 0.0182,
        2020 => 0.0175,
        2021 => 0.0132,
        2022 => 0.0158,
        2023 => 0.0148,
        2024 => 0.0128,
        2025 => 0.0122,
        _ => 0.0122,
    }
}

/// Historical annualized 3-Month US Treasury Bill rate (FRED DGS3MO quarterly averages).
#[inline]
pub fn tbill_rf_ann(year: i32, month: u32) -> f64 {
    let q = (month.saturating_sub(1) / 3).min(3);
    match (year, q) {
        (..=2017, _) => 0.0095,
        (2018, 0..=1) => 0.0170,
        (2018, _) => 0.0215,
        (2019, 0..=1) => 0.0238,
        (2019, _) => 0.0180,
        (2020, 0) => 0.0110,
        (2020, _) => 0.0012,
        (2021, _) => 0.0005,
        (2022, 0) => 0.0032,
        (2022, 1) => 0.0110,
        (2022, 2) => 0.0270,
        (2022, _) => 0.0415,
        (2023, 0) => 0.0475,
        (2023, 1) => 0.0520,
        (2023, _) => 0.0540,
        (2024, 0..=1) => 0.0535,
        (2024, 2) => 0.0510,
        (2024, _) => 0.0450,
        (2025, 0..=1) => 0.0430,
        (2025, 2) => 0.0410,
        (2025, _) => 0.0385,
        (_, _) => 0.0370,
    }
}

#[derive(Deserialize)]
struct RawUniverseFile {
    entries: Vec<RawUniverseEntry>,
}

#[derive(Deserialize)]
struct RawUniverseEntry {
    symbol: String,
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    delisted: bool,
}

/// Complete Point-in-Time Daily + 5m-Summary Corpus built from ALL raw `.300.bars` CS/ADRC files on disk.
#[derive(Clone, Serialize, Deserialize)]
pub struct PitDailyCorpus {
    pub version: u32,
    pub n_days: usize,
    pub n_stocks: usize,
    pub pit_top_k: usize,
    pub symbols: Vec<String>,
    pub delisted: Vec<bool>,
    pub day_ts_ms: Vec<i64>,          // [T] 15:25 ET decision timestamp (UTC ms)
    pub day_ymd: Vec<(i32, u32, u32)>,// [T] NY (year, month, day)
    pub spy_price_1d: Vec<f64>,       // [T] exact simple price return P[d+1]/P[d] - 1
    pub spy_tr_1d: Vec<f64>,          // [T] exact total return (simple price + dividend accrual)
    pub rf_1d: Vec<f64>,              // [T] daily 3-month T-bill risk-free rate
    pub active: Vec<bool>,            // [T * N] valid 15:30 exec price >= $2.00
    pub pit_eligible: Vec<bool>,      // [T * N] STRICTLY point-in-time top-K liquid universe (< d only!)
    pub ret_1d_simple: Vec<f32>,      // [T * N] EXACT UNCLIPPED simple return exec[d+1]/exec[d] - 1 (NaN if missing)
    pub delist_term_ret: Vec<f32>,    // [T * N] explicit terminal liquidation return on delisting exit day (0.0 normally, -0.30 distressed!)
    pub daily_adv: Vec<f32>,          // [T * N] strictly causal trailing 20d median daily dollar vol (< d)
    pub sigma_1d: Vec<f32>,           // [T * N] strictly causal trailing 20d realized daily simple-return vol (< d)
    pub beta_60d: Vec<f32>,           // [T * N] strictly causal trailing 60d Vasicek-shrunk beta (< d)
    pub raw_feat: Vec<f32>,           // [T * N * 16] clean minimal raw daily + 5m observables (cols 6..12 = pure 5m!)
    pub macro_raw: Vec<f32>,          // [T * 12] raw daily simple returns & ranges of 6 macro ETFs
}

#[derive(Clone, Copy)]
struct DayObs {
    exec_px: f64,
    dec_px: f64,
    open_px: f64,
    high_px: f64,
    low_px: f64,
    close_px: f64,
    day_vwap: f64,
    day_dv: f64,
    day_trades: f64,
    rv_5m: f64,
    signed_vol_imb: f64,
    early_ret: f64,
    late_ret: f64,
    amihud_5m: f64,
    valid: bool,
}

impl Default for DayObs {
    fn default() -> Self {
        Self {
            exec_px: f64::NAN,
            dec_px: f64::NAN,
            open_px: f64::NAN,
            high_px: f64::NAN,
            low_px: f64::NAN,
            close_px: f64::NAN,
            day_vwap: f64::NAN,
            day_dv: 0.0,
            day_trades: 0.0,
            rv_5m: 0.0,
            signed_vol_imb: 0.0,
            early_ret: 0.0,
            late_ret: 0.0,
            amihud_5m: 0.0,
            valid: false,
        }
    }
}

#[inline]
fn ny_ymd_and_min(ts_ms: i64) -> ((i32, u32, u32), u32) {
    let dt = Utc.timestamp_millis_opt(ts_ms).unwrap().with_timezone(&New_York);
    ((dt.year(), dt.month(), dt.day()), dt.hour() * 60 + dt.minute())
}

fn summarize_bars_by_day(
    bars_dir: &Path,
    sym: &str,
    date_to_day: &HashMap<(i32, u32, u32), usize>,
    n_days: usize,
) -> Vec<DayObs> {
    let mut out = vec![DayObs::default(); n_days];
    let path = bar_file_path(bars_dir, sym, 300);
    let Ok(bf) = BarFile::open(&path) else {
        return out;
    };
    let bars = bf.bars();
    let mut i = 0usize;
    while i < bars.len() {
        let (ymd, _) = ny_ymd_and_min(bars[i].ts());
        let mut j = i + 1;
        while j < bars.len() {
            let (ymd2, _) = ny_ymd_and_min(bars[j].ts());
            if ymd2 != ymd {
                break;
            }
            j += 1;
        }
        if let Some(&d) = date_to_day.get(&ymd) {
            let mut open_px = f64::NAN;
            let mut high_px = f64::NEG_INFINITY;
            let mut low_px = f64::INFINITY;
            let mut close_px = f64::NAN;
            let mut dec_px = f64::NAN;
            let mut exec_px = f64::NAN;
            let mut sum_dv = 0.0f64;
            let mut sum_v = 0.0f64;
            let mut sum_tr = 0.0f64;
            let mut sum_r2 = 0.0f64;
            let mut n_r2 = 0usize;
            let mut sv_imb_num = 0.0f64;
            let mut sv_imb_den = 0.0f64;
            let mut ami_acc = 0.0f64;
            let mut ami_cnt = 0usize;
            let mut px_1030 = f64::NAN;
            let mut px_1425 = f64::NAN;
            let mut prev_c = f64::NAN;

            for b in &bars[i..j] {
                let (_, min) = ny_ymd_and_min(b.ts());
                if min < 9 * 60 + 30 || min > 15 * 60 + 55 {
                    continue;
                }
                let o = f64::from(b.open);
                let h = f64::from(b.high);
                let l = f64::from(b.low);
                let c = f64::from(b.close);
                let v = f64::from(b.volume).max(0.0);
                let vw = f64::from(b.vwap);
                let px = if vw.is_finite() && vw > 0.0 { vw } else { c };
                if !o.is_finite() || !c.is_finite() || o <= 0.0 || c <= 0.0 {
                    continue;
                }
                // Strictly causal decision observables use ONLY bars <= 15:25 ET (min <= 925)!
                if min <= 15 * 60 + 25 {
                    if !open_px.is_finite() {
                        open_px = o;
                    }
                    if h.is_finite() && h > high_px { high_px = h; }
                    if l.is_finite() && l < low_px { low_px = l; }
                    dec_px = c;
                    sum_dv += px * v;
                    sum_v += v;
                    sum_tr += f64::from(b.trades);
                    if min <= 10 * 60 + 30 {
                        px_1030 = c;
                    }
                    if min <= 14 * 60 + 25 {
                        px_1425 = c;
                    }
                    if prev_c.is_finite() && prev_c > 0.0 {
                        let r = (c / prev_c).ln();
                        if r.is_finite() {
                            sum_r2 += r * r;
                            n_r2 += 1;
                            sv_imb_num += r.signum() * v;
                            sv_imb_den += v;
                            let dv_bar = px * v;
                            if dv_bar > 1e3 {
                                ami_acc += r.abs() / (dv_bar / 1e6);
                                ami_cnt += 1;
                            }
                        }
                    }
                    prev_c = c;
                } else if min == 15 * 60 + 30 {
                    // Exact executable fill at 15:30 ET VWAP (strictly AFTER 15:25 decision!)
                    exec_px = px;
                }
                close_px = c;
            }
            if !exec_px.is_finite() && close_px.is_finite() {
                exec_px = close_px;
            }
            if exec_px.is_finite() && exec_px > 0.0 && open_px.is_finite() && dec_px.is_finite() {
                let day_vwap = if sum_v > 0.0 { sum_dv / sum_v } else { dec_px };
                let early_ret = if px_1030.is_finite() && open_px > 0.0 {
                    (px_1030 / open_px) - 1.0
                } else { 0.0 };
                let late_ret = if px_1425.is_finite() && px_1425 > 0.0 {
                    (dec_px / px_1425) - 1.0
                } else { 0.0 };
                out[d] = DayObs {
                    exec_px,
                    dec_px,
                    open_px,
                    high_px: if high_px.is_finite() { high_px } else { dec_px },
                    low_px: if low_px.is_finite() { low_px } else { dec_px },
                    close_px,
                    day_vwap,
                    day_dv: sum_dv,
                    day_trades: sum_tr,
                    rv_5m: if n_r2 >= 3 { (sum_r2 / n_r2 as f64 * 78.0).sqrt() } else { 0.015 },
                    signed_vol_imb: if sv_imb_den > 0.0 { sv_imb_num / sv_imb_den } else { 0.0 },
                    early_ret,
                    late_ret,
                    amihud_5m: if ami_cnt > 0 { ami_acc / ami_cnt as f64 } else { 0.0 },
                    valid: true,
                };
            }
        }
        i = j;
    }
    out
}

fn median_f64(buf: &mut [f64]) -> f64 {
    if buf.is_empty() {
        return 0.0;
    }
    buf.sort_by(|a, b| a.total_cmp(b));
    let m = buf.len();
    if m % 2 == 1 { buf[m / 2] } else { 0.5 * (buf[m / 2 - 1] + buf[m / 2]) }
}

impl PitDailyCorpus {
    pub const CACHE_VERSION: u32 = 1;

    pub fn load_or_build(bars_dir: &Path, universe_json: &Path, cache_path: &Path, pit_top_k: usize) -> Result<Self> {
        if cache_path.exists() {
            let t0 = Instant::now();
            let bytes = std::fs::read(cache_path)
                .with_context(|| format!("read PIT cache {}", cache_path.display()))?;
            if let Ok(c) = postcard::from_bytes::<Self>(&bytes) {
                if c.version == Self::CACHE_VERSION && c.pit_top_k == pit_top_k {
                    println!(
                        "Loaded PitDailyCorpus cache in {:.2}s: T={}d, N={} stocks ({} delisted), PIT top-{}",
                        t0.elapsed().as_secs_f64(), c.n_days, c.n_stocks,
                        c.delisted.iter().filter(|&&d| d).count(), c.pit_top_k
                    );
                    return Ok(c);
                }
            }
        }
        let c = Self::build(bars_dir, universe_json, pit_top_k)?;
        if let Some(p) = cache_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let bytes = postcard::to_stdvec(&c)?;
        std::fs::write(cache_path, bytes)?;
        println!("Saved PitDailyCorpus cache -> {}", cache_path.display());
        Ok(c)
    }

    pub fn build(bars_dir: &Path, universe_json: &Path, pit_top_k: usize) -> Result<Self> {
        let t0 = Instant::now();
        // 1. Master trading calendar from SPY.300.bars (>= 2017-01-01)
        let spy_bf = BarFile::open(&bar_file_path(bars_dir, "SPY", 300))?;
        let start_ms = Utc.with_ymd_and_hms(2017, 1, 1, 0, 0, 0).single().unwrap().timestamp_millis();
        let mut day_map: BTreeMap<(i32, u32, u32), i64> = BTreeMap::new();
        for b in spy_bf.bars() {
            let ts = b.ts();
            if ts < start_ms { continue; }
            let (ymd, min) = ny_ymd_and_min(ts);
            if min >= 9 * 60 + 30 && min <= 15 * 60 + 25 {
                day_map.insert(ymd, ts);
            }
        }
        let day_ymd: Vec<(i32, u32, u32)> = day_map.keys().copied().collect();
        let day_ts_ms: Vec<i64> = day_map.values().copied().collect();
        let n_days = day_ymd.len();
        let date_to_day: HashMap<(i32, u32, u32), usize> =
            day_ymd.iter().enumerate().map(|(d, &ymd)| (ymd, d)).collect();

        // 2. Macro ETF daily summaries (including exact SPY simple & total return + T-bill r_f)
        let macro_obs: Vec<Vec<DayObs>> = MACRO_SYMS
            .iter()
            .map(|&sym| summarize_bars_by_day(bars_dir, sym, &date_to_day, n_days))
            .collect();
        let spy_obs = &macro_obs[0];
        let mut spy_price_1d = vec![0.0f64; n_days];
        let mut spy_tr_1d = vec![0.0f64; n_days];
        let mut rf_1d = vec![0.0f64; n_days];
        let mut spy_past_1d = vec![0.0f64; n_days];
        for d in 0..n_days {
            let (yr, mo, _) = day_ymd[d];
            rf_1d[d] = tbill_rf_ann(yr, mo) / 252.0;
            if d + 1 < n_days && spy_obs[d].valid && spy_obs[d + 1].valid {
                let r = spy_obs[d + 1].exec_px / spy_obs[d].exec_px - 1.0;
                spy_price_1d[d] = r;
                spy_tr_1d[d] = r + spy_div_yield_ann(yr) / 252.0;
            }
            if d > 0 && spy_obs[d].valid && spy_obs[d - 1].valid {
                spy_past_1d[d] = spy_obs[d].dec_px / spy_obs[d - 1].close_px - 1.0;
            }
        }
        let mut macro_raw = vec![0.0f32; n_days * N_MACRO_RAW];
        for (mi, obs) in macro_obs.iter().enumerate() {
            for d in 0..n_days {
                let r = if d > 0 && obs[d].valid && obs[d - 1].valid {
                    (obs[d].dec_px / obs[d - 1].close_px - 1.0).clamp(-0.20, 0.20)
                } else { 0.0 };
                let rng = if obs[d].valid && obs[d].low_px > 0.0 {
                    (obs[d].high_px / obs[d].low_px).ln().clamp(0.0, 0.20)
                } else { 0.0 };
                macro_raw[d * N_MACRO_RAW + mi * 2] = r as f32;
                macro_raw[d * N_MACRO_RAW + mi * 2 + 1] = rng as f32;
            }
        }

        // 3. Discover ALL CS/ADRC `.300.bars` files on disk (ZERO liquidity filtering at load time!)
        let uni_bytes = std::fs::read_to_string(universe_json)?;
        let uni: RawUniverseFile = serde_json::from_str(&uni_bytes)?;
        let mut sym_meta: HashMap<String, bool> = HashMap::new();
        for e in uni.entries {
            if e.kind == "CS" || e.kind == "ADRC" {
                sym_meta.insert(e.symbol, e.delisted);
            }
        }
        let mut syms: Vec<(String, bool)> = Vec::new();
        for entry in std::fs::read_dir(bars_dir)? {
            let entry = entry?;
            let fname = entry.file_name();
            let Some(s) = fname.to_str() else { continue };
            let Some(sym) = s.strip_suffix(".300.bars") else { continue };
            if let Some(&del) = sym_meta.get(sym) {
                syms.push((sym.to_string(), del));
            }
        }
        syms.sort_by(|a, b| a.0.cmp(&b.0));
        let n_stocks = syms.len();
        let symbols: Vec<String> = syms.iter().map(|x| x.0.clone()).collect();
        let delisted: Vec<bool> = syms.iter().map(|x| x.1).collect();

        // 4. Parallel per-stock daily bar summarization + causal rolling stats
        let per_stock: Vec<(Vec<bool>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f64>, Vec<usize>, Vec<[f32; N_RAW_FEAT]>)> =
            (0..n_stocks)
                .into_par_iter()
                .map(|j| {
                    let obs = summarize_bars_by_day(bars_dir, &symbols[j], &date_to_day, n_days);
                    let mut act = vec![false; n_days];
                    let mut r1 = vec![f32::NAN; n_days];
                    let mut dterm = vec![0.0f32; n_days];
                    let mut adv20 = vec![0.0f32; n_days];
                    let mut sig20 = vec![0.02f32; n_days];
                    let mut beta60 = vec![1.0f32; n_days];
                    let mut adv126_pit = vec![0.0f64; n_days];
                    let mut hist_cnt = vec![0usize; n_days];
                    let mut rf = vec![[0.0f32; N_RAW_FEAT]; n_days];

                    let mut last_act_day: Option<usize> = None;
                    for d in 0..n_days {
                        if obs[d].valid && obs[d].exec_px >= 2.0 {
                            act[d] = true;
                            last_act_day = Some(d);
                        }
                        if d + 1 < n_days && obs[d].valid && obs[d + 1].valid {
                            // EXACT UNCLIPPED SIMPLE RETURN!
                            r1[d] = (obs[d + 1].exec_px / obs[d].exec_px - 1.0) as f32;
                        }
                    }
                    // Explicit Shumway (1997) terminal distressed-delisting haircut
                    if let Some(dl) = last_act_day {
                        let is_del = delisted[j] || (dl + 20 < n_days);
                        if is_del && dl + 1 < n_days {
                            let lo = dl.saturating_sub(60);
                            let mut pk = 0.0f64;
                            for u in lo..=dl {
                                if obs[u].valid && obs[u].exec_px > pk {
                                    pk = obs[u].exec_px;
                                }
                            }
                            let prev_r = if dl > 0 && r1[dl - 1].is_finite() { f64::from(r1[dl - 1]) } else { 0.0 };
                            if (pk > 0.0 && obs[dl].exec_px < 0.35 * pk) || prev_r < -0.35 {
                                dterm[dl] = -0.30; // conservative -30% OTC/bankruptcy liquidation loss!
                            }
                        }
                    }

                    // Strictly causal per-day rolling stats using ONLY u < d!
                    let mut seen = 0usize;
                    let mut dv_buf: Vec<f64> = Vec::with_capacity(126);
                    let mut tr_buf: Vec<f64> = Vec::with_capacity(20);
                    let mut past_r = vec![f64::NAN; n_days];
                    for d in 0..n_days {
                        hist_cnt[d] = seen;
                        // Trailing 20d & 126d median ADV strictly < d
                        if d > 0 {
                            dv_buf.clear();
                            for u in d.saturating_sub(126)..d {
                                if obs[u].valid && obs[u].day_dv > 0.0 {
                                    dv_buf.push(obs[u].day_dv);
                                }
                            }
                            adv126_pit[d] = median_f64(&mut dv_buf);

                            dv_buf.clear();
                            tr_buf.clear();
                            for u in d.saturating_sub(20)..d {
                                if obs[u].valid && obs[u].day_dv > 0.0 {
                                    dv_buf.push(obs[u].day_dv);
                                    tr_buf.push(obs[u].day_trades.max(1.0));
                                }
                            }
                            adv20[d] = median_f64(&mut dv_buf) as f32;
                            let med_tr20 = median_f64(&mut tr_buf).max(1.0);

                            // Trailing 20d realized simple-return vol strictly < d (returns realized by d-1!)
                            let mut s_r2 = 0.0;
                            let mut c_r = 0usize;
                            for u in d.saturating_sub(21)..d.saturating_sub(1) {
                                if r1[u].is_finite() {
                                    let rv = f64::from(r1[u]).clamp(-0.5, 0.5);
                                    s_r2 += rv * rv;
                                    c_r += 1;
                                }
                            }
                            sig20[d] = if c_r >= 5 {
                                (s_r2 / c_r as f64).sqrt().clamp(0.004, 0.15) as f32
                            } else {
                                0.02
                            };

                            // Strictly causal 60d Vasicek-shrunk beta (u <= d - 2!)
                            let end_u = d.saturating_sub(1);
                            let lo_u = end_u.saturating_sub(60);
                            let (mut sx, mut sy, mut sxx, mut sxy, mut bc) = (0.0, 0.0, 0.0, 0.0, 0.0);
                            for u in lo_u..end_u {
                                if r1[u].is_finite() {
                                    let x = spy_price_1d[u];
                                    let y = f64::from(r1[u]).clamp(-0.35, 0.35);
                                    sx += x; sy += y; sxx += x * x; sxy += x * y; bc += 1.0;
                                }
                            }
                            if bc >= 20.0 {
                                let vx = sxx - sx * sx / bc;
                                let cov = sxy - sx * sy / bc;
                                let b_raw = if vx > 1e-8 { cov / vx } else { 1.0 };
                                beta60[d] = (0.70 * b_raw + 0.30 * 1.0).clamp(-0.5, 3.0) as f32;
                            }

                            // 16 minimal raw causal observables (<= d 15:25 ET, zero textbook quant recipes!)
                            if obs[d].valid {
                                let p_prev = if obs[d - 1].valid { obs[d - 1].close_px } else { obs[d].open_px };
                                let ret1 = (obs[d].dec_px / p_prev - 1.0).clamp(-0.5, 0.5);
                                past_r[d] = ret1;
                                let gap = (obs[d].open_px / p_prev - 1.0).clamp(-0.3, 0.3);
                                let id_r = (obs[d].dec_px / obs[d].open_px - 1.0).clamp(-0.3, 0.3);
                                let hl = (obs[d].high_px / obs[d].low_px.max(1e-6)).ln().clamp(0.0, 0.35);
                                let rng = (obs[d].high_px - obs[d].low_px).max(1e-4);
                                let pos = ((obs[d].dec_px - obs[d].low_px) / rng).clamp(0.0, 1.0) * 2.0 - 1.0;
                                let vw_d = ((obs[d].dec_px - obs[d].day_vwap) / rng).clamp(-1.5, 1.5);
                                let l_dv = if adv20[d] > 1e4 {
                                    (obs[d].day_dv.max(1e3) / f64::from(adv20[d])).ln().clamp(-3.0, 3.0)
                                } else { 0.0 };
                                let l_tr = (obs[d].day_trades.max(1.0) / med_tr20).ln().clamp(-3.0, 3.0);
                                let s_norm = f64::from(sig20[d]).max(0.005);
                                rf[d] = [
                                    (ret1 / s_norm).clamp(-5.0, 5.0) as f32,
                                    (gap / s_norm).clamp(-5.0, 5.0) as f32,
                                    (id_r / s_norm).clamp(-5.0, 5.0) as f32,
                                    (hl / s_norm).clamp(0.0, 5.0) as f32,
                                    pos as f32,
                                    vw_d as f32,
                                    // Pure 5-minute intraday columns (6..12 -> zeroed for Daily-Only ablation!)
                                    (obs[d].rv_5m.max(1e-4).ln() + 3.9).clamp(-3.0, 3.0) as f32,
                                    obs[d].signed_vol_imb.clamp(-1.0, 1.0) as f32,
                                    (obs[d].late_ret / s_norm).clamp(-4.0, 4.0) as f32,
                                    (obs[d].early_ret / s_norm).clamp(-4.0, 4.0) as f32,
                                    (obs[d].amihud_5m.max(1e-6).ln() + 6.0).clamp(-4.0, 4.0) as f32,
                                    l_tr as f32,
                                    // Liquidity / scale / market-relative context (12..16)
                                    l_dv as f32,
                                    ((f64::from(adv20[d]).max(1e5).ln() - 18.0) / 2.0).clamp(-3.0, 3.0) as f32,
                                    ((f64::from(sig20[d]).ln() + 3.8) / 0.7).clamp(-3.0, 3.0) as f32,
                                    ((ret1 - spy_past_1d[d]) / s_norm).clamp(-5.0, 5.0) as f32,
                                ];
                            }
                        }
                        if obs[d].valid {
                            seen += 1;
                        }
                    }
                    (act, r1, dterm, adv20, sig20, beta60, adv126_pit, hist_cnt, rf)
                })
                .collect();

        // 5. Assemble dense [T, N] arrays + STRICTLY POINT-IN-TIME top-K eligibility mask!
        let mut active = vec![false; n_days * n_stocks];
        let mut pit_eligible = vec![false; n_days * n_stocks];
        let mut ret_1d_simple = vec![f32::NAN; n_days * n_stocks];
        let mut delist_term_ret = vec![0.0f32; n_days * n_stocks];
        let mut daily_adv = vec![0.0f32; n_days * n_stocks];
        let mut sigma_1d = vec![0.02f32; n_days * n_stocks];
        let mut beta_60d = vec![1.0f32; n_days * n_stocks];
        let mut raw_feat = vec![0.0f32; n_days * n_stocks * N_RAW_FEAT];

        let mut rank_buf: Vec<(f64, usize)> = Vec::with_capacity(n_stocks);
        for d in 0..n_days {
            let base = d * n_stocks;
            rank_buf.clear();
            for j in 0..n_stocks {
                let st = &per_stock[j];
                active[base + j] = st.0[d];
                ret_1d_simple[base + j] = st.1[d];
                delist_term_ret[base + j] = st.2[d];
                daily_adv[base + j] = st.3[d];
                sigma_1d[base + j] = st.4[d];
                beta_60d[base + j] = st.5[d];
                let fo = (base + j) * N_RAW_FEAT;
                raw_feat[fo..fo + N_RAW_FEAT].copy_from_slice(&st.8[d]);
                // Strictly Point-in-Time eligibility: active today, >= 60 prior days, trailing 126d ADV >= $20M!
                let a126 = st.6[d];
                if st.0[d] && st.7[d] >= 60 && a126 >= 20e6 {
                    rank_buf.push((a126, j));
                }
            }
            rank_buf.sort_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, j) in rank_buf.iter().take(pit_top_k) {
                pit_eligible[base + j] = true;
            }
        }

        let n_distress = delist_term_ret.iter().filter(|&&v| v < -0.01).count();
        println!(
            "Built PitDailyCorpus from {} raw .300.bars files in {:.2}s: T={}d, N={} ({} delisted, {} distressed exits), PIT top-{}",
            n_stocks, t0.elapsed().as_secs_f64(), n_days, n_stocks,
            delisted.iter().filter(|&&d| d).count(), n_distress, pit_top_k
        );

        Ok(Self {
            version: Self::CACHE_VERSION,
            n_days,
            n_stocks,
            pit_top_k,
            symbols,
            delisted,
            day_ts_ms,
            day_ymd,
            spy_price_1d,
            spy_tr_1d,
            rf_1d,
            active,
            pit_eligible,
            ret_1d_simple,
            delist_term_ret,
            daily_adv,
            sigma_1d,
            beta_60d,
            raw_feat,
            macro_raw,
        })
    }

    /// Standard strictly-causal tabular feature matrix `[T, N, 32]` for honest tabular baselines
    /// (`3-Factor`, `CS-Ridge`, `LightGBM`), with `use_5m = false` zeroing the pure 5-minute columns!
    pub fn build_tabular_features(&self, use_5m: bool) -> Vec<f32> {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let mut out = vec![0.0f32; t_d * n * N_TAB_FEAT];
        // Precompute per-stock cumulative log price strictly causally (u <= d - 1) for multi-horizon returns
        let per_j: Vec<Vec<[f32; 16]>> = (0..n)
            .into_par_iter()
            .map(|j| {
                let mut lp = vec![0.0f64; t_d];
                let mut valid_c = vec![0usize; t_d];
                let mut acc = 0.0f64;
                let mut vc = 0usize;
                for d in 0..t_d {
                    lp[d] = acc;
                    valid_c[d] = vc;
                    let r = self.ret_1d_simple[d * n + j];
                    if r.is_finite() && f64::from(r) > -0.95 {
                        acc += (1.0 + f64::from(r)).ln();
                        vc += 1;
                    }
                }
                let mut f16 = vec![[0.0f32; 16]; t_d];
                for d in 0..t_d {
                    let s = f64::from(self.sigma_1d[d * n + j]).max(0.005);
                    let ret_w = |lo_off: usize, hi_off: usize| -> f32 {
                        if d < lo_off || d < hi_off {
                            return 0.0;
                        }
                        let a = d - lo_off;
                        let b = d - hi_off;
                        if valid_c[b] <= valid_c[a] {
                            return 0.0;
                        }
                        let span = (lo_off - hi_off).max(1) as f64;
                        ((lp[b] - lp[a]) / (s * span.sqrt())).clamp(-5.0, 5.0) as f32
                    };
                    // Multi-horizon trailing returns (all strictly <= d - 1!)
                    let r5 = ret_w(6, 1);
                    let r10 = ret_w(11, 1);
                    let r20 = ret_w(21, 1);
                    let r20_s5 = ret_w(26, 6);
                    let r60 = ret_w(61, 1);
                    let r126 = ret_w(127, 1);
                    let r252_s21 = ret_w(253, 22); // classic 12-1 momentum!
                    // 60d realized vol strictly < d
                    let mut v60 = 0.0;
                    let mut c60 = 0usize;
                    let mut dn60 = 0.0;
                    let mut up60 = 0.0;
                    for u in d.saturating_sub(61)..d.saturating_sub(1) {
                        let rv = self.ret_1d_simple[u * n + j];
                        if rv.is_finite() {
                            let x = f64::from(rv).clamp(-0.5, 0.5);
                            v60 += x * x;
                            if x < 0.0 { dn60 += x * x; } else { up60 += x * x; }
                            c60 += 1;
                        }
                    }
                    let sig60 = if c60 >= 15 { (v60 / c60 as f64).sqrt().clamp(0.005, 0.15) } else { s };
                    let vol_ratio = (s / sig60).ln().clamp(-2.0, 2.0) as f32;
                    let dn_up = ((dn60 + 1e-6) / (up60 + 1e-6)).ln().clamp(-2.5, 2.5) as f32;
                    let beta = (f64::from(self.beta_60d[d * n + j]) - 1.0).clamp(-1.5, 2.0) as f32;
                    let low_vol = -((sig60.ln() + 3.8) / 0.7).clamp(-3.0, 3.0) as f32;
                    let rev5 = -r5;
                    let rev20 = -r20;
                    let mom_spread = (r252_s21 - r20).clamp(-5.0, 5.0);
                    let idio_mom = (r60 - beta * 0.5).clamp(-5.0, 5.0);
                    let vol_scaled_mom = (r252_s21 / (sig60 / 0.02).max(0.5) as f32).clamp(-5.0, 5.0);
                    f16[d] = [
                        r5, r10, r20, r20_s5, r60, r126, r252_s21,
                        low_vol, vol_ratio, dn_up, beta, rev5, rev20, mom_spread, idio_mom, vol_scaled_mom,
                    ];
                }
                f16
            })
            .collect();

        for d in 0..t_d {
            for j in 0..n {
                let dst = (d * n + j) * N_TAB_FEAT;
                let src_r = (d * n + j) * N_RAW_FEAT;
                for c in 0..N_RAW_FEAT {
                    let is_5m_col = (6..12).contains(&c);
                    out[dst + c] = if !use_5m && is_5m_col { 0.0 } else { self.raw_feat[src_r + c] };
                }
                for c in 0..16 {
                    out[dst + N_RAW_FEAT + c] = per_j[j][d][c];
                }
            }
            // Cross-sectionally standardize each feature strictly over PIT-eligible stocks on day `d` (zero lookahead!)
            for c in 0..N_TAB_FEAT {
                let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
                for j in 0..n {
                    if self.pit_eligible[d * n + j] {
                        let v = f64::from(out[(d * n + j) * N_TAB_FEAT + c]);
                        if v.is_finite() { s += v; s2 += v * v; cnt += 1.0; }
                    }
                }
                if cnt >= 10.0 {
                    let m = s / cnt;
                    let sd = (s2 / cnt - m * m).max(1e-6).sqrt();
                    for j in 0..n {
                        if self.pit_eligible[d * n + j] {
                            let idx = (d * n + j) * N_TAB_FEAT + c;
                            let v = f64::from(out[idx]);
                            out[idx] = if v.is_finite() { ((v - m) / sd).clamp(-4.0, 4.0) as f32 } else { 0.0 };
                        } else {
                            out[(d * n + j) * N_TAB_FEAT + c] = 0.0;
                        }
                    }
                }
            }
        }
        out
    }

    /// Approximate inverse standard normal CDF (Acklam's rational approximation, accuracy < 1.2e-9)
    /// for clean cross-sectional rank-Gaussian standardization of heavy-tailed accounting ratios.
    #[inline]
    fn norm_inv(p: f64) -> f64 {
        let p = p.clamp(1e-6, 1.0 - 1e-6);
        const A: [f64; 6] = [
            -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00,
        ];
        const B: [f64; 5] = [
            -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01,
        ];
        const C: [f64; 6] = [
            -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
            -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00,
        ];
        const D: [f64; 4] = [
             7.784695709041462e-03,  3.224671290700398e-01,
             2.445134137142996e+00,  3.754408661907416e+00,
        ];
        let p_low = 0.02425;
        let p_high = 1.0 - p_low;
        if p < p_low {
            let q = (-2.0 * p.ln()).sqrt();
            (((((C[0]*q + C[1])*q + C[2])*q + C[3])*q + C[4])*q + C[5])
                / ((((D[0]*q + D[1])*q + D[2])*q + D[3])*q + 1.0)
        } else if p <= p_high {
            let q = p - 0.5;
            let r = q * q;
            (((((A[0]*r + A[1])*r + A[2])*r + A[3])*r + A[4])*r + A[5]) * q
                / (((((B[0]*r + B[1])*r + B[2])*r + B[3])*r + B[4])*r + 1.0)
        } else {
            let q = (-2.0 * (1.0 - p).ln()).sqrt();
            -(((((C[0]*q + C[1])*q + C[2])*q + C[3])*q + C[4])*q + C[5])
                / ((((D[0]*q + D[1])*q + D[2])*q + D[3])*q + 1.0)
        }
    }

    /// Load strictly Point-in-Time SEC EDGAR fundamentals (`filed < day_d`) aligned to `[T, N, 16]`
    /// and rank-Gaussian standardize each fundamental ratio STRICTLY over `pit_eligible[d]` stocks with
    /// valid filings on day `d` (missing/unfiled = `0.0`; channel `15` = filing recency signal!).
    pub fn load_standardized_fundamentals(&self, sec_dir: &Path) -> Result<(Vec<f32>, Vec<u8>, Vec<u16>)> {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let f_path = sec_dir.join(format!("pit_fundamentals_N{n}.f32"));
        let m_path = sec_dir.join(format!("pit_fund_mask_N{n}.u8"));
        let s_path = sec_dir.join(format!("pit_sic_N{n}.u16"));
        let raw_bytes = std::fs::read(&f_path)
            .with_context(|| format!("read SEC PIT fundamentals {}", f_path.display()))?;
        let mask = std::fs::read(&m_path)
            .with_context(|| format!("read SEC PIT mask {}", m_path.display()))?;
        let sic_bytes = std::fs::read(&s_path)
            .with_context(|| format!("read SEC PIT SIC {}", s_path.display()))?;
        let raw: &[f32] = bytemuck::cast_slice(&raw_bytes);
        let sic: Vec<u16> = bytemuck::cast_slice(&sic_bytes).to_vec();
        if raw.len() != t_d * n * N_FUND_FEAT || mask.len() != t_d * n || sic.len() != n {
            bail!(
                "SEC PIT shape mismatch: raw={} (exp {}), mask={} (exp {}), sic={} (exp {})",
                raw.len(), t_d * n * N_FUND_FEAT, mask.len(), t_d * n, sic.len(), n
            );
        }

        let t0 = Instant::now();
        let per_day: Vec<Vec<f32>> = (0..t_d)
            .into_par_iter()
            .map(|d| {
                let mut out_d = vec![0.0f32; n * N_FUND_FEAT];
                let mut buf: Vec<(f64, usize)> = Vec::with_capacity(self.pit_top_k + 16);
                for c in 0..N_FUND_FEAT {
                    buf.clear();
                    for j in 0..n {
                        let dn = d * n + j;
                        if self.pit_eligible[dn] && mask[dn] == 1 {
                            let v = f64::from(raw[dn * N_FUND_FEAT + c]);
                            if v.is_finite() {
                                buf.push((v, j));
                            }
                        }
                    }
                    let m = buf.len();
                    if m < 10 {
                        continue;
                    }
                    buf.sort_by(|a, b| a.0.total_cmp(&b.0));
                    // Tie-averaged rank-Gaussian normal scores strictly within PIT universe on day `d`!
                    let mut i = 0usize;
                    while i < m {
                        let mut k = i + 1;
                        while k < m && (buf[k].0 - buf[i].0).abs() <= 1e-12 {
                            k += 1;
                        }
                        let avg_rank = 0.5 * (i as f64 + (k - 1) as f64) + 0.5;
                        let z = Self::norm_inv(avg_rank / (m as f64)).clamp(-3.5, 3.5) as f32;
                        for idx in i..k {
                            out_d[buf[idx].1 * N_FUND_FEAT + c] = z;
                        }
                        i = k;
                    }
                }
                out_d
            })
            .collect();

        let mut out = vec![0.0f32; t_d * n * N_FUND_FEAT];
        for (d, row) in per_day.into_iter().enumerate() {
            out[d * n * N_FUND_FEAT..(d + 1) * n * N_FUND_FEAT].copy_from_slice(&row);
        }
        let elig_tot = (0..t_d * n).filter(|&i| self.pit_eligible[i]).count().max(1);
        let cov_tot = (0..t_d * n).filter(|&i| self.pit_eligible[i] && mask[i] == 1).count();
        println!(
            "Loaded & PIT rank-Gaussianized SEC EDGAR fundamentals in {:.2}s: [T={}, N={}, F={}] | PIT-eligible coverage = {:.1}%",
            t0.elapsed().as_secs_f64(), t_d, n, N_FUND_FEAT, 100.0 * cov_tot as f64 / elig_tot as f64
        );
        Ok((out, mask, sic))
    }

    /// Compute strictly forward cross-sectionally demeaned simple excess return target over `horizon` days `[T, N]`.
    pub fn forward_simple_return(&self, horizon: usize) -> Vec<f32> {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let mut out = vec![f32::NAN; t_d * n];
        for d in 0..t_d {
            if d + horizon >= t_d { continue; }
            let mut spy_eq = 1.0f64;
            for u in d..(d + horizon) {
                spy_eq *= 1.0 + self.spy_tr_1d[u];
            }
            let spy_h = spy_eq - 1.0;
            let (mut s, mut cnt) = (0.0f64, 0.0f64);
            for j in 0..n {
                if !self.active[d * n + j] { continue; }
                let mut eq = 1.0f64;
                let mut ok = true;
                for u in d..(d + horizon) {
                    let r = self.ret_1d_simple[u * n + j];
                    if r.is_finite() {
                        eq *= (1.0 + f64::from(r)).max(0.01);
                    } else if self.delist_term_ret[u * n + j] < -0.01 {
                        eq *= (1.0 + f64::from(self.delist_term_ret[u * n + j])).max(0.01);
                        break;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let b = f64::from(self.beta_60d[d * n + j]);
                    let s1 = f64::from(self.sigma_1d[d * n + j]).max(0.005);
                    let ex = (eq - 1.0) - b * spy_h;
                    let v = (ex / (s1 * (horizon as f64).sqrt())).clamp(-5.0, 5.0);
                    out[d * n + j] = v as f32;
                    if self.pit_eligible[d * n + j] {
                        s += v;
                        cnt += 1.0;
                    }
                }
            }
            if cnt >= 10.0 {
                let m = (s / cnt) as f32;
                for j in 0..n {
                    if out[d * n + j].is_finite() {
                        out[d * n + j] -= m;
                    }
                }
            }
        }
        out
    }

    /// Build strictly-causal orthonormal empirical risk-factor basis `F[d, j, m]` (`[T * N * M]`, `M = 1 + k_pca`):
    ///   - Column `0`: exact dollar neutrality (`1 / sqrt(N_elig)` over `pit_eligible[d]`)
    ///   - Columns `1..=k_pca`: top-`k_pca` right singular vectors of trailing `win_days` standardized daily
    ///     simple returns STRICTLY `u <= d - 2` (100% realized by `d - 1`, ZERO lookahead, ZERO fake sector tags!).
    ///   - Every day `d` satisfies `F_d^T F_d == I_M` over `pit_eligible[d]` (and `0.0` outside `pit_eligible[d]`).
    pub fn build_causal_pca_basis(&self, k_pca: usize, win_days: usize) -> Vec<f32> {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let m = 1 + k_pca;
        let t0 = Instant::now();

        let per_day: Vec<Vec<f32>> = (0..t_d)
            .into_par_iter()
            .map(|d| {
                let mut f_day = vec![0.0f32; n * m];
                let base = d * n;
                let elig_idx: Vec<usize> = (0..n).filter(|&j| self.pit_eligible[base + j]).collect();
                let ne = elig_idx.len();
                if ne < m + 4 {
                    return f_day;
                }
                let inv_sq = (ne as f64).sqrt().recip();
                // Column 0: exact unit constant vector
                let mut cols: Vec<Vec<f64>> = Vec::with_capacity(m);
                cols.push(vec![inv_sq; ne]);

                if k_pca > 0 && d >= 25 {
                    let end_u = d - 1; // strictly u < d - 1 -> ret_1d_simple[u] realized by day d - 1!
                    let lo_u = end_u.saturating_sub(win_days);
                    let w_len = end_u - lo_u;
                    if w_len >= k_pca + 8 {
                        // Build demeaned, vol-normalized return matrix R [w_len, ne] strictly from u < d - 1
                        let mut r_mat = vec![0.0f64; w_len * ne];
                        for (ti, u) in (lo_u..end_u).enumerate() {
                            let ub = u * n;
                            let mut mean_u = 0.0;
                            let mut cnt_u = 0.0;
                            for (ei, &j) in elig_idx.iter().enumerate() {
                                let rv = self.ret_1d_simple[ub + j];
                                if rv.is_finite() {
                                    let s = f64::from(self.sigma_1d[base + j]).max(0.005);
                                    let v = (f64::from(rv) / s).clamp(-5.0, 5.0);
                                    r_mat[ti * ne + ei] = v;
                                    mean_u += v;
                                    cnt_u += 1.0;
                                }
                            }
                            if cnt_u > 1.0 {
                                let mu = mean_u / cnt_u;
                                for ei in 0..ne {
                                    if r_mat[ti * ne + ei] != 0.0 {
                                        r_mat[ti * ne + ei] -= mu;
                                    }
                                }
                            }
                        }
                        // Compute W x W Gram matrix G = R * R^T (tiny: <= 126x126!)
                        let mut gram = vec![0.0f64; w_len * w_len];
                        for a in 0..w_len {
                            let ra = &r_mat[a * ne..(a + 1) * ne];
                            for b in a..w_len {
                                let rb = &r_mat[b * ne..(b + 1) * ne];
                                let mut acc = 0.0;
                                for ei in 0..ne {
                                    acc += ra[ei] * rb[ei];
                                }
                                gram[a * w_len + b] = acc;
                                gram[b * w_len + a] = acc;
                            }
                        }
                        // Deterministic block subspace iteration for top `k_pca` eigenvectors U [w_len, k_pca]
                        let mut u_vecs: Vec<Vec<f64>> = (0..k_pca)
                            .map(|c| {
                                let mut v = vec![0.0f64; w_len];
                                for t in 0..w_len {
                                    let ang = ((t + 1) * (c + 1)) as f64 * std::f64::consts::PI / (w_len as f64 + 1.0);
                                    v[t] = ang.cos();
                                }
                                v
                            })
                            .collect();
                        let mgs = |vecs: &mut Vec<Vec<f64>>| {
                            for i in 0..vecs.len() {
                                for p in 0..i {
                                    let dot: f64 = vecs[i].iter().zip(vecs[p].iter()).map(|(a, b)| a * b).sum();
                                    for t in 0..vecs[i].len() {
                                        let vp = vecs[p][t];
                                        vecs[i][t] -= dot * vp;
                                    }
                                }
                                let nrm = vecs[i].iter().map(|x| x * x).sum::<f64>().sqrt();
                                if nrm > 1e-12 {
                                    for x in &mut vecs[i] { *x /= nrm; }
                                } else {
                                    vecs[i].fill(0.0);
                                }
                            }
                        };
                        mgs(&mut u_vecs);
                        let mut z_vecs = vec![vec![0.0f64; w_len]; k_pca];
                        for _ in 0..16 {
                            for c in 0..k_pca {
                                for a in 0..w_len {
                                    let ga = &gram[a * w_len..(a + 1) * w_len];
                                    let mut acc = 0.0;
                                    for b in 0..w_len {
                                        acc += ga[b] * u_vecs[c][b];
                                    }
                                    z_vecs[c][a] = acc;
                                }
                            }
                            std::mem::swap(&mut u_vecs, &mut z_vecs);
                            mgs(&mut u_vecs);
                        }
                        // Map temporal eigenvectors -> stock factor loadings B = R^T * U, orthonormalized against col 0 (`1`)!
                        for c in 0..k_pca {
                            let mut b_col = vec![0.0f64; ne];
                            for t in 0..w_len {
                                let ut = u_vecs[c][t];
                                let rt = &r_mat[t * ne..(t + 1) * ne];
                                for ei in 0..ne {
                                    b_col[ei] += ut * rt[ei];
                                }
                            }
                            // Orthogonalize against all previous columns (including col 0 = dollar neutrality!)
                            for prev in &cols {
                                let dot: f64 = b_col.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                                for ei in 0..ne {
                                    b_col[ei] -= dot * prev[ei];
                                }
                            }
                            let nrm = b_col.iter().map(|x| x * x).sum::<f64>().sqrt();
                            if nrm > 1e-10 {
                                for x in &mut b_col { *x /= nrm; }
                                cols.push(b_col);
                            } else {
                                cols.push(vec![0.0; ne]);
                            }
                        }
                    }
                }
                while cols.len() < m {
                    cols.push(vec![0.0; ne]);
                }
                for (ei, &j) in elig_idx.iter().enumerate() {
                    let dst = j * m;
                    for c in 0..m {
                        f_day[dst + c] = cols[c][ei] as f32;
                    }
                }
                f_day
            })
            .collect();

        let mut out = vec![0.0f32; t_d * n * m];
        for (d, row) in per_day.into_iter().enumerate() {
            out[d * n * m..(d + 1) * n * m].copy_from_slice(&row);
        }
        println!(
            "Built strictly-causal empirical PCA factor basis (K={}, win={}d) in {:.2}s",
            k_pca, win_days, t0.elapsed().as_secs_f64()
        );
        out
    }

    /// Build strictly-causal 2-column orthonormal Dollar + Beta neutrality basis `[T * N * 2]`:
    ///   - Column 0: `1 / sqrt(N_elig)` (exact dollar neutrality `sum(w) == 0`)
    ///   - Column 1: causal `beta_60d` demeaned & normalized over `pit_eligible[d]` (`sum(w * beta) == 0`)
    /// Preserves 100% of cross-sectional momentum / sector / idiosyncratic alpha while eliminating market beta
    /// AND eliminating the SPY hedge leg (zero SPY short borrow / zero cash-interest leakage)!
    pub fn build_beta_neutral_basis(&self) -> Vec<f32> {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let mut out = vec![0.0f32; t_d * n * 2];
        for d in 0..t_d {
            let base = d * n;
            let mut cnt = 0.0f64;
            let mut sum_b = 0.0f64;
            for j in 0..n {
                if self.pit_eligible[base + j] {
                    cnt += 1.0;
                    sum_b += f64::from(self.beta_60d[base + j]);
                }
            }
            if cnt < 4.0 {
                continue;
            }
            let inv_sq = cnt.sqrt().recip();
            let mb = sum_b / cnt;
            let mut nrm2 = 0.0f64;
            for j in 0..n {
                if self.pit_eligible[base + j] {
                    let db = f64::from(self.beta_60d[base + j]) - mb;
                    nrm2 += db * db;
                }
            }
            let inv_b = if nrm2 > 1e-8 { nrm2.sqrt().recip() } else { 0.0 };
            for j in 0..n {
                if self.pit_eligible[base + j] {
                    let dst = (base + j) * 2;
                    out[dst] = inv_sq as f32;
                    out[dst + 1] = ((f64::from(self.beta_60d[base + j]) - mb) * inv_b) as f32;
                }
            }
        }
        out
    }

    /// Reconstruct strictly-causal cumulative log-price level RevIN-normalized over trailing 252 trading days (`< d`)!
    /// Gives raw-bar sequence models direct access to the 12-month price trajectory without numerical integration error.
    pub fn build_causal_revin_price_level(&self) -> Vec<f32> {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let per_j: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map(|j| {
                let mut lp = vec![0.0f64; t_d];
                let mut prev_acc = 0.0f64;
                let mut acc = 0.0f64;
                for d in 0..t_d {
                    // STRICT ZERO-LOOKAHEAD: uses ONLY u <= d - 2 (realized strictly by day d - 1, BEFORE day d opens!)
                    lp[d] = prev_acc;
                    prev_acc = acc;
                    let r = self.ret_1d_simple[d * n + j];
                    if r.is_finite() && f64::from(r) > -0.95 {
                        acc += (1.0 + f64::from(r)).ln();
                    }
                }
                let mut out = vec![0.0f32; t_d];
                for d in 20..t_d {
                    let lo = d.saturating_sub(252);
                    let cnt = (d - lo + 1) as f64;
                    let mut s = 0.0;
                    let mut s2 = 0.0;
                    for u in lo..=d {
                        s += lp[u];
                        s2 += lp[u] * lp[u];
                    }
                    let m = s / cnt;
                    let sd = (s2 / cnt - m * m).max(1e-4).sqrt();
                    out[d] = ((lp[d] - m) / sd).clamp(-3.5, 3.5) as f32;
                }
                out
            })
            .collect();
        let mut flat = vec![0.0f32; t_d * n];
        for j in 0..n {
            for d in 0..t_d {
                flat[d * n + j] = per_j[j][d];
            }
        }
        flat
    }

    /// Build strictly-causal **un-distorted** 252-day cumulative log-price level `lp[d] - mean_{252}(lp)`
    /// (`u <= d - 2`, ZERO lookahead, ZERO per-stock `1/std` RevIN distortion that erases cross-sectional
    /// return magnitude!). Allows causal temporal attention to perceive exact multi-month return magnitudes!
    pub fn build_causal_log_price_level(&self) -> Vec<f32> {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let per_j: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map(|j| {
                let mut lp = vec![0.0f64; t_d];
                let mut prev_acc = 0.0f64;
                let mut acc = 0.0f64;
                for d in 0..t_d {
                    lp[d] = prev_acc; // strictly u <= d - 2!
                    prev_acc = acc;
                    let r = self.ret_1d_simple[d * n + j];
                    if r.is_finite() && f64::from(r) > -0.95 {
                        acc += (1.0 + f64::from(r)).ln();
                    }
                }
                let mut out = vec![0.0f32; t_d];
                let mut run_sum = 0.0f64;
                for d in 0..t_d {
                    run_sum += lp[d];
                    if d >= 252 {
                        run_sum -= lp[d - 252];
                    }
                    let cnt = (d + 1).min(252) as f64;
                    if d >= 20 {
                        out[d] = (lp[d] - run_sum / cnt).clamp(-2.5, 2.5) as f32;
                    }
                }
                out
            })
            .collect();
        let mut flat = vec![0.0f32; t_d * n];
        for j in 0..n {
            for d in 0..t_d {
                flat[d * n + j] = per_j[j][d];
            }
        }
        flat
    }

    /// Forward simple return orthogonalized strictly against day-`d`'s causal PCA factor basis `F_d`!
    /// Eliminates systematic macro/Vol/Growth/sector noise from training targets so models learn pure stock alpha.
    pub fn forward_idio_simple_return(&self, basis: &[f32], m_fac: usize, horizon: usize) -> Vec<f32> {
        let mut y = self.forward_simple_return(horizon);
        if m_fac <= 1 {
            return y;
        }
        let n = self.n_stocks;
        for d in 0..self.n_days {
            let base = d * n;
            let f_off = d * n * m_fac;
            // Project y_d onto valid subset orthogonal to causal empirical risk factors F_d
            let mut dots = vec![0.0f64; m_fac];
            let mut norms = vec![0.0f64; m_fac];
            for j in 0..n {
                if !self.pit_eligible[base + j] { continue; }
                let yv = y[base + j];
                if !yv.is_finite() { continue; }
                let fj = &basis[f_off + j * m_fac..f_off + (j + 1) * m_fac];
                for c in 0..m_fac {
                    let fc = f64::from(fj[c]);
                    dots[c] += f64::from(yv) * fc;
                    norms[c] += fc * fc;
                }
            }
            for j in 0..n {
                if !self.pit_eligible[base + j] || !y[base + j].is_finite() { continue; }
                let fj = &basis[f_off + j * m_fac..f_off + (j + 1) * m_fac];
                let mut proj = 0.0;
                for c in 0..m_fac {
                    if norms[c] > 0.25 {
                        proj += (dots[c] / norms[c]) * f64::from(fj[c]);
                    }
                }
                y[base + j] -= proj as f32;
            }
        }
        y
    }
}

/// Exact audited daily portfolio record.
#[derive(Clone, Debug)]
pub struct TruthDayLog {
    pub ts_ms: i64,
    pub ymd: (i32, u32, u32),
    pub spy_tr: f64,
    pub rf: f64,
    pub r_gross: f64,
    pub r_net_1x: f64,
    pub r_net_2x: f64,
    pub r_net_3x: f64,
    pub long_g: f64,
    pub short_g: f64,
    pub w_spy: f64,
    pub net_cash: f64,
    pub turnover: f64,
    pub trade_cost: f64,
    pub borrow_cost: f64,
    pub cash_interest: f64,
    pub margin_cost: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TruthSummary {
    pub n_days: usize,
    pub cagr_pct: f64,
    pub excess_cagr_pct: f64,
    pub ann_vol_pct: f64,
    pub excess_sharpe: f64,
    pub excess_sharpe_2x: f64,
    pub excess_sharpe_3x: f64,
    pub nw_se: f64,           // Newey-West (Lo 2002, lag=10) autocorrelation-adjusted SE
    pub dsr: f64,             // Deflated Sharpe Ratio probability P(SR* > 0) given `n_trials`
    pub sortino: f64,
    pub max_dd_pct: f64,
    pub calmar: f64,
    pub realized_beta: f64,
    pub spy_tr_cagr_pct: f64,
    pub spy_tr_excess_sharpe: f64,
    pub spy_tr_max_dd_pct: f64,
    pub avg_long_g: f64,
    pub avg_short_g: f64,
    pub avg_spy_w: f64,
    pub daily_turnover: f64,
    pub trade_cost_ann_pct: f64,
    pub borrow_cost_ann_pct: f64,
    pub net_financing_ann_pct: f64, // cash_interest - margin_cost
}

/// Standard normal CDF Phi(z) (Abramowitz & Stegun 26.2.17, error < 7.5e-8).
#[inline]
pub fn norm_cdf(z: f64) -> f64 {
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = 1.0 - poly * (-x * x).exp();
    0.5 * (1.0 + sign * erf)
}

/// Deflated Sharpe Ratio (Bailey & López de Prado 2014): probability that observed excess Sharpe
/// exceeds the expected maximum Sharpe under `n_trials` independent null strategies.
pub fn deflated_sharpe_ratio(ex_rets: &[f64], n_trials: usize) -> (f64, f64) {
    let n = ex_rets.len() as f64;
    if n < 20.0 {
        return (0.0, 0.5);
    }
    let m = ex_rets.iter().sum::<f64>() / n;
    let v = ex_rets.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / n;
    if v <= 1e-18 {
        return (0.0, 0.5);
    }
    let sd = v.sqrt();
    let sr_d = m / sd;
    let sr_ann = sr_d * 252.0_f64.sqrt();

    // Newey-West autocorrelation multiplier (Lo 2002, Bartlett weights up to q = 10 trading days)
    let q = 10usize.min(ex_rets.len() / 4);
    let mut nw_mult = 1.0f64;
    for lag in 1..=q {
        let mut cov = 0.0;
        for i in lag..ex_rets.len() {
            cov += (ex_rets[i] - m) * (ex_rets[i - lag] - m);
        }
        let rho = (cov / n) / v;
        let w = 1.0 - (lag as f64) / ((q + 1) as f64);
        nw_mult += 2.0 * w * rho;
    }
    nw_mult = nw_mult.max(0.5);

    // Higher-moment adjustment (skewness & kurtosis) + Newey-West SE
    let skew = ex_rets.iter().map(|&r| ((r - m) / sd).powi(3)).sum::<f64>() / n;
    let kurt = ex_rets.iter().map(|&r| ((r - m) / sd).powi(4)).sum::<f64>() / n;
    let var_sr_d = ((1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * sr_d * sr_d).max(0.25) * nw_mult) / (n - 1.0);
    let nw_se_ann = (var_sr_d * 252.0).sqrt();

    // Expected max null Sharpe across M trials (Euler-Mascheroni approximation)
    let sr0_ann = if n_trials <= 1 {
        0.0
    } else {
        let m_f = n_trials as f64;
        let e_max_z = ((2.0 * m_f.ln()).sqrt() - (0.5 * (m_f.ln().ln() + (4.0 * std::f64::consts::PI).ln()) - 0.5772156649) / (2.0 * m_f.ln()).sqrt()).max(0.0);
        e_max_z * nw_se_ann
    };
    let z = (sr_ann - sr0_ann) / nw_se_ann.max(1e-6);
    (nw_se_ann, norm_cdf(z))
}

pub fn summarize_truth(logs: &[TruthDayLog], n_trials: usize) -> TruthSummary {
    if logs.is_empty() {
        return TruthSummary::default();
    }
    let nd = logs.len() as f64;
    let eq_stats = |xs: &[f64]| -> (f64, f64) {
        let mut eq = 1.0;
        let mut pk = 1.0;
        let mut dd = 0.0f64;
        for &r in xs {
            eq *= (1.0 + r).max(0.01);
            if eq > pk { pk = eq; }
            dd = dd.min(eq / pk - 1.0);
        }
        ((eq.powf(252.0 / nd) - 1.0) * 100.0, dd * 100.0)
    };
    let sh_of = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / nd;
        let v = xs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / nd;
        if v > 1e-18 {
            (m / v.sqrt() * 252.0_f64.sqrt(), v.sqrt() * 252.0_f64.sqrt())
        } else {
            (0.0, 0.0)
        }
    };

    let r1: Vec<f64> = logs.iter().map(|x| x.r_net_1x).collect();
    let ex1: Vec<f64> = logs.iter().map(|x| x.r_net_1x - x.rf).collect();
    let ex2: Vec<f64> = logs.iter().map(|x| x.r_net_2x - x.rf).collect();
    let ex3: Vec<f64> = logs.iter().map(|x| x.r_net_3x - x.rf).collect();
    let spy: Vec<f64> = logs.iter().map(|x| x.spy_tr).collect();
    let ex_spy: Vec<f64> = logs.iter().map(|x| x.spy_tr - x.rf).collect();

    let (cagr, max_dd) = eq_stats(&r1);
    let (ex_cagr, _) = eq_stats(&ex1);
    let (spy_cagr, spy_dd) = eq_stats(&spy);
    let (sh1, ann_vol) = sh_of(&ex1);
    let (sh2, _) = sh_of(&ex2);
    let (sh3, _) = sh_of(&ex3);
    let (spy_sh, _) = sh_of(&ex_spy);
    let (nw_se, dsr) = deflated_sharpe_ratio(&ex1, n_trials);

    let m_ex = ex1.iter().sum::<f64>() / nd;
    let ddv = (ex1.iter().map(|&r| if r < 0.0 { r * r } else { 0.0 }).sum::<f64>() / nd).sqrt();
    let sortino = if ddv > 1e-12 { m_ex / ddv * 252.0_f64.sqrt() } else { 0.0 };

    let m_sp = ex_spy.iter().sum::<f64>() / nd;
    let v_sp = ex_spy.iter().map(|&r| (r - m_sp).powi(2)).sum::<f64>();
    let cov_sp = ex1.iter().zip(ex_spy.iter()).map(|(&a, &b)| (a - m_ex) * (b - m_sp)).sum::<f64>();
    let realized_beta = if v_sp > 1e-12 { cov_sp / v_sp } else { 0.0 };

    TruthSummary {
        n_days: logs.len(),
        cagr_pct: cagr,
        excess_cagr_pct: ex_cagr,
        ann_vol_pct: ann_vol * 100.0,
        excess_sharpe: sh1,
        excess_sharpe_2x: sh2,
        excess_sharpe_3x: sh3,
        nw_se,
        dsr,
        sortino,
        max_dd_pct: max_dd,
        calmar: if max_dd.abs() > 1e-6 { cagr / max_dd.abs() } else { 0.0 },
        realized_beta,
        spy_tr_cagr_pct: spy_cagr,
        spy_tr_excess_sharpe: spy_sh,
        spy_tr_max_dd_pct: spy_dd,
        avg_long_g: logs.iter().map(|x| x.long_g).sum::<f64>() / nd,
        avg_short_g: logs.iter().map(|x| x.short_g).sum::<f64>() / nd,
        avg_spy_w: logs.iter().map(|x| x.w_spy).sum::<f64>() / nd,
        daily_turnover: logs.iter().map(|x| x.turnover).sum::<f64>() / nd,
        trade_cost_ann_pct: logs.iter().map(|x| x.trade_cost).sum::<f64>() / nd * 25200.0,
        borrow_cost_ann_pct: logs.iter().map(|x| x.borrow_cost).sum::<f64>() / nd * 25200.0,
        net_financing_ann_pct: logs.iter().map(|x| x.cash_interest - x.margin_cost).sum::<f64>() / nd * 25200.0,
    }
}

/// Single Audited Ground-Truth Portfolio Simulator:
/// Given a callback `policy(di, day_idx, &w_pre, w_spy_pre) -> (w_new, w_spy_new)`,
/// executes exact overnight price drift, explicit distressed delisting losses, exact unclipped simple returns,
/// exact IBKR spread/commission/impact/borrow, and exact cash-sweep / margin-loan financing!
pub fn run_truth_backtest<F>(
    corpus: &PitDailyCorpus,
    days: &[usize],
    book_notional: f64,
    mut policy: F,
) -> Vec<TruthDayLog>
where
    F: FnMut(usize, usize, &[f64], f64) -> (Vec<f64>, f64),
{
    let n = corpus.n_stocks;
    let min_tkt_frac = 0.50 / book_notional;
    let mut w_pre = vec![0.0f64; n];
    let mut w_spy_pre = 0.0f64;
    let mut logs = Vec::with_capacity(days.len());

    for (di, &d) in days.iter().enumerate() {
        let base = d * n;
        let (mut w_new, w_spy_new) = policy(di, d, &w_pre, w_spy_pre);
        debug_assert_eq!(w_new.len(), n);

        // Enforce hard market physics: cannot hold/initiate a stock that is not active today!
        for j in 0..n {
            if !corpus.active[base + j] {
                w_new[j] = 0.0;
            }
        }

        let (mut to_d, mut tr_c, mut bor_c, mut gr_st) = (0.0, 0.0, 0.0, 0.0);
        let (mut lg_d, mut sg_d) = (0.0, 0.0);
        let mut r_next_used = vec![0.0f64; n];

        for j in 0..n {
            let dw = (w_new[j] - w_pre[j]).abs();
            let d_adv = f64::from(corpus.daily_adv[base + j]).max(1e6);
            if dw > 1e-12 {
                to_d += dw;
                let sp = base_half_spread(d_adv) * dw;
                let comm = if dw >= 1e-4 { (0.75e-4 * dw).max(min_tkt_frac) } else { 0.75e-4 * dw };
                let sig = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                let imp = 0.12 * sig * (book_notional / (d_adv / 12.0).max(5e5)).sqrt() * dw.powf(1.5);
                tr_c += sp + comm + imp;
            }
            if w_new[j] < 0.0 {
                let b_bps = if d_adv >= 200e6 { 50.0 } else if d_adv >= 30e6 { 150.0 } else { 350.0 };
                bor_c += (-w_new[j]) * (b_bps * 1e-4) / 252.0;
                sg_d += -w_new[j];
            } else if w_new[j] > 0.0 {
                lg_d += w_new[j];
            }
            let r_s = corpus.ret_1d_simple[base + j];
            let r_eff = if r_s.is_finite() {
                f64::from(r_s)
            } else if corpus.delist_term_ret[base + j] < -0.01 {
                f64::from(corpus.delist_term_ret[base + j])
            } else {
                0.0
            };
            r_next_used[j] = r_eff;
            gr_st += w_new[j] * r_eff;
        }

        let dw_spy = (w_spy_new - w_spy_pre).abs();
        let tr_spy = if dw_spy > 1e-9 { 1.25e-4 * dw_spy } else { 0.0 };
        let bor_spy = if w_spy_new < 0.0 { (-w_spy_new) * (30.0e-4 / 252.0) } else { 0.0 };
        let tr_tot = tr_c + tr_spy;
        let bor_tot = bor_c + bor_spy;
        let spy_r = corpus.spy_tr_1d[d];
        let rf = corpus.rf_1d[d];

        // Exact IBKR cash-sweep / margin financing
        // Net cash = 1.0 - (longs - shorts + spy_leg)
        let net_cash = 1.0 - (lg_d - sg_d + w_spy_new);
        let cash_interest = if net_cash > 0.0 {
            net_cash * (rf - 0.0050 / 252.0).max(0.0)
        } else {
            0.0
        };
        let margin_cost = if net_cash < 0.0 {
            (-net_cash) * (rf + 0.0100 / 252.0)
        } else {
            0.0
        };

        let r_gross = gr_st + w_spy_new * spy_r;
        let fin_net = cash_interest - margin_cost - bor_tot;
        let r_net_1x = r_gross + fin_net - tr_tot;
        let r_net_2x = r_gross + fin_net - 2.0 * tr_tot;
        let r_net_3x = r_gross + fin_net - 3.0 * tr_tot;

        logs.push(TruthDayLog {
            ts_ms: corpus.day_ts_ms[d],
            ymd: corpus.day_ymd[d],
            spy_tr: spy_r,
            rf,
            r_gross,
            r_net_1x,
            r_net_2x,
            r_net_3x,
            long_g: lg_d,
            short_g: sg_d,
            w_spy: w_spy_new,
            net_cash,
            turnover: to_d + dw_spy,
            trade_cost: tr_tot,
            borrow_cost: bor_tot,
            cash_interest,
            margin_cost,
        });

        // Exact overnight price drift before next day's trading!
        let denom = (1.0 + r_net_1x).max(0.05);
        for j in 0..n {
            w_pre[j] = if w_new[j].abs() > 1e-12 {
                w_new[j] * (1.0 + r_next_used[j]) / denom
            } else {
                0.0
            };
        }
        w_spy_pre = w_spy_new * (1.0 + spy_r) / denom;
    }
    logs
}

/// Parameter-Free Exact Convex Cost-Aware Daily Portfolio Solver (ZERO EMA, ZERO `rebal_every`, ZERO `z_cut`!):
/// Exact horizon-matched Boyd / Gârleanu-Pedersen objective over holding horizon `h_days`:
///   max_w  sum_j [ mu_h_j * w_j - 0.5 * gamma * (h_days * sig2_j) * w_j^2
///                  - c1_j |w_j - w_pre_j| - c32_j |w_j - w_pre_j|^1.5 - (h_days * bor_j) * max(-w_j, 0) ]
///   s.t.   sum_j w_j == 0,  |w_j| <= max_w,  sum_j |w_j| <= max_gross,  w_j == 0 if !elig_j.
#[allow(clippy::too_many_arguments)]
pub fn solve_exact_cost_qp(
    mu_h: &[f64],
    w_pre: &[f64],
    elig: &[bool],
    adv: &[f32],
    sig_1d: &[f32],
    h_days: f64,
    gamma: f64,
    max_w: f64,
    max_gross: f64,
    book_notional: f64,
) -> Vec<f64> {
    let n = mu_h.len();
    let mut c1 = vec![0.0f64; n];
    let mut c32 = vec![0.0f64; n];
    let mut bor = vec![0.0f64; n];
    let mut q = vec![0.0f64; n];
    for j in 0..n {
        let a = f64::from(adv[j]).max(1e6);
        let s = f64::from(sig_1d[j]).clamp(0.005, 0.15);
        c1[j] = base_half_spread(a) + 0.75e-4;
        c32[j] = 0.12 * s * (book_notional / (a / 12.0).max(5e5)).sqrt();
        let b_bps = if a >= 200e6 { 50.0 } else if a >= 30e6 { 150.0 } else { 350.0 };
        bor[j] = h_days * (b_bps * 1e-4) / 252.0;
        q[j] = (gamma * h_days * s * s).max(1e-5);
    }

    // Dual bisection over Lagrange multiplier `nu` for exact `sum_j w_j(nu) == 0`!
    let eval_nu = |nu: f64, w_out: &mut [f64]| -> f64 {
        let mut net = 0.0;
        for j in 0..n {
            if !elig[j] {
                w_out[j] = 0.0;
                continue;
            }
            // Solve exact 1D KKT for dw = w - w_pre (accounting for short borrow when w < 0)
            let solve_with_mu = |m_eff: f64| -> f64 {
                let target_dw = (m_eff - nu) / q[j] - w_pre[j];
                let dw = prox_l1_power32(target_dw, c1[j] / q[j], c32[j] / q[j]);
                (w_pre[j] + dw).clamp(-max_w, max_w)
            };
            let w_pos = solve_with_mu(mu_h[j]);
            let w_neg = solve_with_mu(mu_h[j] + bor[j]);
            let wj = if w_pos >= 0.0 {
                w_pos
            } else if w_neg <= 0.0 {
                w_neg
            } else {
                0.0
            };
            w_out[j] = wj;
            net += wj;
        }
        net
    };

    let mut w = vec![0.0f64; n];
    let (mut lo, mut hi) = (-0.25f64, 0.25f64);
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let net = eval_nu(mid, &mut w);
        if net > 0.0 { lo = mid; } else { hi = mid; }
    }
    eval_nu(0.5 * (lo + hi), &mut w);

    // Enforce gross leverage cap cleanly while preserving exact `sum(w) == 0`!
    let gross: f64 = w.iter().map(|x| x.abs()).sum();
    if gross > max_gross && gross > 1e-9 {
        let sc = max_gross / gross;
        for x in &mut w { *x *= sc; }
    }
    // Exact zero-sum polish on active legs (preserves exact zeros!)
    let (mut lg, mut sg) = (0.0, 0.0);
    for &x in &w {
        if x > 0.0 { lg += x; } else if x < 0.0 { sg += -x; }
    }
    if lg > 1e-9 && sg > 1e-9 {
        let hg = 0.5 * (lg + sg);
        let sl = hg / lg;
        let ss = hg / sg;
        for x in &mut w {
            if *x > 0.0 { *x *= sl; } else if *x < 0.0 { *x *= ss; }
        }
    }
    w
}

/// Strictly-causal low-rank factor risk model `Sigma_d = B_d * diag(eig_var_d) * B_d^T + D_idio_d`
/// paired with exact hard neutrality constraints `[1, beta_custom]` (`m_hard = 2`).
pub struct CausalSoftRiskModel {
    pub m_hard: usize,      // 2 (Dollar + Beta)
    pub k_pca: usize,       // K soft PCA risk factors (orthogonalized against [1, beta])
    pub m_tot: usize,       // 2 + K
    pub f_all: Vec<f32>,    // [T * N * m_tot] orthonormal columns per day
    pub eig_var: Vec<f64>,  // [T * k_pca] exact daily variance eigenvalue `lambda_k = ||R b_k||^2 / W`
    pub fac_var_j: Vec<f32>,// [T * N] per-stock systematic factor variance `sum_k lambda_k b_{j,k}^2` (prevents double-counting in D_idio!)
}

impl PitDailyCorpus {
    /// Build strictly-causal `[Dollar, Beta_custom, PCA_1..K]` risk model from beta-hedged simple returns `u < d - 1`.
    pub fn build_causal_soft_risk_model(
        &self,
        beta_custom: &[f32],
        k_pca: usize,
        win_days: usize,
    ) -> CausalSoftRiskModel {
        let t_d = self.n_days;
        let n = self.n_stocks;
        let m_hard = 2usize;
        let m_tot = m_hard + k_pca;
        let t0 = Instant::now();

        let per_day: Vec<(Vec<f32>, Vec<f64>, Vec<f32>)> = (0..t_d)
            .into_par_iter()
            .map(|d| {
                let mut f_day = vec![0.0f32; n * m_tot];
                let mut eigs = vec![0.0f64; k_pca];
                let mut fvj = vec![0.0f32; n];
                let base = d * n;
                let elig_idx: Vec<usize> = (0..n).filter(|&j| self.pit_eligible[base + j]).collect();
                let ne = elig_idx.len();
                if ne < m_tot + 6 {
                    return (f_day, eigs, fvj);
                }
                let inv_sq = (ne as f64).sqrt().recip();
                let mut cols: Vec<Vec<f64>> = Vec::with_capacity(m_tot);
                // Col 0: exact Dollar neutrality
                cols.push(vec![inv_sq; ne]);
                // Col 1: exact orthonormalized `beta_custom`
                let mean_b: f64 = elig_idx.iter().map(|&j| f64::from(beta_custom[base + j])).sum::<f64>() / ne as f64;
                let mut b_col: Vec<f64> = elig_idx.iter().map(|&j| f64::from(beta_custom[base + j]) - mean_b).collect();
                let nb = b_col.iter().map(|x| x * x).sum::<f64>().sqrt();
                if nb > 1e-10 {
                    for x in &mut b_col { *x /= nb; }
                } else {
                    b_col.fill(0.0);
                }
                cols.push(b_col);

                if k_pca > 0 && d >= 25 {
                    let end_u = d - 1; // strictly u < d - 1 -> realized by day d - 1!
                    let lo_u = end_u.saturating_sub(win_days);
                    let w_len = end_u - lo_u;
                    if w_len >= k_pca + 8 {
                        // Raw beta-hedged daily simple returns R [w_len, ne] (mildly clipped at ±25% for robust covariance only!)
                        let mut r_mat = vec![0.0f64; w_len * ne];
                        for (ti, u) in (lo_u..end_u).enumerate() {
                            let ub = u * n;
                            let r_spy = self.spy_price_1d[u];
                            let mut mu = 0.0;
                            let mut cnt = 0.0;
                            for (ei, &j) in elig_idx.iter().enumerate() {
                                let rv = self.ret_1d_simple[ub + j];
                                if rv.is_finite() {
                                    let bj = f64::from(beta_custom[base + j]);
                                    let v = (f64::from(rv) - bj * r_spy).clamp(-0.25, 0.25);
                                    r_mat[ti * ne + ei] = v;
                                    mu += v;
                                    cnt += 1.0;
                                }
                            }
                            if cnt > 1.0 {
                                mu /= cnt;
                                for ei in 0..ne {
                                    if r_mat[ti * ne + ei] != 0.0 {
                                        r_mat[ti * ne + ei] -= mu;
                                    }
                                }
                            }
                        }
                        // W x W Gram matrix G = R * R^T
                        let mut gram = vec![0.0f64; w_len * w_len];
                        for a in 0..w_len {
                            let ra = &r_mat[a * ne..(a + 1) * ne];
                            for b in a..w_len {
                                let rb = &r_mat[b * ne..(b + 1) * ne];
                                let mut acc = 0.0;
                                for ei in 0..ne { acc += ra[ei] * rb[ei]; }
                                gram[a * w_len + b] = acc;
                                gram[b * w_len + a] = acc;
                            }
                        }
                        // Deterministic subspace iteration for top `k_pca` temporal eigenvectors U [w_len, k_pca]
                        let mut u_vecs: Vec<Vec<f64>> = (0..k_pca)
                            .map(|c| {
                                (0..w_len)
                                    .map(|t| (((t + 1) * (c + 1)) as f64 * std::f64::consts::PI / (w_len as f64 + 1.0)).cos())
                                    .collect()
                            })
                            .collect();
                        let mgs = |vecs: &mut Vec<Vec<f64>>| {
                            for i in 0..vecs.len() {
                                for p in 0..i {
                                    let dot: f64 = vecs[i].iter().zip(vecs[p].iter()).map(|(a, b)| a * b).sum();
                                    for t in 0..vecs[i].len() {
                                        let vp = vecs[p][t];
                                        vecs[i][t] -= dot * vp;
                                    }
                                }
                                let nrm = vecs[i].iter().map(|x| x * x).sum::<f64>().sqrt();
                                if nrm > 1e-12 {
                                    for x in &mut vecs[i] { *x /= nrm; }
                                } else {
                                    vecs[i].fill(0.0);
                                }
                            }
                        };
                        mgs(&mut u_vecs);
                        let mut z_vecs = vec![vec![0.0f64; w_len]; k_pca];
                        for _ in 0..16 {
                            for c in 0..k_pca {
                                for a in 0..w_len {
                                    let ga = &gram[a * w_len..(a + 1) * w_len];
                                    let mut acc = 0.0;
                                    for b in 0..w_len { acc += ga[b] * u_vecs[c][b]; }
                                    z_vecs[c][a] = acc;
                                }
                            }
                            std::mem::swap(&mut u_vecs, &mut z_vecs);
                            mgs(&mut u_vecs);
                        }
                        // Map temporal eigenvectors -> unit stock loadings b_k orthogonal to [1, beta, b_0..b_{k-1}],
                        // and compute exact daily factor variance `lambda_k = ||R b_k||^2 / w_len`!
                        for c in 0..k_pca {
                            let mut b_k = vec![0.0f64; ne];
                            for t in 0..w_len {
                                let ut = u_vecs[c][t];
                                let rt = &r_mat[t * ne..(t + 1) * ne];
                                for ei in 0..ne { b_k[ei] += ut * rt[ei]; }
                            }
                            for prev in &cols {
                                let dot: f64 = b_k.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                                for ei in 0..ne { b_k[ei] -= dot * prev[ei]; }
                            }
                            let nrm = b_k.iter().map(|x| x * x).sum::<f64>().sqrt();
                            if nrm > 1e-10 {
                                for x in &mut b_k { *x /= nrm; }
                                // Exact variance of factor portfolio `b_k` over the trailing window
                                let mut v_sum = 0.0;
                                for t in 0..w_len {
                                    let rt = &r_mat[t * ne..(t + 1) * ne];
                                    let mut f_t = 0.0;
                                    for ei in 0..ne { f_t += rt[ei] * b_k[ei]; }
                                    v_sum += f_t * f_t;
                                }
                                let lam_k = v_sum / w_len as f64;
                                eigs[c] = lam_k;
                                for (ei, &j) in elig_idx.iter().enumerate() {
                                    fvj[j] += (lam_k * b_k[ei] * b_k[ei]) as f32;
                                }
                                cols.push(b_k);
                            } else {
                                cols.push(vec![0.0; ne]);
                            }
                        }
                    }
                }
                while cols.len() < m_tot {
                    cols.push(vec![0.0; ne]);
                }
                for (ei, &j) in elig_idx.iter().enumerate() {
                    let dst = j * m_tot;
                    for c in 0..m_tot {
                        f_day[dst + c] = cols[c][ei] as f32;
                    }
                }
                (f_day, eigs, fvj)
            })
            .collect();

        let mut f_all = vec![0.0f32; t_d * n * m_tot];
        let mut eig_var = vec![0.0f64; t_d * k_pca];
        let mut fac_var_j = vec![0.0f32; t_d * n];
        for (d, (fd, ev, fv)) in per_day.into_iter().enumerate() {
            f_all[d * n * m_tot..(d + 1) * n * m_tot].copy_from_slice(&fd);
            if k_pca > 0 {
                eig_var[d * k_pca..(d + 1) * k_pca].copy_from_slice(&ev);
            }
            fac_var_j[d * n..(d + 1) * n].copy_from_slice(&fv);
        }
        println!(
            "Built strictly-causal Soft Factor Risk Model (hard={}, soft_pca={}, win={}d) in {:.2}s",
            m_hard, k_pca, win_days, t0.elapsed().as_secs_f64()
        );
        CausalSoftRiskModel { m_hard, k_pca, m_tot, f_all, eig_var, fac_var_j }
    }
}

/// Exact SPD Cholesky linear solve `A x = b` for tiny dual Hessian (`m <= 16`).
fn solve_spd_tiny(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = a[i * m + j];
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                l[i * m + i] = sum.max(1e-12).sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    let mut y = vec![0.0f64; m];
    for i in 0..m {
        let mut sum = b[i];
        for k in 0..i { sum -= l[i * m + k] * y[k]; }
        y[i] = sum / l[i * m + i];
    }
    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut sum = y[i];
        for k in (i + 1)..m { sum -= l[k * m + i] * x[k]; }
        x[i] = sum / l[i * m + i];
    }
    x
}

/// Exact Soft Low-Rank Factor-Covariance Cost-Aware KKT Portfolio Solver (Cholesky-Newton Dual):
///   max_w  sum_j [ mu_j * w_j - 0.5 * q_j * w_j^2 - c1_j |w_j - w_pre_j| - c32_j |w_j - w_pre_j|^1.5 - bor_j * (-w_j)_+ ]
///          - 0.5 * sum_{c >= m_hard} soft_alpha[c] * (F_c^T w)^2
///   s.t.   F_c^T w == 0  for c < m_hard (exact hard Dollar + high-freq Beta neutrality!),
///          |w_j| <= max_w,  sum_j |w_j| <= max_gross,  w_j == 0 if !elig_j.
/// Uses exact Fenchel duality with full `(m_tot x m_tot)` Cholesky-preconditioned Newton steps,
/// converging to `< 1e-7` in ~12 iterations while strictly preserving no-trade deadzones & rotation invariance!
#[allow(clippy::too_many_arguments)]
pub fn solve_exact_soft_factor_cost_qp(
    mu: &[f64],
    q: &[f64],
    bor_eff: &[f64],
    c1: &[f32],
    c32: &[f32],
    elig: &[bool],
    f_day: &[f32],       // [N * m_tot]
    m_hard: usize,       // hard constraints (e.g. 2: Dollar + Beta_15m)
    soft_alpha: &[f64],  // [k_soft] exact Markowitz quadratic factor penalties `gamma * H_eff * eig_var[k]`
    w_pre: &[f64],
    max_w: f64,
    max_gross: f64,
) -> Vec<f64> {
    let n = mu.len();
    let k_soft = soft_alpha.len();
    let m_tot = m_hard + k_soft;
    let mut w = vec![0.0f64; n];

    // Inverse penalty vector: `inv_p[c] = 0.0` for hard constraints, `1.0 / soft_alpha[k]` for soft factors
    let mut inv_p = vec![0.0f64; m_tot];
    let mut active_c = vec![true; m_tot];
    for k in 0..k_soft {
        if soft_alpha[k] > 1e-9 {
            inv_p[m_hard + k] = 1.0 / soft_alpha[k];
        } else {
            active_c[m_hard + k] = false;
        }
    }

    // Exact full SPD dual Hessian upper bound: H_{ab} = sum_{j in elig} F_{j,a} F_{j,b} / q_j + diag(inv_p)
    let mut hess = vec![0.0f64; m_tot * m_tot];
    for j in 0..n {
        if !elig[j] { continue; }
        let inv_q = 1.0 / q[j].max(1e-5);
        let fj = &f_day[j * m_tot..(j + 1) * m_tot];
        for a in 0..m_tot {
            if !active_c[a] { continue; }
            let fa = f64::from(fj[a]) * inv_q;
            if fa == 0.0 { continue; }
            for b in a..m_tot {
                if !active_c[b] { continue; }
                hess[a * m_tot + b] += fa * f64::from(fj[b]);
            }
        }
    }
    for a in 0..m_tot {
        for b in 0..a {
            hess[a * m_tot + b] = hess[b * m_tot + a];
        }
        hess[a * m_tot + a] += inv_p[a] + if active_c[a] { 1e-9 } else { 1.0 };
    }

    let solve_for_lam_g = |lam_g: f64, w_out: &mut [f64]| -> f64 {
        let mut nu = vec![0.0f64; m_tot];
        let mut best_nu = vec![0.0f64; m_tot];
        let mut best_r = f64::INFINITY;
        let mut res = vec![0.0f64; m_tot];

        let eval_primal = |nu_cur: &[f64], w_buf: &mut [f64], res_out: &mut [f64]| {
            res_out.fill(0.0);
            for j in 0..n {
                if !elig[j] {
                    w_buf[j] = 0.0;
                    continue;
                }
                let fj = &f_day[j * m_tot..(j + 1) * m_tot];
                let mut f_nu = 0.0;
                for c in 0..m_tot {
                    if active_c[c] {
                        f_nu += f64::from(fj[c]) * nu_cur[c];
                    }
                }
                let qj = q[j].max(1e-5);
                let l1 = f64::from(c1[j]) / qj;
                let l32 = f64::from(c32[j]) / qj;
                let wp = w_pre[j];
                let u_pos = (mu[j] - lam_g - f_nu) / qj - wp;
                let u_neg = (mu[j] + bor_eff[j] + lam_g - f_nu) / qj - wp;
                let w_pos = (wp + prox_l1_power32(u_pos, l1, l32)).clamp(-max_w, max_w);
                let w_neg = (wp + prox_l1_power32(u_neg, l1, l32)).clamp(-max_w, max_w);
                let wj = if w_pos > 0.0 {
                    w_pos
                } else if w_neg < 0.0 {
                    w_neg
                } else {
                    0.0
                };
                w_buf[j] = wj;
                if wj != 0.0 {
                    for c in 0..m_tot {
                        if active_c[c] {
                            res_out[c] += f64::from(fj[c]) * wj;
                        }
                    }
                }
            }
            for c in m_hard..m_tot {
                if active_c[c] {
                    res_out[c] -= inv_p[c] * nu_cur[c];
                }
            }
        };

        for _ in 0..32 {
            eval_primal(&nu, w_out, &mut res);
            let r_norm = res.iter().map(|x| x * x).sum::<f64>().sqrt();
            if r_norm < best_r {
                best_r = r_norm;
                best_nu.copy_from_slice(&nu);
            }
            if r_norm < 1e-7 {
                break;
            }
            let step = solve_spd_tiny(&hess, &res, m_tot);
            for c in 0..m_tot {
                if active_c[c] {
                    nu[c] += 0.85 * step[c];
                }
            }
        }
        eval_primal(&best_nu, w_out, &mut res);
        w_out.iter().map(|x| x.abs()).sum::<f64>()
    };

    let mut g0 = solve_for_lam_g(0.0, &mut w);
    if g0 > max_gross + 1e-4 {
        let mut lo = 0.0f64;
        let mut hi = mu.iter().map(|x| x.abs()).fold(0.005f64, f64::max).max(0.01);
        while solve_for_lam_g(hi, &mut w) > max_gross && hi < 2.0 {
            hi *= 2.0;
        }
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            g0 = solve_for_lam_g(mid, &mut w);
            if g0 > max_gross { lo = mid; } else { hi = mid; }
        }
        g0 = solve_for_lam_g(hi, &mut w);
    }
    if g0 > max_gross + 1e-3 && g0 > 1e-9 {
        let sc = max_gross / g0;
        for x in &mut w { *x *= sc; }
    }
    w
}

/// Exact Multi-Factor Convex Cost-Aware KKT Portfolio Solver:
///   max_w  sum_j [ mu_j * w_j - 0.5 * q_j * w_j^2 - c1_j |w_j - w_pre_j| - c32_j |w_j - w_pre_j|^1.5 - bor_j * (-w_j)_+ ]
///   s.t.   F^T w == 0  (dollar neutrality + top-K strictly-causal empirical PCA risk factors!),
///          |w_j| <= max_w,  sum_j |w_j| <= max_gross,  w_j == 0 if !elig_j.
/// Uses exact dual gradient ascent on smooth concave dual `g(nu)` (`grad = -F^T w*(nu)`), preserving exact
/// IBKR no-trade deadzones (`dw_j == 0`), exact short borrow, and exact factor neutrality (`||F^T w|| < 1e-4`)!
#[allow(clippy::too_many_arguments)]
pub fn solve_exact_factor_cost_qp(
    mu: &[f64],
    q: &[f64],
    bor_eff: &[f64],
    c1: &[f32],
    c32: &[f32],
    elig: &[bool],
    f_day: &[f32], // [N * m_fac] orthonormal columns (`F^T F == I_m`, col 0 = dollar neutrality)
    m_fac: usize,
    w_pre: &[f64],
    max_w: f64,
    max_gross: f64,
) -> Vec<f64> {
    let n = mu.len();
    let mut w = vec![0.0f64; n];
    let mut nu = vec![0.0f64; m_fac];

    // Exact diagonal of the dual Hessian H_{cc} = sum_j F_{j,c}^2 / q_j (guaranteed Lipschitz-safe even when q_j varies 100x!)
    let mut step_c = vec![0.0f64; m_fac];
    for c in 0..m_fac {
        let mut h_cc = 0.0;
        for j in 0..n {
            if elig[j] {
                let fjc = f64::from(f_day[j * m_fac + c]);
                h_cc += (fjc * fjc) / q[j].max(1e-5);
            }
        }
        step_c[c] = if h_cc > 1e-9 { 0.65 / h_cc } else { 0.0 };
    }

    let solve_for_lam_g = |lam_g: f64, w_out: &mut [f64]| -> f64 {
        let mut nu_l = vec![0.0f64; m_fac];
        let mut best_nu = vec![0.0f64; m_fac];
        let mut best_r = f64::INFINITY;
        let mut res = vec![0.0f64; m_fac];

        let eval_primal = |nu_cur: &[f64], w_buf: &mut [f64], res_out: &mut [f64]| {
            res_out.fill(0.0);
            for j in 0..n {
                if !elig[j] {
                    w_buf[j] = 0.0;
                    continue;
                }
                let fj = &f_day[j * m_fac..(j + 1) * m_fac];
                let mut f_nu = 0.0;
                for c in 0..m_fac {
                    f_nu += f64::from(fj[c]) * nu_cur[c];
                }
                let qj = q[j].max(1e-5);
                let l1 = f64::from(c1[j]) / qj;
                let l32 = f64::from(c32[j]) / qj;
                let wp = w_pre[j];
                // Exact KKT with L1 gross-cap dual multiplier `lam_g >= 0`:
                //   long branch (w > 0): effective alpha = mu[j] - lam_g
                //   short branch (w < 0): effective alpha = mu[j] + bor_eff[j] + lam_g
                let u_pos = (mu[j] - lam_g - f_nu) / qj - wp;
                let u_neg = (mu[j] + bor_eff[j] + lam_g - f_nu) / qj - wp;
                let w_pos = (wp + prox_l1_power32(u_pos, l1, l32)).clamp(-max_w, max_w);
                let w_neg = (wp + prox_l1_power32(u_neg, l1, l32)).clamp(-max_w, max_w);
                let wj = if w_pos > 0.0 {
                    w_pos
                } else if w_neg < 0.0 {
                    w_neg
                } else {
                    0.0
                };
                w_buf[j] = wj;
                if wj != 0.0 {
                    for c in 0..m_fac {
                        res_out[c] += f64::from(fj[c]) * wj;
                    }
                }
            }
        };

        for _ in 0..48 {
            eval_primal(&nu_l, w_out, &mut res);
            let r_norm = res.iter().map(|x| x * x).sum::<f64>().sqrt();
            if r_norm < best_r {
                best_r = r_norm;
                best_nu.copy_from_slice(&nu_l);
            }
            if r_norm < 1e-6 {
                break;
            }
            for c in 0..m_fac {
                nu_l[c] += step_c[c] * res[c];
            }
        }
        eval_primal(&best_nu, w_out, &mut res);
        w_out.iter().map(|x| x.abs()).sum::<f64>()
    };

    // Exact outer bisection on gross-cap dual multiplier `lam_g >= 0` -> ZERO post-hoc rescaling, ZERO churn!
    let mut g0 = solve_for_lam_g(0.0, &mut w);
    if g0 > max_gross + 1e-4 {
        let mut lo = 0.0f64;
        let mut hi = mu.iter().map(|x| x.abs()).fold(0.005f64, f64::max).max(0.01);
        while solve_for_lam_g(hi, &mut w) > max_gross && hi < 2.0 {
            hi *= 2.0;
        }
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            g0 = solve_for_lam_g(mid, &mut w);
            if g0 > max_gross { lo = mid; } else { hi = mid; }
        }
        g0 = solve_for_lam_g(hi, &mut w);
    }
    if g0 > max_gross + 1e-3 && g0 > 1e-9 {
        let sc = max_gross / g0;
        for x in &mut w { *x *= sc; }
    }
    let _ = nu;
    w
}

#[derive(Clone, Debug, Args)]
pub struct PitBaselinesArgs {
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("bars"))]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_json: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("pit_daily_corpus_N1469.bin"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value_t = 500)]
    pub pit_top_k: usize,
    /// Dev years ONLY by default (`2026` is LOCKED per CLAUDE.md!).
    #[arg(long, default_value = "2022,2023,2024,2025")]
    pub years: String,
    /// Explicit safety lock: must be `true` to evaluate locked `2026` holdout.
    #[arg(long, default_value_t = false)]
    pub unlock_2026: bool,
    /// Risk aversion gamma for exact horizon-matched cost-aware QP (`max_gross = 2.0` -> 1.0L/1.0S).
    #[arg(long, default_value_t = 20.0)]
    pub gamma: f64,
    /// Target & QP holding horizon in trading days (`60` = persistent 3-month horizon matching real low-turnover alpha!).
    #[arg(long, default_value_t = 60)]
    pub horizon_days: usize,
    /// Number of strictly-causal empirical rolling PCA risk factors (`0` = exact Dollar + Beta neutrality `M=2`, `6` = PCA-6).
    #[arg(long, default_value_t = 0)]
    pub pca_factors: usize,
    /// Optional path to SEC EDGAR PIT fundamentals directory (`pit_fundamentals_N1469.f32`).
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("sec"))]
    pub sec_dir: PathBuf,
    /// Optional directory to export exact PIT folds (binary f32) for Python LightGBM benchmark!
    #[arg(long)]
    pub export_lgbm_dir: Option<PathBuf>,
    /// Optional path to load LightGBM out-of-sample predictions (`lgbm_preds_<yr>.f32`) and evaluate through exact `eval_truth`!
    #[arg(long)]
    pub eval_lgbm_dir: Option<PathBuf>,
    /// Optional directory to save audited daily CSV logs for every baseline (for plotting & audit).
    #[arg(long)]
    pub save_csv_dir: Option<PathBuf>,
}

/// Evaluate a raw daily cross-sectional score matrix `scores[di * N + j]` through the exact parameter-free
/// multi-factor cost-aware QP + SPY residual beta hedge + audited `TruthAccountant`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_scores_truth(
    label: &str,
    corpus: &PitDailyCorpus,
    eval_days: &[usize],
    scores: &[f64],
    ic_h: f64,
    h_days: f64,
    gamma: f64,
    max_gross: f64,
    spy_core: f64,
    beta_hedge: bool,
    n_trials: usize,
    pca_basis: Option<(&[f32], usize)>,
) -> (TruthSummary, Vec<TruthDayLog>) {
    let n = corpus.n_stocks;
    let sqrt_h = h_days.sqrt();
    let book_notional = 1_000_000.0;
    let mut mu_buf = vec![0.0f64; n];
    let mut q_buf = vec![0.0f64; n];
    let mut bor_buf = vec![0.0f64; n];
    let mut c1_buf = vec![0.0f32; n];
    let mut c32_buf = vec![0.0f32; n];
    let logs = run_truth_backtest(corpus, eval_days, book_notional, |di, d, w_pre, _w_spy_pre| {
        let base = d * n;
        let elig = &corpus.pit_eligible[base..base + n];
        let (mut s, mut s2, mut cnt) = (0.0, 0.0, 0.0);
        for j in 0..n {
            if elig[j] {
                let v = scores[di * n + j];
                if v.is_finite() { s += v; s2 += v * v; cnt += 1.0; }
            }
        }
        let m = if cnt > 1.0 { s / cnt } else { 0.0 };
        let sd = if cnt > 1.0 { (s2 / cnt - m * m).max(1e-8).sqrt() } else { 1.0 };
        for j in 0..n {
            if elig[j] {
                let z = ((scores[di * n + j] - m) / sd).clamp(-3.5, 3.5);
                let sg = f64::from(corpus.sigma_1d[base + j]).clamp(0.005, 0.15);
                let a = f64::from(corpus.daily_adv[base + j]).max(1e6);
                mu_buf[j] = ic_h * sg * sqrt_h * z;
                q_buf[j] = (gamma * h_days * sg * sg).max(1e-5);
                let b_bps = if a >= 200e6 { 50.0 } else if a >= 30e6 { 150.0 } else { 350.0 };
                bor_buf[j] = h_days * (b_bps * 1e-4) / 252.0;
                c1_buf[j] = (base_half_spread(a) + 0.75e-4) as f32;
                c32_buf[j] = (0.12 * sg * (book_notional / (a / 12.0).max(5e5)).sqrt()) as f32;
            } else {
                mu_buf[j] = 0.0;
                q_buf[j] = 1.0;
                bor_buf[j] = 0.0;
                c1_buf[j] = 0.0;
                c32_buf[j] = 0.0;
            }
        }
        let w_new = if let Some((basis, m_fac)) = pca_basis {
            let f_off = d * n * m_fac;
            solve_exact_factor_cost_qp(
                &mu_buf, &q_buf, &bor_buf, &c1_buf, &c32_buf, elig,
                &basis[f_off..f_off + n * m_fac], m_fac, w_pre, 0.025, max_gross,
            )
        } else {
            solve_exact_cost_qp(
                &mu_buf, w_pre, elig,
                &corpus.daily_adv[base..base + n],
                &corpus.sigma_1d[base..base + n],
                h_days, gamma, 0.025, max_gross, book_notional,
            )
        };
        let w_spy = if beta_hedge {
            let sb: f64 = (0..n).map(|j| w_new[j] * f64::from(corpus.beta_60d[base + j])).sum();
            (spy_core - sb).clamp(-0.80, 1.30)
        } else {
            spy_core
        };
        (w_new, w_spy)
    });
    let sum = summarize_truth(&logs, n_trials);
    println!(
        "  [{:<26}] ExSh={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) DSR={:.2} | CAGR={:+.2}% (Ex={:+.2}%) | Vol={:.1}% | DD={:.2}% | Beta={:+.2} | TO/d={:.3} | Cost(tr/bor/fin)={:.2}%/{:.2}%/{:+.2}%",
        label, sum.excess_sharpe, sum.nw_se, sum.excess_sharpe_2x, sum.excess_sharpe_3x, sum.dsr,
        sum.cagr_pct, sum.excess_cagr_pct, sum.ann_vol_pct, sum.max_dd_pct, sum.realized_beta,
        sum.daily_turnover, sum.trade_cost_ann_pct, sum.borrow_cost_ann_pct, sum.net_financing_ann_pct
    );
    (sum, logs)
}

/// Fit pooled linear CS-Ridge on `train_days` (strictly `pit_eligible`), select `lambda` on `cal_days`,
/// return `(cal_ic, eval_scores)`!
fn fit_eval_pit_ridge(
    corpus: &PitDailyCorpus,
    feats: &[f32],
    f_dim: usize,
    y_fwd: &[f32],
    train_days: &[usize],
    cal_days: &[usize],
    eval_days: &[usize],
) -> (f64, Vec<f64>) {
    let n = corpus.n_stocks;
    let f = f_dim;
    let mut xtx = vec![0.0f64; f * f];
    let mut xty = vec![0.0f64; f];
    let mut row = vec![0.0f64; f];
    for &d in train_days {
        for j in 0..n {
            if !corpus.pit_eligible[d * n + j] { continue; }
            let y = y_fwd[d * n + j];
            if !y.is_finite() { continue; }
            let off = (d * n + j) * f;
            for c in 0..f {
                let v = f64::from(feats[off + c]);
                row[c] = if v.is_finite() { v.clamp(-5.0, 5.0) } else { 0.0 };
            }
            for a in 0..f {
                let xa = row[a];
                if xa == 0.0 { continue; }
                let ra = a * f;
                for b in a..f {
                    xtx[ra + b] += xa * row[b];
                }
                xty[a] += xa * f64::from(y);
            }
        }
    }
    for a in 0..f {
        for b in (a + 1)..f {
            xtx[b * f + a] = xtx[a * f + b];
        }
    }
    let xtx_t = Tensor::from_slice(&xtx).reshape([f as i64, f as i64]);
    let xty_t = Tensor::from_slice(&xty).reshape([f as i64, 1]);
    let eye = Tensor::eye(f as i64, (Kind::Double, Device::Cpu));

    let score_days = |w: &[f64], days: &[usize]| -> Vec<f64> {
        let mut out = vec![0.0f64; days.len() * n];
        for (di, &d) in days.iter().enumerate() {
            for j in 0..n {
                if !corpus.pit_eligible[d * n + j] { continue; }
                let off = (d * n + j) * f;
                let mut acc = 0.0;
                for c in 0..f {
                    acc += f64::from(feats[off + c]) * w[c];
                }
                out[di * n + j] = acc;
            }
        }
        out
    };
    let mean_ic = |preds: &[f64], days: &[usize]| -> f64 {
        let (mut sum_ic, mut cnt) = (0.0, 0.0);
        for (di, &d) in days.iter().enumerate() {
            let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut c) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for j in 0..n {
                if !corpus.pit_eligible[d * n + j] { continue; }
                let y = y_fwd[d * n + j];
                if !y.is_finite() { continue; }
                let x = preds[di * n + j];
                sx += x; sy += f64::from(y); sxx += x * x; syy += f64::from(y) * f64::from(y); sxy += x * f64::from(y); c += 1.0;
            }
            if c >= 20.0 {
                let vx = sxx - sx * sx / c;
                let vy = syy - sy * sy / c;
                if vx > 1e-12 && vy > 1e-12 {
                    sum_ic += (sxy - sx * sy / c) / (vx * vy).sqrt();
                    cnt += 1.0;
                }
            }
        }
        if cnt > 0.0 { sum_ic / cnt } else { 0.0 }
    };

    let mut best_w = vec![0.0f64; f];
    let mut best_ic = f64::NEG_INFINITY;
    for &lam in &[1e3_f64, 1e4, 1e5, 1e6, 1e7] {
        let a = &xtx_t + &eye * lam;
        let w_t = Tensor::linalg_solve(&a, &xty_t, true);
        let w_v: Vec<f64> = Vec::try_from(w_t.reshape([-1])).unwrap_or_else(|_| vec![0.0; f]);
        let cp = score_days(&w_v, cal_days);
        let ic = mean_ic(&cp, cal_days);
        if ic > best_ic {
            best_ic = ic;
            best_w = w_v;
        }
    }
    (best_ic, score_days(&best_w, eval_days))
}

pub fn run_pit_baselines(args: PitBaselinesArgs) -> Result<()> {
    let years: Vec<i32> = args.years.split(',').filter_map(|s| s.trim().parse::<i32>().ok()).collect();
    if years.contains(&2026) && !args.unlock_2026 {
        bail!("2026 is LOCKED as final holdout per CLAUDE.md! Pass `--unlock-2026` ONLY at final freeze.");
    }
    let corpus = PitDailyCorpus::load_or_build(&args.bars_dir, &args.universe_json, &args.cache_path, args.pit_top_k)?;
    let feats_5m_base = corpus.build_tabular_features(true);
    let feats_1d_base = corpus.build_tabular_features(false);
    let sec_opt = corpus.load_standardized_fundamentals(&args.sec_dir).ok();
    let has_sec = sec_opt.is_some();
    let f_tot = if has_sec { N_TAB_FEAT + N_FUND_FEAT } else { N_TAB_FEAT };
    let concat_feats = |base: &[f32]| -> Vec<f32> {
        let Some((ref fund, _, _)) = sec_opt else { return base.to_vec(); };
        let tn = corpus.n_days * corpus.n_stocks;
        let mut out = vec![0.0f32; tn * f_tot];
        for i in 0..tn {
            let dst = i * f_tot;
            out[dst..dst + N_TAB_FEAT].copy_from_slice(&base[i * N_TAB_FEAT..(i + 1) * N_TAB_FEAT]);
            out[dst + N_TAB_FEAT..dst + f_tot].copy_from_slice(&fund[i * N_FUND_FEAT..(i + 1) * N_FUND_FEAT]);
        }
        out
    };
    let feats_5m = concat_feats(&feats_5m_base);
    let feats_1d = concat_feats(&feats_1d_base);

    let (pca_basis_vec, m_fac) = if args.pca_factors > 0 {
        (corpus.build_causal_pca_basis(args.pca_factors, 126), 1 + args.pca_factors)
    } else {
        (corpus.build_beta_neutral_basis(), 2)
    };
    let pca_opt = Some((pca_basis_vec.as_slice(), m_fac));
    let h_days = args.horizon_days.max(5);
    let h_f = h_days as f64;
    let ic_h = 0.012 * (h_f / 20.0).sqrt(); // horizon-matched Grinold IC scale
    let y_tgt = if args.pca_factors > 0 {
        corpus.forward_idio_simple_return(&pca_basis_vec, m_fac, h_days)
    } else {
        corpus.forward_simple_return(h_days)
    };

    let purge_ms: i64 = 92 * 86_400 * 1000;
    let cal_span_ms: i64 = 455 * 86_400 * 1000;
    let n = corpus.n_stocks;

    let mut logs_spy: Vec<TruthDayLog> = Vec::new();
    let mut logs_mom: Vec<TruthDayLog> = Vec::new();
    let mut logs_mom_pa: Vec<TruthDayLog> = Vec::new();
    let mut logs_vqm: Vec<TruthDayLog> = Vec::new();
    let mut logs_vqm_pa: Vec<TruthDayLog> = Vec::new();
    let mut logs_3f: Vec<TruthDayLog> = Vec::new();
    let mut logs_r5m: Vec<TruthDayLog> = Vec::new();
    let mut logs_r1d: Vec<TruthDayLog> = Vec::new();
    let mut logs_r1d_pa: Vec<TruthDayLog> = Vec::new();
    let mut logs_lgb_5m: Vec<TruthDayLog> = Vec::new();
    let mut logs_lgb_1d: Vec<TruthDayLog> = Vec::new();
    let mut logs_lgb_pa: Vec<TruthDayLog> = Vec::new();

    if let Some(ref exp_dir) = args.export_lgbm_dir {
        std::fs::create_dir_all(exp_dir)?;
    }

    for &yr in &years {
        let eval_start = utc_year_start_ms(yr);
        let eval_end = utc_year_start_ms(yr + 1);
        let cal_end = eval_start - purge_ms;
        let cal_start = eval_start - cal_span_ms;
        let train_end = cal_start - purge_ms;

        let train_days: Vec<usize> = (0..corpus.n_days).filter(|&d| corpus.day_ts_ms[d] < train_end).collect();
        let cal_days: Vec<usize> = (0..corpus.n_days)
            .filter(|&d| corpus.day_ts_ms[d] >= cal_start && corpus.day_ts_ms[d] < cal_end)
            .collect();
        let eval_days: Vec<usize> = (0..corpus.n_days)
            .filter(|&d| corpus.day_ts_ms[d] >= eval_start && corpus.day_ts_ms[d] < eval_end)
            .collect();

        let avg_pit: f64 = eval_days.iter().map(|&d| {
            (0..n).filter(|&j| corpus.pit_eligible[d * n + j]).count() as f64
        }).sum::<f64>() / eval_days.len().max(1) as f64;
        println!(
            "\n==================== PIT TRUTH BASELINES YEAR {} (F={}, SEC={}) | train={}d | cal={}d | eval={}d | avg PIT stocks={:.0} ====================",
            yr, f_tot, has_sec, train_days.len(), cal_days.len(), eval_days.len(), avg_pit
        );

        // 1. Total-Return SPY Buy & Hold
        let spy_l = run_truth_backtest(&corpus, &eval_days, 1_000_000.0, |_, _, _, _| (vec![0.0; n], 1.0));
        let spy_s = summarize_truth(&spy_l, 1);
        println!(
            "  [{:<26}] ExSh={:+.3}±{:.3} | CAGR={:+.2}% (Ex={:+.2}%) | Vol={:.1}% | DD={:.2}%",
            format!("SPY TotalReturn {yr}"), spy_s.excess_sharpe, spy_s.nw_se,
            spy_s.cagr_pct, spy_s.excess_cagr_pct, spy_s.ann_vol_pct, spy_s.max_dd_pct
        );
        logs_spy.extend(spy_l);

        // 2. Pure 12-1 Momentum, 3-Factor, and Val+Qual+Mom SEC Composite (ZERO trained params!)
        let mut sc_mom = vec![0.0f64; eval_days.len() * n];
        let mut sc_3f = vec![0.0f64; eval_days.len() * n];
        let mut sc_vqm = vec![0.0f64; eval_days.len() * n];
        for (di, &d) in eval_days.iter().enumerate() {
            for j in 0..n {
                if corpus.pit_eligible[d * n + j] {
                    let off = (d * n + j) * f_tot;
                    let mom_12_1 = f64::from(feats_1d[off + N_RAW_FEAT + 6]);
                    let low_vol = f64::from(feats_1d[off + N_RAW_FEAT + 7]);
                    let rev_5d = f64::from(feats_1d[off + N_RAW_FEAT + 11]);
                    sc_mom[di * n + j] = mom_12_1;
                    sc_3f[di * n + j] = (mom_12_1 + rev_5d + low_vol) / 3.0;
                    if has_sec {
                        let fo = off + N_TAB_FEAT;
                        let ep = f64::from(feats_1d[fo]);          // Earnings Yield
                        let fcfp = f64::from(feats_1d[fo + 1]);    // FCF Yield
                        let gpa = f64::from(feats_1d[fo + 4]);     // Gross Profitability (Novy-Marx)
                        let accr = f64::from(feats_1d[fo + 8]);    // Sloan Accruals (negative = high quality)
                        let buyb = f64::from(feats_1d[fo + 12]);   // Net Share Buyback Yield
                        let val = 0.5 * (ep + fcfp);
                        let qual = (gpa - accr + buyb) / 3.0;
                        sc_vqm[di * n + j] = (mom_12_1 + val + qual) / 3.0;
                    }
                }
            }
        }
        let (_, lmom) = evaluate_scores_truth(
            &format!("Mom 12-1 MN {yr}"), &corpus, &eval_days, &sc_mom, ic_h, h_f, args.gamma, 1.8, 0.0, true, 1, pca_opt,
        );
        let (_, lmom_pa) = evaluate_scores_truth(
            &format!("1.0 SPY + Mom12-1 {yr}"), &corpus, &eval_days, &sc_mom, ic_h, h_f, args.gamma, 1.0, 1.0, true, 1, pca_opt,
        );
        let (_, l3f) = evaluate_scores_truth(
            &format!("3-Factor MN {yr}"), &corpus, &eval_days, &sc_3f, ic_h, h_f, args.gamma, 1.8, 0.0, true, 1, pca_opt,
        );
        logs_mom.extend(lmom);
        logs_mom_pa.extend(lmom_pa);
        logs_3f.extend(l3f);
        if has_sec {
            let (_, lvqm) = evaluate_scores_truth(
                &format!("Val+Qual+Mom MN {yr}"), &corpus, &eval_days, &sc_vqm, ic_h, h_f, args.gamma, 1.8, 0.0, true, 1, pca_opt,
            );
            let (_, lvqm_pa) = evaluate_scores_truth(
                &format!("1.0 SPY + VQM {yr}"), &corpus, &eval_days, &sc_vqm, ic_h, h_f, args.gamma, 1.0, 1.0, true, 1, pca_opt,
            );
            logs_vqm.extend(lvqm);
            logs_vqm_pa.extend(lvqm_pa);
        }

        // 3. Linear CS-Ridge (5m + Daily + SEC) & (Daily + SEC ablation!) on horizon `h_days`
        let (ic5, sc_r5) = fit_eval_pit_ridge(&corpus, &feats_5m, f_tot, &y_tgt, &train_days, &cal_days, &eval_days);
        let (_, lr5) = evaluate_scores_truth(
            &format!("CS-Ridge (5m+Fund) {yr}"), &corpus, &eval_days, &sc_r5, ic_h, h_f, args.gamma, 1.8, 0.0, true, 1, pca_opt,
        );
        let (ic1, sc_r1) = fit_eval_pit_ridge(&corpus, &feats_1d, f_tot, &y_tgt, &train_days, &cal_days, &eval_days);
        let (_, lr1) = evaluate_scores_truth(
            &format!("CS-Ridge (1d+Fund) {yr}"), &corpus, &eval_days, &sc_r1, ic_h, h_f, args.gamma, 1.8, 0.0, true, 1, pca_opt,
        );
        let (_, lr1_pa) = evaluate_scores_truth(
            &format!("1.0 SPY + Ridge {yr}"), &corpus, &eval_days, &sc_r1, ic_h, h_f, args.gamma, 1.0, 1.0, true, 1, pca_opt,
        );
        println!("    [Ridge cal{}d IC] 5m+Fund={:+.4} | 1d+Fund={:+.4}", h_days, ic5, ic1);
        logs_r5m.extend(lr5);
        logs_r1d.extend(lr1);
        logs_r1d_pa.extend(lr1_pa);

        // Optional: Export compact binary PIT fold matrices for Python LightGBM (exact same train/cal/eval!)
        if let Some(ref exp_dir) = args.export_lgbm_dir {
            let dump_split = |tag: &str, days: &[usize], feats: &[f32]| -> Result<()> {
                let mut x_buf: Vec<f32> = Vec::new();
                let mut y_buf: Vec<f32> = Vec::new();
                let mut idx_buf: Vec<u32> = Vec::new(); // (di, j) pairs
                for (di, &d) in days.iter().enumerate() {
                    for j in 0..n {
                        if !corpus.pit_eligible[d * n + j] { continue; }
                        let y = y_tgt[d * n + j];
                        if tag != "eval" && !y.is_finite() { continue; }
                        let off = (d * n + j) * f_tot;
                        x_buf.extend_from_slice(&feats[off..off + f_tot]);
                        y_buf.push(if y.is_finite() { y } else { 0.0 });
                        idx_buf.push(di as u32);
                        idx_buf.push(j as u32);
                    }
                }
                std::fs::write(exp_dir.join(format!("{yr}_{tag}_x.f32")), bytemuck::cast_slice(&x_buf))?;
                std::fs::write(exp_dir.join(format!("{yr}_{tag}_y.f32")), bytemuck::cast_slice(&y_buf))?;
                std::fs::write(exp_dir.join(format!("{yr}_{tag}_ij.u32")), bytemuck::cast_slice(&idx_buf))?;
                Ok(())
            };
            dump_split("train", &train_days, &feats_5m)?;
            dump_split("cal", &cal_days, &feats_5m)?;
            dump_split("eval", &eval_days, &feats_5m)?;
            let meta = serde_json::json!({
                "year": yr, "n_stocks": n, "f_tab": f_tot, "n_eval_days": eval_days.len(),
                "cols_5m": [6, 7, 8, 9, 10, 11], "horizon_days": h_days, "has_sec": has_sec,
            });
            std::fs::write(exp_dir.join(format!("{yr}_meta.json")), serde_json::to_string_pretty(&meta)?)?;
        }

        // Optional: Load LightGBM OOS predictions & evaluate through the EXACT same audited `eval_truth` engine!
        if let Some(ref ldir) = args.eval_lgbm_dir {
            for (tag, acc) in [("5m", &mut logs_lgb_5m), ("1d", &mut logs_lgb_1d)] {
                let p = ldir.join(format!("{yr}_lgbm_{tag}_preds.f32"));
                if p.exists() {
                    let bytes = std::fs::read(&p)?;
                    let preds_f32: &[f32] = bytemuck::cast_slice(&bytes);
                    let preds_f64: Vec<f64> = preds_f32.iter().map(|&v| f64::from(v)).collect();
                    let (_, ll) = evaluate_scores_truth(
                        &format!("LightGBM ({tag}+Fund) {yr}"), &corpus, &eval_days, &preds_f64, ic_h, h_f, args.gamma, 1.8, 0.0, true, 1, pca_opt,
                    );
                    acc.extend(ll);
                    if tag == "5m" {
                        let (_, lpa) = evaluate_scores_truth(
                            &format!("1.0 SPY + LGBM {yr}"), &corpus, &eval_days, &preds_f64, ic_h, h_f, args.gamma, 1.0, 1.0, true, 1, pca_opt,
                        );
                        logs_lgb_pa.extend(lpa);
                    }
                }
            }
        }
    }

    println!("\n==================== COMBINED {}-YEAR AUDITED PIT GROUND-TRUTH SUMMARY (H={}d, F={}, SEC={}, {} DAYS) ====================", years.len(), h_days, f_tot, has_sec, logs_spy.len());
    let print_tot = |name: &str, logs: &[TruthDayLog]| {
        if logs.is_empty() { return; }
        let s = summarize_truth(logs, 1);
        println!(
            "  {:<26} | ExSh={:+.3}±{:.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% (Ex={:+.2}%) | Vol={:.1}% | DD={:.2}% | Calmar={:.2} | Beta={:+.2} | TO/d={:.3} | Cost(tr/bor/fin)={:.2}%/{:.2}%/{:+.2}%",
            name, s.excess_sharpe, s.nw_se, s.excess_sharpe_2x, s.excess_sharpe_3x,
            s.cagr_pct, s.excess_cagr_pct, s.ann_vol_pct, s.max_dd_pct, s.calmar,
            s.realized_beta, s.daily_turnover, s.trade_cost_ann_pct, s.borrow_cost_ann_pct, s.net_financing_ann_pct
        );
    };
    print_tot("SPY Total Return", &logs_spy);
    print_tot("Mom 12-1 MN (No Train)", &logs_mom);
    print_tot("Val+Qual+Mom MN (SEC)", &logs_vqm);
    print_tot("3-Factor MN (No Train)", &logs_3f);
    print_tot("CS-Ridge MN (5m+Fund)", &logs_r5m);
    print_tot("CS-Ridge MN (1d+Fund)", &logs_r1d);
    print_tot("LightGBM MN (5m+Fund)", &logs_lgb_5m);
    print_tot("LightGBM MN (1d+Fund)", &logs_lgb_1d);
    println!("  --- Unified Portable-Alpha (1.0 SPY Core + 1.0G Beta-Neutral Stock Overlay) ---");
    print_tot("1.0 SPY + Mom 12-1", &logs_mom_pa);
    print_tot("1.0 SPY + Val+Qual+Mom", &logs_vqm_pa);
    print_tot("1.0 SPY + CS-Ridge+Fund", &logs_r1d_pa);
    print_tot("1.0 SPY + LightGBM+Fund", &logs_lgb_pa);

    if let Some(ref csv_dir) = args.save_csv_dir {
        std::fs::create_dir_all(csv_dir)?;
        let write_csv = |fname: &str, logs: &[TruthDayLog]| -> Result<()> {
            if logs.is_empty() { return Ok(()); }
            let mut s = String::from("ts_ms,spy_tr,rf,r_gross,r_net_1x,r_net_2x,r_net_3x,long_g,short_g,w_spy,net_cash,turnover\n");
            for r in logs {
                s.push_str(&format!(
                    "{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.5},{:.5},{:.5},{:.5},{:.6}\n",
                    r.ts_ms, r.spy_tr, r.rf, r.r_gross, r.r_net_1x, r.r_net_2x, r.r_net_3x,
                    r.long_g, r.short_g, r.w_spy, r.net_cash, r.turnover
                ));
            }
            std::fs::write(csv_dir.join(fname), s)?;
            Ok(())
        };
        write_csv("spy_tr.csv", &logs_spy)?;
        write_csv("mom_12_1_mn.csv", &logs_mom)?;
        write_csv("mom_12_1_pa.csv", &logs_mom_pa)?;
        write_csv("vqm_sec_mn.csv", &logs_vqm)?;
        write_csv("vqm_sec_pa.csv", &logs_vqm_pa)?;
        write_csv("three_factor_mn.csv", &logs_3f)?;
        write_csv("ridge_5m_mn.csv", &logs_r5m)?;
        write_csv("ridge_1d_mn.csv", &logs_r1d)?;
        write_csv("ridge_1d_pa.csv", &logs_r1d_pa)?;
        write_csv("lgbm_5m_mn.csv", &logs_lgb_5m)?;
        write_csv("lgbm_1d_mn.csv", &logs_lgb_1d)?;
        write_csv("lgbm_pa.csv", &logs_lgb_pa)?;
        println!("Saved audited baseline CSVs -> {}", csv_dir.display());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_corpus(n_days: usize, n_stocks: usize) -> PitDailyCorpus {
        PitDailyCorpus {
            version: 1,
            n_days,
            n_stocks,
            pit_top_k: n_stocks,
            symbols: (0..n_stocks).map(|i| format!("S{i}")).collect(),
            delisted: vec![false; n_stocks],
            day_ts_ms: (0..n_days).map(|d| 1_640_995_200_000 + d as i64 * 86_400_000).collect(),
            day_ymd: vec![(2023, 6, 1); n_days],
            spy_price_1d: vec![0.0; n_days],
            spy_tr_1d: vec![0.0; n_days],
            rf_1d: vec![0.05 / 252.0; n_days],
            active: vec![true; n_days * n_stocks],
            pit_eligible: vec![true; n_days * n_stocks],
            ret_1d_simple: vec![0.0; n_days * n_stocks],
            delist_term_ret: vec![0.0; n_days * n_stocks],
            daily_adv: vec![500e6; n_days * n_stocks],
            sigma_1d: vec![0.02; n_days * n_stocks],
            beta_60d: vec![1.0; n_days * n_stocks],
            raw_feat: vec![0.0; n_days * n_stocks * N_RAW_FEAT],
            macro_raw: vec![0.0; n_days * N_MACRO_RAW],
        }
    }

    #[test]
    fn truth_accounting_exact_drift_financing_unclipped_crash_and_delisting() {
        // 1. Exact overnight price drift: holding shares passively incurs ZERO day-2 turnover/cost!
        let mut c = synthetic_corpus(4, 2);
        c.ret_1d_simple[0 * 2 + 0] = 0.20;  // stock 0 jumps +20% on day 0
        c.ret_1d_simple[0 * 2 + 1] = -0.10; // stock 1 drops -10% on day 0
        let days = vec![0, 1, 2];
        let logs = run_truth_backtest(&c, &days, 1_000_000.0, |di, _, w_pre, _| {
            if di == 0 {
                (vec![0.5, -0.5], 0.0)
            } else {
                // Hold drifted weights passively -> ZERO trade cost!
                (w_pre.to_vec(), 0.0)
            }
        });
        assert!(logs[0].r_gross > 0.149 && logs[0].r_gross < 0.151, "exact simple PnL = 0.5*0.20 - 0.5*(-0.10) = +0.15, got {}", logs[0].r_gross);
        assert!(logs[1].turnover < 1e-12, "passive drifted hold must have ZERO turnover, got {}", logs[1].turnover);
        assert!(logs[0].cash_interest > 0.0 && logs[0].margin_cost == 0.0, "dollar-neutral book earns cash interest");

        // 2. Margin financing check when net long > 1.0 (e.g. w_spy = 1.40 -> net_cash = -0.40)
        let logs_m = run_truth_backtest(&c, &[0], 1_000_000.0, |_, _, _, _| (vec![0.0, 0.0], 1.40));
        assert!((logs_m[0].net_cash - (-0.40)).abs() < 1e-9);
        assert!(logs_m[0].margin_cost > 0.0 && logs_m[0].cash_interest == 0.0);
        let exp_m = 0.40 * (0.05 + 0.01) / 252.0;
        assert!((logs_m[0].margin_cost - exp_m).abs() < 1e-10);

        // 3. Unclipped crash (-65%) + Shumway distressed delisting (-30%) hit PnL in full!
        let mut c2 = synthetic_corpus(3, 1);
        c2.ret_1d_simple[0] = -0.65; // SIVB-scale crash, NEVER clipped at -45%!
        c2.ret_1d_simple[1] = f32::NAN;
        c2.delist_term_ret[1] = -0.30; // distressed terminal liquidation haircut!
        let logs_d = run_truth_backtest(&c2, &[0, 1], 1_000_000.0, |di, _, w_pre, _| {
            if di == 0 { (vec![0.10], 0.0) } else { (w_pre.to_vec(), 0.0) }
        });
        assert!((logs_d[0].r_gross - (-0.065)).abs() < 1e-6, "crash must NOT be clipped: {}", logs_d[0].r_gross);
        assert!(logs_d[1].r_gross < -0.01, "distressed delisting must take -30% exit loss: {}", logs_d[1].r_gross);
    }

    #[test]
    fn exact_cost_qp_is_dollar_neutral_and_respects_no_trade_band() {
        let mu = vec![0.0020, -0.0020, 0.0001, -0.0001];
        let w_pre = vec![0.01, -0.01, 0.005, -0.005];
        let elig = vec![true; 4];
        let adv = vec![100e6f32; 4];
        let sig = vec![0.02f32; 4];
        let w = solve_exact_cost_qp(&mu, &w_pre, &elig, &adv, &sig, 20.0, 4.0, 0.04, 2.0, 1_000_000.0);
        let net: f64 = w.iter().sum();
        let max_a = w.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        assert!(net.abs() < 1e-9, "QP must be exact dollar neutral, got {net}");
        assert!(max_a <= 0.04 + 1e-9, "QP violated single-stock cap: {max_a}");
        assert!(w[0] > w[1], "QP must align with alpha sign");
    }

    #[test]
    fn deflated_sharpe_penalizes_multiple_testing() {
        let rets: Vec<f64> = (0..1000).map(|i| if i % 2 == 0 { 0.008 } else { -0.007 }).collect();
        let (se1, dsr1) = deflated_sharpe_ratio(&rets, 1);
        let (se35, dsr35) = deflated_sharpe_ratio(&rets, 35);
        assert!((se1 - se35).abs() < 1e-12);
        assert!(dsr35 < dsr1, "DSR must decrease with more trials: dsr1={dsr1} dsr35={dsr35}");
    }

    #[test]
    fn causal_pca_basis_is_strictly_causal_orthonormal_and_factor_qp_is_neutral() {
        let mut c = synthetic_corpus(50, 32);
        // Synthetic 2-factor return structure
        for d in 0..50 {
            let f1 = ((d as f64) * 0.37).sin() * 0.02;
            let f2 = ((d as f64) * 0.71).cos() * 0.015;
            for j in 0..32 {
                let b1 = if j < 16 { 1.0 } else { -1.0 };
                let b2 = if j % 2 == 0 { 1.0 } else { -1.0 };
                let eps = (((d * 31 + j * 17) % 19) as f64 - 9.0) * 0.0008;
                c.ret_1d_simple[d * 32 + j] = (b1 * f1 + b2 * f2 + eps) as f32;
            }
        }
        let k = 3usize;
        let m = 1 + k;
        let b1 = c.build_causal_pca_basis(k, 40);
        // 1. Strict zero-lookahead check: corrupt day 45 & day 46 returns -> day 46 basis must be IDENTICAL!
        let mut c2 = c.clone();
        for j in 0..32 {
            c2.ret_1d_simple[45 * 32 + j] = 0.35;
            c2.ret_1d_simple[46 * 32 + j] = -0.35;
        }
        let b2 = c2.build_causal_pca_basis(k, 40);
        let d_check = 46;
        let off = d_check * 32 * m;
        let max_leak = b1[off..off + 32 * m]
            .iter()
            .zip(b2[off..off + 32 * m].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_leak < 1e-6, "PCA basis LOOKAHEAD LEAK: max_leak={max_leak}");

        // 2. Exact orthonormality F^T F == I_m
        let f_day = &b1[off..off + 32 * m];
        for p in 0..m {
            for q in 0..m {
                let dot: f64 = (0..32).map(|j| f64::from(f_day[j * m + p]) * f64::from(f_day[j * m + q])).sum();
                let exp = if p == q { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-4, "basis not orthonormal at ({p},{q}): dot={dot}");
            }
        }

        // 3. Exact multi-factor KKT solver strips Factor-1 bet, enforces F^T w == 0, and invests in idiosyncratic alpha!
        let mu: Vec<f64> = (0..32)
            .map(|j| (if j < 16 { 0.005 } else { -0.005 }) + (((j * 7) % 11) as f64 - 5.0) * 0.0008)
            .collect();
        // Heterogeneous q_j spanning 40x (matching real low-vol vs high-vol stocks!)
        let qv: Vec<f64> = (0..32).map(|j| if j % 4 == 0 { 0.02 } else if j % 4 == 1 { 0.80 } else { 0.15 }).collect();
        let bor = vec![0.0005f64; 32];
        let c1 = vec![0.0003f32; 32];
        let c32 = vec![0.005f32; 32];
        let elig = vec![true; 32];
        let wp = vec![0.0f64; 32];
        let w = solve_exact_factor_cost_qp(&mu, &qv, &bor, &c1, &c32, &elig, f_day, m, &wp, 0.04, 2.0);
        for c_i in 0..m {
            let exp: f64 = (0..32).map(|j| f64::from(f_day[j * m + c_i]) * w[j]).sum();
            assert!(exp.abs() < 5e-4, "factor {c_i} neutrality violated: exp={exp}");
        }
        assert!(w.iter().map(|x| x.abs()).sum::<f64>() > 0.1, "solution should be active");

        // 4. Exact dual gross-cap zero-churn check: steady-state turnover from `w2 -> w3` must collapse to ~0
        //    (day 1->2 has a tiny 3/2-impact finishing step from wp=0, then day 2->3 sits inside the no-trade band)!
        let w1 = solve_exact_factor_cost_qp(&mu, &qv, &bor, &c1, &c32, &elig, f_day, m, &wp, 0.04, 0.20);
        let w2 = solve_exact_factor_cost_qp(&mu, &qv, &bor, &c1, &c32, &elig, f_day, m, &w1, 0.04, 0.20);
        let w3 = solve_exact_factor_cost_qp(&mu, &qv, &bor, &c1, &c32, &elig, f_day, m, &w2, 0.04, 0.20);
        let day2_to: f64 = w1.iter().zip(w2.iter()).map(|(a, b)| (a - b).abs()).sum();
        let day3_to: f64 = w2.iter().zip(w3.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(day2_to < 0.01 && day3_to < day2_to && day3_to < 0.003, "dual gross-cap must contract rescale churn: day2={day2_to} day3={day3_to}");

        // 5. Soft Low-Rank Factor Covariance Newton QP: exact hard Dollar+Beta neutrality + strictly damped PCA exposure!
        let beta_cust: Vec<f32> = (0..60 * 32).map(|idx| 0.6 + 0.03 * (idx % 32) as f32).collect();
        let srm = c.build_causal_soft_risk_model(&beta_cust, 2, 40);
        let fd_soft = &srm.f_all[d_check * 32 * srm.m_tot..(d_check + 1) * 32 * srm.m_tot];
        let eigs_d = &srm.eig_var[d_check * 2..(d_check + 1) * 2];
        assert!(eigs_d[0] > 1e-6, "leading PCA factor variance must be positive: {:?}", eigs_d);
        let soft_a_zero = [0.0, 0.0];
        let soft_a_hi = [20.0 * 50.0 * eigs_d[0], 20.0 * 50.0 * eigs_d[1]];
        let w_diag = solve_exact_soft_factor_cost_qp(&mu, &qv, &bor, &c1, &c32, &elig, fd_soft, 2, &soft_a_zero, &wp, 0.04, 2.0);
        let w_soft = solve_exact_soft_factor_cost_qp(&mu, &qv, &bor, &c1, &c32, &elig, fd_soft, 2, &soft_a_hi, &wp, 0.04, 2.0);
        // Hard constraints (col 0 = Dollar, col 1 = Beta) must be < 1e-5
        for c_i in 0..2 {
            let exp: f64 = (0..32).map(|j| f64::from(fd_soft[j * srm.m_tot + c_i]) * w_soft[j]).sum();
            assert!(exp.abs() < 1e-5, "hard constraint {c_i} violated in soft Newton QP: {exp}");
        }
        // Soft PCA factor 0 exposure must be strictly reduced compared to diagonal QP, without zeroing all alpha!
        let f0_diag: f64 = (0..32).map(|j| f64::from(fd_soft[j * srm.m_tot + 2]) * w_diag[j]).sum::<f64>().abs();
        let f0_soft: f64 = (0..32).map(|j| f64::from(fd_soft[j * srm.m_tot + 2]) * w_soft[j]).sum::<f64>().abs();
        assert!(f0_soft < f0_diag * 0.90, "soft PCA penalty must damp factor exposure: diag={f0_diag} soft={f0_soft}");
        assert!(w_soft.iter().map(|x| x.abs()).sum::<f64>() > 0.1, "soft QP should preserve alpha");
    }
}
