//! Pure-Rust 10-year 5-minute (`300s`) synchronized cross-sectional intraday panel (`Intraday5mPanel`)
//! and GPU-resident full-universe tensor store (`GpuIntraday5mStore`).
//!
//! Design invariants:
//! - Strictly survivorship-bias-free universe read from `long_data/universe.json` (which was measured
//!   strictly BEFORE `PINNED_SPLIT_BOUNDS.0 = 2025-10-07T12:10:00Z`), admitting BOTH active and
//!   delisted US equities (`CS` / `ADRC`) by descending train-period median dollar volume.
//! - Every single 5-minute regular-session bar (`09:30..15:55 ET`, 78 bars/session) AND pre-market
//!   extended-hours summary (`04:00..09:25 ET`) is ingested directly from zero-copy `mmap`
//!   `long_data/bars/<SYM>.300.bars` files via `rayon`.
//! - Strictly causal execution: features at decision timestamp `t` (5-min bar index `m = dec_to_5m[t]`)
//!   use ONLY bars `<= m`. Execution enters at the NEXT 5-minute bar open `O_{m+1}` and targets are
//!   `ln(O_{m+1+h} / O_{m+1})` for `h in [6, 12, 24, 48, 78, 156]` (30m, 1h, 2h, 4h, 1d, 2d).
//! - Strictly split-invariant features: no raw price levels; every return/range/vwap deviation is
//!   scaled by causal trailing volatility, and volume/trade counts are normalized against trailing
//!   20-session same-time-of-day medians (removing the intraday U-curve).
//! - Strict chronological splits matching `PINNED_SPLIT_BOUNDS` with >= 10-trading-day (780-bar > 5× max H)
//!   purge & embargo on every boundary; terminal test (`>= 2026-03-28`) stays LOCKED until final freeze.

use anyhow::{bail, Context, Result};
use chrono::{Datelike, NaiveDate, TimeZone, Timelike};
use chrono_tz::America::New_York;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use shared::bars::{bar_file_path, BarFile};
use std::collections::HashMap;
use std::path::Path;
use tch::{Device, Kind, Tensor};

use crate::data::ingest::PINNED_SPLIT_BOUNDS;
use crate::data::yahoo_ingest::DailyUniverseMeta;

pub const RES_5M_SECS: u32 = 300;
pub const BARS_PER_DAY_5M: usize = 78; // 09:30 .. 15:55 ET
pub const N_PRIM_5M: usize = 8; // orthogonal per-5m-bar primitives for GPU sequence trunk
/// Doubling horizon grid in 5-minute bars + 1 and 2 full sessions:
/// 5m, 10m, 20m, 40m, 80m, 160m, 1 session (6.5h), 2 sessions (13h).
pub const HORIZONS_5M: [usize; 8] = [1, 2, 4, 8, 16, 32, 78, 156];
pub const N_HORIZONS_5M: usize = HORIZONS_5M.len();
pub const N_SECTORS_5M: usize = 11;
pub const N_RISK_FACTORS_5M: usize = 1 + N_SECTORS_5M; // SPY + 11 GICS sector ETFs

/// Round-to-nearest-even `f32 -> bf16` bit conversion (compact 2-byte storage for native 5m panels).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    if !x.is_finite() {
        return 0;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Exact zero-cost `bf16 -> f32` bit conversion.
#[inline]
pub fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

const VOL_FLOOR_5M: f64 = 3e-4; // per-5m-bar vol floor (~26 bps/day)
const PURGE_MS: i64 = 14 * 86_400 * 1000; // 14 calendar days (~10 trading days = 780 bars > 5 * 156)
const WARMUP_BARS_5M: usize = 20 * BARS_PER_DAY_5M; // 20 sessions causal warmup
/// Chronological split boundaries (UTC ms) for multi-regime 1-year Val + 13-month dual-regime Test:
/// - inner_train: < 2023-07-01 (6.5 yrs)
/// - inner_cal:   2023-07-15 .. 2024-09-30 (1.25 yrs, strictly inside train for freezing MPC & calibrator!)
/// - val:         2024-10-15 .. 2025-10-15 (~252 trading days = 1 full year!)
/// - test:        >= 2025-11-01 (~270 trading days spanning BOTH Nov'25-Mar'26 and Mar'26-Nov'26 regimes!)
const INNER_CAL_CUT_MS: i64 = 1_688_169_600_000; // 2023-07-01T00:00:00Z
const VAL_START_CUT_MS: i64 = 1_727_740_800_000; // 2024-10-01T00:00:00Z
const TEST_START_CUT_MS: i64 = 1_760_486_400_000; // 2025-10-15T00:00:00Z

pub const SECTOR_ETFS: [&str; N_SECTORS_5M] = [
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC",
];
pub const SECTOR_NAMES: [&str; N_SECTORS_5M] = [
    "Information Technology",
    "Financials",
    "Energy",
    "Health Care",
    "Industrials",
    "Consumer Staples",
    "Consumer Discretionary",
    "Utilities",
    "Materials",
    "Real Estate",
    "Communication Services",
];
const ALL_ETFS: [&str; 22] = [
    "SPY", "QQQ", "IWM", "DIA", "TLT", "SHY", "HYG", "LQD", "SMH", "XBI", "KRE",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC",
];

#[derive(Deserialize)]
struct PolygonUniverseFile {
    entries: Vec<PolygonUniverseEntry>,
}

#[derive(Deserialize)]
struct PolygonUniverseEntry {
    symbol: String,
    #[serde(rename = "type", default)]
    kind: String,
    median_dollar_volume: f64,
    #[serde(default)]
    delisted: bool,
}

#[inline]
fn smooth_clip(x: f64, lim: f64) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    (lim * (x / lim).tanh()) as f32
}

/// Rational approximation to inverse standard normal CDF (Acklam's algorithm).
fn norm_inv(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let plow = 0.02425;
    let phigh = 1.0 - plow;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= phigh {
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

fn cs_zscore(vals: &[f32], elig: &[bool], n_t: usize, n_s: usize, clip: f64) -> Vec<u16> {
    let mut out = vec![0u16; n_t * n_s];
    out.par_chunks_mut(n_s).enumerate().for_each(|(t, dst)| {
        let base = t * n_s;
        let mut s = 0.0;
        let mut s2 = 0.0;
        let mut cnt = 0usize;
        for j in 0..n_s {
            let v = f64::from(vals[base + j]);
            if elig[base + j] && v.is_finite() {
                s += v;
                s2 += v * v;
                cnt += 1;
            }
        }
        if cnt < 10 {
            return;
        }
        let mean = s / cnt as f64;
        let sd = ((s2 / cnt as f64) - mean * mean).max(1e-12).sqrt();
        for j in 0..n_s {
            let v = f64::from(vals[base + j]);
            if elig[base + j] && v.is_finite() {
                dst[j] = f32_to_bf16(smooth_clip((v - mean) / sd, clip));
            }
        }
    });
    out
}

fn cs_rank_gauss(vals: &[f32], elig: &[bool], n_t: usize, n_s: usize) -> Vec<u16> {
    let mut out = vec![0u16; n_t * n_s];
    out.par_chunks_mut(n_s).enumerate().for_each(|(t, dst)| {
        let base = t * n_s;
        let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(n_s);
        for j in 0..n_s {
            let v = f64::from(vals[base + j]);
            if elig[base + j] && v.is_finite() {
                pairs.push((v, j));
            }
        }
        let m = pairs.len();
        if m < 10 {
            return;
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let denom = (m + 1) as f64;
        let mut i = 0;
        while i < m {
            let mut k = i + 1;
            while k < m && pairs[k].0 == pairs[i].0 {
                k += 1;
            }
            let avg_rank = 0.5 * ((i + 1) as f64 + k as f64);
            let z = f32_to_bf16(norm_inv(avg_rank / denom).clamp(-3.5, 3.5) as f32);
            for p in &pairs[i..k] {
                dst[p.1] = z;
            }
            i = k;
        }
    });
    out
}

fn map_sector_name(name: &str) -> Option<usize> {
    let lc = name.to_ascii_lowercase();
    for (i, s) in SECTOR_NAMES.iter().enumerate() {
        if lc == s.to_ascii_lowercase() {
            return Some(i);
        }
    }
    if lc.contains("tech") {
        Some(0)
    } else if lc.contains("financ") {
        Some(1)
    } else if lc.contains("energ") {
        Some(2)
    } else if lc.contains("health") {
        Some(3)
    } else if lc.contains("industr") {
        Some(4)
    } else if lc.contains("staple") {
        Some(5)
    } else if lc.contains("discret") {
        Some(6)
    } else if lc.contains("utilit") {
        Some(7)
    } else if lc.contains("mater") {
        Some(8)
    } else if lc.contains("real estate") {
        Some(9)
    } else if lc.contains("commun") || lc.contains("telecom") {
        Some(10)
    } else {
        None
    }
}

/// Complete synchronized 5-minute cross-sectional intraday panel (compact BF16 storage for native 5m grid).
pub struct Intraday5mPanel {
    /// Total 5-minute regular-session timestamps on master clock.
    pub n_5m: usize,
    /// Total decision timestamps (`stride = 1` => native every-5-minute grid!).
    pub n_dec: usize,
    pub decision_stride: usize,
    pub n_slots_per_day: usize,
    pub n_stocks: usize,
    pub n_sectors: i64,
    pub f_stock: usize,
    pub f_macro: usize,
    pub symbols: Vec<String>,
    pub delisted: Vec<bool>,
    pub sector_ids: Vec<i64>,
    pub stock_feature_names: Vec<String>,
    pub macro_feature_names: Vec<String>,
    /// Master 5-min timestamps (ms) [n_5m]
    pub ts_5m_ms: Vec<i64>,
    /// Decision index -> 5-min index [n_dec]
    pub dec_to_5m: Vec<usize>,
    /// Decision timestamps (ms) [n_dec]
    pub dec_ts_ms: Vec<i64>,
    /// Decision time-of-day slot `0..n_slots_per_day` [n_dec]
    pub dec_tod_slot: Vec<usize>,
    /// Exact 5-minute bar slot `0..78` (`0 = 09:30`, `76 = 15:50`) [n_dec]
    pub dec_tod_5m: Vec<u8>,
    /// True iff executing at decision `k` holds across an overnight/holiday boundary (`day(m_next+1) != day(m+1)`).
    pub is_overnight_step: Vec<bool>,
    /// Orthogonal 5-minute primitives `[n_5m * n_stocks * N_PRIM_5M]` stored as BF16 bits (`u16`).
    pub prim_5m: Vec<u16>,
    /// Decision-point tabular + cross-sectional features `[n_dec * n_stocks * f_stock]` as BF16 bits (`u16`).
    pub stock_features: Vec<u16>,
    /// Decision-point macro + ToD features `[n_dec * f_macro]`
    pub macro_features: Vec<f32>,
    /// Executable raw VWAP log returns `ln(vwap_{m+1+h} / vwap_{m+1})` `[n_dec * n_stocks * N_HORIZONS_5M]` (BF16).
    pub y_exec_raw: Vec<u16>,
    /// Cross-sectional demeaned & vol-normalized target `[n_dec * n_stocks * N_HORIZONS_5M]` (BF16).
    pub y_exec_z: Vec<u16>,
    /// High-SNR ex-ante beta-adjusted & sector-neutralized residual target `[n_dec * n_stocks * N_HORIZONS_5M]` (BF16).
    pub y_sec_resid_z: Vec<u16>,
    /// Target validity mask `[n_dec * n_stocks * N_HORIZONS_5M]`
    pub y_valid: Vec<bool>,
    /// Forward realized 5m range vol ratio `ln(fwd_rv / sig_1d)` `[n_dec * n_stocks * N_HORIZONS_5M]` (BF16).
    pub y_fwd_log_rv: Vec<u16>,
    /// Single-step executable VWAP return `ln(vwap_{m_next+1} / vwap_{m+1})` `[n_dec * n_stocks]`
    pub step_exec_ret: Vec<f32>,
    /// Causal 5-min bar vol (1-session realized std per 5m bar) `[n_dec * n_stocks]`
    pub sigma_bar: Vec<f32>,
    /// Causal trailing 20d median 5-min bar dollar volume `[n_dec * n_stocks]`
    pub bar_adv_5m: Vec<f32>,
    /// Causal trailing 20d median daily dollar volume (`78 * bar_adv_5m`) `[n_dec * n_stocks]`
    pub daily_adv: Vec<f32>,
    /// Causal market beta `[n_dec * n_stocks]`
    pub beta_mkt: Vec<f32>,
    /// Strictly causal investable eligibility at decision `t` `[n_dec * n_stocks]`
    pub eligible: Vec<bool>,
    /// SPY next-bar to next-decision-bar executable VWAP return `[n_dec]`
    pub spy_step_ret: Vec<f32>,
    /// Strictly causal past-step factor returns `[n_dec * N_RISK_FACTORS_5M]` (`[SPY, XLK..XLC]`) for MPC covariance!
    pub factor_past_ret: Vec<f32>,
    /// Full training split (`< 2024-10-01`)
    pub train_idx: Vec<usize>,
    /// Inner training split strictly inside `train_idx` (`< 2023-07-01`) for train-only calibrator/MPC fitting
    pub inner_train_idx: Vec<usize>,
    /// Inner calibration split strictly inside `train_idx` (`2023-07-15 .. 2024-09-30`) for freezing MPC hyperparams
    pub inner_cal_idx: Vec<usize>,
    /// Full-year purged Validation split (`2024-10-15 .. 2025-10-15`, ~252 days)
    pub val_idx: Vec<usize>,
    /// 13-month dual-regime purged Test split (`>= 2025-11-01`, ~270 days)
    pub test_idx: Vec<usize>,
}

impl Intraday5mPanel {
    #[inline]
    pub fn sf(&self, idx: usize) -> f32 {
        bf16_to_f32(self.stock_features[idx])
    }
    #[inline]
    pub fn y_raw(&self, idx: usize) -> f32 {
        bf16_to_f32(self.y_exec_raw[idx])
    }
    #[inline]
    pub fn y_z(&self, idx: usize) -> f32 {
        bf16_to_f32(self.y_exec_z[idx])
    }
    #[inline]
    pub fn y_res(&self, idx: usize) -> f32 {
        bf16_to_f32(self.y_sec_resid_z[idx])
    }
    #[inline]
    pub fn y_lrv(&self, idx: usize) -> f32 {
        bf16_to_f32(self.y_fwd_log_rv[idx])
    }
}

#[derive(Serialize, Deserialize)]
struct PanelCacheHeader {
    n_5m: usize,
    n_dec: usize,
    decision_stride: usize,
    n_slots_per_day: usize,
    n_stocks: usize,
    n_sectors: i64,
    f_stock: usize,
    f_macro: usize,
    horizons: Vec<usize>,
    symbols: Vec<String>,
    delisted: Vec<bool>,
    sector_ids: Vec<i64>,
    stock_feature_names: Vec<String>,
    macro_feature_names: Vec<String>,
    ts_5m_ms: Vec<i64>,
    dec_to_5m: Vec<usize>,
    dec_ts_ms: Vec<i64>,
    dec_tod_slot: Vec<usize>,
    dec_tod_5m: Vec<u8>,
    is_overnight_step: Vec<bool>,
    train_idx: Vec<usize>,
    inner_train_idx: Vec<usize>,
    inner_cal_idx: Vec<usize>,
    val_idx: Vec<usize>,
    test_idx: Vec<usize>,
}

fn write_u16_vec<W: std::io::Write>(w: &mut W, v: &[u16]) -> std::io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    w.write_all(bytes)
}
fn read_u16_vec<R: std::io::Read>(r: &mut R) -> std::io::Result<Vec<u16>> {
    let mut len_b = [0u8; 8];
    r.read_exact(&mut len_b)?;
    let n = u64::from_le_bytes(len_b) as usize;
    let mut v = vec![0u16; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 2) };
    r.read_exact(bytes)?;
    Ok(v)
}
fn write_f32_vec<W: std::io::Write>(w: &mut W, v: &[f32]) -> std::io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    w.write_all(bytes)
}
fn read_f32_vec<R: std::io::Read>(r: &mut R) -> std::io::Result<Vec<f32>> {
    let mut len_b = [0u8; 8];
    r.read_exact(&mut len_b)?;
    let n = u64::from_le_bytes(len_b) as usize;
    let mut v = vec![0.0f32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}
fn write_bool_vec<W: std::io::Write>(w: &mut W, v: &[bool]) -> std::io::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) };
    w.write_all(bytes)
}
fn read_bool_vec<R: std::io::Read>(r: &mut R) -> std::io::Result<Vec<bool>> {
    let mut len_b = [0u8; 8];
    r.read_exact(&mut len_b)?;
    let n = u64::from_le_bytes(len_b) as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    Ok(buf.into_iter().map(|b| b != 0).collect())
}

struct EtStamp {
    date: NaiveDate,
    min_of_day: u32,
    dow: u32,
}

#[inline]
fn et_stamp(ts_ms: i64) -> EtStamp {
    let dt = New_York
        .timestamp_millis_opt(ts_ms)
        .single()
        .or_else(|| New_York.timestamp_millis_opt(ts_ms).earliest())
        .expect("valid timestamp");
    EtStamp {
        date: dt.date_naive(),
        min_of_day: dt.hour() * 60 + dt.minute(),
        dow: dt.weekday().num_days_from_monday(),
    }
}

struct PerStock5m {
    exec_px: Vec<f64>,
    tot_var: Vec<f64>,
    sig_1d: Vec<f64>,
    bar_adv: Vec<f64>,
    beta_mkt: Vec<f64>,
    elig: Vec<bool>,
    /// `[n_5m * N_PRIM_5M]` as BF16 bits
    prim: Vec<u16>,
    /// Direct non-CS features at decision timestamps `[n_dec][48]` as BF16 bits
    dec_direct: Vec<[u16; 48]>,
    // Raw values at decision timestamps for cross-sectional / sector-relative / leader-lag passes
    dec_r30m: Vec<f32>,
    dec_r1h: Vec<f32>,
    dec_r4h: Vec<f32>,
    dec_r1d: Vec<f32>,
    dec_r5d: Vec<f32>,
    dec_gap: Vec<f32>,
    dec_vwap_dev: Vec<f32>,
    dec_tod_vol: Vec<f32>,
    dec_trade_sz: Vec<f32>,
    dec_sig1d: Vec<f32>,
    dec_log_adv: Vec<f32>,
    dec_amihud: Vec<f32>,
}

const CACHE_MAGIC_I5M2: &[u8; 4] = b"I5M2";

impl Intraday5mPanel {
    fn save_binary(&self, path: &Path) -> Result<u64> {
        use std::io::Write;
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let tmp = path.with_extension("tmp");
        let file = std::fs::File::create(&tmp)?;
        let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        w.write_all(CACHE_MAGIC_I5M2)?;
        let hdr = PanelCacheHeader {
            n_5m: self.n_5m,
            n_dec: self.n_dec,
            decision_stride: self.decision_stride,
            n_slots_per_day: self.n_slots_per_day,
            n_stocks: self.n_stocks,
            n_sectors: self.n_sectors,
            f_stock: self.f_stock,
            f_macro: self.f_macro,
            horizons: HORIZONS_5M.to_vec(),
            symbols: self.symbols.clone(),
            delisted: self.delisted.clone(),
            sector_ids: self.sector_ids.clone(),
            stock_feature_names: self.stock_feature_names.clone(),
            macro_feature_names: self.macro_feature_names.clone(),
            ts_5m_ms: self.ts_5m_ms.clone(),
            dec_to_5m: self.dec_to_5m.clone(),
            dec_ts_ms: self.dec_ts_ms.clone(),
            dec_tod_slot: self.dec_tod_slot.clone(),
            dec_tod_5m: self.dec_tod_5m.clone(),
            is_overnight_step: self.is_overnight_step.clone(),
            train_idx: self.train_idx.clone(),
            inner_train_idx: self.inner_train_idx.clone(),
            inner_cal_idx: self.inner_cal_idx.clone(),
            val_idx: self.val_idx.clone(),
            test_idx: self.test_idx.clone(),
        };
        let hdr_bytes = postcard::to_allocvec(&hdr)?;
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        write_u16_vec(&mut w, &self.prim_5m)?;
        write_u16_vec(&mut w, &self.stock_features)?;
        write_f32_vec(&mut w, &self.macro_features)?;
        write_u16_vec(&mut w, &self.y_exec_raw)?;
        write_u16_vec(&mut w, &self.y_exec_z)?;
        write_u16_vec(&mut w, &self.y_sec_resid_z)?;
        write_bool_vec(&mut w, &self.y_valid)?;
        write_u16_vec(&mut w, &self.y_fwd_log_rv)?;
        write_f32_vec(&mut w, &self.step_exec_ret)?;
        write_f32_vec(&mut w, &self.sigma_bar)?;
        write_f32_vec(&mut w, &self.bar_adv_5m)?;
        write_f32_vec(&mut w, &self.daily_adv)?;
        write_f32_vec(&mut w, &self.beta_mkt)?;
        write_bool_vec(&mut w, &self.eligible)?;
        write_f32_vec(&mut w, &self.spy_step_ret)?;
        write_f32_vec(&mut w, &self.factor_past_ret)?;
        w.flush()?;
        drop(w);
        let len = std::fs::metadata(&tmp)?.len();
        std::fs::rename(&tmp, path)?;
        Ok(len)
    }

    fn load_binary(path: &Path, max_equities: usize, decision_stride: usize) -> Result<Option<Self>> {
        use std::io::Read;
        let file = std::fs::File::open(path)?;
        let mut r = std::io::BufReader::with_capacity(8 * 1024 * 1024, file);
        let mut magic = [0u8; 4];
        if r.read_exact(&mut magic).is_err() || &magic != CACHE_MAGIC_I5M2 {
            return Ok(None);
        }
        let mut hlen_b = [0u8; 8];
        r.read_exact(&mut hlen_b)?;
        let hlen = u64::from_le_bytes(hlen_b) as usize;
        let mut hdr_bytes = vec![0u8; hlen];
        r.read_exact(&mut hdr_bytes)?;
        let hdr: PanelCacheHeader = postcard::from_bytes(&hdr_bytes)?;
        if hdr.decision_stride != decision_stride
            || hdr.horizons != HORIZONS_5M
            || hdr.n_stocks > max_equities
            || hdr.n_stocks < (max_equities * 8) / 10
        {
            return Ok(None);
        }
        let prim_5m = read_u16_vec(&mut r)?;
        let stock_features = read_u16_vec(&mut r)?;
        let macro_features = read_f32_vec(&mut r)?;
        let y_exec_raw = read_u16_vec(&mut r)?;
        let y_exec_z = read_u16_vec(&mut r)?;
        let y_sec_resid_z = read_u16_vec(&mut r)?;
        let y_valid = read_bool_vec(&mut r)?;
        let y_fwd_log_rv = read_u16_vec(&mut r)?;
        let step_exec_ret = read_f32_vec(&mut r)?;
        let sigma_bar = read_f32_vec(&mut r)?;
        let bar_adv_5m = read_f32_vec(&mut r)?;
        let daily_adv = read_f32_vec(&mut r)?;
        let beta_mkt = read_f32_vec(&mut r)?;
        let eligible = read_bool_vec(&mut r)?;
        let spy_step_ret = read_f32_vec(&mut r)?;
        let factor_past_ret = read_f32_vec(&mut r)?;
        Ok(Some(Self {
            n_5m: hdr.n_5m,
            n_dec: hdr.n_dec,
            decision_stride: hdr.decision_stride,
            n_slots_per_day: hdr.n_slots_per_day,
            n_stocks: hdr.n_stocks,
            n_sectors: hdr.n_sectors,
            f_stock: hdr.f_stock,
            f_macro: hdr.f_macro,
            symbols: hdr.symbols,
            delisted: hdr.delisted,
            sector_ids: hdr.sector_ids,
            stock_feature_names: hdr.stock_feature_names,
            macro_feature_names: hdr.macro_feature_names,
            ts_5m_ms: hdr.ts_5m_ms,
            dec_to_5m: hdr.dec_to_5m,
            dec_ts_ms: hdr.dec_ts_ms,
            dec_tod_slot: hdr.dec_tod_slot,
            dec_tod_5m: hdr.dec_tod_5m,
            is_overnight_step: hdr.is_overnight_step,
            prim_5m,
            stock_features,
            macro_features,
            y_exec_raw,
            y_exec_z,
            y_sec_resid_z,
            y_valid,
            y_fwd_log_rv,
            step_exec_ret,
            sigma_bar,
            bar_adv_5m,
            daily_adv,
            beta_mkt,
            eligible,
            spy_step_ret,
            factor_past_ret,
            train_idx: hdr.train_idx,
            inner_train_idx: hdr.inner_train_idx,
            inner_cal_idx: hdr.inner_cal_idx,
            val_idx: hdr.val_idx,
            test_idx: hdr.test_idx,
        }))
    }

    /// Load cached panel if present and matching `(max_equities, decision_stride, HORIZONS_5M)`,
    /// otherwise build directly from `long_data/bars/*.300.bars` and save streaming binary cache.
    pub fn load_or_build(
        bars_dir: &Path,
        universe_path: &Path,
        daily_meta_path: Option<&Path>,
        max_equities: usize,
        decision_stride: usize,
        start_year: i32,
        cache_path: Option<&Path>,
    ) -> Result<Self> {
        if let Some(cp) = cache_path {
            if cp.is_file() {
                let t0 = std::time::Instant::now();
                if let Ok(Some(panel)) = Self::load_binary(cp, max_equities, decision_stride) {
                    println!(
                        "Loaded cached 5m panel in {:.2}s: T_5m={}, T_dec={} (stride={}), N={} ({} delisted), H={}, F_stock={}, F_macro={} | train={} (cal={}), val={}, test={}",
                        t0.elapsed().as_secs_f64(),
                        panel.n_5m,
                        panel.n_dec,
                        panel.decision_stride,
                        panel.n_stocks,
                        panel.delisted.iter().filter(|&&d| d).count(),
                        N_HORIZONS_5M,
                        panel.f_stock,
                        panel.f_macro,
                        panel.train_idx.len(),
                        panel.inner_cal_idx.len(),
                        panel.val_idx.len(),
                        panel.test_idx.len(),
                    );
                    return Ok(panel);
                }
            }
        }
        let panel = Self::build(bars_dir, universe_path, daily_meta_path, max_equities, decision_stride, start_year)?;
        if let Some(cp) = cache_path {
            if let Ok(len) = panel.save_binary(cp) {
                println!(
                    "Saved streaming binary 5m panel cache ({:.1} MB) -> {}",
                    len as f64 / 1e6,
                    cp.display()
                );
            }
        }
        Ok(panel)
    }

    pub fn build(
        bars_dir: &Path,
        universe_path: &Path,
        daily_meta_path: Option<&Path>,
        max_equities: usize,
        decision_stride: usize,
        start_year: i32,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let stride = decision_stride.max(1);
        let raw_u = std::fs::read_to_string(universe_path)
            .with_context(|| format!("read {}", universe_path.display()))?;
        let uni: PolygonUniverseFile = serde_json::from_str(&raw_u)?;

        // Optional known GICS sector map from universe_daily.json (strictly static metadata)
        let mut known_sector: HashMap<String, usize> = HashMap::new();
        if let Some(dp) = daily_meta_path {
            if dp.is_file() {
                if let Ok(txt) = std::fs::read_to_string(dp) {
                    if let Ok(dm) = serde_json::from_str::<DailyUniverseMeta>(&txt) {
                        for s in dm.symbols {
                            if let Some(idx) = map_sector_name(&s.sector) {
                                known_sector.insert(s.symbol, idx);
                            }
                        }
                    }
                }
            }
        }

        // 1. Master 5-minute regular-session clock from SPY.300.bars (09:30..15:55 ET)
        let spy_path = bar_file_path(bars_dir, "SPY", RES_5M_SECS);
        let spy_file = BarFile::open(&spy_path)
            .with_context(|| format!("open SPY 5m bars at {}", spy_path.display()))?;
        let start_ms = chrono::Utc
            .with_ymd_and_hms(start_year, 1, 1, 0, 0, 0)
            .single()
            .unwrap()
            .timestamp_millis();

        let mut ts_5m_ms: Vec<i64> = Vec::with_capacity(200_000);
        let mut day_ids: Vec<u32> = Vec::with_capacity(200_000);
        let mut tod_5m: Vec<usize> = Vec::with_capacity(200_000); // 0..78
        let mut dow_5m: Vec<u32> = Vec::with_capacity(200_000);
        let mut is_day_open: Vec<bool> = Vec::with_capacity(200_000);
        let mut last_date: Option<NaiveDate> = None;
        let mut cur_day_id = 0u32;

        for b in spy_file.bars() {
            let ts = b.ts();
            if ts < start_ms {
                continue;
            }
            let st = et_stamp(ts);
            if st.min_of_day < 9 * 60 + 30 || st.min_of_day > 15 * 60 + 55 {
                continue;
            }
            let slot = ((st.min_of_day - (9 * 60 + 30)) / 5) as usize;
            if slot >= BARS_PER_DAY_5M {
                continue;
            }
            let new_day = last_date != Some(st.date);
            if new_day {
                if last_date.is_some() {
                    cur_day_id += 1;
                }
                last_date = Some(st.date);
            }
            ts_5m_ms.push(ts);
            day_ids.push(cur_day_id);
            tod_5m.push(slot);
            dow_5m.push(st.dow);
            is_day_open.push(new_day);
        }
        let n_5m = ts_5m_ms.len();
        if n_5m < WARMUP_BARS_5M + 500 {
            bail!("SPY 5m master clock too short: {n_5m} bars");
        }
        let ts_to_idx: HashMap<i64, usize> =
            ts_5m_ms.iter().enumerate().map(|(i, &t)| (t, i)).collect();

        // Build decision grid: strictly inside regular session, skipping the final 5-min bar of the day
        // (15:55 ET) so `vwap_{m+1}` stays in the same regular session (`09:35..15:55 ET`).
        let n_slots_per_day = (BARS_PER_DAY_5M - 1) / stride;
        let mut dec_to_5m: Vec<usize> = Vec::with_capacity(n_5m / stride + 1);
        let mut dec_ts_ms: Vec<i64> = Vec::with_capacity(n_5m / stride + 1);
        let mut dec_tod_slot: Vec<usize> = Vec::with_capacity(n_5m / stride + 1);
        let mut dec_tod_5m: Vec<u8> = Vec::with_capacity(n_5m / stride + 1);
        for m in WARMUP_BARS_5M..n_5m.saturating_sub(1 + *HORIZONS_5M.last().unwrap()) {
            let slot5 = tod_5m[m];
            if slot5 % stride == 0 && (slot5 / stride) < n_slots_per_day {
                dec_to_5m.push(m);
                dec_ts_ms.push(ts_5m_ms[m]);
                dec_tod_slot.push(slot5 / stride);
                dec_tod_5m.push(slot5 as u8);
            }
        }
        let n_dec = dec_to_5m.len();
        let mut is_overnight_step = vec![false; n_dec];
        for k in 0..n_dec.saturating_sub(1) {
            let m0 = dec_to_5m[k] + 1;
            let m1 = dec_to_5m[k + 1] + 1;
            if m1 < n_5m && day_ids[m1] != day_ids[m0] {
                is_overnight_step[k] = true;
            }
        }

        // 2. Load Macro & Sector ETFs onto master 5m clock (extracting clean VWAP execution prices!)
        let load_etf_5m = |sym: &str| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut ex = vec![f64::NAN; n_5m];
            let mut cl = vec![f64::NAN; n_5m];
            let mut r1 = vec![0.0f64; n_5m];
            let p = bar_file_path(bars_dir, sym, RES_5M_SECS);
            if let Ok(f) = BarFile::open(&p) {
                for b in f.bars() {
                    if let Some(&idx) = ts_to_idx.get(&b.ts()) {
                        let o = f64::from(b.open);
                        let c = f64::from(b.close);
                        let vw = f64::from(b.vwap);
                        if o.is_finite() && c.is_finite() && o > 0.0 && c > 0.0 {
                            ex[idx] = if vw.is_finite() && vw > 0.0 { vw } else { o };
                            cl[idx] = c;
                        }
                    }
                }
                let mut prev = f64::NAN;
                for i in 0..n_5m {
                    if cl[i].is_finite() {
                        if prev.is_finite() {
                            r1[i] = (cl[i] / prev).ln().clamp(-0.15, 0.15);
                        }
                        prev = cl[i];
                    } else if prev.is_finite() {
                        cl[i] = prev;
                    }
                }
            }
            (ex, cl, r1)
        };

        let mut etf_close: HashMap<&'static str, Vec<f64>> = HashMap::new();
        let mut etf_r1: HashMap<&'static str, Vec<f64>> = HashMap::new();
        let mut spy_exec = vec![f64::NAN; n_5m];
        for &sym in &ALL_ETFS {
            let (ex, cl, r1) = load_etf_5m(sym);
            if sym == "SPY" {
                spy_exec = ex;
            }
            etf_close.insert(sym, cl);
            etf_r1.insert(sym, r1);
        }
        let spy_r1 = etf_r1["SPY"].clone();
        let sector_etf_r1: Vec<Vec<f64>> = SECTOR_ETFS.iter().map(|s| etf_r1[s].clone()).collect();

        // SPY single-step executable VWAP return across decision grid
        let mut spy_step_ret = vec![0.0f32; n_dec];
        for k in 0..n_dec.saturating_sub(1) {
            let m0 = dec_to_5m[k] + 1;
            let m1 = dec_to_5m[k + 1] + 1;
            if m1 < n_5m && spy_exec[m0].is_finite() && spy_exec[m1].is_finite() && spy_exec[m0] > 0.0 && spy_exec[m1] > 0.0 {
                spy_step_ret[k] = (spy_exec[m1] / spy_exec[m0]).ln() as f32;
            }
        }
        // Strictly causal past-step factor returns `[n_dec * N_RISK_FACTORS_5M]` ([SPY, XLK..XLC]) for MPC covariance!
        let mut factor_past_ret = vec![0.0f32; n_dec * N_RISK_FACTORS_5M];
        let risk_syms: [&str; N_RISK_FACTORS_5M] = [
            "SPY", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC",
        ];
        for (fi, &sym) in risk_syms.iter().enumerate() {
            let cl = &etf_close[sym];
            for k in 1..n_dec {
                let m0 = dec_to_5m[k - 1];
                let m1 = dec_to_5m[k];
                if cl[m0].is_finite() && cl[m1].is_finite() && cl[m0] > 0.0 && cl[m1] > 0.0 {
                    factor_past_ret[k * N_RISK_FACTORS_5M + fi] = (cl[m1] / cl[m0]).ln().clamp(-0.20, 0.20) as f32;
                }
            }
        }

        // 3. Select top `max_equities` liquid US equities (CS + ADRC, active AND delisted!) present on disk
        let mut symbols: Vec<String> = Vec::with_capacity(max_equities);
        let mut delisted: Vec<bool> = Vec::with_capacity(max_equities);
        let mut init_sector: Vec<Option<usize>> = Vec::with_capacity(max_equities);
        for e in &uni.entries {
            if symbols.len() >= max_equities {
                break;
            }
            if e.kind != "CS" && e.kind != "ADRC" {
                continue;
            }
            if e.median_dollar_volume < 1_000_000.0 {
                continue;
            }
            let p = bar_file_path(bars_dir, &e.symbol, RES_5M_SECS);
            if !p.is_file() {
                continue;
            }
            if let Ok(meta) = p.metadata() {
                if meta.len() < 64 + 36 * 2000 {
                    continue;
                }
            } else {
                continue;
            }
            init_sector.push(known_sector.get(&e.symbol).copied());
            symbols.push(e.symbol.clone());
            delisted.push(e.delisted);
        }
        let n_stocks = symbols.len();
        if n_stocks < 50 {
            bail!("only {n_stocks} equity .300.bars files available in {}", bars_dir.display());
        }
        let n_delisted = delisted.iter().filter(|&&d| d).count();
        println!(
            "Building pure-Rust 5m intraday panel: T_5m={n_5m}, T_dec={n_dec} (stride={stride}), N={n_stocks} ({n_delisted} delisted)..."
        );

        // Train cutoff index on 5m clock (for causal train-only empirical sector assignment of unknown tickers)
        let train_cut_5m = ts_5m_ms
            .partition_point(|&t| t < PINNED_SPLIT_BOUNDS.0)
            .min(n_5m);

        // Precompute `date_to_day` ONCE outside the parallel stock loop (avoids 140M redundant tz lookups!)
        let max_day = (*day_ids.last().unwrap_or(&0) as usize) + 1;
        let mut date_to_day: HashMap<NaiveDate, usize> = HashMap::with_capacity(max_day);
        for i in 0..n_5m {
            if is_day_open[i] {
                date_to_day.insert(et_stamp(ts_5m_ms[i]).date, day_ids[i] as usize);
            }
        }

        // 4. Parallel per-stock 5-minute feature extraction (using all CPU cores!)
        let per_stock_res: Vec<(usize, PerStock5m)> = (0..n_stocks)
            .into_par_iter()
            .map(|j| {
                let path = bar_file_path(bars_dir, &symbols[j], RES_5M_SECS);
                let file = BarFile::open(&path).expect("bar file checked above");
                let mut open = vec![f64::NAN; n_5m];
                let mut high = vec![f64::NAN; n_5m];
                let mut low = vec![f64::NAN; n_5m];
                let mut close = vec![f64::NAN; n_5m];
                let mut vol = vec![0.0f64; n_5m];
                let mut vwap = vec![f64::NAN; n_5m];
                let mut trades = vec![0.0f64; n_5m];
                // Pre-market summary per regular-session day_id
                let mut pre_open = vec![f64::NAN; max_day];
                let mut pre_close = vec![f64::NAN; max_day];
                let mut pre_vol = vec![0.0f64; max_day];

                for b in file.bars() {
                    let ts = b.ts();
                    if ts < start_ms {
                        continue;
                    }
                    if let Some(&idx) = ts_to_idx.get(&ts) {
                        let o = f64::from(b.open);
                        let h = f64::from(b.high);
                        let l = f64::from(b.low);
                        let c = f64::from(b.close);
                        if o.is_finite() && h.is_finite() && l.is_finite() && c.is_finite() && o > 0.0 && l > 0.0 {
                            open[idx] = o;
                            high[idx] = h.max(o).max(c);
                            low[idx] = l.min(o).min(c);
                            close[idx] = c;
                            let v = f64::from(b.volume);
                            vol[idx] = if v.is_finite() && v > 0.0 { v } else { 0.0 };
                            let vw = f64::from(b.vwap);
                            vwap[idx] = if vw.is_finite() && vw > 0.0 { vw } else { (o + h + l + c) * 0.25 };
                            trades[idx] = f64::from(b.trades);
                        }
                    } else {
                        // Capture strictly causal pre-market (04:00..09:25 ET) activity for today's session!
                        let st = et_stamp(ts);
                        if st.min_of_day >= 4 * 60 && st.min_of_day < 9 * 60 + 30 {
                            if let Some(&did) = date_to_day.get(&st.date) {
                                let o = f64::from(b.open);
                                let c = f64::from(b.close);
                                let v = f64::from(b.volume);
                                if o.is_finite() && c.is_finite() && o > 0.0 && c > 0.0 {
                                    if !pre_open[did].is_finite() {
                                        pre_open[did] = o;
                                    }
                                    pre_close[did] = c;
                                    if v.is_finite() && v > 0.0 {
                                        pre_vol[did] += v;
                                    }
                                }
                            }
                        }
                    }
                }

                // Compute 5-min returns & bar variances
                let mut r_5m = vec![f64::NAN; n_5m];
                let mut r_oc = vec![f64::NAN; n_5m];
                let mut r_gap = vec![f64::NAN; n_5m];
                let mut tot_var = vec![f64::NAN; n_5m];
                let mut dv_5m = vec![0.0f64; n_5m];
                let mut last_c = f64::NAN;
                for t in 0..n_5m {
                    if close[t].is_finite() {
                        let o = open[t];
                        let h = high[t];
                        let l = low[t];
                        let c = close[t];
                        r_oc[t] = (c / o).ln().clamp(-0.35, 0.35);
                        let hl = (h / l).ln();
                        let gk = 0.5 * hl * hl - (2.0 * 2.0_f64.ln() - 1.0) * r_oc[t] * r_oc[t];
                        let mut tv = gk.max(0.0);
                        if last_c.is_finite() {
                            r_5m[t] = (c / last_c).ln().clamp(-0.35, 0.35);
                            r_gap[t] = (o / last_c).ln().clamp(-0.35, 0.35);
                            tv += r_gap[t] * r_gap[t];
                        }
                        tot_var[t] = tv;
                        dv_5m[t] = c * vol[t];
                        last_c = c;
                    }
                }

                // Assign sector: known GICS sector OR strictly train-only highest correlation to 11 Sector ETFs
                let sec_id = if let Some(s) = init_sector[j] {
                    s
                } else {
                    let mut best_s = 0usize;
                    let mut best_corr = f64::NEG_INFINITY;
                    for s in 0..N_SECTORS_5M {
                        let er = &sector_etf_r1[s];
                        let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut cnt) =
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                        // Subsample every 6th bar on TRAIN strictly for fast exact correlation
                        for t in (0..train_cut_5m).step_by(6) {
                            let x = r_5m[t];
                            if x.is_finite() {
                                let y = er[t];
                                sx += x;
                                sy += y;
                                sxx += x * x;
                                syy += y * y;
                                sxy += x * y;
                                cnt += 1.0;
                            }
                        }
                        if cnt >= 100.0 {
                            let cov = sxy - sx * sy / cnt;
                            let vx = (sxx - sx * sx / cnt).max(1e-12);
                            let vy = (syy - sy * sy / cnt).max(1e-12);
                            let corr = cov / (vx * vy).sqrt();
                            if corr > best_corr {
                                best_corr = corr;
                                best_s = s;
                            }
                        }
                    }
                    best_s
                };
                let own_sec_r = &sector_etf_r1[sec_id];

                // Causal prefix sums for O(1) rolling windows across all 190k 5m bars!
                let mut ps_cnt = vec![0usize; n_5m + 1];
                let mut ps_var = vec![0.0f64; n_5m + 1];
                let mut ps_rv_pos = vec![0.0f64; n_5m + 1];
                let mut ps_rv_neg = vec![0.0f64; n_5m + 1];
                let mut ps_r3 = vec![0.0f64; n_5m + 1];
                let mut ps_absr = vec![0.0f64; n_5m + 1];
                let mut ps_dv = vec![0.0f64; n_5m + 1];
                let mut ps_ami = vec![0.0f64; n_5m + 1];
                let mut ps_rm = vec![0.0f64; n_5m + 1];
                let mut ps_mm = vec![0.0f64; n_5m + 1];
                let mut ps_rs = vec![0.0f64; n_5m + 1];
                let mut ps_ss = vec![0.0f64; n_5m + 1];
                let mut ps_on = vec![0.0f64; n_5m + 1]; // overnight gaps (at tod==0)
                let mut ps_id = vec![0.0f64; n_5m + 1]; // intraday returns (at tod>0 + tod==0 oc)
                let mut ps_signed_flow = vec![0.0f64; n_5m + 1];

                // Trailing 20-day same-ToD exponential moving averages for vol, trades, avg_trade_sz, range!
                let mut tod_vol_ema = [0.0f64; BARS_PER_DAY_5M];
                let mut tod_tr_ema = [0.0f64; BARS_PER_DAY_5M];
                let mut tod_sz_ema = [0.0f64; BARS_PER_DAY_5M];
                let mut tod_cnt = [0usize; BARS_PER_DAY_5M];
                let mut tod_rel_vol = vec![0.0f64; n_5m];
                let mut tod_rel_tr = vec![0.0f64; n_5m];
                let mut avg_tr_sz_z = vec![0.0f64; n_5m];

                // Session-running accumulators (reset strictly at `is_day_open[t]`)
                let mut sess_open = f64::NAN;
                let mut prev_day_close = f64::NAN;
                let mut cur_day_last_close = f64::NAN;
                let mut sess_high = f64::NAN;
                let mut sess_low = f64::NAN;
                let mut sess_vwap_num = 0.0f64;
                let mut sess_vwap_den = 0.0f64;
                let mut sess_open_30m_ret = 0.0f64;
                let mut sess_gap = 0.0f64;
                let mut sess_pre_ret = 0.0f64;
                let mut sess_pre_vol = 0.0f64;
                let mut sess_vwap_dev = vec![0.0f64; n_5m];
                let mut ret_from_open = vec![0.0f64; n_5m];
                let mut pos_day_rng = vec![0.0f64; n_5m];
                let mut open_30m_arr = vec![0.0f64; n_5m];
                let mut gap_arr = vec![0.0f64; n_5m];
                let mut pre_ret_arr = vec![0.0f64; n_5m];
                let mut pre_vsh_arr = vec![0.0f64; n_5m];
                let mut pv_corr_x = vec![0.0f64; n_5m];
                let mut pv_corr_y = vec![0.0f64; n_5m];
                let mut prev_lvol = f64::NAN;

                for t in 0..n_5m {
                    if is_day_open[t] {
                        if cur_day_last_close.is_finite() {
                            prev_day_close = cur_day_last_close;
                        }
                        sess_open = open[t];
                        sess_high = high[t];
                        sess_low = low[t];
                        sess_vwap_num = 0.0;
                        sess_vwap_den = 0.0;
                        sess_open_30m_ret = 0.0;
                        sess_gap = if sess_open.is_finite() && prev_day_close.is_finite() {
                            (sess_open / prev_day_close).ln().clamp(-0.35, 0.35)
                        } else {
                            0.0
                        };
                        let did = day_ids[t] as usize;
                        sess_pre_ret = if pre_close[did].is_finite() && prev_day_close.is_finite() {
                            (pre_close[did] / prev_day_close).ln().clamp(-0.35, 0.35)
                        } else if pre_close[did].is_finite() && pre_open[did].is_finite() {
                            (pre_close[did] / pre_open[did]).ln().clamp(-0.35, 0.35)
                        } else {
                            0.0
                        };
                        sess_pre_vol = pre_vol[did];
                    }

                    let slot = tod_5m[t];
                    if close[t].is_finite() {
                        if !sess_open.is_finite() {
                            sess_open = open[t];
                        }
                        sess_high = if sess_high.is_finite() { sess_high.max(high[t]) } else { high[t] };
                        sess_low = if sess_low.is_finite() { sess_low.min(low[t]) } else { low[t] };
                        if vol[t] > 0.0 && vwap[t].is_finite() {
                            sess_vwap_num += vwap[t] * vol[t];
                            sess_vwap_den += vol[t];
                        }
                        if slot == 5 && sess_open.is_finite() {
                            // 09:55 bar completes the opening 30-minute range (09:30..10:00)
                            sess_open_30m_ret = (close[t] / sess_open).ln().clamp(-0.35, 0.35);
                        } else if slot < 5 && sess_open.is_finite() {
                            sess_open_30m_ret = (close[t] / sess_open).ln().clamp(-0.35, 0.35);
                        }
                        let cur_vwap = if sess_vwap_den > 0.0 {
                            sess_vwap_num / sess_vwap_den
                        } else {
                            vwap[t]
                        };
                        sess_vwap_dev[t] = (close[t] / cur_vwap.max(1e-6)).ln();
                        ret_from_open[t] = (close[t] / sess_open.max(1e-6)).ln();
                        let rng = (sess_high - sess_low).max(1e-6);
                        pos_day_rng[t] = (2.0 * (close[t] - sess_low) / rng - 1.0).clamp(-1.0, 1.0);
                        open_30m_arr[t] = sess_open_30m_ret;
                        gap_arr[t] = sess_gap;
                        pre_ret_arr[t] = sess_pre_ret;

                        // Strictly causal trailing same-ToD EMA (read BEFORE updating with bar `t`!)
                        let v_now = vol[t].max(1.0);
                        let tr_now = trades[t].max(1.0);
                        let sz_now = dv_5m[t] / tr_now;
                        if tod_cnt[slot] >= 3 {
                            tod_rel_vol[t] = (v_now / tod_vol_ema[slot].max(1.0)).ln();
                            tod_rel_tr[t] = (tr_now / tod_tr_ema[slot].max(1.0)).ln();
                            avg_tr_sz_z[t] = ((sz_now + 1.0) / (tod_sz_ema[slot] + 1.0)).ln();
                        }
                        let alpha = if tod_cnt[slot] == 0 { 1.0 } else { 0.10 };
                        tod_vol_ema[slot] = (1.0 - alpha) * tod_vol_ema[slot] + alpha * v_now;
                        tod_tr_ema[slot] = (1.0 - alpha) * tod_tr_ema[slot] + alpha * tr_now;
                        tod_sz_ema[slot] = (1.0 - alpha) * tod_sz_ema[slot] + alpha * sz_now;
                        tod_cnt[slot] += 1;

                        let lvol = (vol[t] + 1.0).ln();
                        if prev_lvol.is_finite() && r_5m[t].is_finite() {
                            pv_corr_x[t] = r_5m[t];
                            pv_corr_y[t] = lvol - prev_lvol;
                        }
                        prev_lvol = lvol;
                        cur_day_last_close = close[t];
                    }

                    let r = if r_5m[t].is_finite() { r_5m[t] } else { 0.0 };
                    let v_ok = close[t].is_finite() && tot_var[t].is_finite();
                    ps_cnt[t + 1] = ps_cnt[t] + usize::from(v_ok);
                    ps_var[t + 1] = ps_var[t] + if v_ok { tot_var[t] } else { 0.0 };
                    ps_rv_pos[t + 1] = ps_rv_pos[t] + if r > 0.0 { r * r } else { 0.0 };
                    ps_rv_neg[t + 1] = ps_rv_neg[t] + if r < 0.0 { r * r } else { 0.0 };
                    ps_r3[t + 1] = ps_r3[t] + r * r * r;
                    ps_absr[t + 1] = ps_absr[t] + r.abs();
                    ps_dv[t + 1] = ps_dv[t] + dv_5m[t];
                    let ami = if dv_5m[t] > 1e3 { r.abs() / (dv_5m[t] / 1e6) } else { 0.0 };
                    ps_ami[t + 1] = ps_ami[t] + ami.min(10.0);
                    let ms = spy_r1[t];
                    let se = own_sec_r[t] - ms; // orthogonalized sector excess over SPY
                    ps_rm[t + 1] = ps_rm[t] + r * ms;
                    ps_mm[t + 1] = ps_mm[t] + ms * ms;
                    ps_rs[t + 1] = ps_rs[t] + r * se;
                    ps_ss[t + 1] = ps_ss[t] + se * se;
                    ps_on[t + 1] = ps_on[t] + if is_day_open[t] { sess_gap } else { 0.0 };
                    ps_id[t + 1] = ps_id[t] + if is_day_open[t] {
                        r_oc[t].clamp(-0.35, 0.35)
                    } else {
                        r
                    };
                    let sflow = if r_oc[t].is_finite() {
                        r_oc[t].signum() * tod_rel_vol[t].clamp(-4.0, 4.0)
                    } else {
                        0.0
                    };
                    ps_signed_flow[t + 1] = ps_signed_flow[t] + sflow;

                    let avg_day_vol = if t >= BARS_PER_DAY_5M {
                        (ps_dv[t + 1] - ps_dv[t + 1 - BARS_PER_DAY_5M]) / close[t].max(1.0)
                    } else {
                        1.0
                    };
                    pre_vsh_arr[t] = (sess_pre_vol / (avg_day_vol.max(1.0) + sess_pre_vol)).clamp(0.0, 1.0);
                }

                // Compute per-5m causal sigma_1d, bar_adv, beta_mkt, eligibility, and 8-channel 5m primitives
                let mut sig_1d = vec![0.002f64; n_5m];
                let mut bar_adv = vec![0.0f64; n_5m];
                let mut beta_mkt = vec![1.0f64; n_5m];
                let mut beta_sec = vec![0.0f64; n_5m];
                let mut elig = vec![false; n_5m];
                let mut prim = vec![0u16; n_5m * N_PRIM_5M];
                let mut exec_px = vec![f64::NAN; n_5m];
                let w_1d = BARS_PER_DAY_5M;
                let w_10d = 10 * BARS_PER_DAY_5M;
                let w_20d = 20 * BARS_PER_DAY_5M;

                for t in 0..n_5m {
                    exec_px[t] = if vwap[t].is_finite() && vwap[t] > 0.0 {
                        vwap[t]
                    } else {
                        open[t]
                    };
                    let s1 = t.saturating_sub(w_1d - 1);
                    let c1 = (ps_cnt[t + 1] - ps_cnt[s1]).max(1);
                    let v1 = ((ps_var[t + 1] - ps_var[s1]) / c1 as f64).max(VOL_FLOOR_5M * VOL_FLOOR_5M).sqrt();
                    let s5 = t.saturating_sub(5 * w_1d - 1);
                    let c5 = (ps_cnt[t + 1] - ps_cnt[s5]).max(1);
                    let v5 = ((ps_var[t + 1] - ps_var[s5]) / c5 as f64).max(VOL_FLOOR_5M * VOL_FLOOR_5M).sqrt();
                    // Shrink 1-day vol smoothly toward 5-day vol for stability
                    sig_1d[t] = (0.55 * v1 + 0.45 * v5).max(VOL_FLOOR_5M);

                    let s20 = t.saturating_sub(w_20d - 1);
                    let c20 = (ps_cnt[t + 1] - ps_cnt[s20]).max(1);
                    bar_adv[t] = (ps_dv[t + 1] - ps_dv[s20]) / c20 as f64;

                    let s10 = t.saturating_sub(w_10d - 1);
                    let mm = ps_mm[t + 1] - ps_mm[s10];
                    let rm = ps_rm[t + 1] - ps_rm[s10];
                    // Shrinkage beta toward 1.0 (prior weight ~ 1e-4)
                    beta_mkt[t] = ((rm + 1e-4) / (mm + 1e-4)).clamp(-0.5, 3.0);
                    let ss = ps_ss[t + 1] - ps_ss[s10];
                    let rs = ps_rs[t + 1] - ps_rs[s10];
                    beta_sec[t] = (rs / (ss + 1e-4)).clamp(-2.0, 2.5);

                    let s2 = t.saturating_sub(2 * w_1d - 1);
                    let c2 = ps_cnt[t + 1] - ps_cnt[s2];
                    elig[t] = t >= WARMUP_BARS_5M
                        && close[t].is_finite()
                        && close[t] >= 2.0
                        && c2 >= (2 * w_1d * 7) / 10
                        && bar_adv[t] >= 50_000.0;

                    if close[t].is_finite() {
                        let sg = sig_1d[t];
                        let r = if r_5m[t].is_finite() { r_5m[t] } else { 0.0 };
                        let oc = if r_oc[t].is_finite() { r_oc[t] } else { 0.0 };
                        let vw_d = (close[t] / vwap[t].max(1e-6)).ln();
                        let hl = (high[t] - low[t]).max(1e-6);
                        let clv = (2.0 * close[t] - high[t] - low[t]) / hl;
                        let dst = &mut prim[t * N_PRIM_5M..(t + 1) * N_PRIM_5M];
                        dst[0] = f32_to_bf16(smooth_clip(r / sg, 6.0));
                        dst[1] = f32_to_bf16(smooth_clip(oc / sg, 6.0));
                        dst[2] = f32_to_bf16(smooth_clip(vw_d / sg, 5.0));
                        dst[3] = f32_to_bf16(clv.clamp(-1.0, 1.0) as f32);
                        dst[4] = f32_to_bf16(smooth_clip(tod_rel_vol[t], 4.0));
                        dst[5] = f32_to_bf16(smooth_clip(tod_rel_tr[t], 4.0));
                        dst[6] = f32_to_bf16(smooth_clip(avg_tr_sz_z[t], 4.0));
                        dst[7] = f32_to_bf16(smooth_clip((r - spy_r1[t]) / sg, 6.0));
                    }
                }

                // Compute 48 rich direct features at every decision timestamp `k` (`m = dec_to_5m[k]`)
                let mut dec_direct = vec![[0u16; 48]; n_dec];
                let mut dec_r30m = vec![f32::NAN; n_dec];
                let mut dec_r1h = vec![f32::NAN; n_dec];
                let mut dec_r4h = vec![f32::NAN; n_dec];
                let mut dec_r1d = vec![f32::NAN; n_dec];
                let mut dec_r5d = vec![f32::NAN; n_dec];
                let mut dec_gap = vec![f32::NAN; n_dec];
                let mut dec_vwap_dev = vec![f32::NAN; n_dec];
                let mut dec_tod_vol = vec![f32::NAN; n_dec];
                let mut dec_trade_sz = vec![f32::NAN; n_dec];
                let mut dec_sig1d = vec![f32::NAN; n_dec];
                let mut dec_log_adv = vec![f32::NAN; n_dec];
                let mut dec_amihud = vec![f32::NAN; n_dec];

                let spy_c = &etf_close["SPY"];
                let own_sec_c = &etf_close[SECTOR_ETFS[sec_id]];

                let ret_lb = |arr: &[f64], m: usize, lb: usize| -> f64 {
                    if m >= lb && arr[m].is_finite() && arr[m - lb].is_finite() && arr[m - lb] > 0.0 {
                        (arr[m] / arr[m - lb]).ln().clamp(-0.6, 0.6)
                    } else {
                        0.0
                    }
                };
                let avg_slice = |arr: &[f64], m: usize, lb: usize| -> f64 {
                    let s = m.saturating_sub(lb - 1);
                    let mut acc = 0.0;
                    for i in s..=m {
                        acc += arr[i];
                    }
                    acc / (m - s + 1) as f64
                };

                for (k, &m) in dec_to_5m.iter().enumerate() {
                    if !elig[m] {
                        continue;
                    }
                    let sg = sig_1d[m];
                    let bm = beta_mkt[m];
                    let bs = beta_sec[m];

                    let r5m = if r_5m[m].is_finite() { r_5m[m] } else { 0.0 };
                    let r15 = ret_lb(&close, m, 3);
                    let r30 = ret_lb(&close, m, 6);
                    let r1h = ret_lb(&close, m, 12);
                    let r2h = ret_lb(&close, m, 24);
                    let r4h = ret_lb(&close, m, 48);
                    let r1d = ret_lb(&close, m, w_1d);
                    let r3d = ret_lb(&close, m, 3 * w_1d);
                    let r5d = ret_lb(&close, m, 5 * w_1d);
                    let r20d = ret_lb(&close, m, 20 * w_1d);

                    // 2-factor orthogonalized idiosyncratic returns against [SPY, SectorETF - SPY]
                    let idio = |lb: usize, r_st: f64| -> f64 {
                        let rs = ret_lb(spy_c, m, lb);
                        let rsec = ret_lb(own_sec_c, m, lb) - rs;
                        r_st - bm * rs - bs * rsec
                    };
                    let id30 = idio(6, r30);
                    let id1h = idio(12, r1h);
                    let id4h = idio(48, r4h);
                    let id1d = idio(w_1d, r1d);
                    let id5d = idio(5 * w_1d, r5d);

                    // Realized semivariance signed jump & skewness over trailing 1d (78 5m bars)
                    let s1d = m + 1 - w_1d;
                    let rvp = ps_rv_pos[m + 1] - ps_rv_pos[s1d];
                    let rvn = ps_rv_neg[m + 1] - ps_rv_neg[s1d];
                    let rvt = (rvp + rvn).max(1e-10);
                    let signed_jump_1d = (rvp - rvn) / rvt;
                    let skew_1d = ((ps_r3[m + 1] - ps_r3[s1d]) / rvt.powf(1.5)).clamp(-5.0, 5.0);

                    // 15m cum VWAP dev
                    let mut vn = 0.0;
                    let mut vd = 0.0;
                    for i in m.saturating_sub(2)..=m {
                        if vwap[i].is_finite() && vol[i] > 0.0 {
                            vn += vwap[i] * vol[i];
                            vd += vol[i];
                        }
                    }
                    let vw15_dev = if vd > 0.0 { (close[m] / (vn / vd)).ln() } else { 0.0 };

                    // Lou-Polk-Skouras overnight vs intraday 5d & 20d
                    let on5 = ps_on[m + 1] - ps_on[m + 1 - 5 * w_1d];
                    let id_c5 = ps_id[m + 1] - ps_id[m + 1 - 5 * w_1d];
                    let on20 = ps_on[m + 1] - ps_on[m + 1 - 20 * w_1d];
                    let id_c20 = ps_id[m + 1] - ps_id[m + 1 - 20 * w_1d];

                    // Volatility term structure
                    let vol_win = |lb: usize| -> f64 {
                        let s = m + 1 - lb;
                        let c = (ps_cnt[m + 1] - ps_cnt[s]).max(1);
                        ((ps_var[m + 1] - ps_var[s]) / c as f64).max(VOL_FLOOR_5M * VOL_FLOOR_5M).sqrt()
                    };
                    let v1h = vol_win(12);
                    let v1d = vol_win(w_1d);
                    let v5d = vol_win(5 * w_1d);
                    let v20d = vol_win(20 * w_1d);

                    // Kaufman efficiency (1h & 1d)
                    let eff_1h = r1h.abs() / (ps_absr[m + 1] - ps_absr[m + 1 - 12]).max(1e-6);
                    let eff_1d = r1d.abs() / (ps_absr[m + 1] - ps_absr[s1d]).max(1e-6);

                    // 1d 5m price-volume correlation + max/min 5m return
                    let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    let mut mx_r = -1.0f64;
                    let mut mn_r = 1.0f64;
                    for i in (m + 1 - w_1d)..=m {
                        let x = pv_corr_x[i];
                        let y = pv_corr_y[i];
                        sx += x;
                        sy += y;
                        sxx += x * x;
                        syy += y * y;
                        sxy += x * y;
                        if r_5m[i].is_finite() {
                            mx_r = mx_r.max(r_5m[i]);
                            mn_r = mn_r.min(r_5m[i]);
                        }
                    }
                    let nf = w_1d as f64;
                    let cov = sxy - sx * sy / nf;
                    let vx = (sxx - sx * sx / nf).max(1e-12);
                    let vy = (syy - sy * sy / nf).max(1e-12);
                    let pv_corr = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);

                    let tv15 = avg_slice(&tod_rel_vol, m, 3);
                    let tv1h = avg_slice(&tod_rel_vol, m, 12);
                    let tr15 = avg_slice(&tod_rel_tr, m, 3);
                    let tr1h = avg_slice(&tod_rel_tr, m, 12);
                    let sz15 = avg_slice(&avg_tr_sz_z, m, 3);
                    let sz1h = avg_slice(&avg_tr_sz_z, m, 12);
                    let sf15 = (ps_signed_flow[m + 1] - ps_signed_flow[m + 1 - 3]) / 3.0;
                    let sf1h = (ps_signed_flow[m + 1] - ps_signed_flow[m + 1 - 12]) / 12.0;

                    let tod_scale = ((tod_5m[m] + 1) as f64).sqrt();
                    let raw48: [f32; 48] = [
                        smooth_clip(r5m / sg, 6.0),
                        smooth_clip(r15 / (sg * 3.0_f64.sqrt()), 6.0),
                        smooth_clip(r30 / (sg * 6.0_f64.sqrt()), 6.0),
                        smooth_clip(r1h / (sg * 12.0_f64.sqrt()), 6.0),
                        smooth_clip(r2h / (sg * 24.0_f64.sqrt()), 6.0),
                        smooth_clip(r4h / (sg * 48.0_f64.sqrt()), 6.0),
                        smooth_clip(r1d / (sg * (w_1d as f64).sqrt()), 6.0),
                        smooth_clip(r3d / (sg * (3.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip(r5d / (sg * (5.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip(r20d / (v20d * (20.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip(vw15_dev / (sg * 3.0_f64.sqrt()), 6.0),
                        smooth_clip(sess_vwap_dev[m] / (sg * tod_scale), 6.0),
                        signed_jump_1d.clamp(-1.0, 1.0) as f32,
                        smooth_clip(skew_1d, 4.0),
                        smooth_clip(tv15, 4.0),
                        smooth_clip(tv1h, 4.0),
                        smooth_clip(tr15, 4.0),
                        smooth_clip(tr1h, 4.0),
                        smooth_clip(sz15, 4.0),
                        smooth_clip(sz1h, 4.0),
                        smooth_clip(sf15, 4.0),
                        smooth_clip(sf1h, 4.0),
                        smooth_clip(gap_arr[m] / (sg * 4.0), 6.0),
                        smooth_clip(pre_ret_arr[m] / (sg * 4.0), 6.0),
                        pre_vsh_arr[m] as f32,
                        smooth_clip(open_30m_arr[m] / (sg * 6.0_f64.sqrt()), 6.0),
                        smooth_clip(ret_from_open[m] / (sg * tod_scale), 6.0),
                        pos_day_rng[m] as f32,
                        smooth_clip(on5 / (sg * (5.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip(id_c5 / (sg * (5.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip(on20 / (v20d * (20.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip(id_c20 / (v20d * (20.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip(bm - 1.0, 2.5),
                        smooth_clip(bs, 2.5),
                        smooth_clip(id30 / (sg * 6.0_f64.sqrt()), 6.0),
                        smooth_clip(id1h / (sg * 12.0_f64.sqrt()), 6.0),
                        smooth_clip(id4h / (sg * 48.0_f64.sqrt()), 6.0),
                        smooth_clip(id1d / (sg * (w_1d as f64).sqrt()), 6.0),
                        smooth_clip(id5d / (sg * (5.0 * w_1d as f64).sqrt()), 6.0),
                        smooth_clip((v1d.ln() + 6.2) / 0.7, 5.0),
                        smooth_clip((v1h / v1d).ln(), 4.0),
                        smooth_clip((v1d / v5d).ln(), 4.0),
                        smooth_clip((v5d / v20d).ln(), 4.0),
                        eff_1h.clamp(0.0, 1.0) as f32,
                        eff_1d.clamp(0.0, 1.0) as f32,
                        pv_corr as f32,
                        smooth_clip(if mx_r > -0.5 { mx_r / sg } else { 0.0 }, 6.0),
                        smooth_clip(if mn_r < 0.5 { mn_r / sg } else { 0.0 }, 6.0),
                    ];
                    let mut packed = [0u16; 48];
                    for q in 0..48 {
                        packed[q] = f32_to_bf16(raw48[q]);
                    }
                    dec_direct[k] = packed;

                    // Stash raw values for cross-sectional / sector / leader-lag features
                    dec_r30m[k] = r30 as f32;
                    dec_r1h[k] = r1h as f32;
                    dec_r4h[k] = r4h as f32;
                    dec_r1d[k] = r1d as f32;
                    dec_r5d[k] = r5d as f32;
                    dec_gap[k] = gap_arr[m] as f32;
                    dec_vwap_dev[k] = (sess_vwap_dev[m] / (sg * tod_scale)) as f32;
                    dec_tod_vol[k] = tv1h as f32;
                    dec_trade_sz[k] = sz1h as f32;
                    dec_sig1d[k] = v1d as f32;
                    dec_log_adv[k] = (bar_adv[m] + 1.0).ln() as f32;
                    let ami5 = (ps_ami[m + 1] - ps_ami[m + 1 - 5 * w_1d]) / (5 * w_1d) as f64;
                    dec_amihud[k] = (ami5 + 1e-6).ln() as f32;
                }

                (
                    sec_id,
                    PerStock5m {
                        exec_px,
                        tot_var,
                        sig_1d,
                        bar_adv,
                        beta_mkt,
                        elig,
                        prim,
                        dec_direct,
                        dec_r30m,
                        dec_r1h,
                        dec_r4h,
                        dec_r1d,
                        dec_r5d,
                        dec_gap,
                        dec_vwap_dev,
                        dec_tod_vol,
                        dec_trade_sz,
                        dec_sig1d,
                        dec_log_adv,
                        dec_amihud,
                    },
                )
            })
            .collect();

        let sector_ids: Vec<i64> = per_stock_res.iter().map(|(s, _)| *s as i64).collect();
        let mut per_stock: Vec<PerStock5m> = per_stock_res.into_iter().map(|(_, p)| p).collect();

        // 5. Transpose 5m primitives `[n_5m, n_stocks, N_PRIM_5M]` (BF16) and decision arrays `[n_dec, n_stocks]`
        let mut prim_5m = vec![0u16; n_5m * n_stocks * N_PRIM_5M];
        prim_5m
            .par_chunks_mut(n_stocks * N_PRIM_5M)
            .enumerate()
            .for_each(|(t, dst_t)| {
                let src = t * N_PRIM_5M;
                for j in 0..n_stocks {
                    let dst = j * N_PRIM_5M;
                    dst_t[dst..dst + N_PRIM_5M].copy_from_slice(&per_stock[j].prim[src..src + N_PRIM_5M]);
                }
            });
        for st in &mut per_stock {
            st.prim = Vec::new();
        }

        let dn = n_dec * n_stocks;
        let mut eligible = vec![false; dn];
        let mut sigma_bar = vec![0.002f32; dn];
        let mut bar_adv_5m = vec![0.0f32; dn];
        let mut daily_adv = vec![0.0f32; dn];
        let mut beta_mkt = vec![1.0f32; dn];
        let mut m_r30 = vec![f32::NAN; dn];
        let mut m_r1h = vec![f32::NAN; dn];
        let mut m_r4h = vec![f32::NAN; dn];
        let mut m_r1d = vec![f32::NAN; dn];
        let mut m_r5d = vec![f32::NAN; dn];
        let mut m_gap = vec![f32::NAN; dn];
        let mut m_vw = vec![f32::NAN; dn];
        let mut m_tv = vec![f32::NAN; dn];
        let mut m_tsz = vec![f32::NAN; dn];
        let mut m_sig = vec![f32::NAN; dn];
        let mut m_ladv = vec![f32::NAN; dn];
        let mut m_ami = vec![f32::NAN; dn];

        for (j, st) in per_stock.iter().enumerate() {
            for (k, &m) in dec_to_5m.iter().enumerate() {
                let idx = k * n_stocks + j;
                eligible[idx] = st.elig[m];
                sigma_bar[idx] = st.sig_1d[m] as f32;
                bar_adv_5m[idx] = st.bar_adv[m] as f32;
                daily_adv[idx] = (st.bar_adv[m] * BARS_PER_DAY_5M as f64) as f32;
                beta_mkt[idx] = st.beta_mkt[m] as f32;
                m_r30[idx] = st.dec_r30m[k];
                m_r1h[idx] = st.dec_r1h[k];
                m_r4h[idx] = st.dec_r4h[k];
                m_r1d[idx] = st.dec_r1d[k];
                m_r5d[idx] = st.dec_r5d[k];
                m_gap[idx] = st.dec_gap[k];
                m_vw[idx] = st.dec_vwap_dev[k];
                m_tv[idx] = st.dec_tod_vol[k];
                m_tsz[idx] = st.dec_trade_sz[k];
                m_sig[idx] = st.dec_sig1d[k];
                m_ladv[idx] = st.dec_log_adv[k];
                m_ami[idx] = st.dec_amihud[k];
            }
        }
        for st in &mut per_stock {
            st.dec_r30m = Vec::new();
            st.dec_r1h = Vec::new();
            st.dec_r4h = Vec::new();
            st.dec_r1d = Vec::new();
            st.dec_r5d = Vec::new();
            st.dec_gap = Vec::new();
            st.dec_vwap_dev = Vec::new();
            st.dec_tod_vol = Vec::new();
            st.dec_trade_sz = Vec::new();
            st.dec_sig1d = Vec::new();
            st.dec_log_adv = Vec::new();
            st.dec_amihud = Vec::new();
        }

        // Cross-sectional z-scores & Gaussianized ranks (parallel across all decision timestamps!)
        let cs_ladv = cs_zscore(&m_ladv, &eligible, n_dec, n_stocks, 5.0);
        let cs_ami = cs_zscore(&m_ami, &eligible, n_dec, n_stocks, 5.0);
        let rk_r30 = cs_rank_gauss(&m_r30, &eligible, n_dec, n_stocks);
        let rk_r1h = cs_rank_gauss(&m_r1h, &eligible, n_dec, n_stocks);
        let rk_r4h = cs_rank_gauss(&m_r4h, &eligible, n_dec, n_stocks);
        let rk_r1d = cs_rank_gauss(&m_r1d, &eligible, n_dec, n_stocks);
        let rk_r5d = cs_rank_gauss(&m_r5d, &eligible, n_dec, n_stocks);
        let rk_gap = cs_rank_gauss(&m_gap, &eligible, n_dec, n_stocks);
        let rk_vw = cs_rank_gauss(&m_vw, &eligible, n_dec, n_stocks);
        let rk_tv = cs_rank_gauss(&m_tv, &eligible, n_dec, n_stocks);
        let rk_tsz = cs_rank_gauss(&m_tsz, &eligible, n_dec, n_stocks);
        let rk_vol = cs_rank_gauss(&m_sig, &eligible, n_dec, n_stocks);

        let stock_feature_names: Vec<String> = [
            "r_5m_z", "r_15m_z", "r_30m_z", "r_1h_z", "r_2h_z", "r_4h_z", "r_1d_z", "r_3d_z",
            "r_5d_z", "r_20d_z", "vwap_dev_15m_z", "sess_vwap_dev_z", "signed_jump_1d", "skew_1d",
            "tod_vol_15m", "tod_vol_1h", "tod_trades_15m", "tod_trades_1h", "avg_tr_sz_15m",
            "avg_tr_sz_1h", "signed_flow_15m", "signed_flow_1h", "overnight_gap_z", "premarket_ret_z",
            "premarket_vsh", "open_30m_ret_z", "ret_from_open_z", "pos_day_range", "cum_on_5d_z",
            "cum_id_5d_z", "cum_on_20d_z", "cum_id_20d_z", "mkt_beta_10d", "sec_beta_10d",
            "idio_r30m_z", "idio_r1h_z", "idio_r4h_z", "idio_r1d_z", "idio_r5d_z", "log_sig1d_abs",
            "vol_ratio_1h_1d", "vol_ratio_1d_5d", "vol_ratio_5d_20d",
            "kaufman_eff_1h", "kaufman_eff_1d", "pv_corr_1d", "max_r5m_1d_z", "min_r5m_1d_z",
            "log_adv_cs", "amihud_5d_cs",
            "cs_rank_r30m", "cs_rank_r1h", "cs_rank_r4h", "cs_rank_r1d", "cs_rank_r5d",
            "cs_rank_gap", "cs_rank_vwap_dev", "cs_rank_tod_vol", "cs_rank_trade_sz", "cs_rank_vol1d",
            "sec_rel_r30m", "sec_rel_r1h", "sec_rel_r4h", "sec_rel_r1d", "sec_rel_vwap_dev",
            "leader_lag_30m", "leader_lag_1h", "leader_lag_4h",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let f_stock = stock_feature_names.len();
        assert_eq!(f_stock, 68);

        // Parallel fused packing of `stock_features` (BF16) + sector-relative + Hou leader-lag features!
        let mut stock_features = vec![0u16; dn * f_stock];
        stock_features
            .par_chunks_mut(n_stocks * f_stock)
            .enumerate()
            .for_each(|(k, dst_k)| {
                let base = k * n_stocks;
                let mut sums = [[0.0f64; 5]; N_SECTORS_5M];
                let mut cnts = [[0usize; 5]; N_SECTORS_5M];
                let mut l_num = [[0.0f64; 3]; N_SECTORS_5M];
                let mut l_den = [0.0f64; N_SECTORS_5M];
                for j in 0..n_stocks {
                    if !eligible[base + j] {
                        continue;
                    }
                    let s = sector_ids[j] as usize;
                    let vals = [
                        f64::from(m_r30[base + j]),
                        f64::from(m_r1h[base + j]),
                        f64::from(m_r4h[base + j]),
                        f64::from(m_r1d[base + j]),
                        f64::from(m_vw[base + j]),
                    ];
                    for (q, &v) in vals.iter().enumerate() {
                        if v.is_finite() {
                            sums[s][q] += v;
                            cnts[s][q] += 1;
                        }
                    }
                    let w = f64::from(bar_adv_5m[base + j]).max(1.0).powf(0.75);
                    if vals[0].is_finite() && vals[1].is_finite() && vals[2].is_finite() {
                        l_num[s][0] += w * vals[0];
                        l_num[s][1] += w * vals[1];
                        l_num[s][2] += w * vals[2];
                        l_den[s] += w;
                    }
                }
                for j in 0..n_stocks {
                    let idx = base + j;
                    let dst = &mut dst_k[j * f_stock..(j + 1) * f_stock];
                    dst[..48].copy_from_slice(&per_stock[j].dec_direct[k]);
                    dst[48] = cs_ladv[idx];
                    dst[49] = cs_ami[idx];
                    dst[50] = rk_r30[idx];
                    dst[51] = rk_r1h[idx];
                    dst[52] = rk_r4h[idx];
                    dst[53] = rk_r1d[idx];
                    dst[54] = rk_r5d[idx];
                    dst[55] = rk_gap[idx];
                    dst[56] = rk_vw[idx];
                    dst[57] = rk_tv[idx];
                    dst[58] = rk_tsz[idx];
                    dst[59] = rk_vol[idx];
                    if eligible[idx] {
                        let s = sector_ids[j] as usize;
                        let sg = f64::from(sigma_bar[idx]).max(VOL_FLOOR_5M);
                        let r30 = f64::from(m_r30[idx]);
                        let r1h = f64::from(m_r1h[idx]);
                        let r4h = f64::from(m_r4h[idx]);
                        let r1d = f64::from(m_r1d[idx]);
                        let vw = f64::from(m_vw[idx]);
                        if cnts[s][0] >= 2 && r30.is_finite() {
                            dst[60] = f32_to_bf16(smooth_clip((r30 - sums[s][0] / cnts[s][0] as f64) / (sg * 6.0_f64.sqrt()), 6.0));
                        }
                        if cnts[s][1] >= 2 && r1h.is_finite() {
                            dst[61] = f32_to_bf16(smooth_clip((r1h - sums[s][1] / cnts[s][1] as f64) / (sg * 12.0_f64.sqrt()), 6.0));
                        }
                        if cnts[s][2] >= 2 && r4h.is_finite() {
                            dst[62] = f32_to_bf16(smooth_clip((r4h - sums[s][2] / cnts[s][2] as f64) / (sg * 48.0_f64.sqrt()), 6.0));
                        }
                        if cnts[s][3] >= 2 && r1d.is_finite() {
                            dst[63] = f32_to_bf16(smooth_clip((r1d - sums[s][3] / cnts[s][3] as f64) / (sg * (BARS_PER_DAY_5M as f64).sqrt()), 6.0));
                        }
                        if cnts[s][4] >= 2 && vw.is_finite() {
                            dst[64] = f32_to_bf16(smooth_clip(vw - sums[s][4] / cnts[s][4] as f64, 6.0));
                        }
                        if l_den[s] > 1.0 && r30.is_finite() {
                            dst[65] = f32_to_bf16(smooth_clip((l_num[s][0] / l_den[s] - r30) / (sg * 6.0_f64.sqrt()), 6.0));
                            dst[66] = f32_to_bf16(smooth_clip((l_num[s][1] / l_den[s] - r1h) / (sg * 12.0_f64.sqrt()), 6.0));
                            dst[67] = f32_to_bf16(smooth_clip((l_num[s][2] / l_den[s] - r4h) / (sg * 48.0_f64.sqrt()), 6.0));
                        }
                    }
                }
            });
        for st in &mut per_stock {
            st.dec_direct = Vec::new();
        }
        drop((cs_ladv, cs_ami, rk_r30, rk_r1h, rk_r4h, rk_r1d, rk_r5d, rk_gap, rk_vw, rk_tv, rk_tsz, rk_vol));
        drop((m_r30, m_r4h, m_r1d, m_r5d, m_gap, m_vw, m_tv, m_tsz, m_sig, m_ladv, m_ami));

        // 6. Macro + Cross-Sectional Breadth/Dispersion + Compact ToD Features `[n_dec, f_macro]`
        let mut macro_cols: Vec<(String, Vec<f32>)> = Vec::new();
        {
            let mut ew_1h = vec![0.0f32; n_dec];
            let mut disp_1h = vec![0.0f32; n_dec];
            let mut br_1h = vec![0.0f32; n_dec];
            let mut skew_1h = vec![0.0f32; n_dec];
            for k in 0..n_dec {
                let base = k * n_stocks;
                let (mut s, mut pos, mut cnt) = (0.0, 0usize, 0usize);
                for j in 0..n_stocks {
                    let v = f64::from(m_r1h[base + j]);
                    if eligible[base + j] && v.is_finite() {
                        s += v;
                        if v > 0.0 {
                            pos += 1;
                        }
                        cnt += 1;
                    }
                }
                if cnt >= 20 {
                    let mu = s / cnt as f64;
                    let (mut v2, mut v3) = (0.0, 0.0);
                    for j in 0..n_stocks {
                        let v = f64::from(m_r1h[base + j]);
                        if eligible[base + j] && v.is_finite() {
                            let d = v - mu;
                            v2 += d * d;
                            v3 += d * d * d;
                        }
                    }
                    let sd = (v2 / cnt as f64).max(1e-10).sqrt();
                    ew_1h[k] = smooth_clip(mu / 0.004, 6.0);
                    disp_1h[k] = smooth_clip((sd.ln() + 4.8) / 0.6, 5.0);
                    br_1h[k] = (2.0 * pos as f64 / cnt as f64 - 1.0) as f32;
                    skew_1h[k] = smooth_clip((v3 / cnt as f64) / sd.powi(3), 4.0);
                }
            }
            macro_cols.push(("cs_ew_1h".into(), ew_1h));
            macro_cols.push(("cs_disp_1h".into(), disp_1h));
            macro_cols.push(("cs_breadth_1h".into(), br_1h));
            macro_cols.push(("cs_skew_1h".into(), skew_1h));
        }
        drop(m_r1h);
        for &sym in &ALL_ETFS {
            let cl = &etf_close[sym];
            let mut c30 = vec![0.0f32; n_dec];
            let mut c1h = vec![0.0f32; n_dec];
            let mut c4h = vec![0.0f32; n_dec];
            let mut c1d = vec![0.0f32; n_dec];
            for (k, &m) in dec_to_5m.iter().enumerate() {
                let r = |lb: usize, sc: f64| -> f32 {
                    if m >= lb && cl[m].is_finite() && cl[m - lb].is_finite() && cl[m - lb] > 0.0 {
                        smooth_clip((cl[m] / cl[m - lb]).ln() / sc, 6.0)
                    } else {
                        0.0
                    }
                };
                c30[k] = r(6, 0.0025);
                c1h[k] = r(12, 0.0035);
                c4h[k] = r(48, 0.0070);
                c1d[k] = r(BARS_PER_DAY_5M, 0.010);
            }
            macro_cols.push((format!("{sym}_30m"), c30));
            macro_cols.push((format!("{sym}_1h"), c1h));
            macro_cols.push((format!("{sym}_4h"), c4h));
            macro_cols.push((format!("{sym}_1d"), c1d));
        }
        for hb in 0..13usize {
            let col: Vec<f32> = dec_tod_5m.iter().map(|&s5| if (s5 as usize / 6) == hb { 1.0 } else { 0.0 }).collect();
            macro_cols.push((format!("tod_half_{hb}"), col));
        }
        macro_cols.push(("is_open_5m".into(), dec_tod_5m.iter().map(|&s5| if s5 == 0 { 1.0 } else { 0.0 }).collect()));
        macro_cols.push(("is_open_15m".into(), dec_tod_5m.iter().map(|&s5| if s5 < 3 { 1.0 } else { 0.0 }).collect()));
        macro_cols.push(("is_close_15m".into(), dec_tod_5m.iter().map(|&s5| if s5 >= 74 { 1.0 } else { 0.0 }).collect()));
        macro_cols.push(("is_overnight_step".into(), is_overnight_step.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()));
        {
            let mut ts1 = vec![0.0f32; n_dec];
            let mut tc1 = vec![0.0f32; n_dec];
            let mut ts2 = vec![0.0f32; n_dec];
            let mut tc2 = vec![0.0f32; n_dec];
            let mut ds_v = vec![0.0f32; n_dec];
            let mut dc_v = vec![0.0f32; n_dec];
            for (k, &m) in dec_to_5m.iter().enumerate() {
                let ang = 2.0 * std::f64::consts::PI * tod_5m[m] as f64 / BARS_PER_DAY_5M as f64;
                ts1[k] = ang.sin() as f32;
                tc1[k] = ang.cos() as f32;
                ts2[k] = (2.0 * ang).sin() as f32;
                tc2[k] = (2.0 * ang).cos() as f32;
                let dang = 2.0 * std::f64::consts::PI * dow_5m[m] as f64 / 5.0;
                ds_v[k] = dang.sin() as f32;
                dc_v[k] = dang.cos() as f32;
            }
            macro_cols.push(("tod_sin1".into(), ts1));
            macro_cols.push(("tod_cos1".into(), tc1));
            macro_cols.push(("tod_sin2".into(), ts2));
            macro_cols.push(("tod_cos2".into(), tc2));
            macro_cols.push(("dow_sin".into(), ds_v));
            macro_cols.push(("dow_cos".into(), dc_v));
        }
        let macro_feature_names: Vec<String> = macro_cols.iter().map(|(n, _)| n.clone()).collect();
        let f_macro = macro_cols.len();
        let mut macro_features = vec![0.0f32; n_dec * f_macro];
        for k in 0..n_dec {
            for (fi, (_, col)) in macro_cols.iter().enumerate() {
                macro_features[k * f_macro + fi] = col[k];
            }
        }

        // 7. Strictly causal executable VWAP targets (`vwap_{m+1} -> vwap_{m+1+h}`) across all 8 doubling horizons!
        let dnh = dn * N_HORIZONS_5M;
        let mut y_exec_raw = vec![0u16; dnh];
        let mut y_exec_z = vec![0u16; dnh];
        let mut y_sec_resid_z = vec![0u16; dnh];
        let mut y_valid = vec![false; dnh];
        let mut y_fwd_log_rv = vec![0u16; dnh];
        let mut step_exec_ret = vec![0.0f32; dn];

        let tv_ps: Vec<(Vec<f64>, Vec<usize>)> = per_stock
            .par_iter()
            .map(|st| {
                let mut sv = vec![0.0; n_5m + 1];
                let mut sc = vec![0usize; n_5m + 1];
                for t in 0..n_5m {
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

        step_exec_ret
            .par_chunks_mut(n_stocks)
            .enumerate()
            .for_each(|(k, dst)| {
                if k + 1 >= n_dec {
                    return;
                }
                let m0 = dec_to_5m[k] + 1;
                let m1 = dec_to_5m[k + 1] + 1;
                let base = k * n_stocks;
                for j in 0..n_stocks {
                    if !eligible[base + j] {
                        continue;
                    }
                    let p0 = per_stock[j].exec_px[m0];
                    let p1 = per_stock[j].exec_px[m1];
                    if p0.is_finite() && p1.is_finite() && p0 > 0.0 && p1 > 0.0 {
                        dst[j] = (p1 / p0).ln().clamp(-0.5, 0.5) as f32;
                    }
                }
            });

        let nh = N_HORIZONS_5M;
        let row_stride = n_stocks * nh;
        y_exec_raw
            .par_chunks_mut(row_stride)
            .zip(y_exec_z.par_chunks_mut(row_stride))
            .zip(y_sec_resid_z.par_chunks_mut(row_stride))
            .zip(y_valid.par_chunks_mut(row_stride))
            .zip(y_fwd_log_rv.par_chunks_mut(row_stride))
            .enumerate()
            .for_each(|(k, ((((r_dst, z_dst), sr_dst), v_dst), rv_dst))| {
                let m = dec_to_5m[k];
                let m_in = m + 1;
                let base = k * n_stocks;
                let mut raw_row = vec![f64::NAN; n_stocks];
                let mut beta_adj = vec![f64::NAN; n_stocks];
                for (hi, &h) in HORIZONS_5M.iter().enumerate() {
                    let m_out = m + 1 + h;
                    if m_out >= n_5m {
                        continue;
                    }
                    let sqrt_h = (h as f64).sqrt();
                    let spy_fwd = if spy_exec[m_in].is_finite() && spy_exec[m_out].is_finite() && spy_exec[m_in] > 0.0 {
                        (spy_exec[m_out] / spy_exec[m_in]).ln().clamp(-0.35, 0.35)
                    } else {
                        0.0
                    };
                    let mut sum_raw = 0.0;
                    let mut cnt_raw = 0usize;
                    let mut sec_sum = [0.0f64; N_SECTORS_5M];
                    let mut sec_cnt = [0usize; N_SECTORS_5M];
                    for j in 0..n_stocks {
                        raw_row[j] = f64::NAN;
                        if !eligible[base + j] {
                            continue;
                        }
                        let p_in = per_stock[j].exec_px[m_in];
                        let p_out = per_stock[j].exec_px[m_out];
                        if p_in.is_finite() && p_out.is_finite() && p_in > 0.0 && p_out > 0.0 {
                            let r = (p_out / p_in).ln().clamp(-0.6, 0.6);
                            raw_row[j] = r;
                            sum_raw += r;
                            cnt_raw += 1;
                            let ba = r - f64::from(beta_mkt[base + j]) * spy_fwd;
                            beta_adj[j] = ba;
                            let s = sector_ids[j] as usize;
                            sec_sum[s] += ba;
                            sec_cnt[s] += 1;
                        }
                    }
                    if cnt_raw < 20 {
                        continue;
                    }
                    let cs_mean = sum_raw / cnt_raw as f64;
                    for j in 0..n_stocks {
                        let r = raw_row[j];
                        if !r.is_finite() {
                            continue;
                        }
                        let oi = j * nh + hi;
                        let sg = f64::from(sigma_bar[base + j]).max(VOL_FLOOR_5M);
                        let denom = sg * sqrt_h;
                        let cs = r - cs_mean;
                        let s = sector_ids[j] as usize;
                        let s_mean = if sec_cnt[s] >= 2 { sec_sum[s] / sec_cnt[s] as f64 } else { 0.0 };
                        let s_res = beta_adj[j] - s_mean;
                        r_dst[oi] = f32_to_bf16(r as f32);
                        z_dst[oi] = f32_to_bf16((cs / denom).clamp(-10.0, 10.0) as f32);
                        sr_dst[oi] = f32_to_bf16((s_res / denom).clamp(-10.0, 10.0) as f32);
                        v_dst[oi] = true;

                        let (ref sv, ref sc) = tv_ps[j];
                        let vsum = sv[m_out] - sv[m_in];
                        let vcnt = (sc[m_out] - sc[m_in]).max(1);
                        let fwd_rv = (vsum / vcnt as f64).max(VOL_FLOOR_5M * VOL_FLOOR_5M).sqrt();
                        rv_dst[oi] = f32_to_bf16((fwd_rv / sg).ln().clamp(-4.0, 4.0) as f32);
                    }
                }
            });

        // 8. Strict multi-regime chronological splits with 14-calendar-day purge/embargo on EVERY boundary!
        let mut train_idx = Vec::new();
        let mut inner_train_idx = Vec::new();
        let mut inner_cal_idx = Vec::new();
        let mut val_idx = Vec::new();
        let mut test_idx = Vec::new();
        for k in 0..n_dec.saturating_sub(1) {
            let base = k * n_stocks;
            let cnt = eligible[base..base + n_stocks].iter().filter(|&&v| v).count();
            if cnt < 50 {
                continue;
            }
            let ts = dec_ts_ms[k];
            if ts < VAL_START_CUT_MS {
                train_idx.push(k);
                if ts < INNER_CAL_CUT_MS {
                    inner_train_idx.push(k);
                } else if ts >= INNER_CAL_CUT_MS + PURGE_MS {
                    inner_cal_idx.push(k);
                }
            } else if ts >= VAL_START_CUT_MS + PURGE_MS && ts < TEST_START_CUT_MS {
                val_idx.push(k);
            } else if ts >= TEST_START_CUT_MS + PURGE_MS {
                test_idx.push(k);
            }
        }
        if train_idx.is_empty() || inner_cal_idx.is_empty() || val_idx.is_empty() || test_idx.is_empty() {
            bail!(
                "empty 5m split: train={} (inner_tr={}, inner_cal={}), val={}, test={}",
                train_idx.len(),
                inner_train_idx.len(),
                inner_cal_idx.len(),
                val_idx.len(),
                test_idx.len()
            );
        }

        println!(
            "5m Panel built in {:.1}s: H={N_HORIZONS_5M}, F_stock={f_stock}, F_macro={f_macro} | train={} ({:.0}d; cal={:.0}d), val={} ({:.0}d), test={} ({:.0}d)",
            t0.elapsed().as_secs_f64(),
            train_idx.len(),
            train_idx.len() as f64 / n_slots_per_day as f64,
            inner_cal_idx.len() as f64 / n_slots_per_day as f64,
            val_idx.len(),
            val_idx.len() as f64 / n_slots_per_day as f64,
            test_idx.len(),
            test_idx.len() as f64 / n_slots_per_day as f64,
        );

        Ok(Self {
            n_5m,
            n_dec,
            decision_stride: stride,
            n_slots_per_day,
            n_stocks,
            n_sectors: N_SECTORS_5M as i64,
            f_stock,
            f_macro,
            symbols,
            delisted,
            sector_ids,
            stock_feature_names,
            macro_feature_names,
            ts_5m_ms,
            dec_to_5m,
            dec_ts_ms,
            dec_tod_slot,
            dec_tod_5m,
            is_overnight_step,
            prim_5m,
            stock_features,
            macro_features,
            y_exec_raw,
            y_exec_z,
            y_sec_resid_z,
            y_valid,
            y_fwd_log_rv,
            step_exec_ret,
            sigma_bar,
            bar_adv_5m,
            daily_adv,
            beta_mkt,
            eligible,
            spy_step_ret,
            factor_past_ret,
            train_idx,
            inner_train_idx,
            inner_cal_idx,
            val_idx,
            test_idx,
        })
    }
}

/// Chunked BF16 upload from `Vec<u16>` directly to GPU `Kind::BFloat16` tensor (zero peak RAM spike!).
fn upload_bf16_gpu(data: &[u16], shape: &[i64], device: Device) -> Tensor {
    let total = data.len();
    let dst = Tensor::empty([total as i64], (Kind::BFloat16, device));
    let chunk = 16_000_000usize; // 64 MB transient f32 slice
    let mut buf = vec![0.0f32; chunk.min(total.max(1))];
    tch::no_grad(|| {
        let mut off = 0usize;
        while off < total {
            let n = chunk.min(total - off);
            for i in 0..n {
                buf[i] = bf16_to_f32(data[off + i]);
            }
            let src = Tensor::from_slice(&buf[..n])
                .to_kind(Kind::BFloat16)
                .to_device(device);
            let _ = dst.narrow(0, off as i64, n as i64).copy_(&src);
            off += n;
        }
    });
    dst.reshape(shape)
}

/// GPU-resident full-universe 5-minute panel store (zero PCIe/CPU stall during training!).
pub struct GpuIntraday5mStore {
    pub device: Device,
    pub n_5m: i64,
    pub n_dec: i64,
    pub n_stocks: i64,
    pub f_stock: i64,
    pub f_macro: i64,
    pub prim_5m: Tensor,       // [T_5m, N, N_PRIM_5M] bf16
    pub x_stock: Tensor,       // [T_dec, N, F_stock] bf16
    pub x_macro: Tensor,       // [T_dec, F_macro] bf16
    pub dec_to_5m: Tensor,     // [T_dec] i64
    pub dec_tod_slot: Tensor,  // [T_dec] i64
    pub sector_ids: Tensor,    // [N] i64
    pub eligible: Tensor,      // [T_dec, N] bool
    pub y_exec_z: Tensor,      // [T_dec, N, H] bf16 (cast to f32 per-batch!)
    pub y_sec_resid_z: Tensor, // [T_dec, N, H] bf16
    pub y_valid: Tensor,       // [T_dec, N, H] bool
    pub y_log_rv: Tensor,      // [T_dec, N, H] bf16
    pub step_exec_z: Tensor,   // [T_dec, N] bf16
    pub is_overnight: Tensor,  // [T_dec] bool
    pub train_idx: Tensor,     // [N_tr] i64
    pub train_weights: Tensor, // [N_tr] f32
}

pub struct FullPanelBatch {
    pub x_stock: Tensor,     // [B, N, F_stock] bf16
    pub x_seq: Tensor,       // [B, N, L_seq, N_PRIM_5M] bf16
    pub x_macro: Tensor,     // [B, F_macro] bf16
    pub tod_slot: Tensor,    // [B] i64
    pub is_overnight: Tensor,// [B] bool
    pub sector_ids: Tensor,  // [B, N] i64
    pub stock_mask: Tensor,  // [B, N] bool
    pub y_resid: Tensor,     // [B, N, H] f32
    pub y_exec_z: Tensor,    // [B, N, H] f32
    pub y_valid: Tensor,     // [B, N, H] bool
    pub y_log_rv: Tensor,    // [B, N, H] f32
    pub step_exec_z: Tensor, // [B, N] f32
}

/// Dense-in-time contiguous multi-bar batch `[B_seq, L, N, ...]` for LLM-style causal axial pretraining.
pub struct DenseSegmentBatch {
    pub x_in: Tensor,        // [B_seq, L, N, F_stock + N_PRIM_5M] bf16
    pub x_macro: Tensor,     // [B_seq, L, F_macro] bf16
    pub is_overnight: Tensor,// [B_seq, L] bool
    pub sector_ids: Tensor,  // [B_seq, L, N] i64
    pub stock_mask: Tensor,  // [B_seq, L, N] bool
    pub y_resid: Tensor,     // [B_seq, L, N, H] f32
    pub y_exec_z: Tensor,    // [B_seq, L, N, H] f32
    pub y_valid: Tensor,     // [B_seq, L, N, H] bool
    pub y_log_rv: Tensor,    // [B_seq, L, N, H] f32
}

impl GpuIntraday5mStore {
    /// Upload the full panel to GPU in BF16.
    /// When `use_inner_train = true`, training batches are sampled strictly from `panel.inner_train_idx`
    /// (`2017-01 .. 2023-06`, ~1,605 days), keeping `panel.inner_cal_idx` (`2023-07 .. 2024-09`, 304 days)
    /// 100% unseen out-of-fold for unbiased `ReturnCalibrator5m` fitting and MPC freezing!
    pub fn new(
        panel: &Intraday5mPanel,
        device: Device,
        recency_halflife_frac: f64,
        use_inner_train: bool,
    ) -> Self {
        let t5 = panel.n_5m as i64;
        let td = panel.n_dec as i64;
        let n = panel.n_stocks as i64;
        let fs = panel.f_stock as i64;
        let fm = panel.f_macro as i64;
        let nh = N_HORIZONS_5M as i64;

        let prim_5m = upload_bf16_gpu(&panel.prim_5m, &[t5, n, N_PRIM_5M as i64], device);
        let x_stock = upload_bf16_gpu(&panel.stock_features, &[td, n, fs], device);
        let x_macro = Tensor::from_slice(&panel.macro_features)
            .reshape([td, fm])
            .to_kind(Kind::BFloat16)
            .to_device(device);
        let d25: Vec<i64> = panel.dec_to_5m.iter().map(|&v| v as i64).collect();
        let dec_to_5m = Tensor::from_slice(&d25).to_device(device);
        let dtod: Vec<i64> = panel.dec_tod_slot.iter().map(|&v| v as i64).collect();
        let dec_tod_slot = Tensor::from_slice(&dtod).to_device(device);
        let sector_ids = Tensor::from_slice(&panel.sector_ids).to_device(device);
        let eligible = Tensor::from_slice(&panel.eligible)
            .reshape([td, n])
            .to_device(device);
        let y_exec_z = upload_bf16_gpu(&panel.y_exec_z, &[td, n, nh], device);
        let y_sec_resid_z = upload_bf16_gpu(&panel.y_sec_resid_z, &[td, n, nh], device);
        let y_valid = Tensor::from_slice(&panel.y_valid)
            .reshape([td, n, nh])
            .to_device(device);
        let y_log_rv = upload_bf16_gpu(&panel.y_fwd_log_rv, &[td, n, nh], device);

        let n_dec_u = panel.n_dec;
        let n_s_u = panel.n_stocks;
        let step_sqrt = (panel.decision_stride as f64).sqrt();
        let over_sqrt = (BARS_PER_DAY_5M as f64 * 0.65).sqrt();
        let mut step_z_bf16 = vec![0u16; n_dec_u * n_s_u];
        step_z_bf16
            .par_chunks_mut(n_s_u)
            .enumerate()
            .for_each(|(k, dst)| {
                let is_ov = panel.is_overnight_step[k];
                let base = k * n_s_u;
                let spy_r = f64::from(panel.spy_step_ret[k]);
                let mut ba = vec![0.0f64; n_s_u];
                let mut s_sum = [0.0f64; N_SECTORS_5M];
                let mut s_cnt = [0usize; N_SECTORS_5M];
                for j in 0..n_s_u {
                    if !panel.eligible[base + j] {
                        continue;
                    }
                    let r = f64::from(panel.step_exec_ret[base + j]);
                    let adj = r - f64::from(panel.beta_mkt[base + j]) * spy_r;
                    ba[j] = adj;
                    let s = panel.sector_ids[j] as usize;
                    s_sum[s] += adj;
                    s_cnt[s] += 1;
                }
                let mult = if is_ov { over_sqrt } else { step_sqrt };
                for j in 0..n_s_u {
                    if !panel.eligible[base + j] {
                        continue;
                    }
                    let s = panel.sector_ids[j] as usize;
                    let sm = if s_cnt[s] >= 2 { s_sum[s] / s_cnt[s] as f64 } else { 0.0 };
                    let sg = f64::from(panel.sigma_bar[base + j]).max(VOL_FLOOR_5M) * mult;
                    dst[j] = f32_to_bf16(((ba[j] - sm) / sg).clamp(-10.0, 10.0) as f32);
                }
            });
        let step_exec_z = upload_bf16_gpu(&step_z_bf16, &[td, n], device);
        let is_overnight = Tensor::from_slice(&panel.is_overnight_step).to_device(device);

        // Uniform multi-year sampling when `recency_halflife_frac <= 0.0` (eliminates single-regime overfitting!)
        let src_train: &[usize] = if use_inner_train {
            &panel.inner_train_idx
        } else {
            &panel.train_idx
        };
        let tr_i64: Vec<i64> = src_train.iter().map(|&v| v as i64).collect();
        let n_tr = tr_i64.len();
        let train_idx = Tensor::from_slice(&tr_i64).to_device(device);
        let w_vec: Vec<f32> = (0..n_tr)
            .map(|i| {
                if recency_halflife_frac <= 0.0 {
                    1.0f32
                } else {
                    let age = (n_tr - 1 - i) as f64 / n_tr.max(1) as f64;
                    (-std::f64::consts::LN_2 * age / recency_halflife_frac).exp() as f32
                }
            })
            .collect();
        let train_weights = Tensor::from_slice(&w_vec).to_device(device);

        Self {
            device,
            n_5m: t5,
            n_dec: td,
            n_stocks: n,
            f_stock: fs,
            f_macro: fm,
            prim_5m,
            x_stock,
            x_macro,
            dec_to_5m,
            dec_tod_slot,
            sector_ids,
            eligible,
            y_exec_z,
            y_sec_resid_z,
            y_valid,
            y_log_rv,
            step_exec_z,
            is_overnight,
            train_idx,
            train_weights,
        }
    }

    pub fn sample_full_batch(&self, n_blocks: i64, block_len: i64, seq_len: i64) -> FullPanelBatch {
        let bl = block_len.max(1);
        let n_tr = self.train_idx.size()[0];
        let valid_n = (n_tr - bl + 1).max(1);
        let w = self.train_weights.narrow(0, 0, valid_n);
        let starts = w.multinomial(n_blocks, true);
        let offsets = Tensor::arange(bl, (Kind::Int64, self.device));
        let idx_in_tr = (starts.unsqueeze(1) + offsets.unsqueeze(0)).reshape([-1]);
        let dec_ids = self.train_idx.index_select(0, &idx_in_tr);
        self.gather_dec_batch(&dec_ids, seq_len)
    }

    /// Sample `n_seq` contiguous native 5-minute segments of length `seg_len` for LLM-style
    /// dense-in-time axial spatiotemporal supervision (`[n_seq, seg_len, N, ...]`, zero redundant bar recomputation!).
    pub fn sample_dense_segments(&self, n_seq: i64, seg_len: i64) -> DenseSegmentBatch {
        let sl = seg_len.max(2);
        let n_tr = self.train_idx.size()[0];
        let valid_n = (n_tr - sl + 1).max(1);
        let w = self.train_weights.narrow(0, 0, valid_n);
        let starts = w.multinomial(n_seq, true);
        let offsets = Tensor::arange(sl, (Kind::Int64, self.device));
        let idx_in_tr = (starts.unsqueeze(1) + offsets.unsqueeze(0)).reshape([-1]);
        let dec_ids = self.train_idx.index_select(0, &idx_in_tr);
        self.gather_dense_segments(&dec_ids, n_seq, sl)
    }

    /// Gather `[n_seq, seg_len, N, ...]` dense-in-time inputs (concatenating both `x_stock` AND raw `prim_5m`
    /// at every decision bar `t` in a single contiguous GPU gather!).
    pub fn gather_dense_segments(&self, dec_ids: &Tensor, n_seq: i64, seg_len: i64) -> DenseSegmentBatch {
        let n = self.n_stocks;
        let nh = N_HORIZONS_5M as i64;
        let x_st = self.x_stock.index_select(0, dec_ids); // [B*L, N, F_stock]
        let m_5m = self.dec_to_5m.index_select(0, dec_ids);
        let x_pr = self.prim_5m.index_select(0, &m_5m);   // [B*L, N, N_PRIM_5M]
        let x_in = Tensor::cat(&[x_st, x_pr], -1).reshape([n_seq, seg_len, n, self.f_stock + N_PRIM_5M as i64]);
        let x_macro = self.x_macro.index_select(0, dec_ids).reshape([n_seq, seg_len, self.f_macro]);
        let is_overnight = self.is_overnight.index_select(0, dec_ids).reshape([n_seq, seg_len]);
        let stock_mask = self.eligible.index_select(0, dec_ids).reshape([n_seq, seg_len, n]);
        let y_resid = self.y_sec_resid_z.index_select(0, dec_ids).to_kind(Kind::Float).reshape([n_seq, seg_len, n, nh]);
        let y_exec_z = self.y_exec_z.index_select(0, dec_ids).to_kind(Kind::Float).reshape([n_seq, seg_len, n, nh]);
        let y_valid = self.y_valid.index_select(0, dec_ids).reshape([n_seq, seg_len, n, nh]);
        let y_log_rv = self.y_log_rv.index_select(0, dec_ids).to_kind(Kind::Float).reshape([n_seq, seg_len, n, nh]);
        let sector_ids = self.sector_ids.reshape([1, 1, n]).expand([n_seq, seg_len, n], false);
        DenseSegmentBatch {
            x_in,
            x_macro,
            is_overnight,
            sector_ids,
            stock_mask,
            y_resid,
            y_exec_z,
            y_valid,
            y_log_rv,
        }
    }

    pub fn gather_dec_batch(&self, dec_ids: &Tensor, seq_len: i64) -> FullPanelBatch {
        let b = dec_ids.size()[0];
        let x_stock = self.x_stock.index_select(0, dec_ids);
        let x_macro = self.x_macro.index_select(0, dec_ids);
        let tod_slot = self.dec_tod_slot.index_select(0, dec_ids);
        let is_overnight = self.is_overnight.index_select(0, dec_ids);
        let stock_mask = self.eligible.index_select(0, dec_ids);
        let y_resid = self.y_sec_resid_z.index_select(0, dec_ids).to_kind(Kind::Float);
        let y_exec_z = self.y_exec_z.index_select(0, dec_ids).to_kind(Kind::Float);
        let y_valid = self.y_valid.index_select(0, dec_ids);
        let y_log_rv = self.y_log_rv.index_select(0, dec_ids).to_kind(Kind::Float);
        let step_exec_z = self.step_exec_z.index_select(0, dec_ids).to_kind(Kind::Float);
        let sector_ids = self.sector_ids.unsqueeze(0).expand([b, self.n_stocks], false);

        let x_seq = if seq_len > 0 {
            let m_end = self.dec_to_5m.index_select(0, dec_ids);
            let rel = Tensor::arange(seq_len, (Kind::Int64, self.device)) - (seq_len - 1);
            let m_grid = (m_end.unsqueeze(1) + rel.unsqueeze(0)).clamp(0, self.n_5m - 1);
            self.prim_5m
                .index_select(0, &m_grid.reshape([-1]))
                .reshape([b, seq_len, self.n_stocks, N_PRIM_5M as i64])
                .transpose(1, 2)
                .contiguous()
        } else {
            Tensor::zeros([b, self.n_stocks, 1, N_PRIM_5M as i64], (Kind::BFloat16, self.device))
        };

        FullPanelBatch {
            x_stock,
            x_seq,
            x_macro,
            tod_slot,
            is_overnight,
            sector_ids,
            stock_mask,
            y_resid,
            y_exec_z,
            y_valid,
            y_log_rv,
            step_exec_z,
        }
    }
}
