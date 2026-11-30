//! Pure-Rust quantitative baselines: SPY benchmark, HAR-RV vol, classic factors, and Cross-Sectional Ridge.
//!
//! All fitted parameters (HAR-RV weights, Ridge weights and penalty lambdas) are fitted STRICTLY
//! on `panel.train_idx` (using a chronological inner validation split with 25-day purge for lambda
//! selection). `val_idx` and `test_idx` are strictly read-only.

use anyhow::Result;
use clap::Args;
use serde::Serialize;
use std::path::PathBuf;
use tch::{Device, Kind, Tensor};

use super::backtest::{
    blend_horizon_alpha, evaluate_predictions, run_backtest, BacktestConfig, BacktestSummary,
    HorizonMetrics,
};
use super::dataset::{MarketPanel, HORIZONS, N_HORIZONS};

#[derive(Clone, Debug, Args)]
pub struct BaselinesArgs {
    #[arg(long, default_value_os_t = crate::data::ingest::bars_dir())]
    pub data_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub meta_path: PathBuf,
    #[arg(long, default_value_t = 750)]
    pub min_bars: usize,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("panel_baselines_val.json"))]
    pub output: PathBuf,
}

#[derive(Serialize)]
struct SpySummary {
    sharpe: f64,
    cagr_pct: f64,
    max_dd_pct: f64,
}

#[derive(Serialize)]
struct RidgeSummary {
    lambdas: Vec<f64>,
    pred: Vec<HorizonMetrics>,
    backtest: BacktestSummary,
}

#[derive(Serialize)]
struct BaselinesReport {
    spy_val: SpySummary,
    har_rv_val: Vec<HorizonMetrics>,
    factor_rev5: BacktestSummary,
    factor_sec_rev5: BacktestSummary,
    factor_mom12_1: BacktestSummary,
    cs_ridge_val: RidgeSummary,
}

/// Solve `(A + lam * reg) w = b` in FP64 via libtorch Cholesky/linalg_solve on CPU.
fn solve_ridge(xtx: &[f64], xty: &[f64], d: usize, lam: f64) -> Vec<f64> {
    let mut a = xtx.to_vec();
    // Do not penalize the intercept (last coordinate)
    for i in 0..d.saturating_sub(1) {
        a[i * d + i] += lam;
    }
    a[(d - 1) * d + (d - 1)] += 1e-6;
    let a_t = Tensor::from_slice(&a).reshape([d as i64, d as i64]);
    let b_t = Tensor::from_slice(xty).reshape([d as i64, 1]);
    let w_t = Tensor::linalg_solve(&a_t, &b_t, true).reshape([d as i64]);
    Vec::<f64>::try_from(w_t.to_kind(Kind::Double)).expect("solve_ridge vector")
}

fn fit_har_rv(panel: &MarketPanel) -> (Vec<Vec<f64>>, Vec<usize>) {
    let feat_names = [
        "log_sig21_abs",
        "vol_ratio_1_21",
        "vol_ratio_5_21",
        "vol_ratio_21_63",
        "vol_of_vol",
        "gap_var_share",
    ];
    let idxs: Vec<usize> = feat_names
        .iter()
        .map(|name| {
            panel
                .stock_feature_names
                .iter()
                .position(|n| n == name)
                .expect("HAR feature present")
        })
        .collect();
    let d = idxs.len() + 1;
    let mut weights = Vec::with_capacity(N_HORIZONS);

    for hi in 0..N_HORIZONS {
        let mut xtx = vec![0.0f64; d * d];
        let mut xty = vec![0.0f64; d];
        let mut row = vec![0.0f64; d];
        row[d - 1] = 1.0;
        for &t in panel.train_idx.iter().step_by(2) {
            for j in 0..panel.n_stocks {
                let y_idx = (t * panel.n_stocks + j) * N_HORIZONS + hi;
                if !panel.y_valid[y_idx] {
                    continue;
                }
                let f_base = (t * panel.n_stocks + j) * panel.f_stock;
                for (k, &fi) in idxs.iter().enumerate() {
                    row[k] = f64::from(panel.stock_features[f_base + fi]);
                }
                let y = f64::from(panel.y_fwd_log_rv[y_idx]);
                for r in 0..d {
                    xty[r] += row[r] * y;
                    for c in 0..d {
                        xtx[r * d + c] += row[r] * row[c];
                    }
                }
            }
        }
        weights.push(solve_ridge(&xtx, &xty, d, 1.0));
    }
    (weights, idxs)
}

fn predict_har_rv(
    panel: &MarketPanel,
    day_indices: &[usize],
    weights: &[Vec<f64>],
    idxs: &[usize],
) -> Vec<f32> {
    let mut out = vec![0.0f32; day_indices.len() * panel.n_stocks * N_HORIZONS];
    for (k, &t) in day_indices.iter().enumerate() {
        for j in 0..panel.n_stocks {
            let f_base = (t * panel.n_stocks + j) * panel.f_stock;
            for hi in 0..N_HORIZONS {
                let w = &weights[hi];
                let mut acc = w[idxs.len()];
                for (m, &fi) in idxs.iter().enumerate() {
                    acc += w[m] * f64::from(panel.stock_features[f_base + fi]);
                }
                out[(k * panel.n_stocks + j) * N_HORIZONS + hi] = acc as f32;
            }
        }
    }
    out
}

pub fn fit_cs_ridge(panel: &MarketPanel) -> (Vec<Vec<f64>>, Vec<f64>) {
    let d = panel.f_stock + 1;
    let n_tr = panel.train_idx.len();
    let split = (n_tr * 80) / 100;
    let inner_train = &panel.train_idx[..split.saturating_sub(25)];
    let inner_val = &panel.train_idx[split..];

    let accum = |days: &[usize]| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut xtx_all = vec![vec![0.0f64; d * d]; N_HORIZONS];
        let mut xty_all = vec![vec![0.0f64; d]; N_HORIZONS];
        let dev = Device::Cpu;
        for &t in days {
            let base = t * panel.n_stocks;
            let mut active = Vec::with_capacity(panel.n_stocks);
            for j in 0..panel.n_stocks {
                if panel.eligible[base + j] {
                    active.push(j);
                }
            }
            if active.len() < 20 {
                continue;
            }
            let n_a = active.len();
            let mut x_flat = vec![0.0f64; n_a * d];
            for (r, &j) in active.iter().enumerate() {
                let fb = (base + j) * panel.f_stock;
                for f in 0..panel.f_stock {
                    x_flat[r * d + f] = f64::from(panel.stock_features[fb + f]);
                }
                x_flat[r * d + panel.f_stock] = 1.0;
            }
            let x_t = Tensor::from_slice(&x_flat).reshape([n_a as i64, d as i64]);
            for hi in 0..N_HORIZONS {
                let mut m_vec = Vec::with_capacity(n_a);
                let mut y_vec = Vec::with_capacity(n_a);
                let mut any = false;
                for &j in &active {
                    let yi = (base + j) * N_HORIZONS + hi;
                    if panel.y_valid[yi] {
                        m_vec.push(1.0f64);
                        y_vec.push(f64::from(panel.y_exec_z[yi]));
                        any = true;
                    } else {
                        m_vec.push(0.0);
                        y_vec.push(0.0);
                    }
                }
                if !any {
                    continue;
                }
                let m_t = Tensor::from_slice(&m_vec).reshape([n_a as i64, 1]).to_device(dev);
                let xm = &x_t * &m_t;
                let y_t = Tensor::from_slice(&y_vec).reshape([n_a as i64, 1]).to_device(dev);
                let xtx_day = Vec::<f64>::try_from(xm.tr().matmul(&xm).reshape([-1])).unwrap();
                let xty_day = Vec::<f64>::try_from(xm.tr().matmul(&y_t).reshape([-1])).unwrap();
                for (a, b) in xtx_all[hi].iter_mut().zip(&xtx_day) {
                    *a += *b;
                }
                for (a, b) in xty_all[hi].iter_mut().zip(&xty_day) {
                    *a += *b;
                }
            }
        }
        (xtx_all, xty_all)
    };

    let (xtx_in, xty_in) = accum(inner_train);
    let (xtx_full, xty_full) = accum(&panel.train_idx);
    let lambdas = [1e2, 1e3, 1e4, 1e5, 3e5, 1e6, 3e6];
    let mut chosen = Vec::with_capacity(N_HORIZONS);
    let mut weights = Vec::with_capacity(N_HORIZONS);

    for hi in 0..N_HORIZONS {
        let mut best_lam = lambdas[0];
        let mut best_mse = f64::INFINITY;
        for &lam in &lambdas {
            let w = solve_ridge(&xtx_in[hi], &xty_in[hi], d, lam);
            let mut sq = 0.0;
            let mut cnt = 0usize;
            for &t in inner_val {
                let base = t * panel.n_stocks;
                for j in 0..panel.n_stocks {
                    let yi = (base + j) * N_HORIZONS + hi;
                    if !panel.y_valid[yi] {
                        continue;
                    }
                    let fb = (base + j) * panel.f_stock;
                    let mut p = w[panel.f_stock];
                    for f in 0..panel.f_stock {
                        p += w[f] * f64::from(panel.stock_features[fb + f]);
                    }
                    let err = f64::from(panel.y_exec_z[yi]) - p;
                    sq += err * err;
                    cnt += 1;
                }
            }
            let mse = sq / cnt.max(1) as f64;
            if mse < best_mse {
                best_mse = mse;
                best_lam = lam;
            }
        }
        chosen.push(best_lam);
        weights.push(solve_ridge(&xtx_full[hi], &xty_full[hi], d, best_lam));
    }
    (weights, chosen)
}

pub fn predict_ridge(panel: &MarketPanel, day_indices: &[usize], weights: &[Vec<f64>]) -> Vec<f32> {
    let mut out = vec![0.0f32; day_indices.len() * panel.n_stocks * N_HORIZONS];
    for (k, &t) in day_indices.iter().enumerate() {
        let base = t * panel.n_stocks;
        for j in 0..panel.n_stocks {
            let fb = (base + j) * panel.f_stock;
            for hi in 0..N_HORIZONS {
                let w = &weights[hi];
                let mut acc = w[panel.f_stock];
                for f in 0..panel.f_stock {
                    acc += w[f] * f64::from(panel.stock_features[fb + f]);
                }
                out[(k * panel.n_stocks + j) * N_HORIZONS + hi] = acc as f32;
            }
        }
    }
    out
}

fn find_macro_col(panel: &MarketPanel, needle: &str) -> usize {
    panel
        .macro_feature_names
        .iter()
        .position(|n| n.contains(needle))
        .unwrap_or(0)
}

/// Sector-neutralized, recency-weighted Regime-Interaction Ridge (pure CPU FP64, zero leakage).
/// Features: `[f_stock, f_stock * vix_regime, f_stock * dispersion_regime]` demeaned within GICS sector.
pub fn fit_regime_sec_ridge(panel: &MarketPanel) -> (Vec<Vec<f64>>, Vec<f64>, [usize; 2]) {
    let dev = Device::Cpu;
    let fs = panel.f_stock;
    let d = 3 * fs;
    let n_sec = panel.n_sectors as usize;
    let m_vix = find_macro_col(panel, "VIX");
    let m_disp = find_macro_col(panel, "disp");

    let n_tr = panel.train_idx.len();
    let split_in = (n_tr as f64 * 0.80) as usize;
    let inner_train = &panel.train_idx[..split_in.saturating_sub(25)];
    let inner_val = &panel.train_idx[split_in..];
    let t_end = *panel.train_idx.last().unwrap_or(&0) as f64;
    let decay_rate = std::f64::consts::LN_2 / 1500.0;

    let build_day = |t: usize| -> (Vec<usize>, Vec<f64>) {
        let base = t * panel.n_stocks;
        let active: Vec<usize> = (0..panel.n_stocks)
            .filter(|&j| panel.eligible[base + j])
            .collect();
        let n_a = active.len();
        let vix_v = f64::from(panel.macro_features[t * panel.f_macro + m_vix]).clamp(-3.0, 3.0);
        let disp_v = f64::from(panel.macro_features[t * panel.f_macro + m_disp]).clamp(-3.0, 3.0);
        let mut x = vec![0.0f64; n_a * d];
        let mut sec_sum = vec![0.0f64; n_sec * fs];
        let mut sec_cnt = vec![0usize; n_sec];
        for &j in &active {
            let s = panel.sector_ids[j] as usize;
            sec_cnt[s] += 1;
            let fb = (base + j) * fs;
            for f in 0..fs {
                sec_sum[s * fs + f] += f64::from(panel.stock_features[fb + f]);
            }
        }
        for (r, &j) in active.iter().enumerate() {
            let s = panel.sector_ids[j] as usize;
            let sc = sec_cnt[s].max(1) as f64;
            let fb = (base + j) * fs;
            for f in 0..fs {
                let rel = f64::from(panel.stock_features[fb + f]) - sec_sum[s * fs + f] / sc;
                x[r * d + f] = rel;
                x[r * d + fs + f] = rel * vix_v;
                x[r * d + 2 * fs + f] = rel * disp_v;
            }
        }
        (active, x)
    };

    let accum = |days: &[usize]| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut xtx_all = vec![vec![0.0f64; d * d]; N_HORIZONS];
        let mut xty_all = vec![vec![0.0f64; d]; N_HORIZONS];
        for &t in days {
            let (active, x_flat) = build_day(t);
            let n_a = active.len();
            if n_a < 20 {
                continue;
            }
            let w_rec = (-(t_end - t as f64).max(0.0) * decay_rate).exp();
            let base = t * panel.n_stocks;
            let x_t = Tensor::from_slice(&x_flat).reshape([n_a as i64, d as i64]);
            for hi in 0..N_HORIZONS {
                let mut sec_ys = vec![0.0f64; n_sec];
                let mut sec_yc = vec![0usize; n_sec];
                for &j in &active {
                    let yi = (base + j) * N_HORIZONS + hi;
                    if panel.y_valid[yi] {
                        let s = panel.sector_ids[j] as usize;
                        sec_ys[s] += f64::from(panel.y_exec_z[yi]);
                        sec_yc[s] += 1;
                    }
                }
                let mut m_vec = Vec::with_capacity(n_a);
                let mut y_vec = Vec::with_capacity(n_a);
                let mut any = false;
                for &j in &active {
                    let yi = (base + j) * N_HORIZONS + hi;
                    let s = panel.sector_ids[j] as usize;
                    if panel.y_valid[yi] && sec_yc[s] >= 2 {
                        m_vec.push(w_rec.sqrt());
                        y_vec.push((f64::from(panel.y_exec_z[yi]) - sec_ys[s] / sec_yc[s] as f64) * w_rec.sqrt());
                        any = true;
                    } else {
                        m_vec.push(0.0);
                        y_vec.push(0.0);
                    }
                }
                if !any {
                    continue;
                }
                let m_t = Tensor::from_slice(&m_vec).reshape([n_a as i64, 1]).to_device(dev);
                let xm = &x_t * &m_t;
                let y_t = Tensor::from_slice(&y_vec).reshape([n_a as i64, 1]).to_device(dev);
                let xtx_day = Vec::<f64>::try_from(xm.tr().matmul(&xm).reshape([-1])).unwrap();
                let xty_day = Vec::<f64>::try_from(xm.tr().matmul(&y_t).reshape([-1])).unwrap();
                for (a, b) in xtx_all[hi].iter_mut().zip(&xtx_day) {
                    *a += *b;
                }
                for (a, b) in xty_all[hi].iter_mut().zip(&xty_day) {
                    *a += *b;
                }
            }
        }
        (xtx_all, xty_all)
    };

    let (xtx_in, xty_in) = accum(inner_train);
    let (xtx_full, xty_full) = accum(&panel.train_idx);
    let lambdas = [1e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7];
    let mut chosen = Vec::with_capacity(N_HORIZONS);
    let mut weights = Vec::with_capacity(N_HORIZONS);

    // Precompute inner_val features once
    let iv_days: Vec<(usize, Vec<usize>, Vec<f64>)> = inner_val
        .iter()
        .map(|&t| {
            let (a, x) = build_day(t);
            (t, a, x)
        })
        .collect();

    for hi in 0..N_HORIZONS {
        let mut best_lam = lambdas[0];
        let mut best_ic = f64::NEG_INFINITY;
        for &lam in &lambdas {
            let mut a_mat = xtx_in[hi].clone();
            for i in 0..d {
                a_mat[i * d + i] += lam;
            }
            let a_t = Tensor::from_slice(&a_mat).reshape([d as i64, d as i64]);
            let b_t = Tensor::from_slice(&xty_in[hi]).reshape([d as i64, 1]);
            let w: Vec<f64> = Vec::<f64>::try_from(
                Tensor::linalg_solve(&a_t, &b_t, true)
                    .reshape([d as i64])
                    .to_kind(Kind::Double),
            )
            .unwrap();
            let mut ic_sum = 0.0;
            let mut ic_cnt = 0usize;
            for (t, active, x_flat) in &iv_days {
                let base = *t * panel.n_stocks;
                let mut sp = 0.0;
                let mut sy = 0.0;
                let mut spp = 0.0;
                let mut syy = 0.0;
                let mut spy = 0.0;
                let mut n = 0.0;
                for (r, &j) in active.iter().enumerate() {
                    let yi = (base + j) * N_HORIZONS + hi;
                    if !panel.y_valid[yi] {
                        continue;
                    }
                    let mut p = 0.0;
                    for f in 0..d {
                        p += w[f] * x_flat[r * d + f];
                    }
                    let y = f64::from(panel.y_exec_z[yi]);
                    sp += p;
                    sy += y;
                    spp += p * p;
                    syy += y * y;
                    spy += p * y;
                    n += 1.0;
                }
                if n >= 30.0 {
                    let cov = spy - sp * sy / n;
                    let vp = (spp - sp * sp / n).max(0.0);
                    let vy = (syy - sy * sy / n).max(0.0);
                    if vp > 1e-12 && vy > 1e-12 {
                        ic_sum += cov / (vp * vy).sqrt();
                        ic_cnt += 1;
                    }
                }
            }
            let mean_ic = ic_sum / ic_cnt.max(1) as f64;
            if mean_ic > best_ic {
                best_ic = mean_ic;
                best_lam = lam;
            }
        }
        chosen.push(best_lam);
        let mut a_mat = xtx_full[hi].clone();
        for i in 0..d {
            a_mat[i * d + i] += best_lam;
        }
        let a_t = Tensor::from_slice(&a_mat).reshape([d as i64, d as i64]);
        let b_t = Tensor::from_slice(&xty_full[hi]).reshape([d as i64, 1]);
        let w: Vec<f64> = Vec::<f64>::try_from(
            Tensor::linalg_solve(&a_t, &b_t, true)
                .reshape([d as i64])
                .to_kind(Kind::Double),
        )
        .unwrap();
        weights.push(w);
    }
    (weights, chosen, [m_vix, m_disp])
}

pub fn predict_regime_sec_ridge(
    panel: &MarketPanel,
    day_indices: &[usize],
    weights: &[Vec<f64>],
    macro_cols: [usize; 2],
) -> Vec<f32> {
    let fs = panel.f_stock;
    let d = 3 * fs;
    let n_sec = panel.n_sectors as usize;
    let mut out = vec![0.0f32; day_indices.len() * panel.n_stocks * N_HORIZONS];
    for (k, &t) in day_indices.iter().enumerate() {
        let base = t * panel.n_stocks;
        let vix_v = f64::from(panel.macro_features[t * panel.f_macro + macro_cols[0]]).clamp(-3.0, 3.0);
        let disp_v = f64::from(panel.macro_features[t * panel.f_macro + macro_cols[1]]).clamp(-3.0, 3.0);
        let mut sec_sum = vec![0.0f64; n_sec * fs];
        let mut sec_cnt = vec![0usize; n_sec];
        for j in 0..panel.n_stocks {
            if !panel.eligible[base + j] {
                continue;
            }
            let s = panel.sector_ids[j] as usize;
            sec_cnt[s] += 1;
            let fb = (base + j) * fs;
            for f in 0..fs {
                sec_sum[s * fs + f] += f64::from(panel.stock_features[fb + f]);
            }
        }
        for j in 0..panel.n_stocks {
            let s = panel.sector_ids[j] as usize;
            let sc = sec_cnt[s].max(1) as f64;
            let fb = (base + j) * fs;
            for hi in 0..N_HORIZONS {
                let w = &weights[hi];
                let mut acc = 0.0;
                for f in 0..fs {
                    let rel = f64::from(panel.stock_features[fb + f]) - sec_sum[s * fs + f] / sc;
                    acc += w[f] * rel + w[fs + f] * rel * vix_v + w[2 * fs + f] * rel * disp_v;
                }
                let _ = d;
                out[(k * panel.n_stocks + j) * N_HORIZONS + hi] = acc as f32;
            }
        }
    }
    out
}

fn print_train_feature_audit(panel: &MarketPanel) {
    let fs = panel.f_stock;
    let mut stats: Vec<(String, f64, f64, f64)> = Vec::with_capacity(fs);
    // Sample every 4th training day for fast exact TRAIN-ONLY univariate IC audit
    for f in 0..fs {
        let mut ics = [0.0f64; 3]; // h=5 (idx 2), h=10 (idx 3), h=20 (idx 4)
        for (slot, &hi) in [2usize, 3, 4].iter().enumerate() {
            let mut s = 0.0;
            let mut c = 0usize;
            for &t in panel.train_idx.iter().step_by(4) {
                let base = t * panel.n_stocks;
                let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for j in 0..panel.n_stocks {
                    let yi = (base + j) * N_HORIZONS + hi;
                    if !panel.eligible[base + j] || !panel.y_valid[yi] {
                        continue;
                    }
                    let x = f64::from(panel.stock_features[(base + j) * fs + f]);
                    let y = f64::from(panel.y_exec_z[yi]);
                    sx += x;
                    sy += y;
                    sxx += x * x;
                    syy += y * y;
                    sxy += x * y;
                    n += 1.0;
                }
                if n >= 30.0 {
                    let cov = sxy - sx * sy / n;
                    let vx = (sxx - sx * sx / n).max(0.0);
                    let vy = (syy - sy * sy / n).max(0.0);
                    if vx > 1e-12 && vy > 1e-12 {
                        s += cov / (vx * vy).sqrt();
                        c += 1;
                    }
                }
            }
            ics[slot] = s / c.max(1) as f64;
        }
        stats.push((panel.stock_feature_names[f].clone(), ics[0], ics[1], ics[2]));
    }
    stats.sort_by(|a, b| {
        (b.1.abs() + b.2.abs() + b.3.abs()).total_cmp(&(a.1.abs() + a.2.abs() + a.3.abs()))
    });
    println!("\n[TRAIN-ONLY Feature IC Audit] Top 15 features by |IC(h5,h10,h20)|:");
    for (name, i5, i10, i20) in stats.iter().take(15) {
        println!("  {:20}: h5={:+.5} | h10={:+.5} | h20={:+.5}", name, i5, i10, i20);
    }
}

pub fn run(args: BaselinesArgs) -> Result<()> {
    let panel = MarketPanel::build(&args.data_dir, &args.meta_path, args.min_bars)?;
    let val_idx = &panel.val_idx;

    // 1. SPY Buy & Hold on validation
    let spy_r: Vec<f64> = val_idx
        .iter()
        .map(|&t| f64::from(panel.spy_open_ret1[t]).exp_m1())
        .collect();
    let spy_m = spy_r.iter().sum::<f64>() / spy_r.len() as f64;
    let spy_sd = (spy_r.iter().map(|&r| (r - spy_m).powi(2)).sum::<f64>() / spy_r.len() as f64).sqrt();
    let spy_sh = spy_m / spy_sd.max(1e-12) * 252.0_f64.sqrt();
    let mut eq = 1.0f64;
    let mut pk = 1.0f64;
    let mut dd = 0.0f64;
    for &r in &spy_r {
        eq *= 1.0 + r;
        pk = pk.max(eq);
        dd = dd.min(eq / pk - 1.0);
    }
    let spy_cagr = (eq.powf(252.0 / val_idx.len() as f64) - 1.0) * 100.0;
    println!(
        "\n[Benchmark] SPY Buy&Hold (val): Sharpe={spy_sh:.3} | CAGR={spy_cagr:+.2}% | MaxDD={:.2}%",
        dd * 100.0
    );

    // 2. HAR-RV Vol Baseline
    let (har_w, har_idxs) = fit_har_rv(&panel);
    let val_har_lrv = predict_har_rv(&panel, val_idx, &har_w, &har_idxs);
    let zeros = vec![0.0f32; val_idx.len() * panel.n_stocks * N_HORIZONS];
    let har_metrics = evaluate_predictions(&panel, val_idx, &zeros, Some(&val_har_lrv));
    println!("\n[Baseline] HAR-RV Volatility QLIKE (val):");
    for m in &har_metrics {
        println!(
            "  h={:2}: qlike={:.5} (ratio vs persistence={:.4})",
            m.horizon,
            m.vol_qlike.unwrap_or(f64::NAN),
            m.vol_qlike_ratio.unwrap_or(f64::NAN)
        );
    }

    // 3. Classic Factor Baselines
    let bt_cfg = BacktestConfig::default();
    let run_factor = |name: &str, feat: &str, sign: f64| -> BacktestSummary {
        let fi = panel
            .stock_feature_names
            .iter()
            .position(|n| n == feat)
            .expect("factor feature present");
        let mut sig = vec![0.0f64; val_idx.len() * panel.n_stocks];
        for (k, &t) in val_idx.iter().enumerate() {
            for j in 0..panel.n_stocks {
                let fb = (t * panel.n_stocks + j) * panel.f_stock;
                sig[k * panel.n_stocks + j] =
                    sign * f64::from(panel.stock_features[fb + fi]) * f64::from(panel.sigma21[t * panel.n_stocks + j]);
            }
        }
        let (sum, _) = run_backtest(&panel, val_idx, &sig, None, &bt_cfg, "val");
        println!(
            "[Baseline] {name:16}: NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO={:.3} | BE={:.1}bps",
            sum.net_sharpe, sum.net_sharpe_se, sum.gross_sharpe, sum.net_sharpe_2x, sum.net_cagr_pct, sum.max_dd_pct, sum.daily_turnover, sum.breakeven_bps
        );
        sum
    };
    println!();
    let f_rev5 = run_factor("factor_rev5", "cs_rank_r5", -1.0);
    let f_sec_rev5 = run_factor("factor_sec_rev5", "sec_rel_r5", -1.0);
    let f_mom12 = run_factor("factor_mom12_1", "cs_rank_mom12_1", 1.0);

    // 4. Multi-Horizon Cross-Sectional Ridge
    let (ridge_w, lambdas) = fit_cs_ridge(&panel);
    let val_ridge_z = predict_ridge(&panel, val_idx, &ridge_w);
    let ridge_pred = evaluate_predictions(&panel, val_idx, &val_ridge_z, Some(&val_har_lrv));
    let ridge_alpha = blend_horizon_alpha(&panel, val_idx, &val_ridge_z, [0.05, 0.10, 0.25, 0.30, 0.30]);
    let mut ridge_sig = vec![0.0f64; val_idx.len() * panel.n_stocks];
    for (k, &t) in val_idx.iter().enumerate() {
        for j in 0..panel.n_stocks {
            let lrv = f64::from(val_har_lrv[(k * panel.n_stocks + j) * N_HORIZONS + 2]).clamp(-1.5, 1.5);
            ridge_sig[k * panel.n_stocks + j] = f64::from(panel.sigma21[t * panel.n_stocks + j]) * lrv.exp();
        }
    }
    let (ridge_bt, _) = run_backtest(&panel, val_idx, &ridge_alpha, Some(&ridge_sig), &bt_cfg, "val");
    let qp_cfg = BacktestConfig {
        use_cost_aware_qp: true,
        rebalance_alpha: 0.18,
        cost_aversion: 2.0,
        impact_aversion: 0.25,
        top_k_quantile: 0.20,
        ..Default::default()
    };
    let (ridge_bt_qp, _) = run_backtest(&panel, val_idx, &ridge_alpha, Some(&ridge_sig), &qp_cfg, "val");
    println!("\n[Baseline] CS-Ridge (val) lambdas={lambdas:?}:");
    for m in &ridge_pred {
        println!(
            "  h={:2}: RankIC={:+.5} (ICIR={:+.3}) | PearsonIC={:+.5} | MSE/pers={:.6}",
            m.horizon, m.rank_ic, m.rank_icir, m.pearson_ic, m.mse_ratio
        );
    }
    println!(
        "[Baseline] CS-Ridge Backtest (EMA): NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO={:.3} | BE={:.1}bps",
        ridge_bt.net_sharpe, ridge_bt.net_sharpe_se, ridge_bt.gross_sharpe, ridge_bt.net_sharpe_2x, ridge_bt.net_sharpe_3x, ridge_bt.net_cagr_pct, ridge_bt.max_dd_pct, ridge_bt.daily_turnover, ridge_bt.breakeven_bps
    );
    println!(
        "[Baseline] CS-Ridge Backtest (QP ): NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO={:.3} | BE={:.1}bps",
        ridge_bt_qp.net_sharpe, ridge_bt_qp.net_sharpe_se, ridge_bt_qp.gross_sharpe, ridge_bt_qp.net_sharpe_2x, ridge_bt_qp.net_sharpe_3x, ridge_bt_qp.net_cagr_pct, ridge_bt_qp.max_dd_pct, ridge_bt_qp.daily_turnover, ridge_bt_qp.breakeven_bps
    );

    // 5. Sector-Neutralized Recency-Weighted Regime-Interaction Ridge (pure CPU convex anchor)
    let (rr_w, rr_lams, rr_mcols) = fit_regime_sec_ridge(&panel);
    let val_rr_z = predict_regime_sec_ridge(&panel, val_idx, &rr_w, rr_mcols);
    let rr_pred = evaluate_predictions(&panel, val_idx, &val_rr_z, Some(&val_har_lrv));
    let rr_alpha = blend_horizon_alpha(&panel, val_idx, &val_rr_z, [0.05, 0.10, 0.30, 0.30, 0.25]);
    let (rr_bt_qp, _) = run_backtest(&panel, val_idx, &rr_alpha, Some(&ridge_sig), &qp_cfg, "val");
    println!("\n[Baseline] RegimeSecRidge (val) lambdas={rr_lams:?}:");
    for m in &rr_pred {
        println!(
            "  h={:2}: RankIC={:+.5} (ICIR={:+.3}) | PearsonIC={:+.5} | MSE/pers={:.6}",
            m.horizon, m.rank_ic, m.rank_icir, m.pearson_ic, m.mse_ratio
        );
    }
    println!(
        "[Baseline] RegimeSecRidge (QP ): NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO={:.3} | BE={:.1}bps",
        rr_bt_qp.net_sharpe, rr_bt_qp.net_sharpe_se, rr_bt_qp.gross_sharpe, rr_bt_qp.net_sharpe_2x, rr_bt_qp.net_sharpe_3x, rr_bt_qp.net_cagr_pct, rr_bt_qp.max_dd_pct, rr_bt_qp.daily_turnover, rr_bt_qp.breakeven_bps
    );

    print_train_feature_audit(&panel);

    if let Some(p) = args.output.parent() {
        std::fs::create_dir_all(p)?;
    }
    let report = BaselinesReport {
        spy_val: SpySummary {
            sharpe: spy_sh,
            cagr_pct: spy_cagr,
            max_dd_pct: dd * 100.0,
        },
        har_rv_val: har_metrics,
        factor_rev5: f_rev5,
        factor_sec_rev5: f_sec_rev5,
        factor_mom12_1: f_mom12,
        cs_ridge_val: RidgeSummary {
            lambdas,
            pred: ridge_pred,
            backtest: ridge_bt,
        },
    };
    std::fs::write(&args.output, serde_json::to_string_pretty(&report)?)?;
    println!("\nSaved baseline report -> {}", args.output.display());
    let _ = HORIZONS;
    Ok(())
}
