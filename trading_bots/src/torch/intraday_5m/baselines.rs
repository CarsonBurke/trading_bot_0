//! Pure-Rust strong native 5-minute baselines evaluated through the EXACT SAME
//! training-only Empirical-Bayes `ReturnCalibrator5m` and Boyd–GP Convex MPC Optimizer (`mpc.rs`)
//! as our neural models — ensuring 100% fair forecast-only comparisons!
//!
//! All Ridge weights, regularization lambdas, calibration slopes/shrinkage, AND MPC risk aversion
//! are fitted and frozen STRICTLY on `panel.train_idx` (`inner_train_idx` / `inner_cal_idx`).
//! `val_idx` and `test_idx` are strictly read-only.

use anyhow::{bail, Result};
use clap::Args;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tch::{Kind, Tensor};

use super::backtest::{evaluate_predictions_5m, HorizonMetrics5m, IntradayBacktestSummary};
use super::dataset::{Intraday5mPanel, N_HORIZONS_5M};
use super::mpc::{
    freeze_mpc_on_train, run_mpc_backtest_5m, subsample_keeping_overnight, tod_bucket, MpcConfig,
    ReturnCalibrator5m, N_TOD_BUCKETS,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrozenMpcSettings {
    pub mpc: MpcConfig,
    pub shrink_kappa: f64,
}

#[derive(Clone, Debug, Args)]
pub struct Intraday5mBaselinesArgs {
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
    /// Split to evaluate: "val" (1-yr validation) or "test" (13-mo dual-regime test).
    #[arg(long, default_value = "val")]
    pub split: String,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_frozen_mpc.json"))]
    pub mpc_settings_path: PathBuf,
    #[arg(long, default_value_t = false)]
    pub refreeze_mpc: bool,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_baselines_val.json"))]
    pub output: PathBuf,
}

#[derive(Serialize)]
struct SpySummary {
    sharpe: f64,
    cagr_pct: f64,
    max_dd_pct: f64,
}

#[derive(Serialize)]
struct RidgeReport {
    lambdas: Vec<f64>,
    mean_rank_ic: f64,
    mean_sec_rank_ic: f64,
    pred: Vec<HorizonMetrics5m>,
    calibrator: ReturnCalibrator5m,
    backtest_mpc: IntradayBacktestSummary,
}

#[derive(Serialize)]
struct Baselines5mReport {
    split: String,
    n_stocks: usize,
    n_delisted: usize,
    decision_stride: usize,
    frozen_mpc: FrozenMpcSettings,
    spy: SpySummary,
    factors: Vec<(String, IntradayBacktestSummary)>,
    cs_ridge: RidgeReport,
    tod_ridge: RidgeReport,
}

fn solve_ridge(xtx: &[f64], xty: &[f64], d: usize, lam: f64) -> Vec<f64> {
    let mut a = xtx.to_vec();
    for i in 0..d.saturating_sub(1) {
        a[i * d + i] += lam;
    }
    a[(d - 1) * d + (d - 1)] += 1e-6;
    let a_t = Tensor::from_slice(&a).reshape([d as i64, d as i64]);
    let b_t = Tensor::from_slice(xty).reshape([d as i64, 1]);
    let w_t = Tensor::linalg_solve(&a_t, &b_t, true).reshape([d as i64]);
    Vec::<f64>::try_from(w_t.to_kind(Kind::Double)).expect("solve_ridge")
}

/// Accumulate normal equations `(X^T X, X^T y)` in parallel over decision indices.
fn accum_normal_eq(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    bucket_filter: Option<usize>,
    step_by: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let fs = panel.f_stock;
    let d = fs + 1;
    let filtered: Vec<usize> = dec_indices
        .iter()
        .step_by(step_by.max(1))
        .copied()
        .filter(|&k| {
            bucket_filter.map_or(true, |b| {
                tod_bucket(panel.dec_tod_5m[k], panel.is_overnight_step[k]) == b
            })
        })
        .collect();

    let chunk_size = (filtered.len() / rayon::current_num_threads().max(1)).max(16);
    let partials: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = filtered
        .par_chunks(chunk_size)
        .map(|chunk| {
            let mut xtx = vec![vec![0.0f64; d * d]; N_HORIZONS_5M];
            let mut xty = vec![vec![0.0f64; d]; N_HORIZONS_5M];
            let mut row = vec![0.0f64; d];
            row[fs] = 1.0;
            for &k in chunk {
                let base = k * panel.n_stocks;
                for j in 0..panel.n_stocks {
                    if !panel.eligible[base + j] {
                        continue;
                    }
                    let fb = (base + j) * fs;
                    for f in 0..fs {
                        row[f] = f64::from(panel.sf(fb + f));
                    }
                    for hi in 0..N_HORIZONS_5M {
                        let yi = (base + j) * N_HORIZONS_5M + hi;
                        if !panel.y_valid[yi] {
                            continue;
                        }
                        let y = f64::from(panel.y_res(yi));
                        let xt = &mut xtx[hi];
                        let xy = &mut xty[hi];
                        for r in 0..d {
                            let xr = row[r];
                            xy[r] += xr * y;
                            let off = r * d;
                            for c in r..d {
                                xt[off + c] += xr * row[c];
                            }
                        }
                    }
                }
            }
            for hi in 0..N_HORIZONS_5M {
                for r in 0..d {
                    for c in 0..r {
                        xtx[hi][r * d + c] = xtx[hi][c * d + r];
                    }
                }
            }
            (xtx, xty)
        })
        .collect();

    let mut xtx_tot = vec![vec![0.0f64; d * d]; N_HORIZONS_5M];
    let mut xty_tot = vec![vec![0.0f64; d]; N_HORIZONS_5M];
    for (px, py) in partials {
        for hi in 0..N_HORIZONS_5M {
            for (a, b) in xtx_tot[hi].iter_mut().zip(&px[hi]) {
                *a += *b;
            }
            for (a, b) in xty_tot[hi].iter_mut().zip(&py[hi]) {
                *a += *b;
            }
        }
    }
    (xtx_tot, xty_tot)
}

pub fn fit_cs_ridge_5m_on(panel: &Intraday5mPanel, fit_idx: &[usize]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let d = panel.f_stock + 1;
    let n_tr = fit_idx.len();
    let split = (n_tr * 80) / 100;
    let purge = panel.n_slots_per_day * 10;
    let inner_tr = &fit_idx[..split.saturating_sub(purge)];
    let inner_va = &fit_idx[split..];

    // Step by 6 at native 5m (~25k cross-sections = 12M rows) for ultra-fast exact normal equations
    let step_by = if panel.decision_stride == 1 { 6 } else { 2 };
    let (xtx_in, xty_in) = accum_normal_eq(panel, inner_tr, None, step_by);
    let (xtx_full, xty_full) = accum_normal_eq(panel, fit_idx, None, step_by);

    let lambdas = [1e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7];
    let mut chosen = Vec::with_capacity(N_HORIZONS_5M);
    let mut weights = Vec::with_capacity(N_HORIZONS_5M);

    for hi in 0..N_HORIZONS_5M {
        let mut best_lam = lambdas[0];
        let mut best_mse = f64::INFINITY;
        for &lam in &lambdas {
            let w = solve_ridge(&xtx_in[hi], &xty_in[hi], d, lam);
            let mut sq = 0.0;
            let mut cnt = 0usize;
            for &k in inner_va.iter().step_by(step_by * 2) {
                let base = k * panel.n_stocks;
                for j in 0..panel.n_stocks {
                    let yi = (base + j) * N_HORIZONS_5M + hi;
                    if !panel.eligible[base + j] || !panel.y_valid[yi] {
                        continue;
                    }
                    let fb = (base + j) * panel.f_stock;
                    let mut p = w[panel.f_stock];
                    for f in 0..panel.f_stock {
                        p += w[f] * f64::from(panel.sf(fb + f));
                    }
                    let e = f64::from(panel.y_res(yi)) - p;
                    sq += e * e;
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

pub fn fit_cs_ridge_5m(panel: &Intraday5mPanel) -> (Vec<Vec<f64>>, Vec<f64>) {
    fit_cs_ridge_5m_on(panel, &panel.train_idx)
}

pub fn predict_cs_ridge_5m(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    weights: &[Vec<f64>],
) -> Vec<f32> {
    let fs = panel.f_stock;
    let n = panel.n_stocks;
    let mut out = vec![0.0f32; dec_indices.len() * n * N_HORIZONS_5M];
    out.par_chunks_mut(n * N_HORIZONS_5M)
        .enumerate()
        .for_each(|(k, dst)| {
            let dec_i = dec_indices[k];
            let base = dec_i * n;
            for j in 0..n {
                if !panel.eligible[base + j] {
                    continue;
                }
                let fb = (base + j) * fs;
                for hi in 0..N_HORIZONS_5M {
                    let w = &weights[hi];
                    let mut acc = w[fs];
                    for f in 0..fs {
                        acc += w[f] * f64::from(panel.sf(fb + f));
                    }
                    dst[j * N_HORIZONS_5M + hi] = acc as f32;
                }
            }
        });
    out
}

/// Time-of-Day-Bucketed Ridge (`N_TOD_BUCKETS = 5`: Open, Morning, Midday, Afternoon, Close/Overnight).
/// Much better conditioned than 77 separate 5m slots while cleanly separating open & overnight regimes!
pub fn fit_tod_ridge_5m_on(
    panel: &Intraday5mPanel,
    fit_idx: &[usize],
) -> (Vec<Vec<Vec<f64>>>, Vec<f64>) {
    let d = panel.f_stock + 1;
    let n_tr = fit_idx.len();
    let split = (n_tr * 80) / 100;
    let purge = panel.n_slots_per_day * 10;
    let inner_tr = &fit_idx[..split.saturating_sub(purge)];
    let inner_va = &fit_idx[split..];

    let step_by = if panel.decision_stride == 1 { 4 } else { 1 };
    let lambdas = [1e4, 5e4, 2e5, 1e6, 3e6, 1e7];
    let mut b_in = Vec::with_capacity(N_TOD_BUCKETS);
    let mut b_full = Vec::with_capacity(N_TOD_BUCKETS);
    for b in 0..N_TOD_BUCKETS {
        let sb = if b == 4 { 1 } else { step_by }; // Keep ALL closing/overnight bars!
        b_in.push(accum_normal_eq(panel, inner_tr, Some(b), sb));
        b_full.push(accum_normal_eq(panel, fit_idx, Some(b), sb));
    }

    let mut chosen = Vec::with_capacity(N_HORIZONS_5M);
    let mut bucket_weights = vec![Vec::with_capacity(N_HORIZONS_5M); N_TOD_BUCKETS];

    for hi in 0..N_HORIZONS_5M {
        let mut best_lam = lambdas[0];
        let mut best_mse = f64::INFINITY;
        for &lam in &lambdas {
            let ws: Vec<Vec<f64>> = (0..N_TOD_BUCKETS)
                .map(|b| solve_ridge(&b_in[b].0[hi], &b_in[b].1[hi], d, lam))
                .collect();
            let mut sq = 0.0;
            let mut cnt = 0usize;
            for &k in inner_va.iter().step_by(step_by * 2) {
                let b = tod_bucket(panel.dec_tod_5m[k], panel.is_overnight_step[k]);
                let w = &ws[b];
                let base = k * panel.n_stocks;
                for j in 0..panel.n_stocks {
                    let yi = (base + j) * N_HORIZONS_5M + hi;
                    if !panel.eligible[base + j] || !panel.y_valid[yi] {
                        continue;
                    }
                    let fb = (base + j) * panel.f_stock;
                    let mut p = w[panel.f_stock];
                    for f in 0..panel.f_stock {
                        p += w[f] * f64::from(panel.sf(fb + f));
                    }
                    let e = f64::from(panel.y_res(yi)) - p;
                    sq += e * e;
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
        for b in 0..N_TOD_BUCKETS {
            bucket_weights[b].push(solve_ridge(&b_full[b].0[hi], &b_full[b].1[hi], d, best_lam));
        }
    }
    (bucket_weights, chosen)
}

pub fn predict_tod_ridge_5m(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    bucket_weights: &[Vec<Vec<f64>>],
) -> Vec<f32> {
    let fs = panel.f_stock;
    let n = panel.n_stocks;
    let mut out = vec![0.0f32; dec_indices.len() * n * N_HORIZONS_5M];
    out.par_chunks_mut(n * N_HORIZONS_5M)
        .enumerate()
        .for_each(|(k, dst)| {
            let dec_i = dec_indices[k];
            let b = tod_bucket(panel.dec_tod_5m[dec_i], panel.is_overnight_step[dec_i]);
            let base = dec_i * n;
            for j in 0..n {
                if !panel.eligible[base + j] {
                    continue;
                }
                let fb = (base + j) * fs;
                for hi in 0..N_HORIZONS_5M {
                    let w = &bucket_weights[b][hi];
                    let mut acc = w[fs];
                    for f in 0..fs {
                        acc += w[f] * f64::from(panel.sf(fb + f));
                    }
                    dst[j * N_HORIZONS_5M + hi] = acc as f32;
                }
            }
        });
    out
}

fn broadcast_single_factor_preds(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    feat_idx: usize,
    sign: f32,
) -> Vec<f32> {
    let n = panel.n_stocks;
    let fs = panel.f_stock;
    let mut out = vec![0.0f32; dec_indices.len() * n * N_HORIZONS_5M];
    out.par_chunks_mut(n * N_HORIZONS_5M)
        .enumerate()
        .for_each(|(k, dst)| {
            let base = dec_indices[k] * n;
            for j in 0..n {
                if !panel.eligible[base + j] {
                    continue;
                }
                let v = sign * panel.sf((base + j) * fs + feat_idx);
                for hi in 0..N_HORIZONS_5M {
                    dst[j * N_HORIZONS_5M + hi] = v;
                }
            }
        });
    out
}

pub fn load_or_freeze_mpc_settings(
    panel: &Intraday5mPanel,
    path: &std::path::Path,
    refreeze: bool,
) -> Result<FrozenMpcSettings> {
    if !refreeze && path.is_file() {
        let s: FrozenMpcSettings = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        println!(
            "Loaded train-frozen MPC settings from {}: gamma={:.1}, cost_mult={:.2}, kappa={:.1}",
            path.display(),
            s.mpc.risk_aversion,
            s.mpc.cost_mult,
            s.shrink_kappa
        );
        return Ok(s);
    }
    // Strictly train-only & strictly OUT-OF-FOLD freeze:
    //   1. Fit CS-Ridge strictly on `inner_train_idx` (2017-01 .. 2023-06, 1,605d).
    //   2. Split unseen `inner_cal_idx` (304d) chronologically with a 10-day purge into
    //      `cal_fit` (first half, ~147d) and `cal_eval` (second half, ~147d).
    //   3. Fit `ReturnCalibrator5m` strictly OUT-OF-FOLD on `cal_fit` (ZERO in-sample beta inflation!).
    //   4. Select `(gamma, kappa, cost_mult)` strictly OUT-OF-SAMPLE on `cal_eval`!
    let (w_in, _) = fit_cs_ridge_5m_on(panel, &panel.inner_train_idx);
    let n_cal = panel.inner_cal_idx.len();
    let purge = panel.n_slots_per_day * 10;
    let mid = n_cal / 2;
    let cal_fit_raw = &panel.inner_cal_idx[..mid.saturating_sub(purge / 2)];
    let cal_eval_idx = &panel.inner_cal_idx[(mid + purge / 2).min(n_cal)..];
    let cal_fit_idx = subsample_keeping_overnight(panel, cal_fit_raw, if panel.decision_stride == 1 { 2 } else { 1 });
    let p_in_fit = predict_cs_ridge_5m(panel, &cal_fit_idx, &w_in);
    let p_in_eval = predict_cs_ridge_5m(panel, cal_eval_idx, &w_in);

    // Parallel grid across CPU cores: with exact round-trip terminal exit cost ALREADY in the MPC
    // solver, keep realistic `cmult in [1.0, 1.2]` and interior `gamma in [5..50]` so strong models
    // deploy real capital instead of sitting at 2-8% GrossW!
    let kappas = [1.0f64, 2.5, 5.0];
    let cals: Vec<ReturnCalibrator5m> = kappas
        .iter()
        .map(|&kappa| ReturnCalibrator5m::fit(panel, &cal_fit_idx, &p_in_fit, kappa))
        .collect();
    let mut grid: Vec<(usize, f64, f64, bool)> = Vec::new();
    for ki in 0..kappas.len() {
        for &gamma in &[5.0, 12.0, 25.0] {
            for &cmult in &[1.0, 1.2] {
                for &intra_only in &[false, true] {
                    grid.push((ki, gamma, cmult, intra_only));
                }
            }
        }
    }
    let results: Vec<(f64, f64, f64, bool, IntradayBacktestSummary)> = grid
        .par_iter()
        .map(|&(ki, gamma, cmult, intra_only)| {
            let cfg = MpcConfig {
                risk_aversion: gamma,
                cost_mult: cmult,
                admm_iters: 30,
                intraday_only_horizon: intra_only,
                ..Default::default()
            };
            let (s, _) = run_mpc_backtest_5m(
                panel,
                cal_eval_idx,
                &p_in_eval,
                None,
                &cals[ki],
                &cfg,
                "inner_cal_eval",
            );
            (gamma, kappas[ki], cmult, intra_only, s)
        })
        .collect();

    let mut best_score = f64::NEG_INFINITY;
    let mut best_cfg = MpcConfig::default();
    let mut best_kappa = 6.0f64;

    println!("\n=== Freezing Boyd-GP MPC Hyperparameters STRICTLY on Inner Training Split (inner_cal, {} configs parallel) ===", results.len());
    println!(
        "  {:>6} {:>6} {:>6} {:>5} | {:>7} {:>7} {:>6} {:>6} | {:>7} {:>7} {:>6} {:>6} {:>6}",
        "gamma", "kappa", "cmult", "hmode", "NetSh", "Gross", "inG", "ovG", "2xSh", "CAGR%", "DD%", "TO/d", "GrossW"
    );
    for (gamma, kappa, cmult, intra_only, s) in results {
        let active_pen = if s.avg_gross < 0.03 {
            10.0
        } else if s.avg_gross < 0.15 {
            2.0 * (0.15 - s.avg_gross) / 0.12
        } else {
            0.0
        };
        let score = s.net_sharpe + 0.5 * s.net_sharpe_2x - active_pen;
        println!(
            "  {:6.1} {:6.1} {:6.2} {:>5} | {:+7.3} {:+7.3} {:+6.2} {:+6.2} | {:+7.3} {:+6.2}% {:5.2}% {:6.3} {:6.2}",
            gamma, kappa, cmult, if intra_only { "160m" } else { "2d" },
            s.net_sharpe, s.gross_sharpe, s.intraday_gross_sharpe, s.overnight_gross_sharpe,
            s.net_sharpe_2x, s.net_cagr_pct, s.max_dd_pct, s.daily_turnover, s.avg_gross
        );
        if score > best_score {
            best_score = score;
            best_cfg = MpcConfig {
                risk_aversion: gamma,
                cost_mult: cmult,
                admm_iters: 30,
                intraday_only_horizon: intra_only,
                ..Default::default()
            };
            best_kappa = kappa;
        }
    }
    let _ = freeze_mpc_on_train;
    let frozen = FrozenMpcSettings {
        mpc: best_cfg,
        shrink_kappa: best_kappa,
    };
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(&frozen)?)?;
    println!(
        "Saved train-frozen MPC settings -> {} (gamma={:.1}, cost_mult={:.2}, kappa={:.1})",
        path.display(),
        frozen.mpc.risk_aversion,
        frozen.mpc.cost_mult,
        frozen.shrink_kappa
    );
    Ok(frozen)
}

pub fn run(args: Intraday5mBaselinesArgs) -> Result<()> {
    let panel = Intraday5mPanel::load_or_build(
        &args.bars_dir,
        &args.universe_path,
        Some(&args.daily_meta_path),
        args.max_equities,
        args.decision_stride,
        args.start_year,
        Some(&args.cache_path),
    )?;
    let split_idx: &[usize] = match args.split.as_str() {
        "val" => &panel.val_idx,
        "test" => &panel.test_idx,
        other => bail!("unknown split `{other}`; expected val or test"),
    };

    // 0. Load or freeze Boyd-GP MPC hyperparameters STRICTLY on inner training data!
    let frozen = load_or_freeze_mpc_settings(&panel, &args.mpc_settings_path, args.refreeze_mpc)?;
    // Strictly OUT-OF-FOLD calibration window (`inner_cal_idx`, 304 unseen days with 14-day purge on both sides;
    // keeps EVERY closing/overnight bar + every 2nd intraday bar = ~11.8k OOF cross-sections!).
    let oof_cal_idx = subsample_keeping_overnight(
        &panel,
        &panel.inner_cal_idx,
        if panel.decision_stride == 1 { 2 } else { 1 },
    );

    // 1. SPY Buy & Hold
    let mut spy_days = Vec::new();
    let mut cur_sl = usize::MAX;
    for &k in split_idx {
        let r = f64::from(panel.spy_step_ret[k]).exp_m1();
        let sl = panel.dec_tod_slot[k];
        if sl <= cur_sl || spy_days.is_empty() {
            spy_days.push(r);
        } else {
            *spy_days.last_mut().unwrap() += r;
        }
        cur_sl = sl;
    }
    let ms = spy_days.iter().sum::<f64>() / spy_days.len().max(1) as f64;
    let vs = spy_days.iter().map(|&r| (r - ms).powi(2)).sum::<f64>() / spy_days.len().max(1) as f64;
    let spy_sh = if vs > 1e-16 { ms / vs.sqrt() * 252.0_f64.sqrt() } else { 0.0 };
    let (mut eq, mut pk, mut dd) = (1.0f64, 1.0f64, 0.0f64);
    for &r in &spy_days {
        eq *= (1.0 + r).max(1e-4);
        pk = pk.max(eq);
        dd = dd.min(eq / pk - 1.0);
    }
    let spy_cagr = (eq.powf(252.0 / spy_days.len().max(1) as f64) - 1.0) * 100.0;
    println!(
        "\n[Benchmark] SPY Buy&Hold ({}): Sharpe={spy_sh:+.3} | CAGR={spy_cagr:+.2}% | MaxDD={:.2}% ({} days)",
        args.split,
        dd * 100.0,
        spy_days.len()
    );

    // 2. Classic 5m Factors — EVERY factor calibrated on train and executed through the EXACT SAME Frozen MPC!
    let mut factors_out = Vec::new();
    println!();
    for &(label, feat, sign) in &[
        ("rev_1h_mpc", "cs_rank_r1h", -1.0f32),
        ("sec_rev_1h_mpc", "sec_rel_r1h", -1.0),
        ("vwap_rev_mpc", "sec_rel_vwap_dev", -1.0),
        ("leader_lag_mpc", "leader_lag_1h", 1.0),
        ("overnight_mom", "cum_on_5d_z", 1.0),
    ] {
        let fi = panel
            .stock_feature_names
            .iter()
            .position(|n| n == feat)
            .expect("factor feature");
        let p_tr = broadcast_single_factor_preds(&panel, &oof_cal_idx, fi, sign);
        let cal = ReturnCalibrator5m::fit(&panel, &oof_cal_idx, &p_tr, frozen.shrink_kappa);
        let p_ev = broadcast_single_factor_preds(&panel, split_idx, fi, sign);
        let (sum, _) = run_mpc_backtest_5m(&panel, split_idx, &p_ev, None, &cal, &frozen.mpc, &args.split);
        println!(
            "[Factor  ] {label:16}: NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
            sum.net_sharpe, sum.net_sharpe_se, sum.gross_sharpe, sum.intraday_gross_sharpe, sum.overnight_gross_sharpe,
            sum.net_sharpe_2x, sum.net_sharpe_3x, sum.net_cagr_pct, sum.max_dd_pct, sum.daily_turnover, sum.avg_gross, sum.breakeven_bps
        );
        factors_out.push((label.to_owned(), sum));
    }

    // 3. Global CS-Ridge (fitted strictly on `inner_train_idx`, calibrated OOF on `inner_cal_idx`, executed through Frozen MPC!)
    let (cs_w, cs_lams) = fit_cs_ridge_5m_on(&panel, &panel.inner_train_idx);
    let cs_pred_oof = predict_cs_ridge_5m(&panel, &oof_cal_idx, &cs_w);
    let cs_cal = ReturnCalibrator5m::fit(&panel, &oof_cal_idx, &cs_pred_oof, frozen.shrink_kappa);
    let cs_pred_ev = predict_cs_ridge_5m(&panel, split_idx, &cs_w);
    let cs_metrics = evaluate_predictions_5m(&panel, split_idx, &cs_pred_ev, None);
    let (cs_mpc, _) = run_mpc_backtest_5m(&panel, split_idx, &cs_pred_ev, None, &cs_cal, &frozen.mpc, &args.split);
    let cs_mric = cs_metrics.iter().map(|m| m.rank_ic).sum::<f64>() / cs_metrics.len() as f64;
    let cs_msric = cs_metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / cs_metrics.len() as f64;
    println!(
        "\n[Baseline] CS-Ridge ({}) mean_RIC={cs_mric:+.5} mean_SecRIC={cs_msric:+.5} lambdas={cs_lams:?}:",
        args.split
    );
    for (hi, m) in cs_metrics.iter().enumerate() {
        println!(
            "  {:4} ({:3}b): RankIC={:+.5} (ICIR={:+.2}) | SecRIC={:+.5} (ICIR={:+.2}) | OOF cal_beta={:+.4} (t={:+.1})",
            m.label, m.horizon_bars, m.rank_ic, m.rank_icir, m.sec_rank_ic, m.sec_rank_icir,
            cs_cal.global_beta[hi], cs_cal.global_tstat[hi]
        );
    }
    println!(
        "[Baseline] CS-Ridge (MPC): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        cs_mpc.net_sharpe, cs_mpc.net_sharpe_se, cs_mpc.gross_sharpe, cs_mpc.intraday_gross_sharpe, cs_mpc.overnight_gross_sharpe,
        cs_mpc.net_sharpe_2x, cs_mpc.net_sharpe_3x, cs_mpc.net_cagr_pct, cs_mpc.max_dd_pct, cs_mpc.daily_turnover, cs_mpc.avg_gross, cs_mpc.breakeven_bps
    );

    // 4. Time-of-Day-Bucketed ToD-Ridge (fitted strictly on `inner_train_idx`, calibrated OOF on `inner_cal_idx`, executed through Frozen MPC!)
    let (tod_w, tod_lams) = fit_tod_ridge_5m_on(&panel, &panel.inner_train_idx);
    let tod_pred_oof = predict_tod_ridge_5m(&panel, &oof_cal_idx, &tod_w);
    let tod_cal = ReturnCalibrator5m::fit(&panel, &oof_cal_idx, &tod_pred_oof, frozen.shrink_kappa);
    let tod_pred_ev = predict_tod_ridge_5m(&panel, split_idx, &tod_w);
    let tod_metrics = evaluate_predictions_5m(&panel, split_idx, &tod_pred_ev, None);
    let (tod_mpc, _) = run_mpc_backtest_5m(&panel, split_idx, &tod_pred_ev, None, &tod_cal, &frozen.mpc, &args.split);
    let tod_mric = tod_metrics.iter().map(|m| m.rank_ic).sum::<f64>() / tod_metrics.len() as f64;
    let tod_msric = tod_metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / tod_metrics.len() as f64;
    println!(
        "\n[Baseline] ToD-Ridge-5B ({}) mean_RIC={tod_mric:+.5} mean_SecRIC={tod_msric:+.5} lambdas={tod_lams:?}:",
        args.split
    );
    for (hi, m) in tod_metrics.iter().enumerate() {
        println!(
            "  {:4} ({:3}b): RankIC={:+.5} (ICIR={:+.2}) | SecRIC={:+.5} (ICIR={:+.2}) | OOF cal_beta={:+.4} (t={:+.1})",
            m.label, m.horizon_bars, m.rank_ic, m.rank_icir, m.sec_rank_ic, m.sec_rank_icir,
            tod_cal.global_beta[hi], tod_cal.global_tstat[hi]
        );
    }
    println!(
        "[Baseline] ToD-Ridge-5B (MPC): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        tod_mpc.net_sharpe, tod_mpc.net_sharpe_se, tod_mpc.gross_sharpe, tod_mpc.intraday_gross_sharpe, tod_mpc.overnight_gross_sharpe,
        tod_mpc.net_sharpe_2x, tod_mpc.net_sharpe_3x, tod_mpc.net_cagr_pct, tod_mpc.max_dd_pct, tod_mpc.daily_turnover, tod_mpc.avg_gross, tod_mpc.breakeven_bps
    );

    if let Some(p) = args.output.parent() {
        std::fs::create_dir_all(p)?;
    }
    let report = Baselines5mReport {
        split: args.split,
        n_stocks: panel.n_stocks,
        n_delisted: panel.delisted.iter().filter(|&&d| d).count(),
        decision_stride: panel.decision_stride,
        frozen_mpc: frozen,
        spy: SpySummary {
            sharpe: spy_sh,
            cagr_pct: spy_cagr,
            max_dd_pct: dd * 100.0,
        },
        factors: factors_out,
        cs_ridge: RidgeReport {
            lambdas: cs_lams,
            mean_rank_ic: cs_mric,
            mean_sec_rank_ic: cs_msric,
            pred: cs_metrics,
            calibrator: cs_cal,
            backtest_mpc: cs_mpc,
        },
        tod_ridge: RidgeReport {
            lambdas: tod_lams,
            mean_rank_ic: tod_mric,
            mean_sec_rank_ic: tod_msric,
            pred: tod_metrics,
            calibrator: tod_cal,
            backtest_mpc: tod_mpc,
        },
    };
    std::fs::write(&args.output, serde_json::to_string_pretty(&report)?)?;
    println!("\nSaved native 5m MPC baseline report -> {}", args.output.display());
    Ok(())
}
