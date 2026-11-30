//! Strictly causal next-5m-open intraday portfolio backtester, Gârleanu–Pedersen L1–L2
//! cost-aware proximal rebalancer, and multi-horizon prediction evaluator for `intraday_5m`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::dataset::{Intraday5mPanel, BARS_PER_DAY_5M, HORIZONS_5M, N_HORIZONS_5M, N_SECTORS_5M};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntradayBacktestConfig {
    pub book_notional_usd: f64,
    pub target_annual_vol: f64,
    pub max_gross_leverage: f64,
    pub max_name_weight: f64,
    pub top_k_quantile: f64,
    pub rebalance_alpha: f64,
    pub no_trade_band: f64,
    pub use_cost_aware_qp: bool,
    pub cost_aversion: f64,
    pub impact_aversion: f64,
    pub commission_bps: f64,
    pub base_spread_bps: f64,
    pub impact_coeff: f64,
    pub max_participation: f64,
    pub short_borrow_annual_bps: f64,
    pub sector_neutral: bool,
    pub beta_neutral: bool,
    /// Optional multiplier applied to target weights on the final decision slot before overnight (`1.0` = carry full, `0.0` = flat overnight).
    pub overnight_scale: f64,
}

impl Default for IntradayBacktestConfig {
    fn default() -> Self {
        Self {
            book_notional_usd: 1_000_000.0,
            target_annual_vol: 0.14,
            max_gross_leverage: 2.0,
            max_name_weight: 0.025,
            top_k_quantile: 0.20,
            rebalance_alpha: 0.18,
            no_trade_band: 0.00015,
            use_cost_aware_qp: true,
            cost_aversion: 0.60,
            impact_aversion: 0.20,
            commission_bps: 0.35, // IBKR Pro tiered institutional US equity
            base_spread_bps: 1.5, // liquid half-spread floor (scaled up for smaller ADV)
            impact_coeff: 0.10,   // Almgren-Chriss temporary impact coefficient
            max_participation: 0.02, // <= 2% of trailing 5-min bar dollar volume
            short_borrow_annual_bps: 75.0,
            sector_neutral: true,
            beta_neutral: true,
            overnight_scale: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HorizonMetrics5m {
    pub horizon_bars: usize,
    pub label: String,
    pub rank_ic: f64,
    pub rank_icir: f64,
    pub sec_rank_ic: f64,
    pub sec_rank_icir: f64,
    pub pearson_ic: f64,
    pub mse_ratio: f64,
    pub vol_qlike: Option<f64>,
    pub vol_qlike_ratio: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntradayBacktestSummary {
    pub split: String,
    pub n_steps: usize,
    pub n_days: f64,
    pub gross_sharpe: f64,
    pub net_sharpe: f64,
    pub net_sharpe_se: f64,
    pub net_sharpe_2x: f64,
    pub net_sharpe_3x: f64,
    pub gross_cagr_pct: f64,
    pub net_cagr_pct: f64,
    pub ann_vol_pct: f64,
    pub max_dd_pct: f64,
    pub calmar: f64,
    pub daily_turnover: f64,
    pub step_turnover: f64,
    pub avg_cost_bps_per_day: f64,
    pub breakeven_bps: f64,
    pub hit_rate_days: f64,
    pub avg_gross: f64,
    pub avg_abs_net: f64,
    pub avg_abs_beta: f64,
    #[serde(default)]
    pub intraday_gross_sharpe: f64,
    #[serde(default)]
    pub overnight_gross_sharpe: f64,
}

fn ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut out = vec![0.0f64; n];
    let mut i = 0;
    while i < n {
        let mut k = i + 1;
        while k < n && vals[order[k]] == vals[order[i]] {
            k += 1;
        }
        let avg = 0.5 * ((i + 1) as f64 + k as f64);
        for &idx in &order[i..k] {
            out[idx] = avg;
        }
        i = k;
    }
    out
}

fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len();
    if n < 10 {
        return None;
    }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let (mut cov, mut vx, mut vy) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx <= 1e-18 || vy <= 1e-18 {
        return None;
    }
    Some(cov / (vx * vy).sqrt())
}

fn spearman(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() < 10 {
        return None;
    }
    let rx = ranks(x);
    let ry = ranks(y);
    pearson(&rx, &ry)
}

fn horizon_label(h: usize) -> String {
    match h {
        1 => "5m".into(),
        2 => "10m".into(),
        4 => "20m".into(),
        6 => "30m".into(),
        8 => "40m".into(),
        12 => "1h".into(),
        16 => "80m".into(),
        24 => "2h".into(),
        32 => "160m".into(),
        48 => "4h".into(),
        78 => "1d".into(),
        156 => "2d".into(),
        other => format!("{}m", other * 5),
    }
}

/// Evaluate cross-sectional & within-sector Rank-IC, ICIR (annualized by daily aggregation so
/// overlapping intraday bars NEVER artificially inflate ICIR!), MSE ratio, and Vol QLIKE ratio.
pub fn evaluate_predictions_5m(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    pred_mu_z: &[f32],           // [T_sub * N * H]
    pred_log_rv: Option<&[f32]>, // [T_sub * N * H]
) -> Vec<HorizonMetrics5m> {
    let n_stocks = panel.n_stocks;
    let slots_per_day = panel.n_slots_per_day.max(1);

    (0..N_HORIZONS_5M)
        .into_par_iter()
        .map(|hi| {
            let mut rics = Vec::with_capacity(dec_indices.len());
            let mut srics = Vec::with_capacity(dec_indices.len());
            let mut pics = Vec::with_capacity(dec_indices.len());
            let mut sq_err = 0.0f64;
            let mut sq_base = 0.0f64;
            let mut n_mse = 0usize;
            let mut qlike_sum = 0.0f64;
            let mut qlike_pers_sum = 0.0f64;
            let mut n_qlike = 0usize;

            let mut px = Vec::with_capacity(n_stocks);
            let mut py = Vec::with_capacity(n_stocks);
            let mut psy = Vec::with_capacity(n_stocks);
            let mut psec = Vec::with_capacity(n_stocks);

            for (k, &dec_i) in dec_indices.iter().enumerate() {
                let base = dec_i * n_stocks;
                px.clear();
                py.clear();
                psy.clear();
                psec.clear();
                for j in 0..n_stocks {
                    let yi = (base + j) * N_HORIZONS_5M + hi;
                    if !panel.eligible[base + j] || !panel.y_valid[yi] {
                        continue;
                    }
                    let pi = (k * n_stocks + j) * N_HORIZONS_5M + hi;
                    let p = f64::from(pred_mu_z[pi]);
                    let y = f64::from(panel.y_z(yi));
                    let ys = f64::from(panel.y_res(yi));
                    if p.is_finite() && y.is_finite() {
                        px.push(p);
                        py.push(y);
                        psy.push(ys);
                        psec.push(panel.sector_ids[j] as usize);
                        sq_err += (y - p) * (y - p);
                        sq_base += y * y;
                        n_mse += 1;
                    }
                    if let Some(plrv) = pred_log_rv {
                        let pv = f64::from(plrv[pi]).clamp(-3.0, 3.0);
                        let tv = f64::from(panel.y_lrv(yi));
                        if pv.is_finite() && tv.is_finite() {
                            let ratio = (2.0 * (tv - pv)).exp().clamp(1e-6, 1e4);
                            let q = ratio - ratio.ln() - 1.0;
                            let r0 = (2.0 * tv).exp().clamp(1e-6, 1e4);
                            let q0 = r0 - r0.ln() - 1.0;
                            qlike_sum += q;
                            qlike_pers_sum += q0;
                            n_qlike += 1;
                        }
                    }
                }
                if let Some(r) = spearman(&px, &py) {
                    rics.push(r);
                }
                if let Some(r) = pearson(&px, &py) {
                    pics.push(r);
                }
                // Within-sector demeaned Rank-IC against sector-neutral residual target!
                if px.len() >= 30 {
                    let mut s_sum = [0.0f64; N_SECTORS_5M];
                    let mut s_cnt = [0usize; N_SECTORS_5M];
                    for i in 0..px.len() {
                        let s = psec[i];
                        s_sum[s] += px[i];
                        s_cnt[s] += 1;
                    }
                    let px_rel: Vec<f64> = (0..px.len())
                        .map(|i| {
                            let s = psec[i];
                            px[i] - s_sum[s] / s_cnt[s].max(1) as f64
                        })
                        .collect();
                    if let Some(r) = spearman(&px_rel, &psy) {
                        srics.push(r);
                    }
                }
            }

            // Compute honest daily-aggregated ICIR (average IC per trading day -> annualized * sqrt(252))
            let daily_icir = |vals: &[f64]| -> (f64, f64) {
                if vals.is_empty() {
                    return (0.0, 0.0);
                }
                let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                let mut day_means = Vec::new();
                for chunk in vals.chunks(slots_per_day) {
                    day_means.push(chunk.iter().sum::<f64>() / chunk.len() as f64);
                }
                let dm = day_means.iter().sum::<f64>() / day_means.len().max(1) as f64;
                let dvar = day_means.iter().map(|&v| (v - dm) * (v - dm)).sum::<f64>()
                    / day_means.len().max(1) as f64;
                let icir = if dvar > 1e-14 {
                    dm / dvar.sqrt() * 252.0_f64.sqrt()
                } else {
                    0.0
                };
                (mean, icir)
            };

            let (rank_ic, rank_icir) = daily_icir(&rics);
            let (sec_rank_ic, sec_rank_icir) = daily_icir(&srics);
            let pearson_ic = if pics.is_empty() {
                0.0
            } else {
                pics.iter().sum::<f64>() / pics.len() as f64
            };
            let mse_ratio = if n_mse > 0 && sq_base > 1e-12 {
                sq_err / sq_base
            } else {
                1.0
            };
            let (vol_qlike, vol_qlike_ratio) = if n_qlike > 0 && qlike_pers_sum > 1e-12 {
                let q = qlike_sum / n_qlike as f64;
                (Some(q), Some(qlike_sum / qlike_pers_sum))
            } else {
                (None, None)
            };

            HorizonMetrics5m {
                horizon_bars: HORIZONS_5M[hi],
                label: horizon_label(HORIZONS_5M[hi]),
                rank_ic,
                rank_icir,
                sec_rank_ic,
                sec_rank_icir,
                pearson_ic,
                mse_ratio,
                vol_qlike,
                vol_qlike_ratio,
            }
        })
        .collect()
}

/// Blend multi-horizon z-forecasts into a single per-step expected alpha score in return-vol units.
pub fn blend_horizon_alpha_5m(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    pred_mu_z: &[f32],
    weights: [f64; N_HORIZONS_5M],
) -> Vec<f64> {
    let n_stocks = panel.n_stocks;
    let w_sum: f64 = weights.iter().sum::<f64>().max(1e-8);
    let mut out = vec![0.0f64; dec_indices.len() * n_stocks];
    for (k, &dec_i) in dec_indices.iter().enumerate() {
        let base = dec_i * n_stocks;
        for j in 0..n_stocks {
            if !panel.eligible[base + j] {
                continue;
            }
            let mut acc = 0.0;
            for hi in 0..N_HORIZONS_5M {
                acc += weights[hi] * f64::from(pred_mu_z[(k * n_stocks + j) * N_HORIZONS_5M + hi]);
            }
            out[k * n_stocks + j] = (acc / w_sum) * f64::from(panel.sigma_bar[base + j]);
        }
    }
    out
}

/// Compute strictly causal per-stock half-spread (fraction) from trailing daily dollar volume.
#[inline]
fn half_spread_frac(daily_adv_usd: f64, base_spread_bps: f64) -> f64 {
    let adv_m = (daily_adv_usd / 1e6).max(1.0);
    // $500M+/day mega-caps ~ base_spread_bps (1.5 bps); $30M/day mid-caps ~ 4.5 bps; $5M/day ~ 9 bps
    let mult = (100.0 / adv_m).powf(0.35).clamp(0.85, 6.0);
    (base_spread_bps * mult) * 1e-4
}

fn neutralize_and_cap(
    w: &mut [f64],
    elig: &[bool],
    sectors: &[i64],
    betas: &[f32],
    cfg: &IntradayBacktestConfig,
    active_only: bool,
) {
    let n = w.len();
    for j in 0..n {
        if !elig[j] || !w[j].is_finite() {
            w[j] = 0.0;
        }
    }
    let mask: Vec<bool> = (0..n)
        .map(|j| elig[j] && (!active_only || w[j].abs() > 1e-12))
        .collect();
    if mask.iter().filter(|&&m| m).count() < 4 {
        return;
    }
    for _ in 0..4 {
        // 1. Sector neutrality (or dollar neutrality) strictly over active set!
        if cfg.sector_neutral {
            let mut s_sum = [0.0f64; N_SECTORS_5M];
            let mut s_cnt = [0usize; N_SECTORS_5M];
            for j in 0..n {
                if mask[j] {
                    let s = sectors[j] as usize;
                    s_sum[s] += w[j];
                    s_cnt[s] += 1;
                }
            }
            for j in 0..n {
                if mask[j] {
                    let s = sectors[j] as usize;
                    if s_cnt[s] >= 2 {
                        w[j] -= s_sum[s] / s_cnt[s] as f64;
                    }
                }
            }
        }
        // Always enforce exact global dollar neutrality over active set
        let (mut sum, mut cnt) = (0.0, 0usize);
        for j in 0..n {
            if mask[j] {
                sum += w[j];
                cnt += 1;
            }
        }
        if cnt > 0 {
            let m = sum / cnt as f64;
            for j in 0..n {
                if mask[j] {
                    w[j] -= m;
                }
            }
        }

        // 2. Beta neutrality strictly over active set (preserving dollar neutrality!)
        if cfg.beta_neutral {
            let (mut sum_b, mut cnt_b) = (0.0, 0usize);
            for j in 0..n {
                if mask[j] {
                    sum_b += f64::from(betas[j]);
                    cnt_b += 1;
                }
            }
            if cnt_b >= 10 {
                let mb = sum_b / cnt_b as f64;
                let (mut wb, mut bb) = (0.0, 0.0);
                for j in 0..n {
                    if mask[j] {
                        let bc = f64::from(betas[j]) - mb;
                        wb += w[j] * bc;
                        bb += bc * bc;
                    }
                }
                if bb > 1e-8 {
                    let lam = wb / bb;
                    for j in 0..n {
                        if mask[j] {
                            w[j] -= lam * (f64::from(betas[j]) - mb);
                        }
                    }
                }
            }
        }

        // 3. Per-name cap
        for j in 0..n {
            if mask[j] {
                w[j] = w[j].clamp(-cfg.max_name_weight, cfg.max_name_weight);
            } else {
                w[j] = 0.0;
            }
        }
    }

    // 4. Gross leverage cap
    let gross: f64 = w.iter().map(|v| v.abs()).sum();
    if gross > cfg.max_gross_leverage && gross > 1e-12 {
        let sc = cfg.max_gross_leverage / gross;
        for v in w.iter_mut() {
            *v *= sc;
        }
    }
}

fn block_bootstrap_sharpe_se(daily_rets: &[f64]) -> f64 {
    let n = daily_rets.len();
    if n < 15 {
        return 0.0;
    }
    let block = 5usize;
    let n_boot = 250usize;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_usize = |bound: usize| -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as usize) % bound
    };
    let mut shs = Vec::with_capacity(n_boot);
    let mut buf = Vec::with_capacity(n);
    for _ in 0..n_boot {
        buf.clear();
        while buf.len() < n {
            let start = next_usize(n);
            for off in 0..block {
                if buf.len() == n {
                    break;
                }
                buf.push(daily_rets[(start + off) % n]);
            }
        }
        let m = buf.iter().sum::<f64>() / n as f64;
        let v = buf.iter().map(|&r| (r - m) * (r - m)).sum::<f64>() / n as f64;
        if v > 1e-16 {
            shs.push(m / v.sqrt() * 252.0_f64.sqrt());
        }
    }
    if shs.len() < 10 {
        return 0.0;
    }
    let ms = shs.iter().sum::<f64>() / shs.len() as f64;
    let vs = shs.iter().map(|&s| (s - ms) * (s - ms)).sum::<f64>() / shs.len() as f64;
    vs.sqrt()
}

/// Strictly causal next-5m-open intraday backtest with Gârleanu–Pedersen cost-aware rebalancing,
/// liquidity-scaled spread + Almgren-Chriss impact + 5m participation cap + 2×/3× stress tests.
pub fn run_backtest_5m(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    signal: &[f64],             // [T_sub * N]
    pred_vol_5m: Option<&[f64]>, // optional predicted per-5m-bar vol [T_sub * N]
    cfg: &IntradayBacktestConfig,
    split: &str,
) -> (IntradayBacktestSummary, Vec<f64>) {
    let n_steps = dec_indices.len();
    let n = panel.n_stocks;
    let slots_per_day = panel.n_slots_per_day.max(1);
    let step_bars = panel.decision_stride as f64;
    let steps_per_year = 252.0 * slots_per_day as f64;

    let mut w_cur = vec![0.0f64; n];
    let mut w_tgt = vec![0.0f64; n];

    let mut step_gross = Vec::with_capacity(n_steps);
    let mut step_net_1x = Vec::with_capacity(n_steps);
    let mut step_net_2x = Vec::with_capacity(n_steps);
    let mut step_net_3x = Vec::with_capacity(n_steps);
    let mut sum_to = 0.0f64;
    let mut sum_cost_1x = 0.0f64;
    let mut sum_gross_exp = 0.0f64;
    let mut sum_abs_net = 0.0f64;
    let mut sum_abs_beta = 0.0f64;

    // Group step returns by trading day for honest daily Sharpe, MaxDD, CAGR, and Bootstrap SE!
    let mut day_gross: Vec<f64> = Vec::new();
    let mut day_intra_gross: Vec<f64> = Vec::new();
    let mut day_over_gross: Vec<f64> = Vec::new();
    let mut day_net_1x: Vec<f64> = Vec::new();
    let mut day_net_2x: Vec<f64> = Vec::new();
    let mut day_net_3x: Vec<f64> = Vec::new();
    let mut cur_day_slot = usize::MAX;

    for (k, &dec_i) in dec_indices.iter().enumerate() {
        let base = dec_i * n;
        let elig = &panel.eligible[base..base + n];
        let betas = &panel.beta_mkt[base..base + n];
        let sig_row = &signal[k * n..(k + 1) * n];

        // 1. Sector-demean conviction score `z_j = sig / sigma_bar` FIRST, then select crisp Top-K/Bottom-K
        //    and risk-parity weight (`z_rel / sigma_bar`) so middle stocks stay strictly at 0.0!
        let mut raw_z = vec![0.0f64; n];
        let mut s_sum = [0.0f64; N_SECTORS_5M];
        let mut s_cnt = [0usize; N_SECTORS_5M];
        for j in 0..n {
            if !elig[j] {
                continue;
            }
            let s = sig_row[j];
            if s.is_finite() {
                let sb = f64::from(panel.sigma_bar[base + j]).max(3e-4);
                let z = s / sb; // recover dimensionless conviction z-score
                raw_z[j] = z;
                let sec = panel.sector_ids[j] as usize;
                s_sum[sec] += z;
                s_cnt[sec] += 1;
            }
        }
        let mut active_scores: Vec<(f64, usize)> = Vec::with_capacity(n);
        for j in 0..n {
            if !elig[j] || !sig_row[j].is_finite() {
                continue;
            }
            let sec = panel.sector_ids[j] as usize;
            let z_rel = if cfg.sector_neutral && s_cnt[sec] >= 2 {
                raw_z[j] - s_sum[sec] / s_cnt[sec] as f64
            } else {
                raw_z[j]
            };
            active_scores.push((z_rel, j));
        }
        w_tgt.fill(0.0);
        if active_scores.len() >= 30 {
            let m = active_scores.len();
            let mean_s = active_scores.iter().map(|p| p.0).sum::<f64>() / m as f64;
            let var_s = active_scores.iter().map(|p| (p.0 - mean_s).powi(2)).sum::<f64>() / m as f64;
            let sd_s = var_s.sqrt().max(1e-8);
            for p in &mut active_scores {
                p.0 = (p.0 - mean_s) / sd_s;
            }
            active_scores.sort_by(|a, b| a.0.total_cmp(&b.0));
            let q = cfg.top_k_quantile.clamp(0.03, 0.50);
            let k_side = ((m as f64 * q).round() as usize).max(10).min(m / 2);
            // Inverse-vol risk-parity weighting strictly on Top-K longs and Bottom-K shorts!
            for &(z, j) in &active_scores[..k_side] {
                let v_bar = f64::from(panel.sigma_bar[base + j]).clamp(0.0012, 0.012);
                w_tgt[j] = z.min(0.0) / v_bar;
            }
            for &(z, j) in &active_scores[m - k_side..] {
                let v_bar = f64::from(panel.sigma_bar[base + j]).clamp(0.0012, 0.012);
                w_tgt[j] = z.max(0.0) / v_bar;
            }

            let g0: f64 = w_tgt.iter().map(|v| v.abs()).sum();
            if g0 > 1e-12 {
                for v in &mut w_tgt {
                    *v /= g0;
                }
            }
            neutralize_and_cap(&mut w_tgt, elig, &panel.sector_ids, betas, cfg, true);

            // Ex-ante diagonal vol targeting to `target_annual_vol`
            let mut step_var = 0.0f64;
            for j in 0..n {
                if w_tgt[j] != 0.0 {
                    let v_bar = pred_vol_5m
                        .map(|pv| pv[k * n + j])
                        .unwrap_or_else(|| f64::from(panel.sigma_bar[base + j]))
                        .clamp(0.0008, 0.015);
                    let v_step = v_bar * step_bars.sqrt();
                    step_var += (w_tgt[j] * v_step).powi(2);
                }
            }
            let ex_ante_ann_vol = (step_var.max(1e-14).sqrt() * 1.6) * steps_per_year.sqrt();
            if ex_ante_ann_vol > 1e-6 && cfg.target_annual_vol > 0.0 {
                let scale = (cfg.target_annual_vol / ex_ante_ann_vol).min(cfg.max_gross_leverage);
                for v in &mut w_tgt {
                    *v *= scale;
                }
                neutralize_and_cap(&mut w_tgt, elig, &panel.sector_ids, betas, cfg, true);
            }
        }
        if cfg.overnight_scale < 0.999 && panel.dec_tod_slot[dec_i] + 1 >= slots_per_day {
            let os = cfg.overnight_scale.clamp(0.0, 1.0);
            for v in &mut w_tgt {
                *v *= os;
            }
        }

        // 2. Rebalance from `w_cur` toward `w_tgt` (Gârleanu–Pedersen L1–L2 proximal step or EMA)
        let mut w_new = w_cur.clone();
        for j in 0..n {
            if !elig[j] {
                w_new[j] = 0.0;
                continue;
            }
            let diff = w_tgt[j] - w_cur[j];
            let max_step = if panel.bar_adv_5m[base + j] > 0.0 && cfg.book_notional_usd > 0.0 {
                (cfg.max_participation * f64::from(panel.bar_adv_5m[base + j]) / cfg.book_notional_usd)
                    .clamp(0.0005, cfg.max_name_weight)
            } else {
                cfg.max_name_weight
            };

            let v_bar = f64::from(panel.sigma_bar[base + j]).max(3e-4);
            let mut dw = if cfg.use_cost_aware_qp {
                let spr = half_spread_frac(f64::from(panel.daily_adv[base + j]), cfg.base_spread_bps)
                    + cfg.commission_bps * 1e-4;
                let v_step = v_bar.clamp(0.0010, 0.015) * step_bars.sqrt();
                let risk_var = (v_step * v_step).max(1e-9);
                let band = (cfg.cost_aversion * spr / (risk_var * steps_per_year)).clamp(cfg.no_trade_band, 0.0050);
                if diff.abs() <= band {
                    0.0
                } else {
                    let shrunk = diff.signum() * (diff.abs() - band);
                    let liq_pen = 1.0 + cfg.impact_aversion * (5e5 / f64::from(panel.bar_adv_5m[base + j]).max(5e4)).sqrt();
                    shrunk * (cfg.rebalance_alpha / liq_pen).clamp(0.02, 0.75)
                }
            } else if diff.abs() <= cfg.no_trade_band {
                0.0
            } else {
                diff * cfg.rebalance_alpha
            };
            dw = dw.clamp(-max_step, max_step);
            w_new[j] = w_cur[j] + dw;
        }
        neutralize_and_cap(&mut w_new, elig, &panel.sector_ids, betas, cfg, true);

        // 3. Exact causal execution costs & step P&L (`O_{m+1} -> O_{m_next+1}`)
        let mut to_one_way = 0.0f64;
        let mut trade_cost = 0.0f64;
        let mut gross_exp = 0.0f64;
        let mut net_exp = 0.0f64;
        let mut beta_exp = 0.0f64;
        let mut short_exp = 0.0f64;
        let mut pnl_gross = 0.0f64;

        for j in 0..n {
            let dw = (w_new[j] - w_cur[j]).abs();
            if dw > 1e-12 {
                to_one_way += 0.5 * dw;
                let spr = half_spread_frac(f64::from(panel.daily_adv[base + j]), cfg.base_spread_bps);
                let comm = cfg.commission_bps * 1e-4;
                let trade_usd = dw * cfg.book_notional_usd;
                let b_adv = f64::from(panel.bar_adv_5m[base + j]).max(50_000.0);
                let part = (trade_usd / b_adv).min(0.25);
                let v_bar = f64::from(panel.sigma_bar[base + j]).max(3e-4);
                let impact = cfg.impact_coeff * v_bar * part.sqrt();
                trade_cost += dw * (spr + comm + impact);
            }
            let wn = w_new[j];
            if wn != 0.0 {
                gross_exp += wn.abs();
                net_exp += wn;
                beta_exp += wn * f64::from(betas[j]);
                if wn < 0.0 {
                    short_exp += -wn;
                }
                let r_step = f64::from(panel.step_exec_ret[base + j]).exp_m1();
                pnl_gross += wn * r_step;
            }
        }
        let borrow_cost = short_exp * (cfg.short_borrow_annual_bps * 1e-4) / steps_per_year;
        let c1 = trade_cost + borrow_cost;

        let n1 = pnl_gross - c1;
        let n2 = pnl_gross - 2.0 * c1;
        let n3 = pnl_gross - 3.0 * c1;

        step_gross.push(pnl_gross);
        step_net_1x.push(n1);
        step_net_2x.push(n2);
        step_net_3x.push(n3);

        let slot = panel.dec_tod_slot[dec_i];
        let is_overnight = slot + 1 >= slots_per_day;
        if slot <= cur_day_slot || day_net_1x.is_empty() {
            day_gross.push(pnl_gross);
            day_intra_gross.push(if is_overnight { 0.0 } else { pnl_gross });
            day_over_gross.push(if is_overnight { pnl_gross } else { 0.0 });
            day_net_1x.push(n1);
            day_net_2x.push(n2);
            day_net_3x.push(n3);
        } else {
            *day_gross.last_mut().unwrap() += pnl_gross;
            if is_overnight {
                *day_over_gross.last_mut().unwrap() += pnl_gross;
            } else {
                *day_intra_gross.last_mut().unwrap() += pnl_gross;
            }
            *day_net_1x.last_mut().unwrap() += n1;
            *day_net_2x.last_mut().unwrap() += n2;
            *day_net_3x.last_mut().unwrap() += n3;
        }
        cur_day_slot = slot;

        sum_to += to_one_way;
        sum_cost_1x += c1;
        sum_gross_exp += gross_exp;
        sum_abs_net += net_exp.abs();
        sum_abs_beta += beta_exp.abs();
        w_cur = w_new;
    }

    let _ = BARS_PER_DAY_5M;
    let summary = compute_summary_from_daily(
        split,
        n_steps,
        &day_gross,
        &day_intra_gross,
        &day_over_gross,
        &day_net_1x,
        &day_net_2x,
        &day_net_3x,
        sum_to,
        sum_cost_1x,
        sum_gross_exp,
        sum_abs_net,
        sum_abs_beta,
    );
    (summary, day_net_1x)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_summary_from_daily(
    split: &str,
    n_steps: usize,
    day_gross: &[f64],
    day_intra_gross: &[f64],
    day_over_gross: &[f64],
    day_net_1x: &[f64],
    day_net_2x: &[f64],
    day_net_3x: &[f64],
    sum_to: f64,
    sum_cost_1x: f64,
    sum_gross_exp: f64,
    sum_abs_net: f64,
    sum_abs_beta: f64,
) -> IntradayBacktestSummary {
    let n_days = day_net_1x.len().max(1) as f64;
    let sharpe_of = |rs: &[f64]| -> f64 {
        if rs.len() < 5 {
            return 0.0;
        }
        let m = rs.iter().sum::<f64>() / rs.len() as f64;
        let v = rs.iter().map(|&r| (r - m) * (r - m)).sum::<f64>() / rs.len() as f64;
        if v > 1e-16 {
            m / v.sqrt() * 252.0_f64.sqrt()
        } else {
            0.0
        }
    };
    let cagr_of = |rs: &[f64]| -> (f64, f64) {
        let mut eq = 1.0f64;
        let mut pk = 1.0f64;
        let mut dd = 0.0f64;
        for &r in rs {
            eq *= (1.0 + r).max(1e-4);
            pk = pk.max(eq);
            dd = dd.min(eq / pk - 1.0);
        }
        let cagr = (eq.powf(252.0 / rs.len().max(1) as f64) - 1.0) * 100.0;
        (cagr, dd * 100.0)
    };

    let gross_sharpe = sharpe_of(day_gross);
    let net_sharpe = sharpe_of(day_net_1x);
    let net_sharpe_2x = sharpe_of(day_net_2x);
    let net_sharpe_3x = sharpe_of(day_net_3x);
    let net_sharpe_se = block_bootstrap_sharpe_se(day_net_1x);
    let (gross_cagr_pct, _) = cagr_of(day_gross);
    let (net_cagr_pct, max_dd_pct) = cagr_of(day_net_1x);

    let m_d = day_net_1x.iter().sum::<f64>() / n_days;
    let v_d = day_net_1x.iter().map(|&r| (r - m_d).powi(2)).sum::<f64>() / n_days;
    let ann_vol_pct = v_d.sqrt() * 252.0_f64.sqrt() * 100.0;
    let calmar = if max_dd_pct < -1e-4 {
        net_cagr_pct / (-max_dd_pct)
    } else {
        0.0
    };
    let daily_turnover = sum_to / n_days;
    let step_turnover = sum_to / n_steps.max(1) as f64;
    let avg_cost_bps_per_day = (sum_cost_1x / n_days) * 1e4;
    let gross_total: f64 = day_gross.iter().sum();
    let breakeven_bps = if sum_to > 1e-6 {
        (gross_total / (2.0 * sum_to)) * 1e4
    } else {
        0.0
    };
    let hit_rate_days = day_net_1x.iter().filter(|&&r| r > 0.0).count() as f64 / n_days;

    IntradayBacktestSummary {
        split: split.to_owned(),
        n_steps,
        n_days,
        gross_sharpe,
        net_sharpe,
        net_sharpe_se,
        net_sharpe_2x,
        net_sharpe_3x,
        gross_cagr_pct,
        net_cagr_pct,
        ann_vol_pct,
        max_dd_pct,
        calmar,
        daily_turnover,
        step_turnover,
        avg_cost_bps_per_day,
        breakeven_bps,
        hit_rate_days,
        avg_gross: sum_gross_exp / n_steps.max(1) as f64,
        avg_abs_net: sum_abs_net / n_steps.max(1) as f64,
        avg_abs_beta: sum_abs_beta / n_steps.max(1) as f64,
        intraday_gross_sharpe: sharpe_of(day_intra_gross),
        overnight_gross_sharpe: sharpe_of(day_over_gross),
    }
}
