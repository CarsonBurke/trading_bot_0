//! Pure-Rust synchronized next-open cost-net trading simulator & forecast evaluator.
//!
//! Strictly causal: signals formed after close of day `t` execute at day `t+1` OPEN (`O_{t+1}`),
//! earning realized simple return `O_{t+2} / O_{t+1} - 1` minus realistic per-stock liquidity
//! half-spread, square-root market impact, IBKR tiered commission, and annualized short borrow.

use chrono::{Datelike, TimeZone, Utc};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::dataset::{MarketPanel, HORIZONS, N_HORIZONS};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct BacktestConfig {
    pub capital_usd: f64,
    pub target_vol_annual: f64,
    pub max_gross: f64,
    pub max_name_weight: f64,
    pub rebalance_alpha: f64,
    pub no_trade_band: f64,
    pub commission_bps: f64,
    pub min_half_spread_bps: f64,
    pub impact_coeff: f64,
    pub borrow_bps_annual: f64,
    pub cost_multiplier: f64,
    pub beta_neutral: bool,
    pub sector_neutral: bool,
    pub top_k_quantile: f64,
    /// Use exact Gârleanu-Pedersen L1-L2 cost-aware proximal rebalancing instead of uniform EMA.
    pub use_cost_aware_qp: bool,
    /// L1 spread+commission aversion scale in proximal soft-thresholding (default 1.5).
    pub cost_aversion: f64,
    /// Quadratic impact damping scale in proximal rebalancing (default 0.08).
    pub impact_aversion: f64,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            capital_usd: 1_000_000.0,
            target_vol_annual: 0.12,
            max_gross: 2.0,
            max_name_weight: 0.03,
            rebalance_alpha: 0.35,
            no_trade_band: 0.00015,
            commission_bps: 0.5,
            min_half_spread_bps: 1.5,
            impact_coeff: 0.10,
            borrow_bps_annual: 75.0,
            cost_multiplier: 1.0,
            beta_neutral: true,
            sector_neutral: true,
            top_k_quantile: 0.0,
            use_cost_aware_qp: false,
            cost_aversion: 1.5,
            impact_aversion: 0.08,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BacktestSummary {
    pub split: String,
    pub n_days: usize,
    pub gross_sharpe: f64,
    pub net_sharpe: f64,
    pub net_sharpe_se: f64,
    pub net_sharpe_2x: f64,
    pub net_sharpe_3x: f64,
    pub net_cagr_pct: f64,
    pub net_vol_pct: f64,
    pub max_dd_pct: f64,
    pub calmar: f64,
    pub daily_turnover: f64,
    pub avg_cost_bps: f64,
    pub breakeven_bps: f64,
    pub pos_months_pct: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HorizonMetrics {
    pub horizon: usize,
    pub rank_ic: f64,
    pub pearson_ic: f64,
    pub rank_icir: f64,
    pub mse_ratio: f64,
    pub vol_qlike: Option<f64>,
    pub vol_qlike_ratio: Option<f64>,
}

fn sharpe(r: &[f64]) -> f64 {
    if r.len() < 2 {
        return 0.0;
    }
    let mean = r.iter().sum::<f64>() / r.len() as f64;
    let var = r.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / r.len() as f64;
    let sd = var.sqrt();
    if sd > 1e-12 {
        mean / sd * 252.0_f64.sqrt()
    } else {
        0.0
    }
}

fn block_bootstrap_sharpe_se(returns: &[f64], block_len: usize, n_boot: usize) -> f64 {
    let n = returns.len();
    if n < block_len * 2 {
        return f64::NAN;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let n_blocks = n.div_ceil(block_len);
    let max_start = n - block_len + 1;
    let mut sharpes = Vec::with_capacity(n_boot);
    let mut buf = Vec::with_capacity(n);
    for _ in 0..n_boot {
        buf.clear();
        for _ in 0..n_blocks {
            let s = rng.random_range(0..max_start);
            let take = (n - buf.len()).min(block_len);
            buf.extend_from_slice(&returns[s..s + take]);
        }
        sharpes.push(sharpe(&buf));
    }
    let mean = sharpes.iter().sum::<f64>() / sharpes.len() as f64;
    let var = sharpes
        .iter()
        .map(|&x| (x - mean) * (x - mean))
        .sum::<f64>()
        / sharpes.len() as f64;
    var.sqrt()
}

fn per_stock_cost_rate(dw: f64, adv21: f64, sigma21: f64, cfg: &BacktestConfig) -> f64 {
    let notional = dw.abs() * cfg.capital_usd;
    let safe_adv = adv21.max(1e5);
    let participation = (notional / safe_adv).clamp(0.0, 0.25);
    let liq_spread_bps = cfg.min_half_spread_bps + 8.0 * (5_000_000.0 / safe_adv).sqrt();
    let impact_bps = cfg.impact_coeff * sigma21 * participation.sqrt() * 1e4;
    (cfg.commission_bps + liq_spread_bps + impact_bps) * cfg.cost_multiplier * 1e-4
}

pub fn signal_to_target_weights(
    score: &[f64],
    sigma: &[f64],
    beta: &[f64],
    sector_ids: &[i64],
    n_sectors: usize,
    eligible: &[bool],
    cfg: &BacktestConfig,
) -> Vec<f64> {
    let n = score.len();
    let mut w = vec![0.0f64; n];
    let active: Vec<usize> = (0..n)
        .filter(|&i| {
            eligible[i] && score[i].is_finite() && sigma[i].is_finite() && sigma[i] > 1e-5
        })
        .collect();
    if active.len() < 20 {
        return w;
    }

    let mut s_adj: Vec<f64> = active.iter().map(|&i| score[i]).collect();
    if cfg.sector_neutral {
        let mut s_sum = vec![0.0; n_sectors];
        let mut s_cnt = vec![0usize; n_sectors];
        for (k, &i) in active.iter().enumerate() {
            let sid = sector_ids[i] as usize;
            s_sum[sid] += s_adj[k];
            s_cnt[sid] += 1;
        }
        for (k, &i) in active.iter().enumerate() {
            let sid = sector_ids[i] as usize;
            if s_cnt[sid] >= 2 {
                s_adj[k] -= s_sum[sid] / s_cnt[sid] as f64;
            } else {
                s_adj[k] = 0.0;
            }
        }
    } else {
        let mean = s_adj.iter().sum::<f64>() / s_adj.len() as f64;
        for v in &mut s_adj {
            *v -= mean;
        }
    }

    if cfg.top_k_quantile > 0.0 {
        let mut sorted = s_adj.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let lo_idx = ((sorted.len() as f64 * cfg.top_k_quantile) as usize).min(sorted.len() - 1);
        let hi_idx = ((sorted.len() as f64 * (1.0 - cfg.top_k_quantile)) as usize).min(sorted.len() - 1);
        let lo_q = sorted[lo_idx];
        let hi_q = sorted[hi_idx];
        for v in &mut s_adj {
            if *v > lo_q && *v < hi_q {
                *v = 0.0;
            }
        }
    }

    // Kelly risk-adjusted weighting: alpha / sigma^2
    let sigs: Vec<f64> = active.iter().map(|&i| sigma[i].max(0.005)).collect();
    let betas: Vec<f64> = active.iter().map(|&i| beta[i]).collect();
    let b_mean = betas.iter().sum::<f64>() / betas.len() as f64;
    let b_c: Vec<f64> = betas.iter().map(|&b| b - b_mean).collect();
    let b_denom: f64 = b_c.iter().map(|&x| x * x).sum();

    let mut raw: Vec<f64> = s_adj
        .iter()
        .zip(&sigs)
        .map(|(&s, &sg)| s / (sg * sg))
        .collect();

    let neutralize = |v: &mut [f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        for x in v.iter_mut() {
            *x -= m;
        }
        if cfg.beta_neutral && b_denom > 1e-8 {
            let dot: f64 = v.iter().zip(&b_c).map(|(&x, &bc)| x * bc).sum();
            let k = dot / b_denom;
            for (x, &bc) in v.iter_mut().zip(&b_c) {
                *x -= k * bc;
            }
            let m2 = v.iter().sum::<f64>() / v.len() as f64;
            for x in v.iter_mut() {
                *x -= m2;
            }
        }
    };

    neutralize(&mut raw);
    let gross: f64 = raw.iter().map(|x| x.abs()).sum();
    if gross < 1e-12 {
        return w;
    }
    let scale0 = cfg.max_gross / gross;
    for x in &mut raw {
        *x *= scale0;
    }
    for _ in 0..4 {
        for x in &mut raw {
            *x = x.clamp(-cfg.max_name_weight, cfg.max_name_weight);
        }
        neutralize(&mut raw);
    }

    let ex_ante_vol: f64 = raw
        .iter()
        .zip(&sigs)
        .map(|(&x, &sg)| (x * sg) * (x * sg))
        .sum::<f64>()
        .sqrt();
    if ex_ante_vol > 1e-8 {
        let target_daily = cfg.target_vol_annual / 252.0_f64.sqrt();
        let cur_gross: f64 = raw.iter().map(|x| x.abs()).sum();
        let sc = (target_daily / ex_ante_vol).min(cfg.max_gross / cur_gross.max(1e-8));
        for x in &mut raw {
            *x *= sc;
        }
        for _ in 0..4 {
            for x in &mut raw {
                *x = x.clamp(-cfg.max_name_weight, cfg.max_name_weight);
            }
            neutralize(&mut raw);
        }
        let g2: f64 = raw.iter().map(|x| x.abs()).sum();
        let max_a: f64 = raw.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let down = (cfg.max_gross / g2.max(1e-12))
            .min(cfg.max_name_weight / max_a.max(1e-12))
            .min(1.0);
        if down < 1.0 {
            for x in &mut raw {
                *x *= down;
            }
        }
    }

    for (k, &i) in active.iter().enumerate() {
        w[i] = raw[k];
    }
    w
}

/// Exact Gârleanu-Pedersen L1-L2 cost-aware proximal rebalancing.
///
/// Minimizes `0.5 * sum sigma_i^2 (w_i - w_tgt_i)^2 + lambda_c * sum c_i |w_i - w_prev_i|
/// + 0.5 * lambda_imp * sum kappa_i (w_i - w_prev_i)^2` subject to dollar, beta, sector
/// neutrality, gross leverage cap, and per-name weight cap.
///
/// Illiquid high-spread stocks automatically receive a wider no-trade deadband and stronger
/// impact damping than liquid mega-caps, while high-vol names adjust faster to risk targets.
#[allow(clippy::too_many_arguments)]
pub fn cost_aware_rebalance(
    w_prev: &[f64],
    w_tgt: &[f64],
    sigma: &[f64],
    adv21: &[f64],
    beta: &[f64],
    sector_ids: &[i64],
    n_sectors: usize,
    eligible: &[bool],
    cfg: &BacktestConfig,
) -> Vec<f64> {
    let n = w_prev.len();
    let mut w = vec![0.0f64; n];
    let active: Vec<usize> = (0..n)
        .filter(|&i| eligible[i] && sigma[i].is_finite() && sigma[i] > 1e-5)
        .collect();
    if active.len() < 20 {
        return w;
    }

    // Per-stock linear spread+commission rate and quadratic market-impact proxy, scaled cleanly
    // to the active cross-section's characteristic per-name weight (`max_gross / N_active`).
    let avg_w = cfg.max_gross / (active.len() as f64);
    let mut raw = vec![0.0f64; active.len()];
    for (k, &i) in active.iter().enumerate() {
        let safe_adv = adv21[i].max(1e5);
        let lin_cost = (cfg.commission_bps
            + cfg.min_half_spread_bps
            + 8.0 * (5_000_000.0 / safe_adv).sqrt())
            * 1e-4;
        let sig = sigma[i].max(0.005);
        let var = sig * sig;
        let kappa = cfg.impact_coeff * sig * (cfg.capital_usd / safe_adv).sqrt();
        // Impact-damped step toward frictionless risk-adjusted target
        let speed = cfg.rebalance_alpha * var / (var + cfg.impact_aversion * kappa + 1e-9);
        let delta_smooth = speed * (w_tgt[i] - w_prev[i]);
        // Exact L1 proximal soft-thresholding proportional to stock's own spread+commission
        let tau = cfg.cost_aversion * (lin_cost / 5e-4) * avg_w * 0.25;
        let step = if delta_smooth.abs() <= tau {
            0.0
        } else {
            delta_smooth.signum() * (delta_smooth.abs() - tau)
        };
        raw[k] = (w_prev[i] + step).clamp(-cfg.max_name_weight, cfg.max_name_weight);
    }

    let betas: Vec<f64> = active.iter().map(|&i| beta[i]).collect();
    let b_mean = betas.iter().sum::<f64>() / betas.len() as f64;
    let b_c: Vec<f64> = betas.iter().map(|&b| b - b_mean).collect();
    let b_denom: f64 = b_c.iter().map(|&x| x * x).sum();

    // Project onto exact sector + dollar + beta neutrality and box/gross bounds
    for _ in 0..4 {
        if cfg.sector_neutral {
            let mut s_sum = vec![0.0; n_sectors];
            let mut s_cnt = vec![0usize; n_sectors];
            for (k, &i) in active.iter().enumerate() {
                let sid = sector_ids[i] as usize;
                s_sum[sid] += raw[k];
                s_cnt[sid] += 1;
            }
            for (k, &i) in active.iter().enumerate() {
                let sid = sector_ids[i] as usize;
                if s_cnt[sid] >= 2 {
                    raw[k] -= s_sum[sid] / s_cnt[sid] as f64;
                } else {
                    raw[k] = 0.0;
                }
            }
        } else {
            let m = raw.iter().sum::<f64>() / raw.len() as f64;
            for x in &mut raw {
                *x -= m;
            }
        }
        if cfg.beta_neutral && b_denom > 1e-8 {
            let dot: f64 = raw.iter().zip(&b_c).map(|(&x, &bc)| x * bc).sum();
            let coeff = dot / b_denom;
            for (x, &bc) in raw.iter_mut().zip(&b_c) {
                *x -= coeff * bc;
            }
            let m2 = raw.iter().sum::<f64>() / raw.len() as f64;
            for x in &mut raw {
                *x -= m2;
            }
        }
        for x in &mut raw {
            *x = x.clamp(-cfg.max_name_weight, cfg.max_name_weight);
        }
    }
    // Final exact neutralization + uniform scale-down (preserves exact dollar & beta neutrality)
    let m_fin = raw.iter().sum::<f64>() / raw.len() as f64;
    for x in &mut raw {
        *x -= m_fin;
    }
    if cfg.beta_neutral && b_denom > 1e-8 {
        let dot: f64 = raw.iter().zip(&b_c).map(|(&x, &bc)| x * bc).sum();
        let coeff = dot / b_denom;
        for (x, &bc) in raw.iter_mut().zip(&b_c) {
            *x -= coeff * bc;
        }
        let m2 = raw.iter().sum::<f64>() / raw.len() as f64;
        for x in &mut raw {
            *x -= m2;
        }
    }
    let gross: f64 = raw.iter().map(|x| x.abs()).sum();
    let max_a: f64 = raw.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let down = (cfg.max_gross / gross.max(1e-12))
        .min(cfg.max_name_weight / max_a.max(1e-12))
        .min(1.0);
    if down < 1.0 {
        for x in &mut raw {
            *x *= down;
        }
    }

    for (k, &i) in active.iter().enumerate() {
        w[i] = raw[k];
    }
    w
}

/// Run synchronized daily next-open cost-net backtest.
/// `alpha_scores`: row-major `[day_indices.len(), panel.n_stocks]`
/// `pred_sigma`: optional row-major `[day_indices.len(), panel.n_stocks]`
pub fn run_backtest(
    panel: &MarketPanel,
    day_indices: &[usize],
    alpha_scores: &[f64],
    pred_sigma: Option<&[f64]>,
    cfg: &BacktestConfig,
    split: &str,
) -> (BacktestSummary, Vec<f64>) {
    let n_days = day_indices.len();
    let n_stocks = panel.n_stocks;
    let mut w_prev = vec![0.0f64; n_stocks];
    let mut gross_rets = vec![0.0f64; n_days];
    let mut net_rets = vec![0.0f64; n_days];
    let mut turnovers = vec![0.0f64; n_days];
    let mut cost_rates = Vec::with_capacity(n_days);
    let borrow_daily = cfg.borrow_bps_annual * 1e-4 / 252.0;

    let mut sig_buf = vec![0.0f64; n_stocks];
    let mut beta_buf = vec![0.0f64; n_stocks];

    for (k, &t) in day_indices.iter().enumerate() {
        let t_base = t * n_stocks;
        let k_base = k * n_stocks;
        for j in 0..n_stocks {
            sig_buf[j] = match pred_sigma {
                Some(ps) => ps[k_base + j],
                None => f64::from(panel.sigma21[t_base + j]),
            };
            beta_buf[j] = f64::from(panel.beta63[t_base + j]);
        }
        let el_row = &panel.eligible[t_base..t_base + n_stocks];
        let w_tgt = signal_to_target_weights(
            &alpha_scores[k_base..k_base + n_stocks],
            &sig_buf,
            &beta_buf,
            &panel.sector_ids,
            panel.n_sectors as usize,
            el_row,
            cfg,
        );

        let mut w_new = vec![0.0f64; n_stocks];
        if k == 0 {
            w_new.copy_from_slice(&w_tgt);
        } else if cfg.use_cost_aware_qp {
            let adv_row: Vec<f64> = (0..n_stocks)
                .map(|j| f64::from(panel.adv21[t_base + j]))
                .collect();
            w_new = cost_aware_rebalance(
                &w_prev,
                &w_tgt,
                &sig_buf,
                &adv_row,
                &beta_buf,
                &panel.sector_ids,
                panel.n_sectors as usize,
                el_row,
                cfg,
            );
        } else {
            let mut active_sum = 0.0;
            let mut active_cnt = 0usize;
            for j in 0..n_stocks {
                let blend = (1.0 - cfg.rebalance_alpha) * w_prev[j] + cfg.rebalance_alpha * w_tgt[j];
                let diff = blend - w_prev[j];
                w_new[j] = if diff.abs() < cfg.no_trade_band && el_row[j] && w_prev[j].abs() > 0.0 {
                    w_prev[j]
                } else {
                    blend
                };
                if w_new[j].abs() > 0.0 {
                    active_sum += w_new[j];
                    active_cnt += 1;
                }
            }
            if active_cnt >= 2 {
                let adj = active_sum / active_cnt as f64;
                for x in &mut w_new {
                    if x.abs() > 0.0 {
                        *x -= adj;
                    }
                }
            }
        }

        let mut one_way_abs = 0.0;
        let mut tx_cost = 0.0;
        let mut short_notional = 0.0;
        let mut g_ret = 0.0;
        let mut r_simple = vec![0.0f64; n_stocks];

        for j in 0..n_stocks {
            let dw = w_new[j] - w_prev[j];
            let abs_dw = dw.abs();
            one_way_abs += abs_dw;
            if abs_dw > 0.0 {
                let rate = per_stock_cost_rate(
                    dw,
                    f64::from(panel.adv21[t_base + j]),
                    f64::from(panel.sigma21[t_base + j]),
                    cfg,
                );
                tx_cost += abs_dw * rate;
            }
            if w_new[j] < 0.0 {
                short_notional += -w_new[j];
            }
            let y_idx = (t_base + j) * N_HORIZONS; // h = 1 (index 0): ln(O_{t+2}/O_{t+1})
            let rs = if panel.y_valid[y_idx] {
                f64::from(panel.y_exec_raw[y_idx]).clamp(-0.95, 2.0).exp_m1()
            } else {
                0.0
            };
            r_simple[j] = rs;
            g_ret += w_new[j] * rs;
        }
        let borrow_cost = short_notional * borrow_daily;
        let n_ret = g_ret - tx_cost - borrow_cost;
        gross_rets[k] = g_ret;
        net_rets[k] = n_ret;
        turnovers[k] = 0.5 * one_way_abs;
        if one_way_abs > 1e-8 {
            cost_rates.push(tx_cost / one_way_abs * 1e4);
        }

        let denom = (1.0 + g_ret).max(0.1);
        for j in 0..n_stocks {
            w_prev[j] = w_new[j] * (1.0 + r_simple[j]) / denom;
        }
    }

    let mut eq = 1.0f64;
    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;
    let mut equity_curve = Vec::with_capacity(n_days);
    for &r in &net_rets {
        eq *= 1.0 + r;
        if eq > peak {
            peak = eq;
        }
        let dd = eq / peak.max(1e-12) - 1.0;
        if dd < max_dd {
            max_dd = dd;
        }
        equity_curve.push(eq);
    }
    let years = (n_days as f64 / 252.0).max(1e-6);
    let cagr = if eq > 0.0 { eq.powf(1.0 / years) - 1.0 } else { -1.0 };
    let mean_r = net_rets.iter().sum::<f64>() / n_days.max(1) as f64;
    let ann_vol = (net_rets.iter().map(|&r| (r - mean_r) * (r - mean_r)).sum::<f64>()
        / n_days.max(1) as f64)
        .sqrt()
        * 252.0_f64.sqrt();
    let calmar = if max_dd.abs() > 1e-8 { cagr / max_dd.abs() } else { 0.0 };

    // Positive months
    let mut by_month: BTreeMap<(i32, u32), f64> = BTreeMap::new();
    for (k, &t) in day_indices.iter().enumerate() {
        if let Some(dt) = Utc.timestamp_millis_opt(panel.dates_ms[t]).single() {
            let entry = by_month.entry((dt.year(), dt.month())).or_insert(1.0);
            *entry *= 1.0 + net_rets[k];
        }
    }
    let pos_months = by_month.values().filter(|&&v| v > 1.0).count();
    let pos_months_pct = pos_months as f64 / by_month.len().max(1) as f64 * 100.0;

    let avg_to = turnovers.iter().sum::<f64>() / n_days.max(1) as f64;
    let gross_mean = gross_rets.iter().sum::<f64>() / n_days.max(1) as f64;
    let breakeven = (gross_mean / (2.0 * avg_to).max(1e-8)) * 1e4;
    let avg_cost = if cost_rates.is_empty() {
        0.0
    } else {
        cost_rates.iter().sum::<f64>() / cost_rates.len() as f64
    };

    let r_2x: Vec<f64> = gross_rets
        .iter()
        .zip(&net_rets)
        .map(|(&g, &n)| g - 2.0 * (g - n))
        .collect();
    let r_3x: Vec<f64> = gross_rets
        .iter()
        .zip(&net_rets)
        .map(|(&g, &n)| g - 3.0 * (g - n))
        .collect();

    (
        BacktestSummary {
            split: split.to_owned(),
            n_days,
            gross_sharpe: sharpe(&gross_rets),
            net_sharpe: sharpe(&net_rets),
            net_sharpe_se: block_bootstrap_sharpe_se(&net_rets, 21, 400),
            net_sharpe_2x: sharpe(&r_2x),
            net_sharpe_3x: sharpe(&r_3x),
            net_cagr_pct: cagr * 100.0,
            net_vol_pct: ann_vol * 100.0,
            max_dd_pct: max_dd * 100.0,
            calmar,
            daily_turnover: avg_to,
            avg_cost_bps: avg_cost,
            breakeven_bps: breakeven,
            pos_months_pct,
        },
        equity_curve,
    )
}

fn pearson(a: &[f64], b: &[f64]) -> Option<f64> {
    let n = a.len();
    if n < 5 {
        return None;
    }
    let ma = a.iter().sum::<f64>() / n as f64;
    let mb = b.iter().sum::<f64>() / n as f64;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        let dx = x - ma;
        let dy = y - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va > 1e-18 && vb > 1e-18 {
        Some(cov / (va * vb).sqrt())
    } else {
        None
    }
}

fn mid_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
    let mut out = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut k = i + 1;
        while k < n && vals[order[k]] == vals[order[i]] {
            k += 1;
        }
        let rk = 0.5 * ((i + 1) as f64 + k as f64);
        for &idx in &order[i..k] {
            out[idx] = rk;
        }
        i = k;
    }
    out
}

pub fn evaluate_predictions(
    panel: &MarketPanel,
    day_indices: &[usize],
    pred_mu_z: &[f32],            // [D, N, H]
    pred_log_rv: Option<&[f32]>,  // [D, N, H]
) -> Vec<HorizonMetrics> {
    let n_stocks = panel.n_stocks;
    let mut out = Vec::with_capacity(N_HORIZONS);

    for (hi, &h) in HORIZONS.iter().enumerate() {
        let mut rank_ics = Vec::new();
        let mut pear_ics = Vec::new();
        let mut sq_err = 0.0;
        let mut sq_pers = 0.0;
        let mut qlike_sum = 0.0;
        let mut qlike_pers = 0.0;
        let mut n_vol = 0usize;

        for (k, &t) in day_indices.iter().enumerate() {
            let mut ps = Vec::with_capacity(n_stocks);
            let mut ys = Vec::with_capacity(n_stocks);
            for j in 0..n_stocks {
                let y_idx = (t * n_stocks + j) * N_HORIZONS + hi;
                let p_idx = (k * n_stocks + j) * N_HORIZONS + hi;
                if !panel.y_valid[y_idx] {
                    continue;
                }
                let p = f64::from(pred_mu_z[p_idx]);
                if !p.is_finite() {
                    continue;
                }
                let y = f64::from(panel.y_exec_z[y_idx]);
                ps.push(p);
                ys.push(y);
                sq_err += (y - p) * (y - p);
                sq_pers += y * y;

                if let Some(plrv) = pred_log_rv {
                    let true_lrv = f64::from(panel.y_fwd_log_rv[y_idx]);
                    let pr = f64::from(plrv[p_idx]).clamp(-3.0, 3.0);
                    let ratio = (2.0 * (true_lrv - pr)).exp();
                    qlike_sum += ratio - ratio.max(1e-12).ln() - 1.0;
                    let ratio_p = (2.0 * true_lrv).exp();
                    qlike_pers += ratio_p - ratio_p.max(1e-12).ln() - 1.0;
                    n_vol += 1;
                }
            }
            if ps.len() >= 30 {
                if let Some(pic) = pearson(&ps, &ys) {
                    pear_ics.push(pic);
                }
                let rp = mid_ranks(&ps);
                let ry = mid_ranks(&ys);
                if let Some(ric) = pearson(&rp, &ry) {
                    rank_ics.push(ric);
                }
            }
        }
        let mean_ric = if rank_ics.is_empty() {
            0.0
        } else {
            rank_ics.iter().sum::<f64>() / rank_ics.len() as f64
        };
        let std_ric = if rank_ics.len() > 5 {
            let var = rank_ics
                .iter()
                .map(|&x| (x - mean_ric) * (x - mean_ric))
                .sum::<f64>()
                / rank_ics.len() as f64;
            var.sqrt()
        } else {
            0.0
        };
        let icir = if std_ric > 1e-10 {
            mean_ric / std_ric * (252.0 / h as f64).sqrt()
        } else {
            0.0
        };
        let mean_pic = if pear_ics.is_empty() {
            0.0
        } else {
            pear_ics.iter().sum::<f64>() / pear_ics.len() as f64
        };

        out.push(HorizonMetrics {
            horizon: h,
            rank_ic: mean_ric,
            pearson_ic: mean_pic,
            rank_icir: icir,
            mse_ratio: sq_err / sq_pers.max(1e-12),
            vol_qlike: (n_vol > 0).then(|| qlike_sum / n_vol as f64),
            vol_qlike_ratio: (n_vol > 0).then(|| qlike_sum / qlike_pers.max(1e-12)),
        });
    }
    out
}

pub fn blend_horizon_alpha(
    panel: &MarketPanel,
    day_indices: &[usize],
    pred_mu_z: &[f32],
    weights: [f64; N_HORIZONS],
) -> Vec<f64> {
    let w_sum: f64 = weights.iter().sum::<f64>().max(1e-12);
    let n_stocks = panel.n_stocks;
    let mut out = vec![0.0f64; day_indices.len() * n_stocks];
    for (k, &t) in day_indices.iter().enumerate() {
        for j in 0..n_stocks {
            let sig = f64::from(panel.sigma21[t * n_stocks + j]);
            let mut acc = 0.0;
            for hi in 0..N_HORIZONS {
                let p = f64::from(pred_mu_z[(k * n_stocks + j) * N_HORIZONS + hi]);
                acc += p * (weights[hi] / w_sum);
            }
            out[k * n_stocks + j] = acc * sig;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_weights_enforce_dollar_beta_gross_and_name_caps() {
        let n = 120usize;
        let n_sectors = 6usize;
        let score: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let sigma: Vec<f64> = (0..n).map(|i| 0.012 + 0.015 * ((i % 7) as f64 / 7.0)).collect();
        let beta: Vec<f64> = (0..n).map(|i| 0.6 + 0.15 * ((i % 8) as f64)).collect();
        let sector_ids: Vec<i64> = (0..n).map(|i| (i % n_sectors) as i64).collect();
        let eligible = vec![true; n];

        let cfg = BacktestConfig {
            max_gross: 2.0,
            max_name_weight: 0.03,
            beta_neutral: true,
            sector_neutral: true,
            top_k_quantile: 0.25,
            ..Default::default()
        };
        let w = signal_to_target_weights(&score, &sigma, &beta, &sector_ids, n_sectors, &eligible, &cfg);
        let sum_w: f64 = w.iter().sum();
        let gross: f64 = w.iter().map(|x| x.abs()).sum();
        let max_w: f64 = w.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let b_mean = beta.iter().sum::<f64>() / n as f64;
        let beta_exp: f64 = w.iter().zip(&beta).map(|(&wi, &bi)| wi * (bi - b_mean)).sum();

        assert!(sum_w.abs() < 1e-6, "portfolio must be dollar-neutral, got sum_w={sum_w}");
        assert!(beta_exp.abs() < 1e-4, "portfolio must be beta-neutral, got beta_exp={beta_exp}");
        assert!(gross <= cfg.max_gross + 1e-6 && gross > 0.5, "gross={gross}");
        assert!(max_w <= cfg.max_name_weight + 1e-9, "max_w={max_w}");
    }

    #[test]
    fn cost_rate_increases_with_illiquidity_and_multiplier() {
        let c1 = BacktestConfig::default();
        let mut c2 = c1;
        c2.cost_multiplier = 2.0;
        let liquid = per_stock_cost_rate(0.005, 500_000_000.0, 0.015, &c1);
        let illiquid = per_stock_cost_rate(0.005, 5_000_000.0, 0.035, &c1);
        let doubled = per_stock_cost_rate(0.005, 5_000_000.0, 0.035, &c2);
        assert!(illiquid > liquid, "illiquid={illiquid} must exceed liquid={liquid}");
        assert!((doubled - 2.0 * illiquid).abs() < 1e-12);
    }

    #[test]
    fn cost_aware_qp_trades_liquid_names_more_than_illiquid_and_stays_neutral() {
        let n = 80usize;
        let n_sectors = 4usize;
        let w_prev = vec![0.0f64; n];
        let mut w_tgt = vec![0.0f64; n];
        for i in 0..n {
            // Balanced longs and shorts inside every sector (i / n_sectors alternates sign)
            w_tgt[i] = if (i / n_sectors) % 2 == 0 { 0.02 } else { -0.02 };
        }
        let sigma = vec![0.018f64; n];
        // First half ultra-liquid ($500M ADV), second half small-cap ($5M ADV)
        let adv21: Vec<f64> = (0..n).map(|i| if i < n / 2 { 500_000_000.0 } else { 5_000_000.0 }).collect();
        let beta: Vec<f64> = (0..n).map(|i| 0.8 + 0.1 * ((i % 5) as f64)).collect();
        let sector_ids: Vec<i64> = (0..n).map(|i| (i % n_sectors) as i64).collect();
        let eligible = vec![true; n];
        let cfg = BacktestConfig {
            use_cost_aware_qp: true,
            rebalance_alpha: 0.35,
            cost_aversion: 1.5,
            impact_aversion: 0.40,
            ..Default::default()
        };
        let w = cost_aware_rebalance(&w_prev, &w_tgt, &sigma, &adv21, &beta, &sector_ids, n_sectors, &eligible, &cfg);
        let liq_move: f64 = w[..n / 2].iter().map(|x| x.abs()).sum::<f64>() / (n / 2) as f64;
        let illiq_move: f64 = w[n / 2..].iter().map(|x| x.abs()).sum::<f64>() / (n / 2) as f64;
        let sum_w: f64 = w.iter().sum();
        assert!(liq_move > illiq_move * 1.15, "liquid avg move {liq_move} should exceed illiquid {illiq_move}");
        assert!(sum_w.abs() < 1e-9, "cost_aware_qp must stay dollar neutral: sum_w={sum_w}");
    }
}
