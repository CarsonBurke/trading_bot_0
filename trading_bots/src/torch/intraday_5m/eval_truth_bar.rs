//! Audited per-bar accounting: the intraday extension of [`super::eval_truth::run_truth_backtest`].
//!
//! # Record layout
//! One accounting record per trading day `d`, spanning the daily engine's fill (the 15:30 ET bar,
//! slot [`RECORD_START_SLOT`]) on `d` to the same fill on `d + 1`. Its 78 steps are
//! `k = 0..5` → slots 72..77 of `d` and `k = 6..77` → slots 0..71 of `d + 1`. The policy may trade at
//! every step and fills at that bar's VWAP. Its information must end at the close of the previous
//! bar; the engine hands it only weights, so the caller enforces that cutoff.
//!
//! # Price path anchored to the audited daily return
//! Segment `k` runs from step `k` to step `k + 1` (segment 77 ends at the next record's step 0).
//! Intraday segments use VWAP ratios, carrying the last print through empty bars. The overnight
//! segment (`k = 5`, 15:55 on `d` → 09:30 on `d + 1`) is the residual that makes the product of all 78
//! segments exactly `1 + ret_1d_simple[d]`. Corporate actions, data gaps and the Shumway delisting
//! haircut therefore land overnight. A name without a 15:30 print on `d` gets a flat afternoon and
//! cannot trade until the next open, because the daily engine's fallback price for it is the session
//! close.
//!
//! # Costs
//! Every fill pays the daily engine's half-spread and commission, the spread scaled by a time-of-day
//! profile per ADV tier, normalized to 1 at slot 72. Impact follows the same 3/2 power law, applied
//! to the *parent order*: each name carries a signed transient-impact state that decays with
//! [`BarEngineConfig::impact_half_life_bars`] and resets overnight. A fill that extends it pays only
//! the incremental cost `k ((|q| + |dw|)^1.5 - |q|^1.5)`, so slicing an order does not cheapen it.
//! Fills that reverse it pay `k |dw|^1.5`, with no credit for the decaying impact. The impact level
//! also scales by `sqrt(variance share / volume share)` of the slot. Each fill is capped at
//! [`BarEngineConfig::max_participation`] of the bar's realized dollar volume.
//!
//! # Financing and leverage
//! Borrow and the cash sweep or margin are charged once per record, on the book held through the
//! overnight segment; positions opened and closed within one session pay neither. Gross exposure is
//! capped at [`BarEngineConfig::max_gross_intraday`] at every step (targets are pulled toward the
//! current book) and forced to [`BarEngineConfig::max_gross_overnight`] at 15:55, Reg-T style.
//! Wealth compounds per step; cost-stressed wealth (2×, 3×) follows the 1× weight path.
//!
//! # Market physics
//! A name trades at a step only if its bar has a print with volume. At `k = 0` the daily rule
//! applies: a name that is not `active` on `d` is forced flat. After `k = 0` such a name can only
//! shrink.

use super::dataset::BARS_PER_DAY_5M;
use super::eval_truth::{borrow_bps, impact_coef, spread_comm_cost, PitDailyCorpus, TruthDayLog};

/// The daily engine's fill bar (15:30 ET), where every record starts.
pub const RECORD_START_SLOT: usize = 72;
/// Steps per record: one per 5-minute bar from 15:30 on `d` to 15:25 on `d + 1`.
pub const STEPS_PER_RECORD: usize = BARS_PER_DAY_5M;
/// Step at which the book is held overnight (the 15:55 bar of `d`).
pub const OVERNIGHT_STEP: usize = BARS_PER_DAY_5M - 1 - RECORD_START_SLOT;
/// ADV tiers shared with the borrow schedule: >= $200M, >= $30M, below.
pub const N_ADV_TIERS: usize = 3;

#[inline]
pub fn adv_tier(daily_adv: f64) -> usize {
    if daily_adv >= 200e6 {
        0
    } else if daily_adv >= 30e6 {
        1
    } else {
        2
    }
}

/// `(day offset, slot)` of step `k` within a record.
#[inline]
pub fn step_slot(k: usize) -> (usize, usize) {
    if k <= OVERNIGHT_STEP {
        (0, RECORD_START_SLOT + k)
    } else {
        (1, k - OVERNIGHT_STEP - 1)
    }
}

/// An executable bar: its VWAP and realized dollar volume.
#[derive(Clone, Copy, Debug)]
pub struct BarMark {
    pub vwap: f64,
    pub dvol: f64,
}

/// Source of executable per-bar prices.
pub trait BarMarks {
    /// Stock `j`'s bar at `slot` on day `d`, or `None` if it has no print with volume.
    fn mark(&self, j: usize, d: usize, slot: usize) -> Option<BarMark>;
}

/// Time-of-day multipliers on the half-spread and on impact per ADV tier, 1 at [`RECORD_START_SLOT`].
#[derive(Clone, Debug)]
pub struct TodCostProfile {
    pub spread: [[f64; BARS_PER_DAY_5M]; N_ADV_TIERS],
    pub impact: [[f64; BARS_PER_DAY_5M]; N_ADV_TIERS],
}

impl TodCostProfile {
    /// Multipliers are clamped to this range so one noisy slot cannot dominate. The floor of 1 is
    /// deliberate: Abdi–Ranaldo on 5-minute bars reads the open as *cheaper* than 15:30, because
    /// strong post-open reversal biases the mid-range covariance down. No slot is allowed to look
    /// cheaper than the daily fill bar, so the bias can only work against intraday trading.
    pub const CLAMP: (f64, f64) = (1.0, 10.0);

    pub fn flat() -> Self {
        Self { spread: [[1.0; BARS_PER_DAY_5M]; N_ADV_TIERS], impact: [[1.0; BARS_PER_DAY_5M]; N_ADV_TIERS] }
    }

    /// From raw per-slot estimates: half-spread level, share of session dollar volume `u`, and share
    /// of session variance `v`. Impact over one bar scales as `sqrt(v / u)` (square-root law over the
    /// bar's own volatility and volume). A tier without data stays flat.
    pub fn from_estimates(
        spread: &[[f64; BARS_PER_DAY_5M]; N_ADV_TIERS],
        vol_share: &[[f64; BARS_PER_DAY_5M]; N_ADV_TIERS],
        var_share: &[[f64; BARS_PER_DAY_5M]; N_ADV_TIERS],
    ) -> Self {
        let mut p = Self::flat();
        let (lo, hi) = Self::CLAMP;
        let r = RECORD_START_SLOT;
        for t in 0..N_ADV_TIERS {
            if spread[t][r] > 0.0 {
                p.spread[t] = spread[t].map(|s| (s / spread[t][r]).clamp(lo, hi));
            }
            if vol_share[t][r] > 0.0 && var_share[t][r] > 0.0 {
                let base = var_share[t][r] / vol_share[t][r];
                for s in 0..BARS_PER_DAY_5M {
                    let x = var_share[t][s] / vol_share[t][s].max(1e-12) / base;
                    p.impact[t][s] = if x.is_finite() { x.sqrt().clamp(lo, hi) } else { hi };
                }
            }
        }
        p
    }
}

/// Market-access limits and the impact-decay half-life.
#[derive(Clone, Copy, Debug)]
pub struct BarEngineConfig {
    pub book_notional: f64,
    /// Gross cap at every step (Reg-T day-trading buying power: 4×).
    pub max_gross_intraday: f64,
    /// Gross cap on the book carried overnight (Reg-T: 2×), forced at 15:55.
    pub max_gross_overnight: f64,
    /// Largest fill as a fraction of the bar's realized dollar volume.
    pub max_participation: f64,
    /// Half-life of transient impact, in bars.
    pub impact_half_life_bars: f64,
}

impl Default for BarEngineConfig {
    fn default() -> Self {
        Self {
            book_notional: 1e6,
            max_gross_intraday: 4.0,
            max_gross_overnight: 2.0,
            max_participation: 0.2,
            impact_half_life_bars: 6.0,
        }
    }
}

/// Per-record extras the daily [`TruthDayLog`] has no fields for.
#[derive(Clone, Copy, Debug, Default)]
pub struct BarRecordStats {
    /// Steps at which at least one name traded.
    pub trade_steps: usize,
    /// Gross exposure held through the overnight segment.
    pub overnight_gross: f64,
    /// Largest gross exposure at any step.
    pub peak_gross: f64,
    /// Turnover executed after the 15:30 fill (k > 0).
    pub intraday_turnover: f64,
    /// Impact paid, all steps.
    pub impact_cost: f64,
}

/// Segment returns `r[j * 78 + k]` and executable dollar volume `dvol[j * 78 + k]` (0 = no trade
/// possible) of one record, as the module docs describe.
fn record_segments<M: BarMarks>(corpus: &PitDailyCorpus, marks: &M, d: usize, r: &mut [f64], dvol: &mut [f64]) {
    let n = corpus.n_stocks;
    let has_next = d + 1 < corpus.n_days;
    let mut a = [1.0f64; OVERNIGHT_STEP + 1];
    let mut b = [1.0f64; RECORD_START_SLOT + 1];
    for j in 0..n {
        let base = corpus.ret_1d_simple[d * n + j];
        let r_day = if base.is_finite() {
            f64::from(base)
        } else if corpus.delist_term_ret[d * n + j] < -0.01 {
            f64::from(corpus.delist_term_ret[d * n + j])
        } else {
            0.0
        };
        let has_fill = marks.mark(j, d, RECORD_START_SLOT).is_some();
        if has_fill {
            fill_levels(&mut a, |i| marks.mark(j, d, RECORD_START_SLOT + i).map(|m| m.vwap));
        } else {
            a.fill(1.0);
        }
        if has_next {
            fill_levels(&mut b, |i| marks.mark(j, d + 1, i).map(|m| m.vwap));
        } else {
            b.fill(1.0);
        }
        let rj = &mut r[j * STEPS_PER_RECORD..(j + 1) * STEPS_PER_RECORD];
        for k in 0..OVERNIGHT_STEP {
            rj[k] = a[k + 1] / a[k] - 1.0;
        }
        rj[OVERNIGHT_STEP] = (1.0 + r_day) * a[0] * b[0] / (a[OVERNIGHT_STEP] * b[RECORD_START_SLOT]) - 1.0;
        for k in OVERNIGHT_STEP + 1..STEPS_PER_RECORD {
            let i = k - OVERNIGHT_STEP - 1;
            rj[k] = b[i + 1] / b[i] - 1.0;
        }
        for (k, v) in dvol[j * STEPS_PER_RECORD..(j + 1) * STEPS_PER_RECORD].iter_mut().enumerate() {
            let (off, slot) = step_slot(k);
            let open = off == 1 || has_fill;
            *v = if open && d + off < corpus.n_days { marks.mark(j, d + off, slot).map_or(0.0, |m| m.dvol) } else { 0.0 };
        }
    }
}

/// Price levels with empty bars carrying the last print forward; leading empties take the first
/// print, so they contribute zero return. A session with no prints is flat.
fn fill_levels(out: &mut [f64], px: impl Fn(usize) -> Option<f64>) {
    let mut last = (0..out.len()).find_map(&px).unwrap_or(1.0);
    for (i, o) in out.iter_mut().enumerate() {
        if let Some(p) = px(i) {
            last = p;
        }
        *o = last;
    }
}

fn gross(w: &[f64]) -> f64 {
    w.iter().map(|x| x.abs()).sum()
}

/// Pull `target` toward `w_pre` along the straight line until its gross is at most `cap`. Gross is
/// convex along the line and `gross(w_pre) <= cap` is assumed, so bisection finds the boundary.
fn pull_to_gross_cap(w_pre: &[f64], target: &mut [f64], cap: f64) {
    if gross(target) <= cap {
        return;
    }
    let at = |lam: f64| w_pre.iter().zip(target.iter()).map(|(p, t)| (p + lam * (t - p)).abs()).sum::<f64>();
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if at(mid) <= cap {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    for (t, p) in target.iter_mut().zip(w_pre) {
        *t = p + lo * (*t - p);
    }
}

/// Per-bar truth backtest over records `days` with daily-engine accounting.
///
/// At every step `k` of record `di` (day `d`), `policy(di, d, k, w_pre, target)` sees the drifted
/// pre-trade weights and writes the desired weights into `target`, which arrives as a copy of
/// `w_pre`; leaving it untouched means no trade. The engine then applies market access: no print
/// means no trade, fills are capped by participation, and gross is capped.
pub fn run_truth_backtest_bars<M, F>(
    corpus: &PitDailyCorpus,
    marks: &M,
    tod: &TodCostProfile,
    cfg: &BarEngineConfig,
    days: &[usize],
    mut policy: F,
) -> (Vec<TruthDayLog>, Vec<BarRecordStats>)
where
    M: BarMarks,
    F: FnMut(usize, usize, usize, &[f64], &mut [f64]),
{
    let n = corpus.n_stocks;
    let book = cfg.book_notional;
    let min_tkt_frac = 0.50 / book;
    let decay = 0.5f64.powf(1.0 / cfg.impact_half_life_bars);
    let mut w_pre = vec![0.0f64; n];
    let mut q_imp = vec![0.0f64; n];
    let mut target = vec![0.0f64; n];
    let mut seg = vec![0.0f64; n * STEPS_PER_RECORD];
    let mut bar_dvol = vec![0.0f64; n * STEPS_PER_RECORD];
    let mut logs = Vec::with_capacity(days.len());
    let mut stats = Vec::with_capacity(days.len());

    for (di, &d) in days.iter().enumerate() {
        let base = d * n;
        record_segments(corpus, marks, d, &mut seg, &mut bar_dvol);
        let rf = corpus.rf_1d[d];
        let (mut g1, mut g2, mut g3, mut gg) = (1.0f64, 1.0f64, 1.0f64, 1.0f64);
        let (mut turnover, mut trade_c) = (0.0f64, 0.0f64);
        let (mut long_g, mut short_g) = (0.0f64, 0.0f64);
        let (mut borrow_c, mut cash_int, mut margin_c, mut net_cash) = (0.0f64, 0.0f64, 0.0f64, 1.0f64);
        let mut st = BarRecordStats::default();

        for k in 0..STEPS_PER_RECORD {
            target.copy_from_slice(&w_pre);
            policy(di, d, k, &w_pre, &mut target);
            let (_, slot) = step_slot(k);

            // Market access per name.
            let mut fixed = vec![false; n];
            for j in 0..n {
                let active = corpus.active[base + j];
                if k == 0 && !active {
                    target[j] = 0.0; // the daily rule: forced liquidation at the 15:30 fill
                    fixed[j] = true;
                    continue;
                }
                let dv = bar_dvol[j * STEPS_PER_RECORD + k];
                if dv <= 0.0 {
                    target[j] = w_pre[j];
                    fixed[j] = true;
                    continue;
                }
                if !active {
                    let (lo, hi) = (w_pre[j].min(0.0), w_pre[j].max(0.0));
                    target[j] = target[j].clamp(lo, hi);
                }
                let max_dw = cfg.max_participation * dv / book;
                target[j] = target[j].clamp(w_pre[j] - max_dw, w_pre[j] + max_dw);
            }
            // Leverage: the policy may not lever past the intraday cap; drift alone never forces a trade.
            let cap = cfg.max_gross_intraday.max(gross(&w_pre));
            pull_to_gross_cap(&w_pre, &mut target, cap);
            if k == OVERNIGHT_STEP {
                let g_fixed: f64 = (0..n).filter(|&j| fixed[j]).map(|j| target[j].abs()).sum();
                let g_free: f64 = (0..n).filter(|&j| !fixed[j]).map(|j| target[j].abs()).sum();
                if g_fixed + g_free > cfg.max_gross_overnight && g_free > 0.0 {
                    let s = ((cfg.max_gross_overnight - g_fixed) / g_free).clamp(0.0, 1.0);
                    for j in (0..n).filter(|&j| !fixed[j]) {
                        target[j] *= s;
                    }
                }
            }

            let mut step_cost = 0.0f64;
            let mut step_to = 0.0f64;
            for j in 0..n {
                let dw_s = target[j] - w_pre[j];
                let dw = dw_s.abs();
                if dw <= 1e-12 {
                    continue;
                }
                let adv = f64::from(corpus.daily_adv[base + j]).max(1e6);
                let tier = adv_tier(adv);
                let kc = impact_coef(adv, f64::from(corpus.sigma_1d[base + j]), book) * tod.impact[tier][slot];
                let q = q_imp[j];
                let imp = if q * dw_s > 0.0 { kc * ((q.abs() + dw).powf(1.5) - q.abs().powf(1.5)) } else { kc * dw.powf(1.5) };
                q_imp[j] = q + dw_s;
                step_to += dw;
                st.impact_cost += imp;
                step_cost += spread_comm_cost(dw, adv, min_tkt_frac, tod.spread[tier][slot]) + imp;
            }
            if step_to > 0.0 {
                st.trade_steps += 1;
                if k > 0 {
                    st.intraday_turnover += step_to;
                }
            }
            turnover += step_to;
            trade_c += step_cost;
            let g_now = gross(&target);
            st.peak_gross = st.peak_gross.max(g_now);
            if k == 0 {
                long_g = target.iter().filter(|&&w| w > 0.0).sum();
                short_g = -target.iter().filter(|&&w| w < 0.0).sum::<f64>();
            }

            let gross_ret: f64 = (0..n).map(|j| target[j] * seg[j * STEPS_PER_RECORD + k]).sum();
            let mut fin = 0.0f64;
            if k == OVERNIGHT_STEP {
                let (mut lg, mut sg) = (0.0f64, 0.0f64);
                for j in 0..n {
                    let w = target[j];
                    if w > 0.0 {
                        lg += w;
                    } else if w < 0.0 {
                        sg -= w;
                        borrow_c += -w * borrow_bps(f64::from(corpus.daily_adv[base + j]).max(1e6)) * 1e-4 / 252.0;
                    }
                }
                net_cash = 1.0 - (lg - sg);
                cash_int = net_cash.max(0.0) * (rf - 0.0050 / 252.0).max(0.0);
                margin_c = (-net_cash).max(0.0) * (rf + 0.0100 / 252.0);
                fin = cash_int - margin_c - borrow_c;
                st.overnight_gross = lg + sg;
            }
            let net1 = gross_ret + fin - step_cost;
            gg *= 1.0 + gross_ret;
            g1 *= 1.0 + net1;
            g2 *= 1.0 + gross_ret + fin - 2.0 * step_cost;
            g3 *= 1.0 + gross_ret + fin - 3.0 * step_cost;

            let denom = (1.0 + net1).max(0.05);
            for j in 0..n {
                let w = target[j];
                w_pre[j] = if w.abs() > 1e-12 { w * (1.0 + seg[j * STEPS_PER_RECORD + k]) / denom } else { 0.0 };
            }
            // Transient impact decays bar by bar and is gone by the next open.
            if k == OVERNIGHT_STEP {
                q_imp.fill(0.0);
            } else {
                q_imp.iter_mut().for_each(|q| *q *= decay);
            }
        }

        logs.push(TruthDayLog {
            ts_ms: corpus.day_ts_ms[d],
            ymd: corpus.day_ymd[d],
            spy_tr: corpus.spy_tr_1d[d],
            rf,
            r_gross: gg - 1.0,
            r_net_1x: g1 - 1.0,
            r_net_2x: g2 - 1.0,
            r_net_3x: g3 - 1.0,
            long_g,
            short_g,
            w_spy: 0.0,
            net_cash,
            turnover,
            trade_cost: trade_c,
            borrow_cost: borrow_c,
            cash_interest: cash_int,
            margin_cost: margin_c,
        });
        stats.push(st);
    }
    (logs, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::torch::intraday_5m::eval_truth::{run_truth_backtest, synthetic_corpus};

    /// Deterministic random-walk marks with optional holes and ample volume.
    struct SynthMarks {
        n_days: usize,
        px: Vec<Option<f64>>,
        dvol: f64,
    }

    impl SynthMarks {
        fn new(n_days: usize, n_stocks: usize, hole_every: usize) -> Self {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let mut rnd = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            let mut px = vec![None; n_stocks * n_days * BARS_PER_DAY_5M];
            for j in 0..n_stocks {
                let mut p = 50.0 + 10.0 * j as f64;
                for d in 0..n_days {
                    p *= 1.0 + 0.02 * rnd(); // overnight gap unrelated to the corpus return
                    for s in 0..BARS_PER_DAY_5M {
                        p *= 1.0 + 0.004 * rnd();
                        let i = (j * n_days + d) * BARS_PER_DAY_5M + s;
                        // Holes never hit the 15:30 bar here; that case has its own test.
                        if hole_every == 0 || s == RECORD_START_SLOT || i % hole_every != 3 {
                            px[i] = Some(p);
                        }
                    }
                }
            }
            Self { n_days, px, dvol: 1e9 }
        }

        fn idx(&self, j: usize, d: usize, slot: usize) -> usize {
            (j * self.n_days + d) * BARS_PER_DAY_5M + slot
        }
    }

    impl BarMarks for SynthMarks {
        fn mark(&self, j: usize, d: usize, slot: usize) -> Option<BarMark> {
            self.px[self.idx(j, d, slot)].map(|vwap| BarMark { vwap, dvol: self.dvol })
        }
    }

    fn corpus_with_returns(n_days: usize, n: usize) -> PitDailyCorpus {
        let mut c = synthetic_corpus(n_days, n);
        for (i, r) in c.ret_1d_simple.iter_mut().enumerate() {
            *r = (0.03 * ((i as f64 * 1.7).sin())) as f32;
        }
        for (i, a) in c.daily_adv.iter_mut().enumerate() {
            *a = [400e6, 60e6, 10e6][i % 3];
        }
        c
    }

    fn run<F: FnMut(usize, usize, usize, &[f64], &mut [f64])>(
        c: &PitDailyCorpus,
        m: &SynthMarks,
        cfg: &BarEngineConfig,
        days: &[usize],
        f: F,
    ) -> (Vec<TruthDayLog>, Vec<BarRecordStats>) {
        run_truth_backtest_bars(c, m, &TodCostProfile::flat(), cfg, days, f)
    }

    #[test]
    fn segments_compound_to_audited_daily_return() {
        let c = corpus_with_returns(4, 3);
        let mut marks = SynthMarks::new(4, 3, 7);
        let i = marks.idx(1, 2, RECORD_START_SLOT);
        marks.px[i] = None; // one record without a 15:30 print
        let mut seg = vec![0.0; 3 * STEPS_PER_RECORD];
        let mut dv = vec![0.0; 3 * STEPS_PER_RECORD];
        for d in 0..4 {
            record_segments(&c, &marks, d, &mut seg, &mut dv);
            for j in 0..3 {
                let prod: f64 = seg[j * STEPS_PER_RECORD..(j + 1) * STEPS_PER_RECORD].iter().map(|r| 1.0 + r).product();
                let want = 1.0 + f64::from(c.ret_1d_simple[d * 3 + j]);
                assert!((prod - want).abs() < 1e-12, "d={d} j={j}: {prod} vs {want}");
            }
        }
    }

    #[test]
    fn trading_only_at_the_fill_bar_reproduces_the_daily_engine() {
        let (t, n) = (30, 5);
        let c = corpus_with_returns(t, n);
        let marks = SynthMarks::new(t, n, 11);
        let days: Vec<usize> = (0..t - 1).collect();
        let tgt = |di: usize, j: usize| 0.08 * (((di * 7 + j * 3) % 5) as f64 - 2.0);
        let daily = run_truth_backtest(&c, &days, 1e6, |di, _, _, _| ((0..n).map(|j| tgt(di, j)).collect(), 0.0));
        let (bars, st) = run(&c, &marks, &BarEngineConfig::default(), &days, |di, _, k, _, w| {
            if k == 0 {
                for (j, x) in w.iter_mut().enumerate() {
                    *x = tgt(di, j);
                }
            }
        });
        let (mut lw_d, mut lw_b) = (0.0f64, 0.0f64);
        for (a, b) in daily.iter().zip(&bars) {
            // Drifted weights differ by O(cost x return + financing timing), ~1e-8 of book.
            assert!((a.turnover - b.turnover).abs() < 1e-6, "turnover {} vs {}", a.turnover, b.turnover);
            assert!((a.trade_cost - b.trade_cost).abs() < 1e-9);
            // Residuals are cost x return and financing-on-drifted-weights cross terms.
            assert!((a.r_net_1x - b.r_net_1x).abs() < 2e-5, "{} vs {}", a.r_net_1x, b.r_net_1x);
            assert!((a.r_net_3x - b.r_net_3x).abs() < 5e-5);
            lw_d += a.r_net_1x.ln_1p();
            lw_b += b.r_net_1x.ln_1p();
        }
        assert!((lw_d - lw_b).abs() < 2e-4, "log wealth {lw_d} vs {lw_b}");
        assert!(st.iter().all(|s| s.intraday_turnover == 0.0 && s.trade_steps <= 1));
    }

    #[test]
    fn passive_holding_through_bars_has_zero_turnover() {
        let (t, n) = (6, 3);
        let c = corpus_with_returns(t, n);
        let marks = SynthMarks::new(t, n, 0);
        let (logs, _) = run(&c, &marks, &BarEngineConfig::default(), &[0, 1, 2, 3], |di, _, k, _, w| {
            if di == 0 && k == 0 {
                w.copy_from_slice(&[0.3, -0.2, 0.1]);
            }
        });
        assert!(logs[0].turnover > 0.59 && logs[0].turnover < 0.61);
        for l in &logs[1..] {
            assert!(l.turnover < 1e-12, "drifted hold must not trade: {}", l.turnover);
        }
    }

    #[test]
    fn borrow_and_financing_only_on_the_overnight_book() {
        let (t, n) = (3, 1);
        let c = corpus_with_returns(t, n);
        let marks = SynthMarks::new(t, n, 0);
        let cfg = BarEngineConfig::default();
        // Short opened at the next morning's open and covered before 15:30: no borrow, full cash sweep.
        let (day_trip, _) = run(&c, &marks, &cfg, &[0], |_, _, k, _, w| match k {
            k if k == OVERNIGHT_STEP + 1 => w[0] = -0.5,
            k if k == STEPS_PER_RECORD - 1 => w[0] = 0.0,
            _ => {}
        });
        assert_eq!(day_trip[0].borrow_cost, 0.0);
        assert!((day_trip[0].net_cash - 1.0).abs() < 1e-12);
        assert!(day_trip[0].turnover > 0.99);
        // Short held overnight pays one day of borrow at the ADV tier.
        let (held, _) = run(&c, &marks, &cfg, &[0], |_, _, k, _, w| {
            if k == 0 {
                w[0] = -0.5;
            }
        });
        let b = held[0].borrow_cost;
        let tier = borrow_bps(f64::from(c.daily_adv[0])) * 1e-4 / 252.0;
        assert!(b > 0.45 * tier && b < 0.55 * tier, "borrow {b} vs 0.5 x {tier}");
    }

    #[test]
    fn delisting_haircut_and_inactive_names_follow_daily_rules() {
        let (t, n) = (4, 1);
        let mut c = synthetic_corpus(t, n);
        c.ret_1d_simple[0] = f32::NAN;
        c.delist_term_ret[0] = -0.30;
        c.active[n] = false;
        let marks = SynthMarks::new(t, n, 0);
        let (logs, _) = run(&c, &marks, &BarEngineConfig::default(), &[0, 1], |di, _, k, _, w| {
            if di == 0 && k == 0 {
                w[0] = 0.1;
            }
            if di == 1 && k == 10 {
                w[0] = 0.2; // an inactive name cannot be bought after the 15:30 fill
            }
        });
        // Up to the cost x return cross term from the k = 0 trade (~3e-5 x 0.03).
        assert!((logs[0].r_gross - (-0.03)).abs() < 1e-5, "haircut must hit in full: {}", logs[0].r_gross);
        assert!(logs[1].long_g == 0.0 && logs[1].turnover > 0.05 && logs[1].turnover < 0.1, "liquidated at k = 0 only");
    }

    #[test]
    fn names_without_a_print_cannot_trade() {
        let (t, n) = (3, 2);
        let c = corpus_with_returns(t, n);
        let mut marks = SynthMarks::new(t, n, 0);
        let k_dead = 10;
        let (off, slot) = step_slot(k_dead);
        let i = marks.idx(0, off, slot);
        marks.px[i] = None;
        let mut seen = vec![0.0; n];
        let (logs, _) = run(&c, &marks, &BarEngineConfig::default(), &[0], |_, _, k, w_pre, w| {
            if k == k_dead {
                w.copy_from_slice(&[0.4, 0.4]);
            }
            if k == k_dead + 1 {
                seen.copy_from_slice(w_pre);
            }
        });
        assert_eq!(seen[0], 0.0, "stock 0 had no print at step {k_dead}");
        assert!(seen[1] > 0.39);
        assert!((logs[0].turnover - 0.4).abs() < 1e-12);
    }

    #[test]
    fn no_fill_print_means_no_trading_until_the_next_open() {
        let (t, n) = (3, 1);
        let c = corpus_with_returns(t, n);
        let mut marks = SynthMarks::new(t, n, 0);
        let i = marks.idx(0, 0, RECORD_START_SLOT);
        marks.px[i] = None;
        let mut seen = Vec::new();
        run(&c, &marks, &BarEngineConfig::default(), &[0], |_, _, k, w_pre, w| {
            seen.push(w_pre[0]);
            if k <= OVERNIGHT_STEP + 1 {
                w[0] = 0.3;
            }
        });
        assert!(seen[..=OVERNIGHT_STEP + 1].iter().all(|&x| x == 0.0), "no fills on the afternoon without a 15:30 print");
        assert!(seen[OVERNIGHT_STEP + 2] > 0.29, "the next open trades");
    }

    #[test]
    fn slicing_an_order_does_not_cheapen_impact() {
        let (t, n) = (3, 1);
        let mut c = corpus_with_returns(t, n);
        c.daily_adv.fill(10e6); // impact-heavy name
        let marks = SynthMarks::new(t, n, 0);
        let cfg = BarEngineConfig { impact_half_life_bars: f64::INFINITY, ..Default::default() };
        let k0 = OVERNIGHT_STEP + 1;
        let (whole, sw) = run(&c, &marks, &cfg, &[0], |_, _, k, _, w| {
            if k == k0 {
                w[0] = 0.05;
            }
        });
        let (split, ss) = run(&c, &marks, &cfg, &[0], |_, _, k, w_pre, w| {
            if (k0..k0 + 5).contains(&k) {
                w[0] = w_pre[0] + 0.01;
            }
        });
        assert!(sw[0].impact_cost > 1e-6);
        assert!((ss[0].impact_cost - sw[0].impact_cost).abs() < 0.02 * sw[0].impact_cost, "split {} vs whole {}", ss[0].impact_cost, sw[0].impact_cost);
        assert!(split[0].trade_cost >= 0.98 * whole[0].trade_cost);
        // With decay, slicing over time is legitimately a little cheaper, never sqrt(m) cheaper.
        let (_, sd) = run(&c, &marks, &BarEngineConfig::default(), &[0], |_, _, k, w_pre, w| {
            if (k0..k0 + 5).contains(&k) {
                w[0] = w_pre[0] + 0.01;
            }
        });
        assert!(sd[0].impact_cost < ss[0].impact_cost && sd[0].impact_cost > 0.6 * ss[0].impact_cost);
    }

    #[test]
    fn leverage_is_capped_intraday_and_overnight() {
        let (t, n) = (3, 4);
        let c = corpus_with_returns(t, n);
        let marks = SynthMarks::new(t, n, 0);
        let mut after_cap = 0.0;
        let (logs, st) = run(&c, &marks, &BarEngineConfig::default(), &[0], |_, _, k, w_pre, w| match k {
            1 => w.copy_from_slice(&[3.0, -3.0, 3.0, -3.0]),
            2 => after_cap = gross(w_pre),
            3 => w.copy_from_slice(&[0.9, -0.9, 0.9, -0.9]),
            _ => {}
        });
        // Capped at exactly 4x when traded; one bar of drift may move it slightly, which is allowed.
        assert!((after_cap - 4.0).abs() < 0.05, "gross after the capped trade {after_cap}");
        assert!(st[0].peak_gross < 4.1);
        assert!(st[0].overnight_gross <= 2.0 + 1e-9, "overnight gross {}", st[0].overnight_gross);
        assert!(logs[0].margin_cost == 0.0);
    }

    #[test]
    fn fills_are_capped_by_bar_participation() {
        let (t, n) = (3, 1);
        let c = corpus_with_returns(t, n);
        let mut marks = SynthMarks::new(t, n, 0);
        marks.dvol = 50_000.0; // $50k bar: 20% participation = 1% of a $1M book
        let (logs, _) = run(&c, &marks, &BarEngineConfig::default(), &[0], |_, _, k, _, w| {
            if k == 0 {
                w[0] = 0.05;
            }
        });
        assert!((logs[0].turnover - 0.01).abs() < 1e-12, "turnover {}", logs[0].turnover);
    }

    #[test]
    fn time_of_day_profile_normalizes_at_the_fill_bar() {
        let r = RECORD_START_SLOT;
        let mut spread = [[2.0; BARS_PER_DAY_5M]; N_ADV_TIERS];
        spread[0][0] = 6.0;
        spread[1][5] = -1.0; // a degenerate estimate is clamped, not propagated
        let mut vol = [[1.0 / 78.0; BARS_PER_DAY_5M]; N_ADV_TIERS];
        let var = [[1.0 / 78.0; BARS_PER_DAY_5M]; N_ADV_TIERS];
        vol[0][r] = 4.0 / 78.0;
        let p = TodCostProfile::from_estimates(&spread, &vol, &var);
        for t in 0..N_ADV_TIERS {
            assert_eq!(p.spread[t][r], 1.0);
            assert_eq!(p.impact[t][r], 1.0);
        }
        assert!((p.spread[0][0] - 3.0).abs() < 1e-12);
        assert_eq!(p.spread[1][5], TodCostProfile::CLAMP.0);
        assert!((p.impact[0][30] - 2.0).abs() < 1e-12, "a quarter of the volume at equal variance doubles impact");
    }
}
