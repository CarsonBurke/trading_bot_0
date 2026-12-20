//! Exact per-stock costate (marginal continuation value) control under linear costs.
//!
//! For one stock with post-trade weight `w`, daily expected idiosyncratic return `f[k]`, daily
//! risk curvature `kappa`, short-borrow carry `b` per day and linear trade cost `c`, the Bellman
//! equation `V_k(w_pre) = max_w { -c|w - w_pre| + Q_k(w) }` has costate `psi_k = Q_k'` obeying
//!
//! ```text
//! psi_k(w) = f[k+1] - kappa*w + b*1[w<0] + clip(psi_{k+1}(w), -c, +c)
//! ```
//!
//! because the envelope theorem gives `V_k'(w_pre) = clip(psi_k(w_pre), -c, +c)`. Trades never move
//! prices at our size, so the forecast path is exogenous and the recursion needs no rollout. Past the
//! forecast horizon alpha is zero and the position is liquidated, which fixes the terminal costate
//! `psi_H(w) = -kappa*w + b*1[w<0] - c*sign(w)`. The optimal trade is
//! `w* = clip(w_pre, L, U)` with `psi_0(L) = +c` and `psi_0(U) = -c`.

use super::eval_truth::norm_cdf;
use super::ntp_mtp::MTP_DAY_HORIZONS;

/// Piecewise-constant daily expected return: `rate[i]` applies on days `(end[i-1], end[i]]`.
pub const MAX_SEGMENTS: usize = 16;

#[derive(Clone, Copy, Debug, Default)]
pub struct AlphaCurve {
    pub end: [usize; MAX_SEGMENTS],
    pub rate: [f64; MAX_SEGMENTS],
    pub n: usize,
}

impl AlphaCurve {
    /// Builds daily increments from calibrated cumulative expected returns `cum[h]` at the MTP
    /// horizons. Inactive horizons (`None`) are interpolated linearly in cumulative return between
    /// active neighbours; beyond the last active horizon no alpha is assumed.
    pub fn from_cumulative(cum: [Option<f64>; 4]) -> Self {
        let mut out = AlphaCurve::default();
        let (mut prev_h, mut prev_r) = (0usize, 0.0f64);
        for (hi, r) in cum.iter().enumerate() {
            if let Some(r) = *r {
                let h = MTP_DAY_HORIZONS[hi];
                out.end[out.n] = h;
                out.rate[out.n] = (r - prev_r) / (h - prev_h) as f64;
                out.n += 1;
                prev_h = h;
                prev_r = r;
            }
        }
        out
    }

    pub fn horizon(&self) -> usize {
        if self.n == 0 { 0 } else { self.end[self.n - 1] }
    }

    /// Cumulative expected return over the next `h` days.
    pub fn cumulative(&self, h: usize) -> f64 {
        let mut total = 0.0;
        let mut start = 0usize;
        for i in 0..self.n {
            let end = self.end[i].min(h);
            if end > start {
                total += self.rate[i] * (end - start) as f64;
            }
            start = self.end[i];
            if start >= h {
                break;
            }
        }
        total
    }

    /// The same curve with `s` added to every forecast day's alpha: a persistent per-day flow such
    /// as a constraint multiplier or a factor-risk gradient.
    pub fn shifted(&self, s: f64) -> Self {
        let mut out = *self;
        out.rate[..out.n].iter_mut().for_each(|r| *r += s);
        out
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StockCost {
    pub kappa: f64,
    pub c: f64,
    pub borrow: f64,
}

#[inline]
fn carry(w: f64, k: &StockCost) -> f64 {
    -k.kappa * w + if w < 0.0 { k.borrow } else { 0.0 }
}

/// `psi_0(w)` by the backward recursion over the forecast curve.
pub fn costate_at(curve: &AlphaCurve, k: &StockCost, w: f64) -> f64 {
    let sign = if w > 0.0 { 1.0 } else if w < 0.0 { -1.0 } else { 0.0 };
    let base = carry(w, k);
    let mut psi = base - k.c * sign;
    for seg in (0..curve.n).rev() {
        let start = if seg == 0 { 0 } else { curve.end[seg - 1] };
        let a = curve.rate[seg] + base;
        let mut steps = curve.end[seg] - start;
        while steps > 0 {
            if psi >= k.c && a >= 0.0 {
                psi = a + k.c;
                break;
            }
            if psi <= -k.c && a <= 0.0 {
                psi = a - k.c;
                break;
            }
            psi = a + psi.clamp(-k.c, k.c);
            steps -= 1;
        }
    }
    psi
}

/// Exact no-trade band `[L, U]` (`psi_0(L) = c`, `psi_0(U) = -c`), searched within `[-lim, lim]`.
pub fn costate_band(curve: &AlphaCurve, k: &StockCost, lim: f64) -> (f64, f64) {
    bisect_band(|w| costate_at(curve, k, w), k.c, lim)
}

/// Forecast-revision model per curve segment: the daily alpha on segment `i` has stationary
/// standard deviation `sd[i]` (return units) and its revisions decay at `rho[i]` per day.
#[derive(Clone, Copy, Debug, Default)]
pub struct Revision {
    pub sd: [f64; MAX_SEGMENTS],
    pub rho: [f64; MAX_SEGMENTS],
}

impl Revision {
    /// AR(1) revision model implied by the forecasts' own term structure. If spot alpha is AR(1)
    /// with daily persistence `phi` and stationary sd `sd0`, the forecast of day `k` has dispersion
    /// `sd0 phi^k`; `phi` is the least-squares fit of `log(sd_fwd[i] / sd_fwd[0])` on the segment
    /// midpoints, and `sd0` follows. `sd_fwd[i]` is the dispersion of segment `i`'s daily rate
    /// across stocks; `fallback_phi` is used when fewer than two segments are informative.
    pub fn from_forward_dispersion(curve_ends: &[usize], sd_fwd: &[f64], fallback_phi: f64) -> Self {
        let mid = |i: usize| {
            let start = if i == 0 { 0 } else { curve_ends[i - 1] };
            0.5 * (start + 1 + curve_ends[i]) as f64
        };
        let mut out = Revision::default();
        let n = curve_ends.len().min(sd_fwd.len()).min(MAX_SEGMENTS);
        if n == 0 || sd_fwd[0] <= 0.0 {
            return out;
        }
        let (mut sxy, mut sxx) = (0.0f64, 0.0f64);
        for i in 1..n {
            if sd_fwd[i] > 0.0 {
                let x = mid(i) - mid(0);
                sxy += x * (sd_fwd[i] / sd_fwd[0]).ln();
                sxx += x * x;
            }
        }
        let phi = if sxx > 0.0 { (sxy / sxx).exp() } else { fallback_phi }.clamp(0.5, 0.9999);
        let sd0 = sd_fwd[0] / phi.powf(mid(0));
        out.sd[..n].fill(sd0);
        out.rho[..n].fill(phi);
        out
    }
}

#[inline]
fn norm_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() * (0.5 * std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2)
}

/// `E[clip(X, -c, c)]` and `d/dmu` of it for `X ~ N(mu, v)`.
#[inline]
fn smooth_clip(mu: f64, v: f64, c: f64) -> (f64, f64) {
    if v <= 1e-30 {
        return (mu.clamp(-c, c), if mu.abs() < c { 1.0 } else { 0.0 });
    }
    let s = v.sqrt();
    let (a, b) = ((c - mu) / s, (-c - mu) / s);
    let (pa, pb) = (norm_cdf(a), norm_cdf(b));
    let val = -c * pb + c * (1.0 - pa) + mu * (pa - pb) + s * (norm_pdf(b) - norm_pdf(a));
    (val, pa - pb)
}

/// Assumed-density costate: the certainty-equivalent recursion with `clip` replaced by its
/// expectation under the uncertainty, seen from today, of future costates. A future costate moves
/// with revisions of the alpha it accumulates before the next trade; its sensitivity `D` follows
/// `D_k = 1 + rho * P(no trade) * D_{k+1}`, and `Var_0(alpha_k) = sd^2 (1 - rho^(2k))`.
pub fn adc_costate_at(curve: &AlphaCurve, rev: &Revision, k: &StockCost, w: f64) -> f64 {
    let sign = if w > 0.0 { 1.0 } else if w < 0.0 { -1.0 } else { 0.0 };
    let base = carry(w, k);
    let mut psi = base - k.c * sign;
    let mut sens = 0.0f64;
    for seg in (0..curve.n).rev() {
        let start = if seg == 0 { 0 } else { curve.end[seg - 1] };
        let (rate, sd, rho) = (curve.rate[seg], rev.sd[seg], rev.rho[seg]);
        for day in (start + 1..=curve.end[seg]).rev() {
            let var_alpha = sd * sd * (1.0 - rho.powi(2 * day as i32)).max(0.0);
            let (ev, p_hold) = smooth_clip(psi, sens * sens * var_alpha, k.c);
            psi = rate + base + ev;
            sens = 1.0 + rho * p_hold * sens;
        }
    }
    psi
}

fn bisect_band(f: impl Fn(f64) -> f64, c: f64, lim: f64) -> (f64, f64) {
    let root = |target: f64| -> f64 {
        let (mut lo, mut hi) = (-lim, lim);
        if f(lo) <= target {
            return lo;
        }
        if f(hi) >= target {
            return hi;
        }
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if f(mid) > target { lo = mid } else { hi = mid }
        }
        0.5 * (lo + hi)
    };
    (root(c), root(-c))
}

/// Band under forecast uncertainty (see [`adc_costate_at`]).
pub fn adc_band(curve: &AlphaCurve, rev: &Revision, k: &StockCost, lim: f64) -> (f64, f64) {
    bisect_band(|w| adc_costate_at(curve, rev, k, w), k.c, lim)
}

/// Per-stock coefficients for the cross-sectional QP, in per-day flow units.
#[derive(Clone, Copy, Debug)]
pub struct QpStock {
    /// Linear term; the solver's short branch sees `mu + bor`.
    pub mu: f64,
    /// Curvature.
    pub q: f64,
    /// Kink at zero (borrow plus the asymmetric future exit), per day.
    pub bor: f64,
    /// `1 / D`: the trade costs, paid once, amortized over the `D` days the position is held.
    pub cost_scale: f64,
}

/// Maps a stock's exact costate onto the solver's objective
/// `mu w - q w^2/2 + bor min(w, 0) - cost_scale (c |dw| + c32 |dw|^1.5)`.
///
/// `psi(s, w)` is the costate at post-trade weight `w` when a persistent flow `s` is added to every
/// forecast day. Constraint multipliers (neutrality, gross) and the factor-risk gradient are such
/// flows: they act on every day the position is held, so the exact response to them is
/// `s * D / slope`, where `D = d psi / d s` is the expected holding time. Dividing the costate by
/// `D` turns it into a per-day flow in the same units as those terms, which is also what GP does
/// with one global `H_eff` for every stock; here `D` is exact and per stock.
///
/// - The binding edge is known from `w_pre` (buying lands on `L`, selling on `U`). The flow
///   quadratic pins it exactly with cost `c / D` (`D` on the held side). Its slope is the harmonic
///   mean of the one-sided flow slopes `|psi'| / D`, so a multiplier of either sign moves the trade
///   about as the exact problem would. Under certainty equivalence both equal `kappa`.
/// - `bor` carries the exact kink `psi(0-) - psi(0+)`. An edge on the kink reproduces `psi(0+)` and
///   `psi(0-)` themselves, so small multipliers leave the stock flat, as they should.
/// - Inside the band both edges are pinned, scaled by `D(w_pre)`.
pub fn qp_coefficients(psi: impl Fn(f64, f64) -> f64, l: f64, u: f64, w_pre: f64, k: &StockCost) -> QpStock {
    const EPS: f64 = 1e-6;
    const DS: f64 = 1e-8;
    let p = |w: f64| psi(0.0, w);
    let hold = |w: f64| ((psi(DS, w) - psi(-DS, w)) / (2.0 * DS)).max(1.0);
    let jump = (p(-1e-12) - p(1e-12)).max(0.0);
    let short_side = |x: f64| if x < 0.0 { jump } else { 0.0 };
    let flow_slope = |a: f64, b: f64| ((p(a) - p(b)) / (b - a)).max(k.kappa) / hold(0.5 * (a + b));
    let harmonic = |x: f64, y: f64| 2.0 / (1.0 / x + 1.0 / y);
    // Pin `psi(x) = target`; `inside` is +1 if the stock is held above `x` afterwards, -1 below.
    let pin = |x: f64, target: f64, inside: f64| -> QpStock {
        let on_kink = x.abs() < 2.0 * EPS;
        // One-sided evaluation points, moved off the kink when the edge sits on it.
        let (left, right) = if on_kink { (-EPS, EPS) } else { (x, x) };
        let q = harmonic(flow_slope(left - EPS, left), flow_slope(right, right + EPS));
        let m = 1.0 / hold(if inside > 0.0 { right + EPS } else { left - EPS });
        let mu = if on_kink { p(1e-12) * m } else { (target - short_side(x)) * m + q * x };
        QpStock { mu, q, bor: jump * m, cost_scale: m }
    };
    if w_pre < l {
        pin(l, k.c, 1.0)
    } else if w_pre > u {
        pin(u, -k.c, -1.0)
    } else {
        let m = 1.0 / hold(if w_pre == 0.0 { EPS } else { w_pre });
        let (mu, q) = if l < 0.0 && u > 0.0 {
            let q = ((2.0 * k.c - jump) / (u - l)).max(k.kappa);
            (q * u - k.c, q)
        } else {
            let q = (2.0 * k.c / (u - l).max(1e-12)).max(k.kappa);
            (0.5 * (l + u) * q - short_side(0.5 * (l + u)), q)
        };
        QpStock { mu: mu * m, q: q * m, bor: jump * m, cost_scale: m }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force finite-horizon DP on a weight grid: decisions `w_0..w_H`, day-`k+1` reward
    /// `f[k+1] w_k - kappa w_k^2/2 - b (-w_k)_+`, linear costs, forced liquidation after `H`.
    fn brute_force_policy(f: &[f64], k: &StockCost, grid: &[f64]) -> Vec<usize> {
        let g = grid.len();
        let h = f.len();
        let reward = |day: usize, w: f64| -> f64 {
            let fa = if day < h { f[day] } else { 0.0 };
            fa * w - 0.5 * k.kappa * w * w - k.borrow * (-w).max(0.0)
        };
        let mut v_next: Vec<f64> = grid.iter().map(|&w| -k.c * w.abs()).collect();
        let mut best0 = vec![0usize; g];
        for step in (0..=h).rev() {
            let q: Vec<f64> = (0..g).map(|i| reward(step, grid[i]) + v_next[i]).collect();
            let mut v = vec![f64::NEG_INFINITY; g];
            for p in 0..g {
                for i in 0..g {
                    let val = q[i] - k.c * (grid[i] - grid[p]).abs();
                    if val > v[p] {
                        v[p] = val;
                        if step == 0 {
                            best0[p] = i;
                        }
                    }
                }
            }
            v_next = v;
        }
        best0
    }

    fn expand(curve: &AlphaCurve) -> Vec<f64> {
        let mut f = Vec::new();
        for seg in 0..curve.n {
            let start = if seg == 0 { 0 } else { curve.end[seg - 1] };
            for _ in start..curve.end[seg] {
                f.push(curve.rate[seg]);
            }
        }
        f
    }

    #[test]
    fn band_matches_brute_force_dp() {
        let step = 2e-4;
        let grid: Vec<f64> = (0..=500).map(|i| -0.05 + i as f64 * step).collect();
        let cases = [
            ([Some(0.002), Some(0.005), None, None], 0.04, 4e-4, 0.0),
            ([Some(0.003), Some(0.001), Some(-0.002), None], 0.05, 3e-4, 2e-5),
            ([None, Some(-0.004), Some(-0.008), Some(-0.010)], 0.03, 5e-4, 6e-5),
            ([Some(-0.0015), Some(-0.004), None, None], 0.04, 3e-4, 1.2e-4),
            ([Some(0.0002), None, None, None], 0.05, 4e-4, 0.0),
        ];
        for (cum, kappa, c, borrow) in cases {
            let curve = AlphaCurve::from_cumulative(cum);
            let k = StockCost { kappa, c, borrow };
            let (l, u) = costate_band(&curve, &k, 0.05);
            let pol = brute_force_policy(&expand(&curve), &k, &grid);
            for (p, &w_pre) in grid.iter().enumerate() {
                if w_pre < l - 0.01 || w_pre > u + 0.01 {
                    continue;
                }
                let exact = w_pre.clamp(l, u);
                let dp = grid[pol[p]];
                assert!((exact - dp).abs() <= 1.5 * step, "cum={cum:?} w_pre={w_pre} band=[{l},{u}] dp={dp}");
            }
        }
    }

    #[test]
    fn zero_alpha_liquidates_and_persistence_tightens_band() {
        let k = StockCost { kappa: 0.04, c: 4e-4, borrow: 0.0 };
        let (l, u) = costate_band(&AlphaCurve::default(), &k, 1.0);
        assert!(l.abs() < 1e-9 && u.abs() < 1e-9);
        let short = AlphaCurve::from_cumulative([Some(0.005), None, None, None]);
        let long = AlphaCurve::from_cumulative([Some(0.005), Some(0.02), Some(0.06), Some(0.12)]);
        let (ls, us) = costate_band(&short, &k, 1.0);
        let (ll, ul) = costate_band(&long, &k, 1.0);
        assert!(ul - ll < us - ls, "persistent alpha should narrow the band: {ll},{ul} vs {ls},{us}");
        assert!(0.5 * (ll + ul) > 0.0);
    }

    /// Exact stationary stochastic DP for AR(1) alpha (Tauchen chain), costate per fixed `w`.
    fn stochastic_band_exact(rho: f64, sd: f64, a0: f64, k: &StockCost) -> (f64, f64) {
        let n = 61usize;
        let span = 5.0 * sd;
        let xs: Vec<f64> = (0..n).map(|i| -span + 2.0 * span * i as f64 / (n - 1) as f64).collect();
        let step = xs[1] - xs[0];
        let se = sd * (1.0 - rho * rho).sqrt();
        let mut p = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let z = |x: f64| norm_cdf((x - rho * xs[i]) / se);
                let up = if j == n - 1 { 1.0 } else { z(xs[j] + 0.5 * step) };
                let lo = if j == 0 { 0.0 } else { z(xs[j] - 0.5 * step) };
                p[i * n + j] = up - lo;
            }
        }
        let i0 = xs.iter().enumerate().min_by(|a, b| (a.1 - a0).abs().total_cmp(&(b.1 - a0).abs())).unwrap().0;
        let psi_at = |w: f64| -> f64 {
            let mut psi = vec![0.0f64; n];
            for _ in 0..20_000 {
                let clipped: Vec<f64> = psi.iter().map(|v| v.clamp(-k.c, k.c)).collect();
                let mut delta = 0.0f64;
                for i in 0..n {
                    let ev: f64 = (0..n).map(|j| p[i * n + j] * clipped[j]).sum();
                    let new = xs[i] + carry(w, k) + ev;
                    delta = delta.max((new - psi[i]).abs());
                    psi[i] = new;
                }
                if delta < 1e-14 {
                    break;
                }
            }
            psi[i0]
        };
        bisect_band(psi_at, k.c, 0.5)
    }

    #[test]
    fn adc_tracks_exact_stochastic_dp_and_widens_ce() {
        let k = StockCost { kappa: 20.0 * 0.02f64.powi(2) * 0.65, c: 4e-4, borrow: 0.0 };
        for (rho, sd, mult) in [(0.97, 2e-4, 1.0), (0.99, 1.5e-4, 1.0), (0.99, 1.5e-4, 2.0)] {
            let a0 = mult * sd;
            let (le, ue) = stochastic_band_exact(rho, sd, a0, &k);
            let ends = [1usize, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450, 600];
            let mut curve = AlphaCurve::default();
            let mut rev = Revision::default();
            let mut d0 = 0usize;
            for (i, &d1) in ends.iter().enumerate() {
                let mean: f64 = (d0..d1).map(|d| a0 * rho.powi(d as i32)).sum::<f64>() / (d1 - d0) as f64;
                curve.end[i] = d1;
                curve.rate[i] = mean;
                rev.sd[i] = sd;
                rev.rho[i] = rho;
                d0 = d1;
            }
            curve.n = ends.len();
            let (la, ua) = adc_band(&curve, &rev, &k, 0.5);
            let (lc, uc) = costate_band(&curve, &k, 0.5);
            let (we, wa, wc) = (ue - le, ua - la, uc - lc);
            assert!((wa / we - 1.0).abs() < 0.35, "rho={rho} a0={a0}: ADC width {wa} vs exact {we}");
            assert!(wa > wc, "ADC should widen the CE band: {wa} vs {wc}");
            assert!((0.5 * (la + ua) - 0.5 * (le + ue)).abs() < 0.25 * we + 2e-3, "centre drift");
        }
    }

    /// Exact maximiser of the concave scalar QP objective used by `solve_exact_soft_factor_cost_qp`.
    fn scalar_qp(mu: f64, q: f64, bor: f64, c: f64, w_pre: f64) -> f64 {
        let obj = |w: f64| mu * w - 0.5 * q * w * w + bor * w.min(0.0) - c * (w - w_pre).abs();
        let cands = [w_pre, 0.0, (mu - c) / q, (mu + c) / q, (mu + bor - c) / q, (mu + bor + c) / q];
        cands.into_iter().fold(w_pre, |best, w| if obj(w) > obj(best) + 1e-15 { w } else { best })
    }

    #[test]
    fn qp_coefficients_reproduce_band_and_persistent_multiplier_response() {
        let cases = [
            ([Some(0.004), Some(0.012), Some(0.02), None], 0.04, 4e-4, 0.0),
            ([Some(-0.003), Some(-0.008), None, None], 0.05, 3e-4, 6e-5),
            ([Some(0.0005), Some(-0.001), None, None], 0.03, 5e-4, 1.2e-4),
            ([Some(0.0001), None, None, None], 0.05, 4e-4, 2e-5),
        ];
        for (cum, kappa, c, borrow) in cases {
            let k = StockCost { kappa, c, borrow };
            let curve = AlphaCurve::from_cumulative(cum);
            let psi = |s: f64, w: f64| costate_at(&curve.shifted(s), &k, w);
            let (l, u) = costate_band(&curve, &k, 0.5);
            for w_pre in [l - 0.05, l - 1e-3, 0.5 * (l + u), u + 1e-3, u + 0.05, -0.02, 0.0, 0.02] {
                let st = qp_coefficients(psi, l, u, w_pre, &k);
                let cq = c * st.cost_scale;
                let got = scalar_qp(st.mu, st.q, st.bor, cq, w_pre);
                assert!((got - w_pre.clamp(l, u)).abs() < 1e-8, "cum={cum:?} w_pre={w_pre} band=[{l},{u}] got={got}");
                if w_pre > l - 1e-3 && w_pre < u + 1e-3 {
                    continue; // holding, or too close to an edge for the shift to land a trade
                }
                // A persistent flow `s` (constraint multiplier, factor gradient) must move the trade by
                // an amount between the exact responses to `+s` and `-s`.
                let (target, edge) = if w_pre < l { (c, l) } else { (-c, u) };
                let respond = |s: f64| {
                    let (mut lo, mut hi) = (-0.5, 0.5);
                    for _ in 0..80 {
                        let mid = 0.5 * (lo + hi);
                        if psi(s, mid) > target { lo = mid } else { hi = mid }
                    }
                    let exact = 0.5 * (lo + hi);
                    ((exact - edge).abs(), (scalar_qp(st.mu + s, st.q, st.bor, cq, w_pre) - edge).abs())
                };
                let ((e_up, r_up), (e_dn, r_dn)) = (respond(2e-6), respond(-2e-6));
                let (lo, hi) = (e_up.min(e_dn), e_up.max(e_dn));
                for r in [r_up, r_dn] {
                    assert!(r >= 0.9 * lo - 1e-7 && r <= 1.1 * hi + 1e-7,
                        "cum={cum:?} w_pre={w_pre} response {r} outside exact [{lo}, {hi}] at edge {edge}");
                }
            }
        }
    }

    #[test]
    fn certainty_equivalent_flow_stiffness_is_daily_risk() {
        // Under certainty equivalence `psi' = -kappa D`, so per-day flow stiffness is exactly kappa:
        // the costate controller differs from GP only in where each stock's edges sit and in the
        // exact holding time over which its costs are amortized.
        let k = StockCost { kappa: 0.04, c: 4e-4, borrow: 0.0 };
        let curve = AlphaCurve::from_cumulative([Some(0.004), Some(0.012), Some(0.02), Some(0.03)]);
        let psi = |s: f64, w: f64| costate_at(&curve.shifted(s), &k, w);
        let (l, u) = costate_band(&curve, &k, 0.5);
        let st = qp_coefficients(psi, l, u, l - 0.02, &k);
        assert!((st.q / k.kappa - 1.0).abs() < 1e-3, "flow q/kappa = {}", st.q / k.kappa);
        assert!(st.cost_scale < 0.2, "holding time should be many days, got D = {}", 1.0 / st.cost_scale);
    }

    #[test]
    fn revision_model_recovers_ar1_from_forward_dispersion() {
        let (sd0, phi) = (0.3f64, 0.97f64);
        let ends = [5usize, 20, 60, 120];
        let mids = [3.0, 13.0, 40.5, 90.5];
        let sd_fwd: Vec<f64> = mids.iter().map(|&k: &f64| sd0 * phi.powf(k)).collect();
        let rev = Revision::from_forward_dispersion(&ends, &sd_fwd, 0.9);
        assert!((rev.rho[0] - phi).abs() < 1e-9 && (rev.rho[3] - phi).abs() < 1e-9, "{:?}", rev.rho);
        assert!((rev.sd[2] - sd0).abs() < 1e-9, "{:?}", rev.sd);
        let single = Revision::from_forward_dispersion(&ends[..1], &sd_fwd[..1], 0.9);
        assert!((single.rho[0] - 0.9).abs() < 1e-12);
    }
}
