//! Learned decision layers on logged forecasts (`docs/costate_control.md`, Stage C).
//!
//! The market is exogenous to our trades, so any policy can be scored on logged forecasts and
//! realized returns without rollouts, and every holding `w` is a valid state on every logged day.
//! Two learners exploit that:
//!
//! - [`CostateNet`]: the costate Bellman equation fitted on actual forecast transitions (Bellman
//!   SSL). Targets are tomorrow's forecasts, not realized returns, so the fit learns how forecasts
//!   really evolve (the defect of the analytic CE/ADC controllers) at revision-noise, not
//!   return-noise, precision.
//! - [`BandNet`]: bands trained end to end on realized net P&L through [`clamp_scan`], the
//!   associative scan of band-policy maps `w -> clip(a w, lo, hi)`.

use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use tch::{nn, nn::Module, nn::OptimizerConfig, Device, Kind, Tensor};

/// Interpretable per-stock decision inputs every panel carries first (`ntp_mtp::build_learn_panel`).
pub const BASE_FEAT: usize = 13;
/// Raw daily-rate signals after the interpretable inputs, in percent of the stock's volatility: the
/// four L2 MTP horizons' demeaned scores as per-day rates, the L2 next-day head's demeaned mean, and
/// the five Stage L3 factor-residual path heads as per-day rates (0 without them).
pub const RATE_FEAT: usize = 10;
/// First column of the Stage L3 heads within a panel row.
pub const L3_COL: usize = BASE_FEAT + 5;
/// First column of the 64-bin distributional & L1-directional features within a panel row.
pub const DIST_COL: usize = BASE_FEAT + RATE_FEAT;
/// Distributional & regime features: `[log_std_z, skew_z, down_tail, up_tail, var_rel, cs_alpha_disp, l1_mu_1d, l1_mu_5d]`.
pub const DIST_FEAT: usize = 8;
/// Weight grid on which the costate is represented.
pub const GRID: usize = 121;
pub const W_MAX: f64 = 0.03;
const CENTER: usize = GRID / 2;
/// Output scale: the networks predict `psi / (sigma * PSI_UNIT)`, an O(1) quantity.
const PSI_UNIT: f64 = 0.1;

pub fn grid_step() -> f64 {
    2.0 * W_MAX / (GRID - 1) as f64
}

pub fn grid_w(k: usize) -> f64 {
    -W_MAX + k as f64 * grid_step()
}

/// Dense stock-day panel over consecutive trading days, row-major `[T, N]`, built from the same
/// per-stock inputs the evaluator uses (`ntp_mtp::build_learn_panel`).
pub struct LearnPanel {
    pub t: usize,
    pub n: usize,
    pub elig: Vec<bool>,
    /// Columns per stock-day: the [`BASE_FEAT`] interpretable inputs, then any backbone latents.
    pub n_feat: usize,
    /// `[T * N * n_feat]`.
    pub feats: Vec<f32>,
    pub sigma: Vec<f32>,
    /// Daily idiosyncratic risk curvature `gamma * D_idio`.
    pub kappa: Vec<f32>,
    /// Linear trade cost (half-spread + commission).
    pub cost: Vec<f32>,
    /// Short borrow per day.
    pub borrow: Vec<f32>,
    /// Front-segment daily rate of the calibrated term structure (diagnostic).
    pub alpha1: Vec<f32>,
    /// GP's expected return for the next day: the alpha every controller competes on.
    pub gp_alpha: Vec<f32>,
    /// Bellman reward, the expected next-day return the costate integrates. Defaults to `gp_alpha`;
    /// the latent costate replaces it with a forecast head on the backbone state ([`ConsistentHead`]).
    pub reward: Vec<f32>,
    /// Coefficient of the 3/2-power impact cost `c32 |dw|^1.5`, the evaluator's `impact_coef`.
    pub c32: Vec<f32>,
    /// GP's shared horizon scale `H_eff`: GP amortizes each trade's cost over it.
    pub gp_scale: f32,
    /// The solver's per-name weight cap.
    pub w_cap: f32,
    /// Realized return from `t` to `t + 1` net of the day's risk-model factors (dollar, beta and the
    /// PCA factors the solver neutralizes): `r - F F^T r` over eligible stocks, 0 if missing. The
    /// solver's portfolio is near factor-neutral, so this is the return its positions actually earn.
    pub ret_res: Vec<f32>,
    /// Realized simple return from day `t` to `t + 1` (NaN if missing).
    pub ret: Vec<f32>,
    /// Coupling flows of the portfolio solver on each stock-day in costate units, for a long and for a
    /// short holding: `F_j' nu + lam_g sign w` from the multipliers of the coupled controller's one-day
    /// solve along a rollout of the deployed policy (0 = the stock's own problem). That day's decision
    /// is the stock's trade against `psi(w) - flow(sign w)`; the costate carries every later day's
    /// coupling through the Bellman recursion (see [`train_costate`]).
    pub shadow_long: Vec<f32>,
    pub shadow_short: Vec<f32>,
}

impl LearnPanel {
    /// Overnight drift of a held weight from `t` to `t + 1`, `1 + r`. The evaluator divides by
    /// `1 + r_port`, which is about 1 for this near-dollar-neutral book.
    fn drift(&self, t: usize, j: usize) -> Option<f32> {
        let r = self.ret[t * self.n + j];
        r.is_finite().then_some(1.0 + r)
    }
}

struct PanelTensors {
    feats: Tensor,
    /// Bellman reward: the panel's expected next-day return.
    reward: Tensor,
    sigma: Tensor,
    kappa: Tensor,
    cost: Tensor,
    c32: Tensor,
    borrow: Tensor,
    shadow_long: Tensor,
    shadow_short: Tensor,
    /// Drift to the next day, and whether the stock is still eligible there.
    drift: Tensor,
    next_ok: Tensor,
    /// Successor state of each flat index (the same stock on the next day; 0 where there is none).
    next: Tensor,
    /// Flat indices `t * N + j` with a successor day.
    starts: Vec<i64>,
    /// The solver's per-name weight cap.
    w_cap: f64,
}

impl PanelTensors {
    fn new(p: &LearnPanel, dev: Device) -> Self {
        let (t_len, n) = (p.t, p.n);
        let mut drift = vec![1.0f32; t_len * n];
        let mut next_ok = vec![false; t_len * n];
        let mut next = vec![0i64; t_len * n];
        let mut starts = Vec::new();
        for t in 0..t_len {
            for j in 0..n {
                let i = t * n + j;
                if !p.elig[i] || t + 1 >= t_len {
                    continue;
                }
                starts.push(i as i64);
                next[i] = (i + n) as i64;
                if let Some(g) = p.drift(t, j) {
                    drift[i] = g;
                    next_ok[i] = p.elig[i + n];
                }
            }
        }
        let f = |v: &[f32]| Tensor::from_slice(v).to_device(dev);
        PanelTensors {
            feats: Tensor::from_slice(&p.feats).reshape([(t_len * n) as i64, p.n_feat as i64]).to_device(dev),
            sigma: f(&p.sigma),
            kappa: f(&p.kappa),
            cost: f(&p.cost),
            c32: f(&p.c32),
            borrow: f(&p.borrow),
            shadow_long: f(&p.shadow_long),
            shadow_short: f(&p.shadow_short),
            reward: f(&p.reward),
            drift: f(&drift),
            next_ok: Tensor::from_slice(&next_ok).to_device(dev),
            next: Tensor::from_slice(&next).to_device(dev),
            starts,
            w_cap: f64::from(p.w_cap),
        }
    }
}

/// Pooled Pearson correlation of a per-stock-day signal with realized factor-residual returns.
pub fn pooled_ic(p: &LearnPanel, signal: impl Fn(usize) -> f64) -> f64 {
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut m) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in (0..p.t * p.n).filter(|&i| p.elig[i] && p.ret[i].is_finite()) {
        let (x, y) = (signal(i), f64::from(p.ret_res[i]));
        sx += x;
        sy += y;
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
        m += 1.0;
    }
    let cov = sxy / m - sx * sy / (m * m);
    cov / ((sxx / m - (sx / m).powi(2)) * (syy / m - (sy / m).powi(2))).sqrt().max(1e-300)
}

/// Winsorization of the reward head's training target, `±REWARD_TARGET_CLIP sqrt(h)` in units of the
/// start day's volatility for an `h`-day path (targets only; never P&L).
const REWARD_TARGET_CLIP: f64 = 5.0;

/// Horizons (days) the consistent reward is fitted on: the L2 MTP horizons and the next day.
pub const CONSISTENT_HORIZONS: [usize; 5] = [1, 5, 20, 60, 120];

/// Whether a stock-day can be on a reward path: eligible, with a realized next-day return.
fn on_path(p: &LearnPanel, i: usize) -> bool {
    p.elig[i] && p.ret[i].is_finite()
}

/// The noise-split reward `m(x)`, fitted so the costate's own accounting holds at every horizon.
///
/// The costate integrates `m` along the path it will hold, so its value of a position at `t` is right
/// only if `E_t R_{t,h} = E_t sum_{k<h} m(x_{t+k})` at every horizon. The head is linear in the
/// decision state, `u = sigma x` (demeaned across each day's names), `m = u beta`, and is fitted on
/// exactly those moments: `E[u_t (R_{t,h} - sum_{k<h} u_{t+k} beta)] = 0`, everything in units of
/// `sigma_t`, pooled over `CONSISTENT_HORIZONS` with weight `1/h` (path noise grows like `h`).
///
/// This is instrumental variables with the start-day state as the instrument, not least squares on
/// the realized path: later states react to returns inside the path (a score that falls after a
/// positive shock), so `sum_k u_{t+k}` is correlated with the path's return noise and OLS on it is
/// biased. The start-day state is not, because each day's return surprise has mean zero given that
/// day's state, which contains the start day's. A path stopped when the stock leaves the universe (a
/// causal stopping time) keeps the moments valid; paths are truncated there rather than dropped,
/// which would select on survival.
///
/// One-day returns are mostly noise and partly transient (bounce, reversal). The multi-day moments
/// fit `m` to the drift that persists over the costate's holding horizon, the information GP's
/// per-horizon calibration uses. With `horizons = [1]` the instrument is the regressor and the fit is
/// the one-day ridge of Stage L1.
pub struct ConsistentHead {
    cols: Vec<usize>,
    beta: Vec<f64>,
    pub lambda: f64,
    /// Multiplies every prediction, as `alpha_shrink` multiplies GP's calibration slopes.
    pub shrink: f64,
}

/// Weighted path moments in standardized columns: `Z'WX` (`C x C`, row = instrument), `Z'Wy`, `sum W`.
struct PathMoments {
    zx: Vec<f64>,
    zy: Vec<f64>,
    w: f64,
}

impl PathMoments {
    fn zero(c: usize) -> Self {
        PathMoments { zx: vec![0.0; c * c], zy: vec![0.0; c], w: 0.0 }
    }

    fn add(mut self, o: Self) -> Self {
        self.zx.iter_mut().zip(&o.zx).for_each(|(a, b)| *a += b);
        self.zy.iter_mut().zip(&o.zy).for_each(|(a, b)| *a += b);
        self.w += o.w;
        self
    }

    /// Squared norm of the mean moment violation `Z'W(y - X b) / sum W` (`b` in standardized columns).
    fn violation(&self, b: &[f64]) -> f64 {
        let c = b.len();
        (0..c)
            .map(|i| {
                let g = self.zy[i] - (0..c).map(|j| self.zx[i * c + j] * b[j]).sum::<f64>();
                (g / self.w.max(1e-300)).powi(2)
            })
            .sum()
    }
}

/// Day means of `sigma * feats[cols]` over each day's eligible names, `[T * C]`.
fn day_means_u(p: &LearnPanel, cols: &[usize]) -> Vec<f64> {
    let c = cols.len();
    let mut out = vec![0.0f64; p.t * c];
    out.par_chunks_mut(c).enumerate().for_each(|(t, row)| {
        let mut cnt = 0.0f64;
        let base = t * p.n;
        for j in 0..p.n {
            let i = base + j;
            if !p.elig[i] {
                continue;
            }
            let (f, sg) = (&p.feats[i * p.n_feat..(i + 1) * p.n_feat], f64::from(p.sigma[i]));
            for (k, &col) in cols.iter().enumerate() {
                row[k] += sg * f64::from(f[col]);
            }
            cnt += 1.0;
        }
        if cnt > 0.0 {
            let inv = 1.0 / cnt;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    });
    out
}

/// Fast `O(T * N * C)` diagonal second-moment accumulator for 1-day designs (replaces computing
/// a full `C x C` outer product only to read its diagonal).
fn single_day_diag_moment(p: &LearnPanel, cols: &[usize]) -> (Vec<f64>, f64) {
    let c = cols.len();
    let dm = day_means_u(p, cols);
    (0..p.t)
        .into_par_iter()
        .map(|t| {
            let mut diag = vec![0.0f64; c];
            let mut w = 0.0f64;
            let dm_t = &dm[t * c..(t + 1) * c];
            let base = t * p.n;
            for j in 0..p.n {
                let i = base + j;
                if !on_path(p, i) {
                    continue;
                }
                let sg = f64::from(p.sigma[i]);
                let inv_sg = 1.0 / sg.max(1e-4);
                let f = &p.feats[i * p.n_feat..(i + 1) * p.n_feat];
                for (q, &col) in cols.iter().enumerate() {
                    let z = (sg * f64::from(f[col]) - dm_t[q]) * inv_sg;
                    diag[q] += z * z;
                }
                w += 1.0;
            }
            (diag, w)
        })
        .reduce(
            || (vec![0.0f64; c], 0.0f64),
            |(mut d1, w1), (d2, w2)| {
                for (a, b) in d1.iter_mut().zip(&d2) {
                    *a += b;
                }
                (d1, w1 + w2)
            },
        )
}

/// Path moments of one panel over `horizons` (see [`ConsistentHead`]), columns divided by `sd`.
///
/// Exploits the exact algebraic factorization `sum_{s,h} w_h z_s x_{s,h}' = Z' X_bar` where
/// `x_bar_s = sum_h w_h x_{s,h}`, cutting outer-product work by `|horizons|` and executing
/// `Z' X_bar` via FP64 BLAS/cuBLAS GEMM when `c > 16` (`< 1e-13` relative parity).
fn path_moments(p: &LearnPanel, cols: &[usize], horizons: &[usize], sd: &[f64]) -> PathMoments {
    let c = cols.len();
    let dm = day_means_u(p, cols);
    let inv_sd: Vec<f64> = sd.iter().map(|&s| 1.0 / s).collect();

    if c <= 16 {
        return (0..p.n)
            .into_par_iter()
            .map(|j| {
                let mut acc = PathMoments::zero(c);
                let (mut u_cum, mut y_cum) = (Vec::<f64>::new(), Vec::<f64>::new());
                let (mut z, mut x_bar) = (vec![0.0f64; c], vec![0.0f64; c]);
                let mut t = 0usize;
                while t < p.t {
                    if !on_path(p, t * p.n + j) {
                        t += 1;
                        continue;
                    }
                    let a = t;
                    while t < p.t && on_path(p, t * p.n + j) {
                        t += 1;
                    }
                    let b = t;
                    let len = b - a;
                    u_cum.clear();
                    y_cum.clear();
                    u_cum.resize((len + 1) * c, 0.0);
                    y_cum.resize(len + 1, 0.0);
                    for (k, tt) in (a..b).enumerate() {
                        let i = tt * p.n + j;
                        let (f, sg) = (&p.feats[i * p.n_feat..(i + 1) * p.n_feat], f64::from(p.sigma[i]));
                        let dm_t = &dm[tt * c..(tt + 1) * c];
                        for (q, &col) in cols.iter().enumerate() {
                            u_cum[(k + 1) * c + q] = u_cum[k * c + q] + sg * f64::from(f[col]) - dm_t[q];
                        }
                        y_cum[k + 1] = y_cum[k] + f64::from(p.ret_res[i]);
                    }
                    for s in 0..len {
                        let inv_sg0 = 1.0 / f64::from(p.sigma[(a + s) * p.n + j]).max(1e-4);
                        for q in 0..c {
                            z[q] = (u_cum[(s + 1) * c + q] - u_cum[s * c + q]) * inv_sg0 * inv_sd[q];
                        }
                        x_bar.fill(0.0);
                        let mut y_bar = 0.0f64;
                        let mut last_end = usize::MAX;
                        for &h in horizons {
                            let e = (s + h).min(len);
                            if e == last_end {
                                break;
                            }
                            last_end = e;
                            let hh = (e - s) as f64;
                            let w = 1.0 / hh;
                            let w_sg = w * inv_sg0;
                            for q in 0..c {
                                x_bar[q] += w_sg * (u_cum[e * c + q] - u_cum[s * c + q]);
                            }
                            let lim = REWARD_TARGET_CLIP * hh.sqrt();
                            let y = ((y_cum[e] - y_cum[s]) * inv_sg0).clamp(-lim, lim);
                            y_bar += w * y;
                            acc.w += w;
                        }
                        for q in 0..c {
                            x_bar[q] *= inv_sd[q];
                        }
                        for q in 0..c {
                            let zq = z[q];
                            acc.zy[q] += zq * y_bar;
                            let row = &mut acc.zx[q * c..(q + 1) * c];
                            for r in 0..c {
                                row[r] += zq * x_bar[r];
                            }
                        }
                    }
                }
                acc
            })
            .reduce(|| PathMoments::zero(c), PathMoments::add);
    }

    // Large `c` (> 16): build stock-chunked `(Z, X_bar)` matrices in parallel on CPU, then
    // accumulate `Z' X_bar` via FP64 CPU BLAS GEMM (avoids PCIe transfer and 1.5 GB copy).
    let mut total_zx = vec![0.0f64; c * c];
    let mut total_zy = vec![0.0f64; c];
    let mut total_w = 0.0f64;

    for j_start in (0..p.n).step_by(256) {
        let j_end = (j_start + 256).min(p.n);
        let per_stock: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> = (j_start..j_end)
            .into_par_iter()
            .map(|j| {
                let mut z_rows = Vec::<f64>::new();
                let mut xb_rows = Vec::<f64>::new();
                let mut zy_loc = vec![0.0f64; c];
                let mut w_loc = 0.0f64;
                let (mut u_cum, mut y_cum) = (Vec::<f64>::new(), Vec::<f64>::new());
                let mut x_bar = vec![0.0f64; c];
                let mut t = 0usize;
                while t < p.t {
                    if !on_path(p, t * p.n + j) {
                        t += 1;
                        continue;
                    }
                    let a = t;
                    while t < p.t && on_path(p, t * p.n + j) {
                        t += 1;
                    }
                    let b = t;
                    let len = b - a;
                    u_cum.clear();
                    y_cum.clear();
                    u_cum.resize((len + 1) * c, 0.0);
                    y_cum.resize(len + 1, 0.0);
                    for (k, tt) in (a..b).enumerate() {
                        let i = tt * p.n + j;
                        let (f, sg) = (&p.feats[i * p.n_feat..(i + 1) * p.n_feat], f64::from(p.sigma[i]));
                        let dm_t = &dm[tt * c..(tt + 1) * c];
                        for (q, &col) in cols.iter().enumerate() {
                            u_cum[(k + 1) * c + q] = u_cum[k * c + q] + sg * f64::from(f[col]) - dm_t[q];
                        }
                        y_cum[k + 1] = y_cum[k] + f64::from(p.ret_res[i]);
                    }
                    let base_z = z_rows.len();
                    z_rows.resize(base_z + len * c, 0.0);
                    xb_rows.resize(base_z + len * c, 0.0);
                    for s in 0..len {
                        let inv_sg0 = 1.0 / f64::from(p.sigma[(a + s) * p.n + j]).max(1e-4);
                        let z_dst = &mut z_rows[base_z + s * c..base_z + (s + 1) * c];
                        let u_s = &u_cum[s * c..(s + 1) * c];
                        let u_s1 = &u_cum[(s + 1) * c..(s + 2) * c];
                        for q in 0..c {
                            z_dst[q] = (u_s1[q] - u_s[q]) * inv_sg0 * inv_sd[q];
                        }
                        x_bar.fill(0.0);
                        let mut y_bar = 0.0f64;
                        let mut last_end = usize::MAX;
                        for &h in horizons {
                            let e = (s + h).min(len);
                            if e == last_end {
                                break;
                            }
                            last_end = e;
                            let hh = (e - s) as f64;
                            let w = 1.0 / hh;
                            let w_sg = w * inv_sg0;
                            let u_e = &u_cum[e * c..(e + 1) * c];
                            for q in 0..c {
                                x_bar[q] += w_sg * (u_e[q] - u_s[q]);
                            }
                            let lim = REWARD_TARGET_CLIP * hh.sqrt();
                            let y = ((y_cum[e] - y_cum[s]) * inv_sg0).clamp(-lim, lim);
                            y_bar += w * y;
                            w_loc += w;
                        }
                        let xb_dst = &mut xb_rows[base_z + s * c..base_z + (s + 1) * c];
                        for q in 0..c {
                            xb_dst[q] = x_bar[q] * inv_sd[q];
                            zy_loc[q] += z_dst[q] * y_bar;
                        }
                    }
                }
                (z_rows, xb_rows, zy_loc, w_loc)
            })
            .collect();

        let n_rows: usize = per_stock.iter().map(|(z, _, _, _)| z.len() / c).sum();
        if n_rows == 0 {
            continue;
        }
        let mut z_flat = Vec::with_capacity(n_rows * c);
        let mut xb_flat = Vec::with_capacity(n_rows * c);
        for (zr, xbr, zy_l, wl) in per_stock {
            z_flat.extend_from_slice(&zr);
            xb_flat.extend_from_slice(&xbr);
            for q in 0..c {
                total_zy[q] += zy_l[q];
            }
            total_w += wl;
        }
        tch::no_grad(|| {
            let z_t = Tensor::from_slice(&z_flat).reshape([n_rows as i64, c as i64]);
            let xb_t = Tensor::from_slice(&xb_flat).reshape([n_rows as i64, c as i64]);
            let prod = z_t.transpose(0, 1).matmul(&xb_t);
            let prod_v: Vec<f64> = Vec::try_from(prod.reshape([-1])).unwrap();
            for (dst, src) in total_zx.iter_mut().zip(&prod_v) {
                *dst += *src;
            }
        });
    }
    PathMoments { zx: total_zx, zy: total_zy, w: total_w }
}

/// Computes BOTH multi-horizon (`horizons`) and 1-day (`&[1]`) path moments over `cols` in ONE
/// single pass over `p`, sharing `u_cum`, `y_cum`, and the standardized `Z` matrix.
fn path_moments_mh_and_1d(
    p: &LearnPanel,
    cols: &[usize],
    horizons: &[usize],
    sd: &[f64],
) -> (PathMoments, PathMoments) {
    let c = cols.len();
    if c <= 16 {
        return (path_moments(p, cols, horizons, sd), path_moments(p, cols, &[1], sd));
    }
    let dm = day_means_u(p, cols);
    let inv_sd: Vec<f64> = sd.iter().map(|&s| 1.0 / s).collect();
    let mut zx_mh = vec![0.0f64; c * c];
    let mut zy_mh = vec![0.0f64; c];
    let mut w_mh = 0.0f64;
    let mut zx_1d = vec![0.0f64; c * c];
    let mut zy_1d = vec![0.0f64; c];
    let mut w_1d = 0.0f64;

    for j_start in (0..p.n).step_by(256) {
        let j_end = (j_start + 256).min(p.n);
        let per_stock: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, f64, Vec<f64>, f64)> = (j_start..j_end)
            .into_par_iter()
            .map(|j| {
                let mut z_rows = Vec::<f64>::new();
                let mut xb_rows = Vec::<f64>::new();
                let mut zy_m = vec![0.0f64; c];
                let mut zy_1 = vec![0.0f64; c];
                let (mut wm, mut w1) = (0.0f64, 0.0f64);
                let (mut u_cum, mut y_cum) = (Vec::<f64>::new(), Vec::<f64>::new());
                let mut x_bar = vec![0.0f64; c];
                let mut t = 0usize;
                while t < p.t {
                    if !on_path(p, t * p.n + j) {
                        t += 1;
                        continue;
                    }
                    let a = t;
                    while t < p.t && on_path(p, t * p.n + j) {
                        t += 1;
                    }
                    let b = t;
                    let len = b - a;
                    u_cum.clear();
                    y_cum.clear();
                    u_cum.resize((len + 1) * c, 0.0);
                    y_cum.resize(len + 1, 0.0);
                    for (k, tt) in (a..b).enumerate() {
                        let i = tt * p.n + j;
                        let (f, sg) = (&p.feats[i * p.n_feat..(i + 1) * p.n_feat], f64::from(p.sigma[i]));
                        let dm_t = &dm[tt * c..(tt + 1) * c];
                        for (q, &col) in cols.iter().enumerate() {
                            u_cum[(k + 1) * c + q] = u_cum[k * c + q] + sg * f64::from(f[col]) - dm_t[q];
                        }
                        y_cum[k + 1] = y_cum[k] + f64::from(p.ret_res[i]);
                    }
                    let base_z = z_rows.len();
                    z_rows.resize(base_z + len * c, 0.0);
                    xb_rows.resize(base_z + len * c, 0.0);
                    for s in 0..len {
                        let inv_sg0 = 1.0 / f64::from(p.sigma[(a + s) * p.n + j]).max(1e-4);
                        let z_dst = &mut z_rows[base_z + s * c..base_z + (s + 1) * c];
                        let u_s = &u_cum[s * c..(s + 1) * c];
                        let u_s1 = &u_cum[(s + 1) * c..(s + 2) * c];
                        let y1 = ((y_cum[s + 1] - y_cum[s]) * inv_sg0)
                            .clamp(-REWARD_TARGET_CLIP, REWARD_TARGET_CLIP);
                        w1 += 1.0;
                        for q in 0..c {
                            let zq = (u_s1[q] - u_s[q]) * inv_sg0 * inv_sd[q];
                            z_dst[q] = zq;
                            zy_1[q] += zq * y1;
                        }
                        x_bar.fill(0.0);
                        let mut y_bar = 0.0f64;
                        let mut last_end = usize::MAX;
                        for &h in horizons {
                            let e = (s + h).min(len);
                            if e == last_end {
                                break;
                            }
                            last_end = e;
                            let hh = (e - s) as f64;
                            let w = 1.0 / hh;
                            let w_sg = w * inv_sg0;
                            let u_e = &u_cum[e * c..(e + 1) * c];
                            for q in 0..c {
                                x_bar[q] += w_sg * (u_e[q] - u_s[q]);
                            }
                            let lim = REWARD_TARGET_CLIP * hh.sqrt();
                            let y = ((y_cum[e] - y_cum[s]) * inv_sg0).clamp(-lim, lim);
                            y_bar += w * y;
                            wm += w;
                        }
                        let xb_dst = &mut xb_rows[base_z + s * c..base_z + (s + 1) * c];
                        for q in 0..c {
                            xb_dst[q] = x_bar[q] * inv_sd[q];
                            zy_m[q] += z_dst[q] * y_bar;
                        }
                    }
                }
                (z_rows, xb_rows, zy_m, wm, zy_1, w1)
            })
            .collect();

        let n_rows: usize = per_stock.iter().map(|(z, _, _, _, _, _)| z.len() / c).sum();
        if n_rows == 0 {
            continue;
        }
        let mut z_flat = Vec::with_capacity(n_rows * c);
        let mut xb_flat = Vec::with_capacity(n_rows * c);
        for (zr, xbr, zym, wm, zy1, w1) in per_stock {
            z_flat.extend_from_slice(&zr);
            xb_flat.extend_from_slice(&xbr);
            for q in 0..c {
                zy_mh[q] += zym[q];
                zy_1d[q] += zy1[q];
            }
            w_mh += wm;
            w_1d += w1;
        }
        tch::no_grad(|| {
            let z_t = Tensor::from_slice(&z_flat).reshape([n_rows as i64, c as i64]);
            let xb_t = Tensor::from_slice(&xb_flat).reshape([n_rows as i64, c as i64]);
            let z_tr = z_t.transpose(0, 1);
            let prod_mh: Vec<f64> = Vec::try_from(z_tr.matmul(&xb_t).reshape([-1])).unwrap();
            let prod_1d: Vec<f64> = Vec::try_from(z_tr.matmul(&z_t).reshape([-1])).unwrap();
            for (dst, src) in zx_mh.iter_mut().zip(&prod_mh) {
                *dst += *src;
            }
            for (dst, src) in zx_1d.iter_mut().zip(&prod_1d) {
                *dst += *src;
            }
        });
    }
    (
        PathMoments { zx: zx_mh, zy: zy_mh, w: w_mh },
        PathMoments { zx: zx_1d, zy: zy_1d, w: w_1d },
    )
}

/// Shared exact moment cache over a superset of columns `all_cols`, allowing all column-subset
/// multi-horizon heads AND 1-day heads to be fitted via submatrix slices in microseconds from ONE
/// single panel pass (exact mathematical parity with individual [`ConsistentHead::fit`] calls).
pub struct ConsistentCache {
    all_cols: Vec<usize>,
    sd: Vec<f64>,
    tr_mh: PathMoments,
    va_mh: PathMoments,
    tr_1d: PathMoments,
    va_1d: PathMoments,
}

impl ConsistentCache {
    pub fn new(train: &[&LearnPanel], val: &LearnPanel, all_cols: &[usize], horizons: &[usize]) -> Self {
        let c = all_cols.len();
        let (diag, w1) = train
            .iter()
            .map(|p| single_day_diag_moment(p, all_cols))
            .reduce(|(mut d1, wa), (d2, wb)| {
                for (a, b) in d1.iter_mut().zip(&d2) {
                    *a += b;
                }
                (d1, wa + wb)
            })
            .expect("panels");
        let sd: Vec<f64> = (0..c).map(|q| (diag[q] / w1.max(1e-300)).sqrt().max(1e-8)).collect();
        let (tr_mh, tr_1d) = train
            .iter()
            .map(|p| path_moments_mh_and_1d(p, all_cols, horizons, &sd))
            .reduce(|(m1, d1), (m2, d2)| (m1.add(m2), d1.add(d2)))
            .expect("panels");
        let (va_mh, va_1d) = path_moments_mh_and_1d(val, all_cols, horizons, &sd);
        Self { all_cols: all_cols.to_vec(), sd, tr_mh, va_mh, tr_1d, va_1d }
    }

    pub fn fit_subset(
        &self,
        cols: &[usize],
        one_day: bool,
        lambdas: &[f64],
        shrink: f64,
    ) -> ConsistentHead {
        let c_all = self.all_cols.len();
        let pos: Vec<usize> = cols
            .iter()
            .map(|&col| {
                self.all_cols
                    .iter()
                    .position(|&x| x == col)
                    .expect("subset column must belong to ConsistentCache::all_cols")
            })
            .collect();
        let c = cols.len();
        let (tr_src, va_src) = if one_day { (&self.tr_1d, &self.va_1d) } else { (&self.tr_mh, &self.va_mh) };
        let slice_pm = |src: &PathMoments| -> PathMoments {
            let mut zx = vec![0.0f64; c * c];
            let mut zy = vec![0.0f64; c];
            for a in 0..c {
                let pa = pos[a];
                zy[a] = src.zy[pa];
                for b in 0..c {
                    zx[a * c + b] = src.zx[pa * c_all + pos[b]];
                }
            }
            PathMoments { zx, zy, w: src.w }
        };
        let mut tr = slice_pm(tr_src);
        let va = slice_pm(va_src);
        let sd: Vec<f64> = pos.iter().map(|&p| self.sd[p]).collect();
        let wn = tr.w.max(1e-300);
        tr.zx.iter_mut().for_each(|v| *v /= wn);
        tr.zy.iter_mut().for_each(|v| *v /= wn);
        let mut best: Option<(f64, f64, Vec<f64>)> = None;
        for &lam in lambdas {
            let mut a = tr.zx.clone();
            (0..c).for_each(|k| a[k * c + k] += lam);
            let b_std = lin_solve(&a, &tr.zy, c);
            let viol = va.violation(&b_std);
            if best.as_ref().is_none_or(|(v, _, _)| viol < *v) {
                best = Some((viol, lam, b_std));
            }
        }
        let (_, lambda, b_std) = best.expect("ridge grid is non-empty");
        let beta: Vec<f64> = b_std.iter().zip(&sd).map(|(b, s)| b / s).collect();
        ConsistentHead { cols: cols.to_vec(), beta, lambda, shrink }
    }
}

/// Solves `A b = r` for a square `A` (`c x c`, row-major) by Gaussian elimination with partial pivoting.
fn lin_solve(a: &[f64], r: &[f64], c: usize) -> Vec<f64> {
    let mut m: Vec<f64> = a.to_vec();
    let mut b = r.to_vec();
    for col in 0..c {
        let piv = (col..c).max_by(|&i, &j| m[i * c + col].abs().total_cmp(&m[j * c + col].abs())).unwrap_or(col);
        if piv != col {
            for k in 0..c {
                m.swap(col * c + k, piv * c + k);
            }
            b.swap(col, piv);
        }
        let d = m[col * c + col];
        let d = if d.abs() < 1e-12 { 1e-12f64.copysign(d) } else { d };
        for row in col + 1..c {
            let f = m[row * c + col] / d;
            if f != 0.0 {
                for k in col..c {
                    m[row * c + k] -= f * m[col * c + k];
                }
                b[row] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0f64; c];
    for row in (0..c).rev() {
        let s: f64 = (row + 1..c).map(|k| m[row * c + k] * x[k]).sum();
        let d = m[row * c + row];
        x[row] = (b[row] - s) / if d.abs() < 1e-12 { 1e-12f64.copysign(d) } else { d };
    }
    x
}

impl ConsistentHead {
    /// Ridge strengths for heads on many columns, relative to the weighted second moments of
    /// standardized columns. The grid includes 0 (no penalty).
    pub const LAMBDAS: [f64; 13] = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0];

    /// Fits `beta` on the training panels by pooled instrumental variables, `(Z'WX + lambda I) b =
    /// Z'Wy`; among `lambdas`, the one whose `b` best satisfies the same moments on `val` (the
    /// walk-forward purge gap, whose paths end before the evaluation year).
    pub fn fit(
        train: &[&LearnPanel],
        val: &LearnPanel,
        cols: &[usize],
        horizons: &[usize],
        lambdas: &[f64],
        shrink: f64,
    ) -> Self {
        let c = cols.len();
        // Column scales from single-day designs `sigma x / sigma`, so the penalty is isotropic.
        let (diag, w1) = train
            .iter()
            .map(|p| single_day_diag_moment(p, cols))
            .reduce(|(mut d1, wa), (d2, wb)| {
                for (a, b) in d1.iter_mut().zip(&d2) {
                    *a += b;
                }
                (d1, wa + wb)
            })
            .expect("panels");
        let sd: Vec<f64> = (0..c).map(|q| (diag[q] / w1.max(1e-300)).sqrt().max(1e-8)).collect();
        let mut tr = train.iter().map(|p| path_moments(p, cols, horizons, &sd)).reduce(PathMoments::add).expect("panels");
        let va = path_moments(val, cols, horizons, &sd);
        let wn = tr.w.max(1e-300);
        tr.zx.iter_mut().for_each(|v| *v /= wn);
        tr.zy.iter_mut().for_each(|v| *v /= wn);
        let mut best: Option<(f64, f64, Vec<f64>)> = None;
        for &lam in lambdas {
            let mut a = tr.zx.clone();
            (0..c).for_each(|k| a[k * c + k] += lam);
            let b_std = lin_solve(&a, &tr.zy, c);
            let viol = va.violation(&b_std);
            if best.as_ref().is_none_or(|(v, _, _)| viol < *v) {
                best = Some((viol, lam, b_std));
            }
        }
        let (_, lambda, b_std) = best.expect("ridge grid is non-empty");
        let beta: Vec<f64> = b_std.iter().zip(&sd).map(|(b, s)| b / s).collect();
        ConsistentHead { cols: cols.to_vec(), beta, lambda, shrink }
    }

    pub fn with_shrink(self, shrink: f64) -> Self {
        ConsistentHead { shrink, ..self }
    }

    /// Unshrunk coefficients on `sigma * feats[cols]`.
    pub fn beta(&self) -> &[f64] {
        &self.beta
    }

    /// `m = shrink * sigma x beta` per stock-day, demeaned across each day's eligible names (0 elsewhere).
    pub fn predict(&self, p: &LearnPanel) -> Vec<f32> {
        let mut out = vec![0.0f32; p.t * p.n];
        let n = p.n;
        let nf = p.n_feat;
        out.par_chunks_mut(n).enumerate().for_each(|(t, row_out)| {
            let base = t * n;
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            let mut vals = Vec::<(usize, f64)>::with_capacity(512);
            for j in 0..n {
                let i = base + j;
                if !p.elig[i] {
                    continue;
                }
                let f = &p.feats[i * nf..(i + 1) * nf];
                let mut xb = 0.0f64;
                for (&k, &b) in self.cols.iter().zip(&self.beta) {
                    xb += f64::from(f[k]) * b;
                }
                let zi = f64::from(p.sigma[i]) * xb;
                sum += zi;
                cnt += 1;
                vals.push((j, zi));
            }
            if cnt == 0 {
                return;
            }
            let zm = sum / cnt as f64;
            for (j, zi) in vals {
                row_out[j] = (self.shrink * (zi - zm)) as f32;
            }
        });
        out
    }
}

/// Forecast diagnostics of a per-stock-day signal `m` (return units) at horizon `h` over full
/// `h`-day paths: `(IC, slope)`, the pooled correlation of `m_t` with the factor-residual return over
/// `t..t+h`, and `sum m_t R_{t,h} / sum m_t sum_{k<h} m_{t+k}`, the instrumental-variables slope of
/// the realized return on the signal's own cumulative path forecast with `m_t` as instrument (1 when
/// the signal is calibrated and horizon-consistent; immune to later forecasts reacting to returns).
pub fn horizon_diag(p: &LearnPanel, m: &[f32], h: usize) -> (f64, f64) {
    let n = p.n;
    let max_s = p.t.saturating_sub(h);
    if h == 0 || max_s == 0 {
        return (f64::NAN, f64::NAN);
    }
    let a = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut acc = [0.0f64; 8]; // 0..7 moments + 7 = cnt
            let (mut m_cum, mut y_cum) = (Vec::<f64>::new(), Vec::<f64>::new());
            let mut t = 0usize;
            while t < p.t {
                if !on_path(p, t * n + j) {
                    t += 1;
                    continue;
                }
                let run_a = t;
                while t < p.t && on_path(p, t * n + j) {
                    t += 1;
                }
                let run_b = t;
                let len = run_b - run_a;
                if len < h || run_a >= max_s {
                    continue;
                }
                let s_end = (len + 1 - h).min(max_s - run_a);
                let pref_len = s_end - 1 + h;
                m_cum.clear();
                y_cum.clear();
                m_cum.resize(pref_len + 1, 0.0);
                y_cum.resize(pref_len + 1, 0.0);
                for k in 0..pref_len {
                    let i = (run_a + k) * n + j;
                    m_cum[k + 1] = m_cum[k] + f64::from(m[i]);
                    y_cum[k + 1] = y_cum[k] + f64::from(p.ret_res[i]);
                }
                for s in 0..s_end {
                    let cm = m_cum[s + h] - m_cum[s];
                    let y = y_cum[s + h] - y_cum[s];
                    let x = f64::from(m[(run_a + s) * n + j]);
                    acc[0] += x;
                    acc[1] += y;
                    acc[2] += x * x;
                    acc[3] += y * y;
                    acc[4] += x * y;
                    acc[5] += x * y;
                    acc[6] += x * cm;
                    acc[7] += 1.0;
                }
            }
            acc
        })
        .reduce(
            || [0.0f64; 8],
            |mut x, y| {
                for k in 0..8 {
                    x[k] += y[k];
                }
                x
            },
        );
    let cnt = a[7];
    let cov = a[4] / cnt - a[0] * a[1] / (cnt * cnt);
    let ic = cov / ((a[2] / cnt - (a[0] / cnt).powi(2)) * (a[3] / cnt - (a[1] / cnt).powi(2))).sqrt().max(1e-300);
    let slope = if a[6].abs() > 1e-300 { a[5] / a[6] } else { f64::NAN };
    (ic, slope)
}

/// Pooled correlation of a signal with itself `lag` days later for the same stock (both eligible):
/// the forecast persistence the costate's continuation learns from transitions.
pub fn persistence(p: &LearnPanel, m: &[f32], lag: usize) -> f64 {
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy, mut c) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..p.t.saturating_sub(lag) * p.n {
        let k = i + lag * p.n;
        if p.elig[i] && p.elig[k] {
            let (x, y) = (f64::from(m[i]), f64::from(m[k]));
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
            c += 1.0;
        }
    }
    let cov = sxy / c - sx * sy / (c * c);
    cov / ((sxx / c - (sx / c).powi(2)) * (syy / c - (sy / c).powi(2))).sqrt().max(1e-300)
}

/// Alpha-factor risk of a forecast `m` on a panel: `(mean slope, slope sd / mean, median q, median k)`.
///
/// If realized residual returns are `r = b_t m + e` with a day-level slope `b_t` (mean `b`, variance
/// `s^2` beyond sampling noise), the one-period mean-variance book is `w = D^{-1} m b / (gamma (1 +
/// (s/b)^2 q_t))` with `q_t = sum_j (b m_j)^2 / D_j`: forecast uncertainty that is common across names
/// scales the whole book by `k_t = 1 / (1 + (s/b)^2 q_t)`, independently of `gamma`. A `k` near 1
/// means a calibrated `m` needs no further uncertainty shrinkage; a `k` that varies over days is a
/// time-varying de-leveraging a fixed shrink cannot express.
pub fn alpha_factor_risk(p: &LearnPanel, m: &[f32]) -> (f64, f64, f64, f64) {
    let mut days: Vec<(f64, f64, f64, f64)> = Vec::new(); // (b_t, sampling var, sum m^2 / D, n)
    for t in 0..p.t {
        let rows: Vec<usize> = (t * p.n..(t + 1) * p.n).filter(|&i| on_path(p, i)).collect();
        if rows.len() < 50 {
            continue;
        }
        let (mut smm, mut smr, mut q) = (0.0f64, 0.0f64, 0.0f64);
        for &i in &rows {
            let (mi, ri) = (f64::from(m[i]), f64::from(p.ret_res[i]));
            smm += mi * mi;
            smr += mi * ri;
            let sg = f64::from(p.sigma[i]);
            let d_idio = (f64::from(p.feats[i * p.n_feat + 12]) * sg * sg).max(1e-8);
            q += mi * mi / d_idio;
        }
        if smm <= 0.0 {
            continue;
        }
        let b = smr / smm;
        let sv: f64 = rows
            .iter()
            .map(|&i| {
                let (mi, e) = (f64::from(m[i]), f64::from(p.ret_res[i]) - b * f64::from(m[i]));
                mi * mi * e * e
            })
            .sum::<f64>()
            / (smm * smm);
        days.push((b, sv, q, rows.len() as f64));
    }
    if days.len() < 20 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let nd = days.len() as f64;
    let bm = days.iter().map(|d| d.0).sum::<f64>() / nd;
    let vb = days.iter().map(|d| (d.0 - bm).powi(2)).sum::<f64>() / (nd - 1.0);
    let s2 = (vb - days.iter().map(|d| d.1).sum::<f64>() / nd).max(0.0);
    let rel2 = s2 / (bm * bm).max(1e-300);
    let mut qs: Vec<f64> = days.iter().map(|d| bm * bm * d.2).collect();
    qs.sort_by(f64::total_cmp);
    let q_med = qs[qs.len() / 2];
    (bm, rel2.sqrt(), q_med, 1.0 / (1.0 + rel2 * q_med))
}

fn mlp(p: &nn::Path, n_in: i64, hidden: i64, out: i64) -> nn::Sequential {
    let cfg = nn::LinearConfig::default();
    nn::seq()
        .add(nn::linear(p / "l0", n_in, hidden, cfg))
        .add_fn(|x| x.gelu("none"))
        .add(nn::linear(p / "l1", hidden, hidden, cfg))
        .add_fn(|x| x.gelu("none"))
        .add(nn::linear(p / "out", hidden, out, cfg))
}

/// Linear interpolation of grid values `vals [B, GRID]` at weights `w [B, K]`, flat beyond the grid.
fn interp(vals: &Tensor, w: &Tensor) -> Tensor {
    let pos = ((w + W_MAX) / grid_step()).clamp(0.0, (GRID - 1) as f64);
    let lo = pos.floor().clamp(0.0, (GRID - 2) as f64);
    let frac = &pos - &lo;
    let lo = lo.to_kind(Kind::Int64);
    let hi = &lo + 1;
    let v_lo = vals.gather(1, &lo, false);
    let v_hi = vals.gather(1, &hi, false);
    &v_lo + (&v_hi - &v_lo) * frac
}

/// Costate `psi(x, w)` and expected holding time `D(x, w)` on the weight grid.
pub struct CostateNet {
    net: nn::Sequential,
    n_feat: usize,
    /// Input standardization `(mean, sd)` per column, fitted on the training panels and saved with
    /// the weights (latent columns have arbitrary scale).
    x_mean: Tensor,
    x_sd: Tensor,
}

impl CostateNet {
    pub fn new(p: &nn::Path, n_feat: usize, hidden: i64) -> Self {
        let n = n_feat as i64;
        CostateNet {
            net: mlp(p, n, hidden, (2 * GRID) as i64),
            n_feat,
            x_mean: p.zeros_no_train("x_mean", &[n]),
            x_sd: p.ones_no_train("x_sd", &[n]),
        }
    }

    pub fn n_feat(&self) -> usize {
        self.n_feat
    }

    /// `(psi, D)` from already-standardized inputs `x_norm = (x - x_mean) / x_sd`.
    fn forward_norm(&self, x_norm: &Tensor, sigma: &Tensor) -> (Tensor, Tensor) {
        let out = self.net.forward(x_norm);
        let level = out.narrow(1, 0, 1);
        // Decrements per grid step; the -2 offset starts the slope near kappa * D for typical names.
        let dec = (out.narrow(1, 1, (GRID - 1) as i64) - 2.0).softplus();
        let cum = Tensor::cat(&[dec.zeros_like().narrow(1, 0, 1), dec.cumsum(1, Kind::Float)], 1);
        let rel = cum.narrow(1, CENTER as i64, 1) - &cum;
        let psi = (level + rel) * sigma.unsqueeze(1) * PSI_UNIT;
        let hold = 1.0 + out.narrow(1, GRID as i64, GRID as i64).softplus() * 10.0;
        (psi, hold)
    }

    /// `(psi, D)`, each `[B, GRID]`; `psi` in return units, strictly decreasing in `w`.
    fn forward(&self, x: &Tensor, sigma: &Tensor) -> (Tensor, Tensor) {
        self.forward_norm(&((x - &self.x_mean) / &self.x_sd), sigma)
    }

    /// Grids for a batch of stocks: `(psi, D)`, each `[B * GRID]` row-major.
    /// Automatically chunks very large batches (e.g. full multi-year panels) to bound peak VRAM
    /// while amortizing GPU launch overhead across all days in one call.
    pub fn grids(&self, feats: &[f32], sigma: &[f32], dev: Device) -> (Vec<f32>, Vec<f32>) {
        let total = sigma.len();
        if total == 0 {
            return (Vec::new(), Vec::new());
        }
        const CHUNK: usize = 65_536;
        let mut psi_out = Vec::with_capacity(total * GRID);
        let mut hold_out = Vec::with_capacity(total * GRID);
        tch::no_grad(|| {
            let mut off = 0usize;
            while off < total {
                let take = (total - off).min(CHUNK);
                let x = Tensor::from_slice(&feats[off * self.n_feat..(off + take) * self.n_feat])
                    .reshape([take as i64, self.n_feat as i64])
                    .to_device(dev);
                let s = Tensor::from_slice(&sigma[off..off + take]).to_device(dev);
                let (psi, hold) = self.forward(&x, &s);
                let pv = Vec::<f32>::try_from(psi.to_device(Device::Cpu).to_kind(Kind::Float).reshape([-1])).unwrap();
                let hv = Vec::<f32>::try_from(hold.to_device(Device::Cpu).to_kind(Kind::Float).reshape([-1])).unwrap();
                psi_out.extend_from_slice(&pv);
                hold_out.extend_from_slice(&hv);
                off += take;
            }
        });
        (psi_out, hold_out)
    }
}

/// Linear interpolation of one stock's grid at weight `w` (flat beyond the grid).
#[inline]
pub fn grid_at(vals: &[f32], w: f64) -> f64 {
    let pos = ((w + W_MAX) / grid_step()).clamp(0.0, (GRID - 1) as f64);
    let lo = (pos.floor() as usize).min(GRID - 2);
    let frac = pos - lo as f64;
    f64::from(vals[lo]) * (1.0 - frac) + f64::from(vals[lo + 1]) * frac
}

/// No-trade band `[L, U]` of a decreasing grid costate: `psi(L) = c`, `psi(U) = -c`.
#[inline]
pub fn grid_band(psi: &[f32], c: f64) -> (f64, f64) {
    let root = |target: f64| -> f64 {
        if f64::from(psi[0]) <= target {
            return -W_MAX;
        }
        if f64::from(psi[GRID - 1]) >= target {
            return W_MAX;
        }
        // Binary search on strictly decreasing `psi[0..GRID]` (7 steps vs 120 linear scan).
        let (mut lo, mut hi) = (0usize, GRID - 1);
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if f64::from(psi[mid]) >= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (a, b) = (f64::from(psi[lo]), f64::from(psi[lo + 1]));
        if a > b {
            grid_w(lo) + grid_step() * (a - target) / (a - b)
        } else {
            grid_w(lo)
        }
    };
    let (l, u) = (root(c), root(-c));
    (l.min(u), u.max(l))
}

pub struct CostateFit {
    pub vs: nn::VarStore,
    pub net: CostateNet,
}

/// Marginal value of a drifted holding `w_pre` when the next trade pays `c |dw| + c32 |dw|^1.5`.
///
/// By the envelope theorem `V'(w_pre) = psi(w*)`, with `w*` the optimal next holding. Inside the
/// band `|psi(w_pre)| <= c` there is no trade and `V' = psi(w_pre)`. Above it the buy `w* > w_pre`
/// solves `psi(w*) = c + 1.5 c32 sqrt(w* - w_pre)` (and symmetrically for sells), so `V'` is the
/// marginal trade cost at `w*`: impact makes a far-from-band holding worth more than the flat `±c`
/// of the linear-cost clip, which it reduces to at `c32 = 0`. At the solver's name cap `V'` is the
/// marginal cost of the capped trade. A holding drifted past the cap must be cut back to it at
/// least, so its marginal unit is worth minus the marginal cost of that forced sale (or `psi(w*)`
/// when the optimum sells further). `psi [B, GRID]`, `w_pre [B, K]`, `psi_pre = psi(w_pre)`.
fn impact_exact_marginal(psi: &Tensor, w_pre: &Tensor, psi_pre: &Tensor, c: &Tensor, c32: &Tensor, cap: f64) -> Tensor {
    let start = w_pre.clamp(-cap, cap);
    // Furthest holding in direction `side` (from the capped start) whose marginal value still covers
    // the marginal cost of the whole trade from `w_pre`.
    let marginal = |side: f64| -> Tensor {
        let mut lo = start.shallow_clone();
        let mut hi = start.full_like(side * cap);
        for _ in 0..24 {
            let mid: Tensor = (&lo + &hi) * 0.5;
            let cost = c + (&mid - w_pre).abs().sqrt() * c32 * 1.5;
            let ok = (interp(psi, &mid) * side - cost).ge(0.0);
            lo = mid.where_self(&ok, &lo);
            hi = hi.where_self(&ok, &mid);
        }
        (c + (&lo - w_pre).abs().sqrt() * c32 * 1.5) * side
    };
    let (buy, sell) = (marginal(1.0), marginal(-1.0));
    let inside = buy.where_self(&psi_pre.gt_tensor(c), &sell.where_self(&psi_pre.lt_tensor(&(-c)), psi_pre));
    sell.where_self(&w_pre.gt(cap), &buy.where_self(&w_pre.lt(-cap), &inside))
}

/// One stock's own optimal holding from `w_pre` under its grid costate and `c |dw| + c32 |dw|^1.5`,
/// ignoring every other stock: `w_pre` inside the band, else the root of `psi(w*) = ±(c + 1.5 c32
/// sqrt|w* - w_pre|)`, within `±cap`; a holding past the cap is cut back at least to it (the scalar
/// form of [`impact_exact_marginal`]).
pub fn impact_exact_target(psi: &[f32], w_pre: f64, c: f64, c32: f64, cap: f64) -> f64 {
    let side = if w_pre.abs() > cap {
        -w_pre.signum()
    } else {
        let p0 = grid_at(psi, w_pre);
        if p0.abs() <= c {
            return w_pre;
        }
        p0.signum()
    };
    let (mut lo, mut hi) = (w_pre.clamp(-cap, cap), side * cap);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if side * grid_at(psi, mid) - c - 1.5 * c32 * (mid - w_pre).abs().sqrt() >= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Bit-exact equivalent of building `eff[k] = psi[k] - (if grid_w(k) >= 0 { s_long } else { s_short })`
/// and calling [`impact_exact_target(&eff, ...)`], without materializing the 121-element array.
pub fn impact_exact_target_shifted(
    psi: &[f32],
    s_long: f32,
    s_short: f32,
    w_pre: f64,
    c: f64,
    c32: f64,
    cap: f64,
) -> f64 {
    let eff_at = |w: f64| -> f64 {
        let pos = ((w + W_MAX) / grid_step()).clamp(0.0, (GRID - 1) as f64);
        let lo = (pos.floor() as usize).min(GRID - 2);
        let f = pos - lo as f64;
        let e_lo = psi[lo] - if lo >= CENTER { s_long } else { s_short };
        let e_hi = psi[lo + 1] - if lo + 1 >= CENTER { s_long } else { s_short };
        f64::from(e_lo) * (1.0 - f) + f64::from(e_hi) * f
    };
    let side = if w_pre.abs() > cap {
        -w_pre.signum()
    } else {
        let p0 = eff_at(w_pre);
        if p0.abs() <= c {
            return w_pre;
        }
        p0.signum()
    };
    let (mut lo, mut hi) = (w_pre.clamp(-cap, cap), side * cap);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if side * eff_at(mid) - c - 1.5 * c32 * (mid - w_pre).abs().sqrt() >= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Fitted Bellman iteration on logged forecast transitions:
/// `psi_t(w) = alpha_t - kappa w + b 1[w<0] + g V'_{t+1}(g w)` and
/// `D_t(w) = 1 + g 1[|psi_{t+1}(g w)| < c] D_{t+1}(g w)`, at every grid weight of every stock-day,
/// where `V'` is the impact-exact marginal value of the drifted holding ([`impact_exact_marginal`];
/// `clip(psi_{t+1}, -c, c)` under linear costs). A stock leaving the universe is liquidated
/// (`-c sign(w)`).
pub fn train_costate(
    panels: &[LearnPanel],
    dev: Device,
    seed: u64,
    rounds: usize,
    steps_per_round: usize,
    init: Option<&nn::VarStore>,
) -> CostateFit {
    tch::manual_seed(seed as i64);
    let n_feat = panels[0].n_feat;
    assert!(panels.iter().all(|p| p.n_feat == n_feat), "panels disagree on the feature layout");
    let vs = nn::VarStore::new(dev);
    let net = CostateNet::new(&vs.root(), n_feat, 128);
    let vs_tgt = nn::VarStore::new(dev);
    let tgt = CostateNet::new(&vs_tgt.root(), n_feat, 128);
    for (k, p) in panels.iter().enumerate() {
        println!(
            "      [costate reward] panel {k} ({} days): IC vs factor-residual return: reward={:+.4}, GP alpha={:+.4}, front-rate alpha1={:+.4}",
            p.t,
            pooled_ic(p, |i| f64::from(p.reward[i])),
            pooled_ic(p, |i| f64::from(p.gp_alpha[i])),
            pooled_ic(p, |i| f64::from(p.alpha1[i]))
        );
    }
    let data: Vec<PanelTensors> = panels.iter().map(|p| PanelTensors::new(p, dev)).collect();
    // Column standardization over eligible stock-days of all panels.
    tch::no_grad(|| {
        let rows: Vec<Tensor> = data
            .iter()
            .map(|d| d.feats.index_select(0, &Tensor::from_slice(&d.starts).to_device(dev)))
            .collect();
        let all = Tensor::cat(&rows, 0);
        let mean = all.mean_dim([0].as_slice(), false, Kind::Float);
        let sd = all.std_dim([0].as_slice(), false, false).clamp_min(1e-6);
        let vars = vs.variables();
        for (name, val) in [("x_mean", &mean), ("x_sd", &sd)] {
            vars.get(name).expect("normalization buffer").shallow_clone().copy_(val);
        }
    });
    if let Some(src) = init {
        // Warm start (policy iteration): same architecture; the normalization is recomputed above.
        tch::no_grad(|| {
            let (dst, src) = (vs.variables(), src.variables());
            for (name, t) in dst.iter().filter(|(k, _)| !k.starts_with("x_")) {
                t.shallow_clone().copy_(&src[name]);
            }
        });
    }
    if rounds == 0 || steps_per_round == 0 {
        return CostateFit { vs, net };
    }
    let use_eager = !dev.is_cuda() || std::env::var_os("NTP_EAGER_COSTATE").is_some();
    if use_eager {
        return train_costate_eager(vs, net, vs_tgt, tgt, &data, dev, seed, rounds, steps_per_round);
    }
    drop((vs_tgt, tgt));
    train_costate_fused(vs, net, &data, dev, seed, rounds, steps_per_round)
}

/// Eager tch-rs fallback / A/B reference (`NTP_EAGER_COSTATE=1` or CPU).
#[allow(clippy::too_many_arguments)]
fn train_costate_eager(
    vs: nn::VarStore,
    net: CostateNet,
    mut vs_tgt: nn::VarStore,
    tgt: CostateNet,
    data: &[PanelTensors],
    dev: Device,
    seed: u64,
    rounds: usize,
    steps_per_round: usize,
) -> CostateFit {
    const BATCH: usize = 2048;
    let weights: Vec<f64> = data.iter().map(|d| d.starts.len() as f64).collect();
    let total: f64 = weights.iter().sum();
    let mut opt = nn::AdamW { wd: 1e-4, ..Default::default() }.build(&vs, 1e-3).expect("optimizer");
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let w_grid = Tensor::from_slice(&(0..GRID).map(|k| grid_w(k) as f32).collect::<Vec<_>>()).to_device(dev).unsqueeze(0);
    let short = w_grid.lt(0.0).to_kind(Kind::Float);
    let sign_w = w_grid.sign();
    let n_steps = rounds * steps_per_round;
    for step in 0..n_steps {
        if step % steps_per_round == 0 {
            vs_tgt.copy(&vs).expect("target copy");
        }
        // Panel chosen in proportion to its stock-days.
        let mut u = rng.random::<f64>() * total;
        let pi = weights.iter().position(|&w| { u -= w; u <= 0.0 }).unwrap_or(data.len() - 1);
        let d = &data[pi];
        let idx: Vec<i64> = (0..BATCH).map(|_| d.starts[rng.random_range(0..d.starts.len())]).collect();
        let idx = Tensor::from_slice(&idx).to_device(dev);
        let nxt = d.next.index_select(0, &idx);
        let (x, s) = (d.feats.index_select(0, &idx), d.sigma.index_select(0, &idx));
        let (y_psi, y_hold) = tch::no_grad(|| {
            let (psi1, hold1) = tgt.forward(&d.feats.index_select(0, &nxt), &d.sigma.index_select(0, &nxt));
            // Coupled continuation (envelope theorem on the portfolio problem): tomorrow's one-day
            // solve adds its multipliers' flow `s` once; the costate carries later days' coupling
            // through the recursion. The stock trades until `psi - s` meets its marginal cost.
            let flow = d
                .shadow_long
                .index_select(0, &nxt)
                .unsqueeze(1)
                .where_self(&w_grid.ge(0.0), &d.shadow_short.index_select(0, &nxt).unsqueeze(1));
            let psi1 = &psi1 - flow;
            let g = d.drift.index_select(0, &idx).unsqueeze(1);
            let wg = &w_grid * &g;
            let psi_at = interp(&psi1, &wg);
            let hold_at = interp(&hold1, &wg);
            let c1 = d.cost.index_select(0, &nxt).unsqueeze(1);
            let c32 = d.c32.index_select(0, &nxt).unsqueeze(1);
            let ok = d.next_ok.index_select(0, &idx).unsqueeze(1);
            let cont = impact_exact_marginal(&psi1, &wg, &psi_at, &c1, &c32, d.w_cap) * &g;
            // Leaving the universe: the drifted position is sold at the exit day's marginal cost.
            let exit = -(&c1 + wg.abs().sqrt() * &c32 * 1.5) * &g * &sign_w;
            let cont = cont.where_self(&ok, &exit);
            let y = d.reward.index_select(0, &idx).unsqueeze(1) - d.kappa.index_select(0, &idx).unsqueeze(1) * &w_grid
                + d.borrow.index_select(0, &idx).unsqueeze(1) * &short
                + cont;
            let inside = psi_at.abs().lt_tensor(&c1).logical_and(&ok).to_kind(Kind::Float);
            let hold = 1.0 + &g * inside * hold_at;
            (y, hold)
        });
        let (psi, hold) = net.forward(&x, &s);
        let scale = s.unsqueeze(1) * PSI_UNIT;
        let loss = ((&psi - &y_psi) / &scale).square().mean(Kind::Float)
            + ((&hold - &y_hold) / 30.0).square().mean(Kind::Float);
        opt.backward_step(&loss);
        if (step + 1) % (n_steps / 8).max(1) == 0 {
            println!("      [costate-td step {:5}/{n_steps}] loss={:.5}", step + 1, loss.double_value(&[]));
        }
    }
    CostateFit { vs, net }
}

/// Fused in-graph GPU Bellman + CUDA-Graph MLP trainer (~70-100x faster than eager tch while
/// keeping identical Bellman equations, loss, and decoupled AdamW updates).
///
/// Each round draws `steps_per_round * BATCH` row indices on GPU (`Tensor::randint`), then replays
/// one persistent CUDA graph that computes exact target-network Bellman targets ONLY for those
/// sampled rows (constant work regardless of panel length `T`) followed by all `steps_per_round`
/// AdamW updates with zero eager launches and zero per-round host syncs except on log steps.
///
/// Note on RNG stream: batch row indices are drawn on GPU with `Tensor::randint` (seeded via
/// `tch::manual_seed(seed)`) instead of CPU `StdRng`. Set `NTP_EAGER_COSTATE=1` for exact CPU-RNG
/// eager A/B comparison.
#[allow(clippy::too_many_arguments)]
fn train_costate_fused(
    vs: nn::VarStore,
    net: CostateNet,
    data: &[PanelTensors],
    dev: Device,
    _seed: u64,
    rounds: usize,
    steps_per_round: usize,
) -> CostateFit {
    const BATCH: usize = 2048;

    // Compact all panels' valid `(start -> next)` transitions into contiguous GPU arrays once.
    let (
        x_cur_norm,
        x_nxt_norm,
        s_nxt,
        sh_l,
        sh_s,
        drift,
        next_ok,
        c1,
        c32,
        rew,
        kap,
        bor,
        s_cur,
        w_cap,
        total_m,
    ) = tch::no_grad(|| {
        let cap = data.len();
        let mut x_c_v = Vec::with_capacity(cap);
        let mut x_n_v = Vec::with_capacity(cap);
        let mut sn_v = Vec::with_capacity(cap);
        let mut shl_v = Vec::with_capacity(cap);
        let mut shs_v = Vec::with_capacity(cap);
        let mut dr_v = Vec::with_capacity(cap);
        let mut ok_v = Vec::with_capacity(cap);
        let mut c1_v = Vec::with_capacity(cap);
        let mut c32_v = Vec::with_capacity(cap);
        let mut rw_v = Vec::with_capacity(cap);
        let mut kp_v = Vec::with_capacity(cap);
        let mut br_v = Vec::with_capacity(cap);
        let mut sc_v = Vec::with_capacity(cap);
        let mut wc_v = Vec::with_capacity(cap);
        let mut total_rows = 0i64;
        for d in data {
            let idx_t = Tensor::from_slice(&d.starts).to_device(dev);
            let nxt_t = d.next.index_select(0, &idx_t);
            let m_p = idx_t.size()[0];
            x_c_v.push(((&d.feats.index_select(0, &idx_t) - &net.x_mean) / &net.x_sd).contiguous());
            x_n_v.push(((&d.feats.index_select(0, &nxt_t) - &net.x_mean) / &net.x_sd).contiguous());
            sn_v.push(d.sigma.index_select(0, &nxt_t).contiguous());
            shl_v.push(d.shadow_long.index_select(0, &nxt_t).contiguous());
            shs_v.push(d.shadow_short.index_select(0, &nxt_t).contiguous());
            dr_v.push(d.drift.index_select(0, &idx_t).contiguous());
            ok_v.push(d.next_ok.index_select(0, &idx_t).to_kind(Kind::Uint8).contiguous());
            c1_v.push(d.cost.index_select(0, &nxt_t).contiguous());
            c32_v.push(d.c32.index_select(0, &nxt_t).contiguous());
            rw_v.push(d.reward.index_select(0, &idx_t).contiguous());
            kp_v.push(d.kappa.index_select(0, &idx_t).contiguous());
            br_v.push(d.borrow.index_select(0, &idx_t).contiguous());
            sc_v.push(d.sigma.index_select(0, &idx_t).contiguous());
            wc_v.push(Tensor::full([m_p], d.w_cap, (Kind::Float, dev)));
            total_rows += m_p;
        }
        let cat1 = |mut v: Vec<Tensor>| -> Tensor {
            if v.len() == 1 {
                v.pop().unwrap()
            } else {
                Tensor::cat(&v, 0).contiguous()
            }
        };
        (
            cat1(x_c_v),
            cat1(x_n_v),
            cat1(sn_v),
            cat1(shl_v),
            cat1(shs_v),
            cat1(dr_v),
            cat1(ok_v),
            cat1(c1_v),
            cat1(c32_v),
            cat1(rw_v),
            cat1(kp_v),
            cat1(br_v),
            cat1(sc_v),
            cat1(wc_v),
            total_rows,
        )
    });

    let vars = vs.variables();
    let names = ["l0.weight", "l0.bias", "l1.weight", "l1.bias", "out.weight", "out.bias"];
    let ps: Vec<Tensor> = names
        .iter()
        .map(|k| vars.get(*k).expect("CostateNet parameter").shallow_clone())
        .collect();
    let exp_avg: Vec<Tensor> = ps.iter().map(|t| t.zeros_like()).collect();
    let exp_avg_sq: Vec<Tensor> = ps.iter().map(|t| t.zeros_like()).collect();
    let mut trainer = fused_kernels::CostateBellmanTrainer::new(
        &x_cur_norm,
        &x_nxt_norm,
        &s_nxt,
        &sh_l,
        &sh_s,
        &drift,
        &next_ok,
        &c1,
        &c32,
        &rew,
        &kap,
        &bor,
        &s_cur,
        &w_cap,
        [&ps[0], &ps[1], &ps[2], &ps[3], &ps[4], &ps[5]],
        [&exp_avg[0], &exp_avg[1], &exp_avg[2], &exp_avg[3], &exp_avg[4], &exp_avg[5]],
        [&exp_avg_sq[0], &exp_avg_sq[1], &exp_avg_sq[2], &exp_avg_sq[3], &exp_avg_sq[4], &exp_avg_sq[5]],
        GRID as i64,
        W_MAX,
        PSI_UNIT,
        steps_per_round as i64,
        BATCH as i64,
        fused_kernels::AdamW { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: 1e-4 },
    );

    let n_steps = rounds * steps_per_round;
    let log_every = (rounds / 8).max(1);
    let mut adam_step = 1i64;
    for r in 0..rounds {
        let idx_all = Tensor::randint(total_m, trainer.index_shape(), (Kind::Int64, dev));
        let is_log = (r + 1) % log_every == 0 || r + 1 == rounds;
        let loss = trainer.round(&idx_all, adam_step, is_log);
        adam_step += steps_per_round as i64;
        if let Some(last_loss) = loss {
            let done_steps = (r + 1) * steps_per_round;
            println!("      [costate-td step {:5}/{n_steps}] loss={last_loss:.5}", done_steps);
        }
    }
    CostateFit { vs, net }
}

/// Natural O(1) continuation scale `s_cont = max(c1 + 1.5 * c32 * sqrt(w_cap), 1e-5)` so the
/// residual continuation `C_tilde(x, w) = C(x, w) / s_cont` is bounded O(1) across all liquidity,
/// volatility, and risk-aversion regimes.
#[inline]
pub fn res_cont_scale(c1: f32, c32: f32, w_cap: f32) -> f32 {
    (c1 + 1.5 * c32 * w_cap.max(0.0).sqrt()).max(1e-5)
}

/// Residual Continuation Costate network: learns ONLY the smooth bounded monotone continuation
/// `C_theta(x, w) = s_cont * C_tilde(x, w)` on the `GRID`-point weight grid. The full costate
/// `psi(x, w) = r(x) - kappa w + b 1[w < 0] + C_theta(x, w)` preserves exact immediate alpha,
/// exact risk curvature, and the exact discontinuous borrow kink at `w = 0`, and deploys directly
/// through [`super::eval_truth::solve_exact_costate_portfolio`] with zero linearization or `D` head.
pub struct ResCostateNet {
    net: nn::Sequential,
    feat_cols: Vec<usize>,
    x_mean: Tensor,
    x_sd: Tensor,
}

pub struct ResCostateFit {
    pub vs: nn::VarStore,
    pub net: ResCostateNet,
}

impl ResCostateNet {
    pub fn new(p: &nn::Path, feat_cols: &[usize], hidden: i64) -> Self {
        let n = feat_cols.len() as i64;
        ResCostateNet {
            net: mlp(p, n, hidden, GRID as i64),
            feat_cols: feat_cols.to_vec(),
            x_mean: p.zeros_no_train("x_mean", &[n]),
            x_sd: p.ones_no_train("x_sd", &[n]),
        }
    }

    pub fn feat_cols(&self) -> &[usize] {
        &self.feat_cols
    }

    /// Normalized continuation `C_tilde(x, w)` `[B, GRID]`, strictly non-increasing in `w`.
    fn forward_tilde_norm(&self, x_norm: &Tensor) -> Tensor {
        let out = self.net.forward(x_norm);
        let level = out.narrow(1, 0, 1);
        let dec = (out.narrow(1, 1, (GRID - 1) as i64) - 4.0).softplus();
        let cum = Tensor::cat(&[dec.zeros_like().narrow(1, 0, 1), dec.cumsum(1, Kind::Float)], 1);
        level + (cum.narrow(1, CENTER as i64, 1) - &cum)
    }

    /// Continuation `C(x, w) = scale * C_tilde(x, w)` `[B, GRID]` in return units.
    fn forward_cont(&self, x_sel: &Tensor, scale: &Tensor) -> Tensor {
        let x_norm = (x_sel - &self.x_mean) / &self.x_sd;
        self.forward_tilde_norm(&x_norm) * scale.unsqueeze(1)
    }

    /// Evaluates continuation grids `[B * GRID]` in return units for `B` stock-days whose selected
    /// features `x_sel` are already compacted `[B * feat_cols.len()]`.
    pub fn cont_grids(&self, x_sel: &[f32], scales: &[f32], dev: Device) -> Vec<f32> {
        let total = scales.len();
        if total == 0 {
            return Vec::new();
        }
        let nf = self.feat_cols.len();
        const CHUNK: usize = 65_536;
        let mut out = Vec::with_capacity(total * GRID);
        tch::no_grad(|| {
            let mut off = 0usize;
            while off < total {
                let take = (total - off).min(CHUNK);
                let x = Tensor::from_slice(&x_sel[off * nf..(off + take) * nf])
                    .reshape([take as i64, nf as i64])
                    .to_device(dev);
                let sc = Tensor::from_slice(&scales[off..off + take]).to_device(dev);
                let c = self.forward_cont(&x, &sc);
                let cv = Vec::<f32>::try_from(c.to_device(Device::Cpu).to_kind(Kind::Float).reshape([-1])).unwrap();
                out.extend_from_slice(&cv);
                off += take;
            }
        });
        out
    }
}

/// Exact analytical residual Bellman marginal value `V'_{t+1}(w_pre)` for eager reference & tests,
/// reconstructing `psi_{t+1}(u) = r_{t+1} - kap_{t+1} u + bor_{t+1} 1[u<0] + C_{t+1}(u)`.
fn res_impact_exact_marginal(
    cont_nxt: &Tensor,
    r_nxt: &Tensor,
    kap_nxt: &Tensor,
    bor_nxt: &Tensor,
    w_pre: &Tensor,
    c1: &Tensor,
    c32: &Tensor,
    cap: &Tensor,
) -> Tensor {
    let psi_at = |u: &Tensor, short_at_zero: bool| -> Tensor {
        let is_s = if short_at_zero {
            u.le(0.0).to_kind(Kind::Float)
        } else {
            u.lt(0.0).to_kind(Kind::Float)
        };
        r_nxt - kap_nxt * u + bor_nxt * is_s + interp(cont_nxt, u)
    };
    let neg_cap = -cap;
    let start = w_pre.clamp_tensor(Some(&neg_cap), Some(cap));
    let marginal = |side: f64| -> Tensor {
        let short_zero = side < 0.0;
        let mut lo = start.shallow_clone();
        let mut hi = (cap * side).expand_as(&start);
        for _ in 0..24 {
            let mid: Tensor = (&lo + &hi) * 0.5;
            let cost = c1 + (&mid - w_pre).abs().sqrt() * c32 * 1.5;
            let ok = (psi_at(&mid, short_zero) * side - cost).ge(0.0);
            lo = mid.where_self(&ok, &lo);
            hi = hi.where_self(&ok, &mid);
        }
        (c1 + (&lo - w_pre).abs().sqrt() * c32 * 1.5) * side
    };
    let (buy, sell) = (marginal(1.0), marginal(-1.0));
    let p_plus = psi_at(w_pre, false);
    let p_minus = psi_at(w_pre, true);
    let is_zero = w_pre.eq(0.0);
    let is_pos = w_pre.gt(0.0);
    let p0 = p_plus.where_self(&is_pos, &p_minus);
    let zero_mid = ((&p_plus + &p_minus) * 0.5).clamp_tensor(Some(&(-c1)), Some(c1));
    let zero_inside = buy.where_self(
        &p_plus.gt_tensor(c1),
        &sell.where_self(&p_minus.lt_tensor(&(-c1)), &zero_mid),
    );
    let nz_inside = buy.where_self(
        &p0.gt_tensor(c1),
        &sell.where_self(&p0.lt_tensor(&(-c1)), &p0),
    );
    let inside = zero_inside.where_self(&is_zero, &nz_inside);
    sell.where_self(&w_pre.gt_tensor(cap), &buy.where_self(&w_pre.lt_tensor(&neg_cap), &inside))
}

/// Fits a Residual Continuation Costate network (`ResCostateNet`) via exact Bellman SSL on logged
/// forecast transitions, keeping `r - kappa w + b 1[w<0]` exact and analytical.
#[allow(clippy::too_many_arguments)]
pub fn train_res_costate(
    panels: &[LearnPanel],
    feat_cols: &[usize],
    dev: Device,
    seed: u64,
    rounds: usize,
    steps_per_round: usize,
    wd: f64,
    hidden: i64,
) -> ResCostateFit {
    const BATCH: usize = 2048;
    tch::manual_seed(seed as i64);
    assert!(!panels.is_empty() && !feat_cols.is_empty());
    let n_feat_sel = feat_cols.len();
    let vs = nn::VarStore::new(dev);
    let net = ResCostateNet::new(&vs.root(), feat_cols, hidden);

    // Compact selected features and transition arrays across all panels on CPU, then upload once.
    let mut x_cur_v = Vec::<f32>::new();
    let mut x_nxt_v = Vec::<f32>::new();
    let mut r_nxt_v = Vec::<f32>::new();
    let mut kap_nxt_v = Vec::<f32>::new();
    let mut bor_nxt_v = Vec::<f32>::new();
    let mut scale_nxt_v = Vec::<f32>::new();
    let mut drift_v = Vec::<f32>::new();
    let mut next_ok_v = Vec::<u8>::new();
    let mut c1_nxt_v = Vec::<f32>::new();
    let mut c32_nxt_v = Vec::<f32>::new();
    let mut scale_cur_v = Vec::<f32>::new();
    let mut w_cap_v = Vec::<f32>::new();
    let mut total_rows = 0usize;

    for p in panels {
        let nf = p.n_feat;
        for t in 0..p.t.saturating_sub(1) {
            for j in 0..p.n {
                let i = t * p.n + j;
                if !p.elig[i] {
                    continue;
                }
                let nxt = i + p.n;
                let row_c = &p.feats[i * nf..(i + 1) * nf];
                let row_n = &p.feats[nxt * nf..(nxt + 1) * nf];
                for &col in feat_cols {
                    x_cur_v.push(row_c[col]);
                    x_nxt_v.push(row_n[col]);
                }
                let (g, ok) = match p.drift(t, j) {
                    Some(gv) => (gv, p.elig[nxt]),
                    None => (1.0f32, false),
                };
                r_nxt_v.push(p.reward[nxt]);
                kap_nxt_v.push(p.kappa[nxt]);
                bor_nxt_v.push(p.borrow[nxt]);
                scale_nxt_v.push(res_cont_scale(p.cost[nxt], p.c32[nxt], p.w_cap));
                drift_v.push(g);
                next_ok_v.push(u8::from(ok));
                c1_nxt_v.push(p.cost[nxt]);
                c32_nxt_v.push(p.c32[nxt]);
                scale_cur_v.push(res_cont_scale(p.cost[i], p.c32[i], p.w_cap));
                w_cap_v.push(p.w_cap);
                total_rows += 1;
            }
        }
    }
    assert!(total_rows > 0, "train_res_costate received empty transition set");

    let (
        x_cur_norm,
        x_nxt_norm,
        r_nxt,
        kap_nxt,
        bor_nxt,
        scale_nxt,
        drift,
        next_ok,
        c1_nxt,
        c32_nxt,
        scale_cur,
        w_cap,
    ) = tch::no_grad(|| {
        let xc = Tensor::from_slice(&x_cur_v)
            .reshape([total_rows as i64, n_feat_sel as i64])
            .to_device(dev);
        let xn = Tensor::from_slice(&x_nxt_v)
            .reshape([total_rows as i64, n_feat_sel as i64])
            .to_device(dev);
        let mean = xc.mean_dim([0].as_slice(), false, Kind::Float);
        let sd = xc.std_dim([0].as_slice(), false, false).clamp_min(1e-6);
        let vars = vs.variables();
        vars.get("x_mean").unwrap().shallow_clone().copy_(&mean);
        vars.get("x_sd").unwrap().shallow_clone().copy_(&sd);
        let f = |v: &[f32]| Tensor::from_slice(v).to_device(dev);
        (
            ((&xc - &mean) / &sd).contiguous(),
            ((&xn - &mean) / &sd).contiguous(),
            f(&r_nxt_v),
            f(&kap_nxt_v),
            f(&bor_nxt_v),
            f(&scale_nxt_v),
            f(&drift_v),
            Tensor::from_slice(&next_ok_v).to_device(dev),
            f(&c1_nxt_v),
            f(&c32_nxt_v),
            f(&scale_cur_v),
            f(&w_cap_v),
        )
    });

    if rounds == 0 || steps_per_round == 0 {
        return ResCostateFit { vs, net };
    }

    let use_eager = !dev.is_cuda() || std::env::var_os("NTP_EAGER_COSTATE").is_some();
    let total_m = total_rows as i64;
    let n_steps = rounds * steps_per_round;
    let log_every = (rounds / 4).max(1);

    if use_eager {
        let mut vs_tgt = nn::VarStore::new(dev);
        let tgt = ResCostateNet::new(&vs_tgt.root(), feat_cols, hidden);
        let mut opt = nn::AdamW { wd, ..Default::default() }.build(&vs, 1e-3).expect("optimizer");
        let w_grid = Tensor::from_slice(&(0..GRID).map(|k| grid_w(k) as f32).collect::<Vec<_>>())
            .to_device(dev)
            .unsqueeze(0);
        let sign_w = w_grid.sign();
        for r in 0..rounds {
            vs_tgt.copy(&vs).expect("target copy");
            let idx_all = Tensor::randint(total_m, [steps_per_round as i64, BATCH as i64], (Kind::Int64, dev));
            let mut last_loss = 0.0f64;
            for step in 0..steps_per_round {
                let idx = idx_all.select(0, step as i64);
                let y_cont_norm = tch::no_grad(|| {
                    let xn_b = x_nxt_norm.index_select(0, &idx);
                    let sc_n = scale_nxt.index_select(0, &idx).unsqueeze(1);
                    let cont_n = tgt.forward_tilde_norm(&xn_b) * &sc_n;
                    let rn = r_nxt.index_select(0, &idx).unsqueeze(1);
                    let kn = kap_nxt.index_select(0, &idx).unsqueeze(1);
                    let bn = bor_nxt.index_select(0, &idx).unsqueeze(1);
                    let g = drift.index_select(0, &idx).unsqueeze(1);
                    let wg = &w_grid * &g;
                    let c1_b = c1_nxt.index_select(0, &idx).unsqueeze(1);
                    let c32_b = c32_nxt.index_select(0, &idx).unsqueeze(1);
                    let ok = next_ok.index_select(0, &idx).ne(0).unsqueeze(1);
                    let cap = w_cap.index_select(0, &idx).unsqueeze(1);
                    let cont = res_impact_exact_marginal(&cont_n, &rn, &kn, &bn, &wg, &c1_b, &c32_b, &cap) * &g;
                    let exit = -(&c1_b + wg.abs().sqrt() * &c32_b * 1.5) * &g * &sign_w;
                    let cont = cont.where_self(&ok, &exit);
                    cont / scale_cur.index_select(0, &idx).unsqueeze(1)
                });
                let xc_b = x_cur_norm.index_select(0, &idx);
                let pred = net.forward_tilde_norm(&xc_b);
                let loss = (pred - y_cont_norm).square().mean(Kind::Float);
                last_loss = loss.double_value(&[]);
                opt.backward_step(&loss);
            }
            if (r + 1) % log_every == 0 || r + 1 == rounds {
                println!(
                    "      [res-costate-td step {:5}/{n_steps}] loss={last_loss:.5}",
                    (r + 1) * steps_per_round
                );
            }
        }
        return ResCostateFit { vs, net };
    }

    let vars = vs.variables();
    let names = ["l0.weight", "l0.bias", "l1.weight", "l1.bias", "out.weight", "out.bias"];
    let ps: Vec<Tensor> = names
        .iter()
        .map(|k| vars.get(*k).expect("ResCostateNet param").shallow_clone())
        .collect();
    let exp_avg: Vec<Tensor> = ps.iter().map(Tensor::zeros_like).collect();
    let exp_avg_sq: Vec<Tensor> = ps.iter().map(Tensor::zeros_like).collect();
    let mut trainer = fused_kernels::ResCostateBellmanTrainer::new(
        &x_cur_norm,
        &x_nxt_norm,
        &r_nxt,
        &kap_nxt,
        &bor_nxt,
        &scale_nxt,
        &drift,
        &next_ok,
        &c1_nxt,
        &c32_nxt,
        &scale_cur,
        &w_cap,
        [&ps[0], &ps[1], &ps[2], &ps[3], &ps[4], &ps[5]],
        [&exp_avg[0], &exp_avg[1], &exp_avg[2], &exp_avg[3], &exp_avg[4], &exp_avg[5]],
        [&exp_avg_sq[0], &exp_avg_sq[1], &exp_avg_sq[2], &exp_avg_sq[3], &exp_avg_sq[4], &exp_avg_sq[5]],
        GRID as i64,
        W_MAX,
        steps_per_round as i64,
        BATCH as i64,
        fused_kernels::AdamW { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd },
    );

    let mut adam_step = 1i64;
    for r in 0..rounds {
        let idx_all = Tensor::randint(total_m, trainer.index_shape(), (Kind::Int64, dev));
        let is_log = (r + 1) % log_every == 0 || r + 1 == rounds;
        let loss = trainer.round(&idx_all, adam_step, is_log);
        adam_step += steps_per_round as i64;
        if let Some(last_loss) = loss {
            println!(
                "      [res-costate-td step {:5}/{n_steps}] loss={last_loss:.5}",
                (r + 1) * steps_per_round
            );
        }
    }
    ResCostateFit { vs, net }
}

/// Inclusive prefix composition of band-policy maps `f_t(w) = clip(a_t w, lo_t, hi_t)` along dim 0.
/// Returns `(A, Lo, Hi)` with `f_t o ... o f_0 (w) = clip(A_t w, Lo_t, Hi_t)`, in `ceil(log2 T)`
/// differentiable steps. Requires `lo <= hi` and `a > 0`.
pub fn clamp_scan(a: &Tensor, lo: &Tensor, hi: &Tensor) -> (Tensor, Tensor, Tensor) {
    const BIG: f64 = 1e9;
    let t_len = a.size()[0];
    let (mut a, mut lo, mut hi) = (a.shallow_clone(), lo.shallow_clone(), hi.shallow_clone());
    let mut off = 1i64;
    while off < t_len {
        // Earlier map, padded with the identity for t < off.
        let pad = |x: &Tensor, fill: f64| {
            let head = x.narrow(0, 0, off).full_like(fill);
            Tensor::cat(&[head, x.narrow(0, 0, t_len - off)], 0)
        };
        let (pa, plo, phi) = (pad(&a, 1.0), pad(&lo, -BIG), pad(&hi, BIG));
        // (f_cur o f_prev)(w) = clip(a_c clip(a_p w, lo_p, hi_p), lo_c, hi_c)
        //                     = clip(a_c a_p w, clip(a_c lo_p, lo_c, hi_c), clip(a_c hi_p, lo_c, hi_c)).
        let nlo = (&a * plo).clamp_tensor(Some(&lo), Some(&hi));
        let nhi = (&a * phi).clamp_tensor(Some(&lo), Some(&hi));
        a = &a * pa;
        lo = nlo;
        hi = nhi;
        off *= 2;
    }
    (a, lo, hi)
}

/// Bands `(L, U)` as linear corrections to GP's isolated band: a center shift and a half-width
/// change, each linear in the decision state (28 parameters). Zero corrections reproduce GP exactly,
/// so training can only move the bands where realized net P&L supports it.
pub struct BandNet {
    lin: nn::Linear,
}

impl BandNet {
    pub fn new(p: &nn::Path) -> Self {
        let cfg = nn::LinearConfig { ws_init: nn::Init::Const(0.0), bs_init: Some(nn::Init::Const(0.0)), bias: true };
        BandNet { lin: nn::linear(p / "lin", BASE_FEAT as i64, 2, cfg) }
    }

    /// `(center shift, half-width change)` in weight units, each `[B]`.
    fn corrections(&self, x: &Tensor) -> (Tensor, Tensor) {
        let out = self.lin.forward(x) * 0.01;
        (out.narrow(1, 0, 1).squeeze_dim(1), out.narrow(1, 1, 1).squeeze_dim(1))
    }

    /// The band the solver deploys: the isolated band of GP's per-day problem
    /// `alpha' w - kappa w^2/2 + b min(w, 0) - c' |dw|` with `alpha' = alpha + kappa shift` and
    /// `c' = (c / H_eff + kappa widen)_+`, so the borrow kink at zero and the weight cap act exactly
    /// as in the solver (which applies `mu += q shift`, `c += q widen` with `q = H_eff kappa`).
    fn forward(&self, x: &Tensor, g: &GpGeometry) -> (Tensor, Tensor) {
        let (shift, widen) = self.corrections(x);
        let alpha = &g.alpha + &g.kappa * shift;
        let c = (&g.c_amort + &g.kappa * widen).relu();
        let edge = |t: &Tensor| -> Tensor {
            let pos: Tensor = (&alpha - t) / &g.kappa;
            let neg: Tensor = (&alpha + &g.borrow - t) / &g.kappa;
            let zero = pos.zeros_like();
            let e = pos.where_self(&pos.ge(0.0), &neg.where_self(&neg.lt(0.0), &zero));
            e.clamp(-g.cap, g.cap)
        };
        (edge(&c), edge(&(-&c)))
    }

    /// Per-stock `(center shift, half-width change)` for the solver, which applies them to GP's own
    /// coefficients (`mu += q shift`, `c += q widen`) so zero corrections are GP exactly. `feats` holds
    /// the [`BASE_FEAT`] interpretable columns of each stock.
    pub fn corrections_for(&self, feats: &[f32], dev: Device) -> Vec<(f64, f64)> {
        let b = (feats.len() / BASE_FEAT) as i64;
        if b == 0 {
            return Vec::new();
        }
        tch::no_grad(|| {
            let x = Tensor::from_slice(feats).reshape([b, BASE_FEAT as i64]).to_device(dev);
            let (s, h) = self.corrections(&x);
            let s = Vec::<f64>::try_from(s.to_device(Device::Cpu).to_kind(Kind::Double)).unwrap();
            let h = Vec::<f64>::try_from(h.to_device(Device::Cpu).to_kind(Kind::Double)).unwrap();
            s.into_iter().zip(h).collect()
        })
    }

}

/// Per-stock inputs of GP's isolated band, each `[B]`.
struct GpGeometry {
    alpha: Tensor,
    kappa: Tensor,
    borrow: Tensor,
    c_amort: Tensor,
    cap: f64,
}

impl GpGeometry {
    fn new(p: &LearnPanel, dev: Device) -> Self {
        let f = |v: &[f32]| Tensor::from_slice(v).to_device(dev);
        GpGeometry {
            alpha: f(&p.gp_alpha),
            kappa: f(&p.kappa).clamp_min(1e-12),
            borrow: f(&p.borrow),
            c_amort: f(&p.cost) / f64::from(p.gp_scale),
            cap: f64::from(p.w_cap),
        }
    }
}

pub struct BandFit {
    pub vs: nn::VarStore,
    pub net: BandNet,
}

/// Trains bands on realized idiosyncratic net P&L of the band policy over whole panels:
/// `w r_res - kappa w^2/2 - c |w - w_pre| - b (-w)_+` (`r_res`: factor-residual return), with `w_t = clip(g_t w_{t-1}, L_t, U_t)`
/// evaluated by [`clamp_scan`]. Ineligible stock-days are forced flat.
///
/// Realized returns are mostly noise, so the gradient uses only the first `1 - VAL_FRAC` of each
/// panel's days and the returned weights are those of the epoch with the best utility on the
/// remaining, later days (the scan still runs through them, so their starting holdings are causal).
pub fn train_bands(panels: &[LearnPanel], dev: Device, seed: u64, epochs: usize) -> BandFit {
    const VAL_FRAC: f64 = 0.25;
    tch::manual_seed(seed as i64);
    let vs = nn::VarStore::new(dev);
    let mut vs_best = nn::VarStore::new(dev);
    let best_net = BandNet::new(&vs_best.root());
    let net = BandNet::new(&vs.root());
    let mut opt = nn::AdamW { wd: 1e-3, ..Default::default() }.build(&vs, 3e-3).expect("optimizer");
    struct Full {
        x: Tensor,
        geo: GpGeometry,
        elig: Tensor,
        a: Tensor,
        r_res: Tensor,
        kappa: Tensor,
        cost: Tensor,
        borrow: Tensor,
        /// `[T, 1]`: 1 on training days, 0 on validation days.
        train: Tensor,
        shape: [i64; 2],
    }
    let data: Vec<Full> = panels
        .iter()
        .map(|p| {
            let (t_len, n) = (p.t, p.n);
            let mut a = vec![1.0f32; t_len * n];
            let mut r_res = vec![0.0f32; t_len * n];
            for t in 0..t_len {
                for j in 0..n {
                    let i = t * n + j;
                    if t > 0 {
                        a[i] = p.drift(t - 1, j).unwrap_or(1.0);
                    }
                    if p.elig[i] {
                        r_res[i] = p.ret_res[i];
                    }
                }
            }
            let shape = [t_len as i64, n as i64];
            let f = |v: &[f32]| Tensor::from_slice(v).reshape(shape).to_device(dev);
            let split = ((1.0 - VAL_FRAC) * t_len as f64).round() as usize;
            let train: Vec<f32> = (0..t_len).map(|t| if t < split { 1.0 } else { 0.0 }).collect();
            Full {
                x: Tensor::from_slice(&p.feats)
                    .reshape([(t_len * n) as i64, p.n_feat as i64])
                    .narrow(1, 0, BASE_FEAT as i64)
                    .to_device(dev),
                geo: GpGeometry::new(p, dev),
                elig: Tensor::from_slice(&p.elig).reshape(shape).to_device(dev),
                a: f(&a),
                r_res: f(&r_res),
                kappa: f(&p.kappa),
                cost: f(&p.cost),
                borrow: f(&p.borrow),
                train: Tensor::from_slice(&train).reshape([shape[0], 1]).to_device(dev),
                shape,
            }
        })
        .collect();
    let n_train: f64 = data.iter().map(|d| d.train.sum(Kind::Float).double_value(&[])).sum();
    let n_val: f64 = data.iter().map(|d| d.shape[0] as f64).sum::<f64>() - n_train;
    let (mut best_val, mut best_epoch) = (f64::NEG_INFINITY, 0usize);
    for epoch in 0..epochs {
        let mut fit = Tensor::zeros([], (Kind::Float, dev));
        let mut val = 0.0;
        for d in &data {
            let (l, u) = net.forward(&d.x, &d.geo);
            let zero = l.zeros_like().reshape(d.shape);
            let l = l.reshape(d.shape).where_self(&d.elig, &zero);
            let u = u.reshape(d.shape).where_self(&d.elig, &zero);
            let (_, lo, hi) = clamp_scan(&d.a, &l, &u);
            let w = zero.clamp_tensor(Some(&lo), Some(&hi));
            let w_prev = Tensor::cat(&[w.narrow(0, 0, 1).zeros_like(), w.narrow(0, 0, d.shape[0] - 1)], 0);
            let w_pre = &d.a * w_prev;
            let pnl: Tensor = &w * &d.r_res - &d.kappa * w.square() * 0.5 - &d.cost * (&w - &w_pre).abs()
                - &d.borrow * (-&w).relu();
            let daily = pnl.sum_dim_intlist(1, true, Kind::Float);
            fit = fit + (&daily * &d.train).sum(Kind::Float);
            let held_out: Tensor = tch::no_grad(|| &daily * (1.0 - &d.train));
            val += held_out.sum(Kind::Float).double_value(&[]);
        }
        // Utility per year on each split; the validation score belongs to the weights before this step.
        let val = val * 252.0 / n_val.max(1.0);
        if val > best_val {
            best_val = val;
            best_epoch = epoch;
            vs_best.copy(&vs).expect("snapshot");
        }
        let loss = -fit * (252.0 / n_train.max(1.0));
        if (epoch + 1) % (epochs / 5).max(1) == 0 {
            println!(
                "      [e2e-bands epoch {:4}/{epochs}] net utility/yr train={:+.5} val={val:+.5}",
                epoch + 1,
                -loss.double_value(&[])
            );
        }
        opt.backward_step(&loss);
    }
    println!("      [e2e-bands] best validation utility/yr={best_val:+.5} at epoch {best_epoch}");
    BandFit { vs: vs_best, net: best_net }
}

/// Low-DOF (18-parameter), fold-invariant Rollout-Free Parallel-Scan Policy (`ScanPolicyNet`).
///
/// Initialized at zero parameters so epoch 0 reproduces `GP-Heff` bit-for-bit, then trained
/// end-to-end across ALL in-fold trading days (`T ≈ 1100..1950`) in `ceil(log2 T)` parallel GPU
/// steps via [`clamp_scan`] on exact cross-sectionally factor-neutralized net-of-cost wealth
/// (exact `c1 |dw| + c32 |dw|^1.5 + borrow`, Group-DRO across calendar years).
///
/// Outputs per stock-day:
/// - `alpha_theta`: cost-aware daily expected return combining GP alpha, calibrated forward
///   segment rates, L2 1d NTP, L1 15:25 1d/5d directional signals, and 64-bin skew/tail asymmetry.
/// - `kappa_theta`: distributional & dispersion-conditioned risk curvature.
/// - `h_theta`: per-stock dynamic effective holding horizon (cost amortization).
pub struct ScanPolicyNet {
    /// `[9]`: `[w_seg0..3, w_ntp1, w_l1_1d, w_l1_5d, w_skew, w_tail]` (global alpha scale fixed at 1.0)
    alpha_w: Tensor,
    /// `[3]`: `[k_var_rel, k_log_std, k_cs_disp]` (global risk scale fixed at user's `gamma`)
    kappa_w: Tensor,
    /// `[6]`: `[h0, h_cost_sig, h_log_sig, h_log_adv, h_var_rel, h_short_long]`
    horiz_w: Tensor,
    /// Training-panel scalar centers `[mean_f9, mean_f8, mean_f11, mean_log_disp, mean_dist_lstd]`.
    ref_means: Tensor,
}

pub struct ScanPolicyFit {
    pub vs: nn::VarStore,
    pub net: ScanPolicyNet,
}

impl ScanPolicyNet {
    pub fn new(p: &nn::Path) -> Self {
        ScanPolicyNet {
            alpha_w: p.zeros("alpha_w", &[9]),
            kappa_w: p.zeros("kappa_w", &[3]),
            horiz_w: p.zeros("horiz_w", &[6]),
            ref_means: p.zeros_no_train("ref_means", &[5]),
        }
    }

    /// Evaluates `(alpha_theta, kappa_theta, h_theta)` tensors of shape `[T, N]` on GPU.
    /// `f_alpha`: `[T, N, 9]`, `f_kappa`: `[T, N, 3]`, `f_horiz`: `[T, N, 5]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_grid(
        &self,
        gp_alpha: &Tensor,
        kappa: &Tensor,
        sigma: &Tensor,
        elig_f: &Tensor,
        f_alpha: &Tensor,
        f_kappa: &Tensor,
        f_horiz: &Tensor,
        h_eff: f64,
    ) -> (Tensor, Tensor, Tensor) {
        let aw = self.alpha_w.clamp(-2.0, 2.0);
        // Extra alpha in return units (`sigma * 1e-3 * dot(f_alpha, aw)`), cross-sectionally demeaned per day.
        let extra_raw = (f_alpha.matmul(&aw) * sigma * 1e-3) * elig_f;
        let cnt = elig_f.sum_dim_intlist([1].as_slice(), true, Kind::Float).clamp_min(1.0);
        let extra_mean = extra_raw.sum_dim_intlist([1].as_slice(), true, Kind::Float) / &cnt;
        let alpha_theta = (gp_alpha + (extra_raw - extra_mean)) * elig_f;

        let kw = self.kappa_w.clamp(-1.5, 1.5);
        let log_k = f_kappa.matmul(&kw).clamp(-1.0, 1.0);
        let kappa_theta = (kappa * log_k.exp()).clamp_min(1e-8);

        let h0 = self.horiz_w.narrow(0, 0, 1);
        let hw = self.horiz_w.narrow(0, 1, 5);
        let log_h = (h0 + f_horiz.matmul(&hw)).clamp(-1.5, 1.5);
        let h_theta = (log_h.exp() * h_eff).clamp(1.0, 150.0);

        (alpha_theta, kappa_theta, h_theta)
    }

    /// Evaluates `(alpha_theta, kappa_theta, h_theta)` for every stock-day of `p` (`[T * N]` each).
    pub fn predict_panel(&self, p: &LearnPanel, dev: Device) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        tch::no_grad(|| {
            let ref_m: Vec<f32> = Vec::try_from(self.ref_means.to_device(Device::Cpu)).unwrap();
            let (f_a, f_k, f_h) = extract_scan_feature_tensors(p, &ref_m, dev);
            let shape = [p.t as i64, p.n as i64];
            let ft = |v: &[f32]| Tensor::from_slice(v).reshape(shape).to_device(dev);
            let elig_f = Tensor::from_slice(&p.elig)
                .reshape(shape)
                .to_device(dev)
                .to_kind(Kind::Float);
            let (a, k, h) = self.forward_grid(
                &ft(&p.gp_alpha),
                &ft(&p.kappa),
                &ft(&p.sigma),
                &elig_f,
                &f_a,
                &f_k,
                &f_h,
                f64::from(p.gp_scale),
            );
            let to_v = |t: Tensor| Vec::<f32>::try_from(t.to_device(Device::Cpu).reshape([-1])).unwrap();
            (to_v(a), to_v(k), to_v(h))
        })
    }

    pub fn summary(&self) -> String {
        tch::no_grad(|| {
            let a: Vec<f32> = Vec::try_from(self.alpha_w.to_device(Device::Cpu)).unwrap();
            let k: Vec<f32> = Vec::try_from(self.kappa_w.to_device(Device::Cpu)).unwrap();
            let h: Vec<f32> = Vec::try_from(self.horiz_w.to_device(Device::Cpu)).unwrap();
            format!(
                "seg=[{:+.2},{:+.2},{:+.2},{:+.2}] ntp={:+.2} l1=[{:+.2},{:+.2}] sk/tl=[{:+.2},{:+.2}] | k=[{:+.2},{:+.2},{:+.2}] | h=[{:+.2},{:+.2},{:+.2},{:+.2},{:+.2},{:+.2}]",
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                k[0], k[1], k[2],
                h[0], h[1], h[2], h[3], h[4], h[5]
            )
        })
    }
}

/// Computes panel reference means `[mean_f9, mean_f8, mean_f11, mean_log_disp, mean_dist_lstd]` over eligible rows.
fn compute_scan_ref_means(p: &LearnPanel) -> [f32; 5] {
    let nf = p.n_feat;
    let (mut s9, mut s8, mut s11, mut sd, mut sls, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..p.t * p.n {
        if !p.elig[i] {
            continue;
        }
        let row = &p.feats[i * nf..(i + 1) * nf];
        s9 += f64::from(row[9]);
        s8 += f64::from(row[8]);
        s11 += f64::from(row[11]);
        sd += f64::from(row[DIST_COL + 5]).max(1e-3).ln();
        sls += f64::from(row[DIST_COL]);
        cnt += 1.0;
    }
    let inv = 1.0 / cnt.max(1.0);
    [
        (s9 * inv) as f32,
        (s8 * inv) as f32,
        (s11 * inv) as f32,
        (sd * inv) as f32,
        (sls * inv) as f32,
    ]
}

/// Builds `(f_alpha [T,N,9], f_kappa [T,N,3], f_horiz [T,N,5])` tensors on `dev`.
fn extract_scan_feature_tensors(p: &LearnPanel, ref_m: &[f32], dev: Device) -> (Tensor, Tensor, Tensor) {
    let (t_len, n, nf) = (p.t, p.n, p.n_feat);
    let mut fa = vec![0.0f32; t_len * n * 9];
    let mut fk = vec![0.0f32; t_len * n * 3];
    let mut fh = vec![0.0f32; t_len * n * 5];
    for i in 0..t_len * n {
        if !p.elig[i] {
            continue;
        }
        let row = &p.feats[i * nf..(i + 1) * nf];
        let a = &mut fa[i * 9..(i + 1) * 9];
        // Forward calibrated segment rates (4), L2 1d NTP (1), L1 15:25 1d & 5d (2), 64-bin skew & tail asymmetry (2).
        a[0] = row[4].clamp(-5.0, 5.0);
        a[1] = row[5].clamp(-5.0, 5.0);
        a[2] = row[6].clamp(-5.0, 5.0);
        a[3] = row[7].clamp(-5.0, 5.0);
        a[4] = (row[BASE_FEAT + 4] * 0.01).clamp(-2.5, 2.5);
        a[5] = row[DIST_COL + 6].clamp(-2.5, 2.5);
        a[6] = row[DIST_COL + 7].clamp(-2.5, 2.5);
        a[7] = row[DIST_COL + 1].clamp(-3.0, 3.0);
        a[8] = (row[DIST_COL + 3] - row[DIST_COL + 2]).clamp(-0.5, 0.5) * 4.0;

        let k = &mut fk[i * 3..(i + 1) * 3];
        k[0] = row[DIST_COL + 4].clamp(-0.5, 1.5);
        k[1] = (row[DIST_COL] - ref_m[4]).clamp(-1.5, 1.5);
        k[2] = (row[DIST_COL + 5].max(1e-3).ln() - ref_m[3]).clamp(-2.0, 2.0);

        let h = &mut fh[i * 5..(i + 1) * 5];
        h[0] = (row[9] - ref_m[0]).clamp(-3.0, 3.0);
        h[1] = (row[8] - ref_m[1]).clamp(-3.0, 3.0);
        h[2] = (row[11] - ref_m[2]).clamp(-3.0, 3.0);
        h[3] = row[DIST_COL + 4].clamp(-0.5, 1.5);
        let f_s = row[4].abs();
        let f_l = row[6].abs();
        h[4] = (f_s - f_l) / (f_s + f_l + 0.5);
    }
    let t = t_len as i64;
    let ni = n as i64;
    (
        Tensor::from_slice(&fa).reshape([t, ni, 9]).to_device(dev),
        Tensor::from_slice(&fk).reshape([t, ni, 3]).to_device(dev),
        Tensor::from_slice(&fh).reshape([t, ni, 5]).to_device(dev),
    )
}

/// Trains [`ScanPolicyNet`] end-to-end through the exact `O(log T)` associative parallel scan
/// [`clamp_scan`] over ALL in-fold days (`p.t`), with exact daily Dollar + Beta-15m factor
/// neutralization (`f_hard [T * N * 2]`), exact smooth gross cap, exact `c1 |dw| + c32 |dw|^1.5 + borrow`,
/// and scale-invariant pooled-std Group-DRO Net Sharpe across calendar years (`cost_weights` = weights
/// on `[1x, 2x, 3x]` net Sharpe, summing to 1.0).
#[allow(clippy::too_many_arguments)]
pub fn train_scan_policy(
    p: &LearnPanel,
    f_hard: &[f32], // [T * N * 2] orthonormal Dollar + Beta columns per day
    day_years: &[i32],
    cost_weights: [f64; 3],
    max_gross: f64,
    dev: Device,
    seed: u64,
    epochs: usize,
) -> ScanPolicyFit {
    tch::manual_seed(seed as i64);
    let (t_len, n) = (p.t, p.n);
    assert_eq!(f_hard.len(), t_len * n * 2);
    assert_eq!(day_years.len(), t_len);

    let vs = nn::VarStore::new(dev);
    let net = ScanPolicyNet::new(&vs.root());
    let ref_m = compute_scan_ref_means(p);
    tch::no_grad(|| {
        vs.variables()
            .get("ref_means")
            .unwrap()
            .shallow_clone()
            .copy_(&Tensor::from_slice(&ref_m).to_device(dev));
    });

    let shape = [t_len as i64, n as i64];
    let mut a_drift = vec![1.0f32; t_len * n];
    let mut r_simple = vec![0.0f32; t_len * n];
    let mut valid_day = vec![1.0f32; t_len];
    for t in 0..t_len {
        let mut any_fin = false;
        for j in 0..n {
            let i = t * n + j;
            if t > 0 {
                a_drift[i] = p.drift(t - 1, j).unwrap_or(1.0);
            }
            if p.elig[i] && p.ret[i].is_finite() {
                r_simple[i] = p.ret[i];
                any_fin = true;
            }
        }
        if !any_fin || t + 1 == t_len {
            valid_day[t] = 0.0;
        }
    }
    let valid_total: f64 = valid_day.iter().map(|&x| f64::from(x)).sum::<f64>().max(1.0);
    let valid_mask_t = Tensor::from_slice(&valid_day).to_device(dev);
    // Group valid days by calendar year (min 40 days per group) for Group-DRO!
    let mut yr_map: std::collections::BTreeMap<i32, Vec<usize>> = std::collections::BTreeMap::new();
    for (t, &y) in day_years.iter().enumerate() {
        if valid_day[t] > 0.5 {
            yr_map.entry(y).or_default().push(t);
        }
    }
    let yr_masks: Vec<(Tensor, f64)> = yr_map
        .into_values()
        .filter(|v| v.len() >= 40)
        .map(|idxs| {
            let mut m = vec![0.0f32; t_len];
            for &t in &idxs {
                m[t] = 1.0;
            }
            (Tensor::from_slice(&m).to_device(dev), idxs.len() as f64)
        })
        .collect();
    assert!(!yr_masks.is_empty(), "train_scan_policy needs at least one >=40d calendar year");

    let ft = |v: &[f32]| Tensor::from_slice(v).reshape(shape).to_device(dev);
    let elig_b = Tensor::from_slice(&p.elig).reshape(shape).to_device(dev);
    let elig_f = elig_b.to_kind(Kind::Float);
    let (f_alpha, f_kappa, f_horiz) = extract_scan_feature_tensors(p, &ref_m, dev);
    let gp_alpha = ft(&p.gp_alpha);
    let kappa = ft(&p.kappa);
    let sigma = ft(&p.sigma);
    let borrow = ft(&p.borrow);
    let c1 = ft(&p.cost);
    let c32 = ft(&p.c32);
    let drift_t = ft(&a_drift);
    let ret_t = ft(&r_simple);
    let f_h_t = Tensor::from_slice(f_hard)
        .reshape([t_len as i64, n as i64, 2])
        .to_device(dev);
    let f_h_0 = f_h_t.select(2, 0);
    let f_h_1 = f_h_t.select(2, 1);
    let cap = f64::from(p.w_cap);
    let h_eff = f64::from(p.gp_scale);
    let zero_grid = Tensor::zeros(shape, (Kind::Float, dev));
    let zero_row = Tensor::zeros([1, n as i64], (Kind::Float, dev));
    let inv_valid = 1.0 / valid_total;
    let sqrt_252 = 252.0f64.sqrt();
    // 2.5%/yr daily variance floor prevents 0/0 division while staying transparent at normal 4-15% vol.
    let var_floor = (0.025 / sqrt_252).powi(2);

    let mut opt = nn::AdamW { wd: 0.0, ..Default::default() }.build(&vs, 2e-2).expect("optimizer");
    let mut vs_best = nn::VarStore::new(dev);
    let best_net = ScanPolicyNet::new(&vs_best.root());
    vs_best.copy(&vs).expect("init copy");
    let mut best_obj = f64::NEG_INFINITY;

    for epoch in 0..epochs {
        let (alpha_th, kappa_th, h_th) =
            net.forward_grid(&gp_alpha, &kappa, &sigma, &elig_f, &f_alpha, &f_kappa, &f_horiz, h_eff);
        let c_amort = &c1 / &h_th;
        let edge = |t_cost: &Tensor| -> Tensor {
            let pos = (&alpha_th - t_cost) / &kappa_th;
            let neg = (&alpha_th + &borrow - t_cost) / &kappa_th;
            let e = pos.where_self(&pos.ge(0.0), &neg.where_self(&neg.lt(0.0), &zero_grid));
            e.clamp(-cap, cap)
        };
        let l = edge(&c_amort).where_self(&elig_b, &zero_grid);
        let u = edge(&(-&c_amort)).where_self(&elig_b, &zero_grid);

        // Exact O(log T) rollout-free associative parallel scan over all T days!
        let (_, lo, hi) = clamp_scan(&drift_t, &l, &u);
        let w_raw = zero_grid.clamp_tensor(Some(&lo), Some(&hi));

        // Exact daily Dollar + Beta-15m projection.
        let d0 = (&w_raw * &f_h_0).sum_dim_intlist([1].as_slice(), true, Kind::Float);
        let d1 = (&w_raw * &f_h_1).sum_dim_intlist([1].as_slice(), true, Kind::Float);
        let w_neut = (&w_raw - &f_h_0 * d0 - &f_h_1 * d1) * &elig_f;

        let gross_d = (w_neut.square() + 1e-12).sqrt().sum_dim_intlist([1].as_slice(), true, Kind::Float);
        let g_scale = (max_gross / gross_d.clamp_min(1e-6)).clamp_max(1.0);
        let w = &w_neut * &g_scale;

        let w_prev = Tensor::cat(&[zero_row.shallow_clone(), w.narrow(0, 0, (t_len - 1) as i64)], 0);
        let w_pre = &drift_t * w_prev;
        let dw_sq = (&w - &w_pre).square() + 1e-12;
        let adw = dw_sq.sqrt();
        let r_gross = (&w * &ret_t).sum_dim_intlist([1].as_slice(), false, Kind::Float);
        let tc = (&c1 * &adw + &c32 * dw_sq.pow_tensor_scalar(0.75))
            .sum_dim_intlist([1].as_slice(), false, Kind::Float);
        let bc = (&borrow * (-&w).relu()).sum_dim_intlist([1].as_slice(), false, Kind::Float);
        let r_net_1x = &r_gross - &tc - &bc;
        let r_net_2x = &r_gross - &tc * 2.0 - &bc;
        let r_net_3x = &r_gross - &tc * 3.0 - &bc;

        // Shared pooled daily std (monotone even in negative years, strictly scale-invariant!).
        let pooled_std = |r: &Tensor| -> Tensor {
            let mu = (r * &valid_mask_t).sum(Kind::Float) * inv_valid;
            let var = ((r - &mu).square() * &valid_mask_t).sum(Kind::Float) * inv_valid;
            (var + var_floor).sqrt()
        };
        let sd1 = pooled_std(&r_net_1x);
        let sd2 = pooled_std(&r_net_2x);
        let sd3 = pooled_std(&r_net_3x);

        let mut yr_scores = Vec::with_capacity(yr_masks.len());
        for (mask, cnt) in &yr_masks {
            let inv_c = 1.0 / *cnt;
            let sh1 = ((&r_net_1x * mask).sum(Kind::Float) * inv_c / &sd1) * sqrt_252;
            let sh2 = ((&r_net_2x * mask).sum(Kind::Float) * inv_c / &sd2) * sqrt_252;
            let sh3 = ((&r_net_3x * mask).sum(Kind::Float) * inv_c / &sd3) * sqrt_252;
            yr_scores.push(sh1 * cost_weights[0] + sh2 * cost_weights[1] + sh3 * cost_weights[2]);
        }
        let scores_t = Tensor::stack(&yr_scores, 0);
        // Smooth Group-DRO across calendar years (`tau = 1.0` in Sharpe units).
        const TAU: f64 = 1.0;
        let dro_sh = -((-&scores_t * TAU).logsumexp([0].as_slice(), false)
            - (yr_masks.len() as f64).ln())
            / TAU;
        // L2 anchor back to GP-Heff (`theta = 0`): prevents chasing small-sample noise.
        let l2_pen = (net.alpha_w.square().sum(Kind::Float)
            + net.kappa_w.square().sum(Kind::Float)
            + net.horiz_w.square().sum(Kind::Float))
            * 0.04;
        let obj = &dro_sh - &l2_pen;
        let obj_val = obj.double_value(&[]);
        if obj_val > best_obj {
            best_obj = obj_val;
            vs_best.copy(&vs).expect("snapshot");
        }
        if epoch == 0 || (epoch + 1) == epochs {
            let mean_sh = scores_t.mean(Kind::Float).double_value(&[]);
            let min_sh = scores_t.min().double_value(&[]);
            println!(
                "      [scan-policy ep {:3}/{epochs}] dro_sh={:+.3} mean_sh={:+.3} min_yr_sh={:+.3} obj={:+.3}",
                epoch + 1,
                dro_sh.double_value(&[]),
                mean_sh,
                min_sh,
                obj_val
            );
        }
        let loss = -obj;
        opt.backward_step(&loss);
    }
    println!("      [scan-policy learned] {}", best_net.summary());
    ScanPolicyFit { vs: vs_best, net: best_net }
}

/// Standalone single-stock outcome of a weight path, scored with the E2E objective.
#[derive(Debug, Clone, Copy)]
pub struct PathStats {
    /// `sum_j [w r_res - kappa w^2/2 - c |w - w_pre| - b (-w)_+]` per year.
    pub utility_yr: f64,
    /// Idiosyncratic P&L alone, per year.
    pub pnl_yr: f64,
    pub cost_yr: f64,
    pub gross: f64,
    pub turnover: f64,
}

/// Scores a post-trade weight path `w [T * N]` on a panel, with overnight drift between days.
pub fn path_stats(p: &LearnPanel, w: &[f64]) -> PathStats {
    let (mut util, mut pnl, mut cost, mut gross, mut turn) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for t in 0..p.t {
        for j in 0..p.n {
            let i = t * p.n + j;
            let w_pre = if t == 0 { 0.0 } else { f64::from(p.drift(t - 1, j).unwrap_or(1.0)) * w[i - p.n] };
            let wi = w[i];
            let r_res = if p.elig[i] { f64::from(p.ret_res[i]) } else { 0.0 };
            let c = f64::from(p.cost[i]) * (wi - w_pre).abs();
            pnl += wi * r_res;
            cost += c;
            util += wi * r_res - 0.5 * f64::from(p.kappa[i]) * wi * wi - c - f64::from(p.borrow[i]) * (-wi).max(0.0);
            gross += wi.abs();
            turn += (wi - w_pre).abs();
        }
    }
    let days = p.t.max(1) as f64;
    PathStats {
        utility_yr: util * 252.0 / days,
        pnl_yr: pnl * 252.0 / days,
        cost_yr: cost * 252.0 / days,
        gross: gross / days,
        turnover: turn / days,
    }
}

/// Weight path of the band policy `w_t = clip(g_t w_{t-1}, L_t, U_t)`; ineligible stock-days are flat.
pub fn band_path(p: &LearnPanel, bands: &[(f64, f64)]) -> Vec<f64> {
    let mut w = vec![0.0f64; p.t * p.n];
    for t in 0..p.t {
        for j in 0..p.n {
            let i = t * p.n + j;
            if !p.elig[i] {
                continue;
            }
            let w_pre = if t == 0 { 0.0 } else { f64::from(p.drift(t - 1, j).unwrap_or(1.0)) * w[i - p.n] };
            let (l, u) = bands[i];
            w[i] = w_pre.clamp(l, u.max(l));
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_scan_matches_sequential_band_policy() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (t_len, n) = (37usize, 5usize);
        let mut a = vec![0f32; t_len * n];
        let mut lo = vec![0f32; t_len * n];
        let mut hi = vec![0f32; t_len * n];
        for i in 0..t_len * n {
            a[i] = 0.9 + 0.2 * rng.random::<f32>();
            let c = rng.random::<f32>() * 2.0 - 1.0;
            let h = rng.random::<f32>() * 0.5;
            lo[i] = c - h;
            hi[i] = c + h;
        }
        let shape = [t_len as i64, n as i64];
        let tt = |v: &[f32]| Tensor::from_slice(v).reshape(shape);
        let (_, plo, phi) = clamp_scan(&tt(&a), &tt(&lo), &tt(&hi));
        let w_scan = tt(&vec![0f32; t_len * n]).clamp_tensor(Some(&plo), Some(&phi));
        let w_scan = Vec::<f32>::try_from(w_scan.reshape([-1])).unwrap();
        for j in 0..n {
            let mut w = 0f32;
            for t in 0..t_len {
                let i = t * n + j;
                w = (a[i] * w).clamp(lo[i], hi[i]);
                assert!((w - w_scan[i]).abs() < 1e-5, "t={t} j={j} seq={w} scan={}", w_scan[i]);
            }
        }
    }

    #[test]
    fn grid_band_and_interpolation_are_consistent() {
        // psi(w) = 0.002 - 0.1 w on the grid: band edges at (0.002 -/+ c) / 0.1.
        let psi: Vec<f32> = (0..GRID).map(|k| (0.002 - 0.1 * grid_w(k)) as f32).collect();
        let c = 5e-4;
        let (l, u) = grid_band(&psi, c);
        assert!((l - 0.015).abs() < 1e-6 && (u - 0.025).abs() < 1e-6, "band [{l}, {u}]");
        assert!((grid_at(&psi, 0.0123) - (0.002 - 0.1 * 0.0123)).abs() < 1e-7);
    }

    #[test]
    fn untrained_band_net_reproduces_gp_bands() {
        let vs = nn::VarStore::new(Device::Cpu);
        let net = BandNet::new(&vs.root());
        let (kappa, borrow, c_amort) = (0.01f64, 1.4e-4f64, 5e-5f64);
        let alphas = [2e-4f64, -5e-5, -3e-4, 1e-3];
        let geo = GpGeometry {
            alpha: Tensor::from_slice(&alphas),
            kappa: Tensor::from_slice(&[kappa; 4]),
            borrow: Tensor::from_slice(&[borrow; 4]),
            c_amort: Tensor::from_slice(&[c_amort; 4]),
            cap: 0.025,
        };
        let x = Tensor::from_slice(&(0..4 * BASE_FEAT).map(|k| (k as f32 * 0.37).sin()).collect::<Vec<_>>())
            .reshape([4, BASE_FEAT as i64]);
        let (l, u) = net.forward(&x, &geo);
        let (l, u) = (Vec::<f64>::try_from(l).unwrap(), Vec::<f64>::try_from(u).unwrap());
        for (b, &a) in alphas.iter().enumerate() {
            // Scalar GP isolated band with the borrow kink, as the solver sees it.
            let edge = |t: f64| {
                let (pos, neg) = ((a - t) / kappa, (a + borrow - t) / kappa);
                (if pos >= 0.0 { pos } else if neg < 0.0 { neg } else { 0.0 }).clamp(-0.025, 0.025)
            };
            assert!((l[b] - edge(c_amort)).abs() < 1e-12, "{b}: {} vs {}", l[b], edge(c_amort));
            assert!((u[b] - edge(-c_amort)).abs() < 1e-12, "{b}: {} vs {}", u[b], edge(-c_amort));
        }
        // The small-short case sits on the kink: GP's band is [0, 0].
        assert_eq!((l[1], u[1]), (0.0, 0.0));
    }

    #[test]
    fn impact_exact_marginal_reduces_to_clip_and_solves_the_crossing() {
        // Linear costate psi(w) = a - k w; band edges at (a -/+ c) / k = [0.005, 0.015].
        let (a, k, c) = (0.001f64, 0.1f64, 5e-4f64);
        let psi_v: Vec<f32> = (0..GRID).map(|g| (a - k * grid_w(g)) as f32).collect();
        let psi = Tensor::from_slice(&psi_v).unsqueeze(0);
        let w_pre_v = [-0.02f32, 0.0, 0.004, 0.01, 0.02, 0.028];
        let w_pre = Tensor::from_slice(&w_pre_v).unsqueeze(0);
        let psi_pre = interp(&psi, &w_pre);
        let ct = Tensor::from_slice(&[c as f32]).unsqueeze(0);
        let run = |c32: f32| -> Vec<f64> {
            let c32 = Tensor::from_slice(&[c32]).unsqueeze(0);
            let v = impact_exact_marginal(&psi, &w_pre, &psi_pre, &ct, &c32, W_MAX);
            Vec::<f64>::try_from(v.reshape([-1]).to_kind(Kind::Double)).unwrap()
        };
        for (b, &wp) in w_pre_v.iter().enumerate() {
            let clip = (a - k * f64::from(wp)).clamp(-c, c);
            assert!((run(0.0)[b] - clip).abs() < 1e-7, "c32 = 0 at {wp}: {} vs {clip}", run(0.0)[b]);
        }
        let c32 = 0.003f64;
        let v = run(c32 as f32);
        for (b, &wp) in w_pre_v.iter().enumerate() {
            let wp = f64::from(wp);
            let p0 = a - k * wp;
            if p0.abs() <= c {
                assert!((v[b] - p0).abs() < 1e-7, "inside the band V' = psi");
                continue;
            }
            // Analytic root of a - k w = side (c + 1.5 c32 sqrt(|w - wp|)) by dense search.
            let side = p0.signum();
            let (mut best, mut w) = (f64::INFINITY, 0.0);
            for s in 0..=200_000 {
                let cand = wp + side * 0.06 * s as f64 / 200_000.0;
                if cand.abs() > W_MAX {
                    break;
                }
                let gap = ((a - k * cand) - side * (c + 1.5 * c32 * (cand - wp).abs().sqrt())).abs();
                if gap < best {
                    best = gap;
                    w = cand;
                }
            }
            let want = a - k * w;
            assert!((v[b] - want).abs() < 2e-6, "w_pre {wp}: V' {} vs psi(w*) {want}", v[b]);
            assert!(v[b].abs() > c, "impact makes the marginal value exceed the linear cost");
        }
    }

    /// Panel with persistent per-stock AR(1) signals `x` and next-day residual returns
    /// `r = sigma beta x + noise`, all eligible except a block of names that leaves the universe.
    fn synthetic_panel(t: usize, n: usize, beta: f64, feedback: f64, seed: u64) -> LearnPanel {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let n_feat = BASE_FEAT + RATE_FEAT;
        let mut gauss = || {
            let (u1, u2): (f64, f64) = (rng.random::<f64>().max(1e-12), rng.random::<f64>());
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };
        let mut p = LearnPanel {
            t,
            n,
            elig: vec![true; t * n],
            n_feat,
            feats: vec![0.0; t * n * n_feat],
            sigma: vec![0.02; t * n],
            kappa: vec![1e-3; t * n],
            cost: vec![5e-4; t * n],
            borrow: vec![0.0; t * n],
            alpha1: vec![0.0; t * n],
            gp_alpha: vec![0.0; t * n],
            reward: vec![0.0; t * n],
            c32: vec![0.0; t * n],
            gp_scale: 10.0,
            w_cap: 0.03,
            ret_res: vec![0.0; t * n],
            ret: vec![0.0; t * n],
            shadow_long: vec![0.0; t * n],
            shadow_short: vec![0.0; t * n],
        };
        let (mut x, mut shock) = (vec![0.0f64; n], vec![0.0f64; n]);
        for tt in 0..t {
            for j in 0..n {
                // The score reacts to yesterday's return surprise (`feedback`): a later state is then
                // correlated with return noise inside any multi-day path that contains it.
                x[j] = 0.95 * x[j] + 0.31 * gauss() + feedback * shock[j];
                let i = tt * n + j;
                p.feats[i * n_feat + BASE_FEAT] = x[j] as f32;
                p.feats[i * n_feat + 12] = 0.6;
                shock[j] = gauss();
                let r = 0.02 * (beta * x[j] + shock[j]);
                p.ret_res[i] = r as f32;
                p.ret[i] = r as f32;
                // Names 0..n/4 leave the universe after day t/2.
                if j < n / 4 && tt > t / 2 {
                    p.elig[i] = false;
                }
            }
        }
        p.ret[(t - 1) * n..].iter_mut().for_each(|v| *v = f32::NAN);
        p
    }

    #[test]
    fn consistent_head_recovers_the_one_day_drift_at_every_horizon() {
        let beta = 0.05;
        // With scores that react to returns (-0.5: reversal-like), least squares on realized path
        // sums is biased; the start-day instrument is not.
        for feedback in [0.0, -0.5] {
            let train = synthetic_panel(400, 300, beta, feedback, 11);
            let val = synthetic_panel(120, 300, beta, feedback, 12);
            let col = [BASE_FEAT];
            for horizons in [&[1usize][..], &CONSISTENT_HORIZONS[..]] {
                let head = ConsistentHead::fit(&[&train], &val, &col, horizons, &[0.0], 1.0);
                let b = head.beta()[0];
                assert!((b - beta).abs() < 0.015, "feedback {feedback}, horizons {horizons:?}: beta {b} vs {beta}");
                // The cumulative path forecast is calibrated at every horizon.
                let m = head.predict(&train);
                for h in [5usize, 20] {
                    let (ic, slope) = horizon_diag(&train, &m, h);
                    assert!(ic > 0.0 && (slope - 1.0).abs() < 0.3, "h {h}: ic {ic} slope {slope}");
                }
            }
        }
    }

    #[test]
    fn scalar_impact_target_matches_the_crossing() {
        let (a, k, c, c32) = (0.001f64, 0.1f64, 5e-4f64, 0.003f64);
        let psi: Vec<f32> = (0..GRID).map(|g| (a - k * grid_w(g)) as f32).collect();
        for wp in [-0.02f64, 0.0, 0.01, 0.022] {
            let w = impact_exact_target(&psi, wp, c, 0.0, 0.025);
            assert!((w - wp.clamp(0.005, 0.015)).abs() < 1e-6, "no impact: clip to the band, {wp} -> {w}");
            let w = impact_exact_target(&psi, wp, c, c32, 0.025);
            let p = a - k * w;
            if (a - k * wp).abs() > c {
                let want = (c + 1.5 * c32 * (w - wp).abs().sqrt()) * (a - k * wp).signum();
                assert!((p - want).abs() < 1e-7 && (w - wp).abs() < (wp.clamp(0.005, 0.015) - wp).abs(), "{wp} -> {w}");
            }
        }
    }

    #[test]
    fn a_holding_past_the_cap_is_cut_back_and_valued_at_the_forced_sale() {
        let (k, c, c32, cap, wp) = (0.1f64, 5e-4f64, 0.003f64, 0.012f64, 0.02f64);
        let forced = -(c + 1.5 * c32 * (wp - cap).sqrt());
        let marginal = |psi_v: &[f32]| -> f64 {
            let psi = Tensor::from_slice(psi_v).unsqueeze(0);
            let w = Tensor::from_slice(&[wp as f32]).unsqueeze(0);
            let one = |v: f64| Tensor::from_slice(&[v as f32]).unsqueeze(0);
            let v = impact_exact_marginal(&psi, &w, &interp(&psi, &w), &one(c), &one(c32), cap);
            Vec::<f64>::try_from(v.reshape([-1]).to_kind(Kind::Double)).unwrap()[0]
        };
        // Wants to hold about +1% (band [0.005, 0.015] straddles the cap): stops at the cap and the
        // marginal unit is worth minus the forced sale's marginal cost, although psi(w_pre) < c.
        let psi: Vec<f32> = (0..GRID).map(|g| (0.001 - k * grid_w(g)) as f32).collect();
        assert!((impact_exact_target(&psi, wp, c, c32, cap) - cap).abs() < 1e-9);
        assert!((marginal(&psi) - forced).abs() < 1e-6, "{} vs {forced}", marginal(&psi));
        // Wants to be flat-to-short: sells through the cap to the crossing (inside ±cap), V' = psi(w*).
        let psi: Vec<f32> = (0..GRID).map(|g| (-0.0013 - k * grid_w(g)) as f32).collect();
        let w = impact_exact_target(&psi, wp, c, c32, cap);
        let p = -0.0013 - k * w;
        assert!(w < cap && w > -cap && (p + c + 1.5 * c32 * (wp - w).sqrt()).abs() < 1e-7, "{w}");
        assert!((marginal(&psi) - p).abs() < 1e-5, "{} vs {p}", marginal(&psi));
    }

    #[test]
    fn path_moments_and_consistent_head_match_scalar_reference() {
        // Random multi-column panel (c = 24 > 16 to exercise the FP64 GEMM path!) with truncated runs.
        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        let make_panel = |t: usize, n: usize, rng: &mut rand::rngs::StdRng| -> LearnPanel {
            let n_feat = 24usize;
            let mut p = LearnPanel {
                t,
                n,
                elig: vec![true; t * n],
                n_feat,
                feats: (0..t * n * n_feat).map(|_| rng.random_range(-2.0f32..2.0)).collect(),
                sigma: (0..t * n).map(|_| rng.random_range(0.008f32..0.04)).collect(),
                kappa: vec![1e-3; t * n],
                cost: vec![5e-4; t * n],
                borrow: vec![0.0; t * n],
                alpha1: vec![0.0; t * n],
                gp_alpha: vec![0.0; t * n],
                reward: vec![0.0; t * n],
                c32: vec![0.0; t * n],
                gp_scale: 10.0,
                w_cap: 0.03,
                ret_res: (0..t * n).map(|_| rng.random_range(-0.04f32..0.04)).collect(),
                ret: vec![0.0; t * n],
                shadow_long: vec![0.0; t * n],
                shadow_short: vec![0.0; t * n],
            };
            // Truncate paths mid-panel and on last day.
            for tt in 0..t {
                for j in 0..n {
                    let i = tt * n + j;
                    p.ret[i] = p.ret_res[i];
                    if (j % 5 == 0 && tt >= t / 3 && tt <= t / 2) || (j % 7 == 0 && tt > 2 * t / 3) {
                        p.elig[i] = false;
                    }
                    if (j + tt) % 37 == 0 {
                        p.ret[i] = f32::NAN;
                    }
                }
            }
            p.ret[(t - 1) * n..].fill(f32::NAN);
            p
        };
        let train = make_panel(90, 40, &mut rng);
        let val = make_panel(45, 40, &mut rng);
        let cols: Vec<usize> = (0..24).collect();

        // Scalar reference implementation of `path_moments` (pre-optimization formula).
        let scalar_ref = |p: &LearnPanel, cols: &[usize], horizons: &[usize], sd: &[f64]| -> PathMoments {
            let c = cols.len();
            let dm = day_means_u(p, cols);
            let mut acc = PathMoments::zero(c);
            for j in 0..p.n {
                let mut t = 0usize;
                while t < p.t {
                    if !on_path(p, t * p.n + j) {
                        t += 1;
                        continue;
                    }
                    let a = t;
                    while t < p.t && on_path(p, t * p.n + j) {
                        t += 1;
                    }
                    let b = t;
                    let mut u_cum = vec![0.0f64; (b - a + 1) * c];
                    let mut y_cum = vec![0.0f64; b - a + 1];
                    for (k, tt) in (a..b).enumerate() {
                        let i = tt * p.n + j;
                        let (f, sg) = (&p.feats[i * p.n_feat..(i + 1) * p.n_feat], f64::from(p.sigma[i]));
                        for (q, &col) in cols.iter().enumerate() {
                            u_cum[(k + 1) * c + q] = u_cum[k * c + q] + sg * f64::from(f[col]) - dm[tt * c + q];
                        }
                        y_cum[k + 1] = y_cum[k] + f64::from(p.ret_res[i]);
                    }
                    for s in 0..b - a {
                        let sg0 = f64::from(p.sigma[(a + s) * p.n + j]).max(1e-4);
                        let z: Vec<f64> = (0..c)
                            .map(|q| (u_cum[(s + 1) * c + q] - u_cum[s * c + q]) / (sg0 * sd[q]))
                            .collect();
                        let mut last_end = usize::MAX;
                        for &h in horizons {
                            let e = (s + h).min(b - a);
                            if e == last_end {
                                break;
                            }
                            last_end = e;
                            let hh = (e - s) as f64;
                            let w = 1.0 / hh;
                            let x: Vec<f64> = (0..c)
                                .map(|q| (u_cum[e * c + q] - u_cum[s * c + q]) / (sg0 * sd[q]))
                                .collect();
                            let lim = REWARD_TARGET_CLIP * hh.sqrt();
                            let y = ((y_cum[e] - y_cum[s]) / sg0).clamp(-lim, lim);
                            for q in 0..c {
                                acc.zy[q] += w * z[q] * y;
                                for r in 0..c {
                                    acc.zx[q * c + r] += w * z[q] * x[r];
                                }
                            }
                            acc.w += w;
                        }
                    }
                }
            }
            acc
        };

        let ones = vec![1.0f64; cols.len()];
        let m1_ref = scalar_ref(&train, &cols, &[1], &ones);
        let (diag_fast, w1_fast) = single_day_diag_moment(&train, &cols);
        assert!((w1_fast - m1_ref.w).abs() < 1e-12);
        for q in 0..cols.len() {
            let ref_d = m1_ref.zx[q * cols.len() + q];
            assert!((diag_fast[q] - ref_d).abs() <= 1e-11 * ref_d.abs().max(1.0));
        }

        let sd: Vec<f64> = (0..cols.len()).map(|q| (diag_fast[q] / w1_fast).sqrt().max(1e-8)).collect();
        let tr_fast = path_moments(&train, &cols, &CONSISTENT_HORIZONS, &sd);
        let tr_ref = scalar_ref(&train, &cols, &CONSISTENT_HORIZONS, &sd);
        assert!((tr_fast.w - tr_ref.w).abs() <= 1e-11 * tr_ref.w);
        for (a, b) in tr_fast.zx.iter().zip(&tr_ref.zx) {
            assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0), "zx mismatch: {a} vs {b}");
        }
        for (a, b) in tr_fast.zy.iter().zip(&tr_ref.zy) {
            assert!((a - b).abs() <= 1e-10 * b.abs().max(1.0), "zy mismatch: {a} vs {b}");
        }

        // Verify ConsistentHead::fit picks the exact same lambda and beta as the scalar reference.
        let head_fast = ConsistentHead::fit(&[&train], &val, &cols, &CONSISTENT_HORIZONS, &ConsistentHead::LAMBDAS, 1.0);
        let va_ref = scalar_ref(&val, &cols, &CONSISTENT_HORIZONS, &sd);
        let mut tr_n = tr_ref;
        let wn = tr_n.w.max(1e-300);
        tr_n.zx.iter_mut().for_each(|v| *v /= wn);
        tr_n.zy.iter_mut().for_each(|v| *v /= wn);
        let mut best: Option<(f64, f64, Vec<f64>)> = None;
        for &lam in &ConsistentHead::LAMBDAS {
            let mut a = tr_n.zx.clone();
            (0..cols.len()).for_each(|k| a[k * cols.len() + k] += lam);
            let b_std = lin_solve(&a, &tr_n.zy, cols.len());
            let viol = va_ref.violation(&b_std);
            if best.as_ref().is_none_or(|(v, _, _)| viol < *v) {
                best = Some((viol, lam, b_std));
            }
        }
        let (_, lam_ref, b_std_ref) = best.unwrap();
        assert_eq!(head_fast.lambda, lam_ref, "ridge lambda mismatch");
        for (bf, (br, s)) in head_fast.beta().iter().zip(b_std_ref.iter().zip(&sd)) {
            let b_ref = br / s;
            assert!((bf - b_ref).abs() <= 1e-9 * b_ref.abs().max(1.0), "beta mismatch: {bf} vs {b_ref}");
        }
    }

    #[test]
    fn horizon_diag_matches_naive_scan() {
        let mut train = synthetic_panel(120, 45, 0.04, -0.3, 77);
        // Add mid-series gaps to exercise truncated runs.
        for j in 0..45 {
            if j % 3 == 0 {
                train.elig[40 * 45 + j] = false;
            }
            if j % 4 == 0 {
                train.ret[75 * 45 + j] = f32::NAN;
            }
        }
        let m: Vec<f32> = (0..train.t * train.n)
            .map(|i| train.feats[i * train.n_feat + BASE_FEAT] * 0.002)
            .collect();
        for h in [1usize, 5, 20, 60] {
            let (ic_fast, sl_fast) = horizon_diag(&train, &m, h);
            let mut a = [0.0f64; 7];
            let mut cnt = 0.0f64;
            for j in 0..train.n {
                for s in 0..train.t.saturating_sub(h) {
                    if !(0..h).all(|k| on_path(&train, (s + k) * train.n + j)) {
                        continue;
                    }
                    let (mut cm, mut y) = (0.0f64, 0.0f64);
                    for k in 0..h {
                        let i = (s + k) * train.n + j;
                        cm += f64::from(m[i]);
                        y += f64::from(train.ret_res[i]);
                    }
                    let x = f64::from(m[s * train.n + j]);
                    a[0] += x; a[1] += y; a[2] += x * x; a[3] += y * y;
                    a[4] += x * y; a[5] += x * y; a[6] += x * cm;
                    cnt += 1.0;
                }
            }
            let cov = a[4] / cnt - a[0] * a[1] / (cnt * cnt);
            let ic_ref = cov / ((a[2] / cnt - (a[0] / cnt).powi(2)) * (a[3] / cnt - (a[1] / cnt).powi(2))).sqrt().max(1e-300);
            let sl_ref = if a[6].abs() > 1e-300 { a[5] / a[6] } else { f64::NAN };
            assert!((ic_fast - ic_ref).abs() < 1e-12, "h={h} ic {ic_fast} vs {ic_ref}");
            assert!((sl_fast - sl_ref).abs() < 1e-12, "h={h} slope {sl_fast} vs {sl_ref}");
        }
    }

    /// A job trains hundreds of 300-round heads. Training must hold no device memory after it
    /// returns: the per-round graph capture this replaced ran jobs 43413/43414 out of memory.
    #[test]
    fn fused_training_returns_device_memory_across_heads() {
        let dev = Device::cuda_if_available();
        if !dev.is_cuda() || std::env::var_os("NTP_EAGER_COSTATE").is_some() {
            return;
        }
        let settled_mib = || fused_kernels::cuda_settled_memory_mib(0);
        let panels = [synthetic_panel(200, 300, 0.05, -0.2, 5), synthetic_panel(150, 300, 0.05, -0.2, 6)];
        let mut fit = train_costate(&panels, dev, 1, 60, 25, None);
        let first = settled_mib();
        for seed in 2..8 {
            fit = train_costate(&panels, dev, seed, 60, 25, Some(&fit.vs));
        }
        drop(fit);
        let last = settled_mib();
        eprintln!("(allocated, reserved) MiB after head 1: {first:?}, after head 7: {last:?}");
        assert!(
            last.0 <= first.0 + 1.0 && last.1 <= first.1 + 2.0,
            "fused costate training holds device memory: {first:?} MiB after one head, {last:?} after seven"
        );
    }

    #[test]
    fn fused_bellman_matches_eager_with_shadows_exits_and_warm_init() {
        let dev = Device::cuda_if_available();
        if !dev.is_cuda() {
            return;
        }
        let mut p = synthetic_panel(40, 24, 0.05, -0.2, 55);
        p.w_cap = 0.015; // exercises above-cap holdings since W_MAX = 0.03
        for i in 0..p.t * p.n {
            p.c32[i] = 0.008;
            p.borrow[i] = 1e-4;
            p.reward[i] = (i as f32 * 0.13).sin() * 4e-4;
            p.shadow_long[i] = (i as f32 * 0.07).cos() * 2e-4;
            p.shadow_short[i] = (i as f32 * 0.11).sin() * 2e-4;
        }
        let d = PanelTensors::new(&p, dev);
        tch::manual_seed(77);
        let vs = nn::VarStore::new(dev);
        let net = CostateNet::new(&vs.root(), p.n_feat, 128);
        let idx = Tensor::from_slice(&d.starts).to_device(dev);
        let nxt = d.next.index_select(0, &idx);
        let w_grid = Tensor::from_slice(&(0..GRID).map(|k| grid_w(k) as f32).collect::<Vec<_>>())
            .to_device(dev)
            .unsqueeze(0);
        let short = w_grid.lt(0.0).to_kind(Kind::Float);
        let sign_w = w_grid.sign();

        // One forward pass feeds both arms: this checks the Bellman kernel, and two separate
        // matmuls need not agree to 1e-4 when other tests share the GPU.
        let (psi1_net, hold1_net) =
            tch::no_grad(|| net.forward(&d.feats.index_select(0, &nxt), &d.sigma.index_select(0, &nxt)));
        // Eager Bellman target reference (with shadows, impact, above-cap, universe exits).
        let (ref_yp_norm, ref_yh): (Tensor, Tensor) = tch::no_grad(|| {
            let flow = d
                .shadow_long
                .index_select(0, &nxt)
                .unsqueeze(1)
                .where_self(&w_grid.ge(0.0), &d.shadow_short.index_select(0, &nxt).unsqueeze(1));
            let psi1 = &psi1_net - flow;
            let g = d.drift.index_select(0, &idx).unsqueeze(1);
            let wg = &w_grid * &g;
            let psi_at = interp(&psi1, &wg);
            let hold_at = interp(&hold1_net, &wg);
            let c1 = d.cost.index_select(0, &nxt).unsqueeze(1);
            let c32 = d.c32.index_select(0, &nxt).unsqueeze(1);
            let ok = d.next_ok.index_select(0, &idx).unsqueeze(1);
            let cont = impact_exact_marginal(&psi1, &wg, &psi_at, &c1, &c32, d.w_cap) * &g;
            let exit = -(&c1 + wg.abs().sqrt() * &c32 * 1.5) * &g * &sign_w;
            let cont = cont.where_self(&ok, &exit);
            let y = d.reward.index_select(0, &idx).unsqueeze(1) - d.kappa.index_select(0, &idx).unsqueeze(1) * &w_grid
                + d.borrow.index_select(0, &idx).unsqueeze(1) * &short
                + cont;
            let s = d.sigma.index_select(0, &idx).unsqueeze(1);
            let inside = psi_at.abs().lt_tensor(&c1).logical_and(&ok).to_kind(Kind::Float);
            let hold = 1.0 + &g * inside * hold_at;
            (y / (s * PSI_UNIT), hold)
        });

        let (fused_yp_norm, fused_yh) = tch::no_grad(|| {
            let flow = d
                .shadow_long
                .index_select(0, &nxt)
                .unsqueeze(1)
                .where_self(&w_grid.ge(0.0), &d.shadow_short.index_select(0, &nxt).unsqueeze(1));
            let psi1_c = (&psi1_net - flow).contiguous();
            fused_kernels::costate_bellman_target(
                &psi1_c,
                &hold1_net.contiguous(),
                &d.drift.index_select(0, &idx).contiguous(),
                &d.next_ok.index_select(0, &idx).contiguous(),
                &d.cost.index_select(0, &nxt).contiguous(),
                &d.c32.index_select(0, &nxt).contiguous(),
                &d.reward.index_select(0, &idx).contiguous(),
                &d.kappa.index_select(0, &idx).contiguous(),
                &d.borrow.index_select(0, &idx).contiguous(),
                &d.sigma.index_select(0, &idx).contiguous(),
                W_MAX,
                PSI_UNIT,
                d.w_cap,
                true,
            )
        });
        let diff_psi = (ref_yp_norm - fused_yp_norm).abs().max().double_value(&[]);
        let diff_hold = (ref_yh - fused_yh).abs().max().double_value(&[]);
        assert!(diff_psi < 1e-4, "fused Bellman y_psi_norm max diff {diff_psi}");
        assert!(diff_hold < 1e-4, "fused Bellman y_hold max diff {diff_hold}");

        // Exercise full `train_costate` fused path including `init: Some(&vs)` warm start and `rounds = 0`.
        let fit1 = train_costate(std::slice::from_ref(&p), dev, 101, 2, 16, None);
        let fit2 = train_costate(std::slice::from_ref(&p), dev, 102, 2, 16, Some(&fit1.vs));
        let fit0 = train_costate(std::slice::from_ref(&p), dev, 103, 0, 1, Some(&fit2.vs));
        let (p2, h2) = fit2.net.grids(&p.feats[..p.n_feat * 4], &p.sigma[..4], dev);
        let (p0, h0) = fit0.net.grids(&p.feats[..p.n_feat * 4], &p.sigma[..4], dev);
        assert_eq!(p2, p0);
        assert_eq!(h2, h0);
    }

    #[test]
    fn bellman_trainer_matches_eager_end_to_end_across_rounds_shadows_exits_and_caps() {
        use tch::nn::OptimizerConfig;
        let dev = Device::cuda_if_available();
        if !dev.is_cuda() {
            return;
        }
        // Two panels with different `w_cap`, shadows, impact, borrow, and forced universe exits.
        let mut p1 = synthetic_panel(30, 20, 0.05, -0.2, 81);
        let mut p2 = synthetic_panel(25, 18, 0.05, -0.2, 82);
        p1.w_cap = 0.014;
        p2.w_cap = 0.021;
        for (pi, p) in [&mut p1, &mut p2].into_iter().enumerate() {
            for i in 0..p.t * p.n {
                p.c32[i] = 0.009;
                p.borrow[i] = 1.2e-4;
                p.reward[i] = ((i + pi * 17) as f32 * 0.13).sin() * 4e-4;
                p.shadow_long[i] = ((i + pi * 7) as f32 * 0.07).cos() * 2.5e-4;
                p.shadow_short[i] = ((i + pi * 11) as f32 * 0.11).sin() * 2.5e-4;
                // Force ~15% universe exits on interior days so `next_ok == false` is exercised.
                if (i + pi * 3) % 7 == 0 && i >= p.n {
                    p.elig[i] = false;
                }
            }
        }
        let panels = [p1, p2];
        let data: Vec<PanelTensors> = panels.iter().map(|p| PanelTensors::new(p, dev)).collect();
        let n_feat = panels[0].n_feat;

        // Warm-start source weights.
        tch::manual_seed(999);
        let vs_init = nn::VarStore::new(dev);
        let _net_init = CostateNet::new(&vs_init.root(), n_feat, 128);

        let init_model = || {
            let vs = nn::VarStore::new(dev);
            let net = CostateNet::new(&vs.root(), n_feat, 128);
            tch::no_grad(|| {
                let rows: Vec<Tensor> = data
                    .iter()
                    .map(|d| d.feats.index_select(0, &Tensor::from_slice(&d.starts).to_device(dev)))
                    .collect();
                let all = Tensor::cat(&rows, 0);
                let mean = all.mean_dim([0].as_slice(), false, Kind::Float);
                let sd = all.std_dim([0].as_slice(), false, false).clamp_min(1e-6);
                let vars = vs.variables();
                vars.get("x_mean").unwrap().shallow_clone().copy_(&mean);
                vars.get("x_sd").unwrap().shallow_clone().copy_(&sd);
                let src = vs_init.variables();
                for (name, t) in vars.iter().filter(|(k, _)| !k.starts_with("x_")) {
                    t.shallow_clone().copy_(&src[name]);
                }
            });
            (vs, net)
        };

        let (vs_eager, net_eager) = init_model();
        let (mut vs_tgt, tgt_eager) = init_model();
        let (vs_fused, net_fused) = init_model();

        // Compact multi-panel arrays (identical to `train_costate_fused`).
        let (
            x_cur_raw, x_nxt_raw, x_cur_norm, x_nxt_norm, s_nxt, sh_l, sh_s, drift, next_ok_bool,
            next_ok_u8, c1, c32, rew, kap, bor, s_cur, w_cap, total_m,
        ) = tch::no_grad(|| {
            let (mut xcr, mut xnr, mut xc, mut xn) = (vec![], vec![], vec![], vec![]);
            let (mut sn, mut shl, mut shs, mut dr) = (vec![], vec![], vec![], vec![]);
            let (mut okb, mut oku, mut c1v, mut c32v) = (vec![], vec![], vec![], vec![]);
            let (mut rw, mut kp, mut br, mut sc, mut wc) = (vec![], vec![], vec![], vec![], vec![]);
            let mut tot = 0i64;
            for d in &data {
                let idx_t = Tensor::from_slice(&d.starts).to_device(dev);
                let nxt_t = d.next.index_select(0, &idx_t);
                let m_p = idx_t.size()[0];
                let f_c = d.feats.index_select(0, &idx_t);
                let f_n = d.feats.index_select(0, &nxt_t);
                xc.push(((&f_c - &net_fused.x_mean) / &net_fused.x_sd).contiguous());
                xn.push(((&f_n - &net_fused.x_mean) / &net_fused.x_sd).contiguous());
                xcr.push(f_c.contiguous());
                xnr.push(f_n.contiguous());
                sn.push(d.sigma.index_select(0, &nxt_t).contiguous());
                shl.push(d.shadow_long.index_select(0, &nxt_t).contiguous());
                shs.push(d.shadow_short.index_select(0, &nxt_t).contiguous());
                dr.push(d.drift.index_select(0, &idx_t).contiguous());
                let ok_t = d.next_ok.index_select(0, &idx_t);
                okb.push(ok_t.contiguous());
                oku.push(ok_t.to_kind(Kind::Uint8).contiguous());
                c1v.push(d.cost.index_select(0, &nxt_t).contiguous());
                c32v.push(d.c32.index_select(0, &nxt_t).contiguous());
                rw.push(d.reward.index_select(0, &idx_t).contiguous());
                kp.push(d.kappa.index_select(0, &idx_t).contiguous());
                br.push(d.borrow.index_select(0, &idx_t).contiguous());
                sc.push(d.sigma.index_select(0, &idx_t).contiguous());
                wc.push(Tensor::full([m_p], d.w_cap, (Kind::Float, dev)));
                tot += m_p;
            }
            (
                Tensor::cat(&xcr, 0), Tensor::cat(&xnr, 0), Tensor::cat(&xc, 0), Tensor::cat(&xn, 0),
                Tensor::cat(&sn, 0), Tensor::cat(&shl, 0), Tensor::cat(&shs, 0), Tensor::cat(&dr, 0),
                Tensor::cat(&okb, 0), Tensor::cat(&oku, 0), Tensor::cat(&c1v, 0), Tensor::cat(&c32v, 0),
                Tensor::cat(&rw, 0), Tensor::cat(&kp, 0), Tensor::cat(&br, 0), Tensor::cat(&sc, 0),
                Tensor::cat(&wc, 0), tot,
            )
        });

        const ROUNDS: usize = 3;
        const STEPS: usize = 4;
        const BATCH: i64 = 128;
        tch::manual_seed(54321);
        let round_indices: Vec<Tensor> = (0..ROUNDS)
            .map(|_| Tensor::randint(total_m, [STEPS as i64, BATCH], (Kind::Int64, dev)))
            .collect();

        // Arm A: Eager multi-round Bellman + AdamW with per-row `w_cap`.
        let mut opt = nn::AdamW { wd: 1e-4, ..Default::default() }.build(&vs_eager, 1e-3).unwrap();
        let w_grid = Tensor::from_slice(&(0..GRID).map(|k| grid_w(k) as f32).collect::<Vec<_>>())
            .to_device(dev)
            .unsqueeze(0);
        let short = w_grid.lt(0.0).to_kind(Kind::Float);
        let sign_w = w_grid.sign();
        let mut eager_loss = 0.0f64;
        for idx_r in &round_indices {
            vs_tgt.copy(&vs_eager).unwrap();
            for step in 0..STEPS as i64 {
                let idx = idx_r.select(0, step);
                let x = x_cur_raw.index_select(0, &idx);
                let s = s_cur.index_select(0, &idx);
                let (y_psi, y_hold) = tch::no_grad(|| {
                    let (psi1, hold1) =
                        tgt_eager.forward(&x_nxt_raw.index_select(0, &idx), &s_nxt.index_select(0, &idx));
                    let flow = sh_l
                        .index_select(0, &idx)
                        .unsqueeze(1)
                        .where_self(&w_grid.ge(0.0), &sh_s.index_select(0, &idx).unsqueeze(1));
                    let psi1 = &psi1 - flow;
                    let g = drift.index_select(0, &idx).unsqueeze(1);
                    let wg = &w_grid * &g;
                    let psi_at = interp(&psi1, &wg);
                    let hold_at = interp(&hold1, &wg);
                    let c1_b = c1.index_select(0, &idx).unsqueeze(1);
                    let c32_b = c32.index_select(0, &idx).unsqueeze(1);
                    let ok = next_ok_bool.index_select(0, &idx).unsqueeze(1);
                    let cap_b = w_cap.index_select(0, &idx).unsqueeze(1);
                    let start = wg.clamp_tensor(Some(&(-&cap_b)), Some(&cap_b));
                    let marginal = |side: f64| -> Tensor {
                        let mut lo = start.shallow_clone();
                        let mut hi = &cap_b * side;
                        for _ in 0..24 {
                            let mid: Tensor = (&lo + &hi) * 0.5;
                            let cost = &c1_b + (&mid - &wg).abs().sqrt() * &c32_b * 1.5;
                            let ge_ok = (interp(&psi1, &mid) * side - cost).ge(0.0);
                            lo = mid.where_self(&ge_ok, &lo);
                            hi = hi.where_self(&ge_ok, &mid);
                        }
                        (&c1_b + (&lo - &wg).abs().sqrt() * &c32_b * 1.5) * side
                    };
                    let (buy, sell) = (marginal(1.0), marginal(-1.0));
                    let inside = buy.where_self(
                        &psi_at.gt_tensor(&c1_b),
                        &sell.where_self(&psi_at.lt_tensor(&(-&c1_b)), &psi_at),
                    );
                    let vp = sell.where_self(
                        &wg.gt_tensor(&cap_b),
                        &buy.where_self(&wg.lt_tensor(&(-&cap_b)), &inside),
                    );
                    let cont = vp * &g;
                    let exit = -(&c1_b + wg.abs().sqrt() * &c32_b * 1.5) * &g * &sign_w;
                    let cont = cont.where_self(&ok, &exit);
                    let y = rew.index_select(0, &idx).unsqueeze(1)
                        - kap.index_select(0, &idx).unsqueeze(1) * &w_grid
                        + bor.index_select(0, &idx).unsqueeze(1) * &short
                        + cont;
                    let in_band = psi_at.abs().lt_tensor(&c1_b).logical_and(&ok).to_kind(Kind::Float);
                    let hold = 1.0 + &g * in_band * hold_at;
                    (y, hold)
                });
                let (psi, hold) = net_eager.forward(&x, &s);
                let scale = s.unsqueeze(1) * PSI_UNIT;
                let loss = ((&psi - &y_psi) / &scale).square().mean(Kind::Float)
                    + ((&hold - &y_hold) / 30.0).square().mean(Kind::Float);
                eager_loss = loss.double_value(&[]);
                opt.backward_step(&loss);
            }
        }

        // Arm B: Fused in-graph `CostateBellmanTrainer`.
        let vars_f = vs_fused.variables();
        let names = ["l0.weight", "l0.bias", "l1.weight", "l1.bias", "out.weight", "out.bias"];
        let ps: Vec<Tensor> = names.iter().map(|k| vars_f.get(*k).unwrap().shallow_clone()).collect();
        let ms: Vec<Tensor> = ps.iter().map(Tensor::zeros_like).collect();
        let vs_sq: Vec<Tensor> = ps.iter().map(Tensor::zeros_like).collect();
        let mut trainer = fused_kernels::CostateBellmanTrainer::new(
            &x_cur_norm, &x_nxt_norm, &s_nxt, &sh_l, &sh_s, &drift, &next_ok_u8,
            &c1, &c32, &rew, &kap, &bor, &s_cur, &w_cap,
            [&ps[0], &ps[1], &ps[2], &ps[3], &ps[4], &ps[5]],
            [&ms[0], &ms[1], &ms[2], &ms[3], &ms[4], &ms[5]],
            [&vs_sq[0], &vs_sq[1], &vs_sq[2], &vs_sq[3], &vs_sq[4], &vs_sq[5]],
            GRID as i64, W_MAX, PSI_UNIT, STEPS as i64, BATCH,
            fused_kernels::AdamW { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: 1e-4 },
        );
        let mut fused_loss = 0.0f64;
        for (r, idx_r) in round_indices.iter().enumerate() {
            let sync = r + 1 == ROUNDS;
            if let Some(l) = trainer.round(idx_r, 1 + (r * STEPS) as i64, sync) {
                fused_loss = l;
            }
        }
        assert!(
            (eager_loss - fused_loss).abs() < 5e-4,
            "multi-round Bellman eager vs fused loss mismatch: eager={eager_loss} fused={fused_loss}"
        );
        let vars_e = vs_eager.variables();
        for name in names {
            let d = (vars_e.get(name).unwrap() - vars_f.get(name).unwrap())
                .abs()
                .max()
                .double_value(&[]);
            assert!(d < 5e-4, "multi-round Bellman eager vs fused param {name} max diff {d}");
        }
    }

    #[test]
    fn consistent_cache_matches_individual_fits_exact() {
        let mut train = synthetic_panel(80, 18, 0.05, -0.2, 41);
        let mut val = synthetic_panel(30, 18, 0.05, -0.2, 42);
        let nf = 28usize;
        for (seed, p) in [(101u64, &mut train), (202u64, &mut val)] {
            p.n_feat = nf;
            p.feats = vec![0.0f32; p.t * p.n * nf];
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            for v in &mut p.feats {
                *v = rng.random_range(-2.0..2.0);
            }
            for i in 0..p.t * p.n {
                p.ret_res[i] = 0.004 * p.feats[i * nf + 2] - 0.002 * p.feats[i * nf + 19] + rng.random_range(-0.01..0.01);
            }
        }
        let all: Vec<usize> = (0..nf).collect();
        let sub1: Vec<usize> = (0..5).collect();
        let sub2: Vec<usize> = [1, 3, 7, 11, 14, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27].to_vec();
        let cache = ConsistentCache::new(&[&train], &val, &all, &CONSISTENT_HORIZONS);
        for (cols, one_day) in [(&all, true), (&sub1, false), (&sub2, false), (&all, false)] {
            let horizons: &[usize] = if one_day { &[1] } else { &CONSISTENT_HORIZONS };
            let h_ref = ConsistentHead::fit(&[&train], &val, cols, horizons, &ConsistentHead::LAMBDAS, 1.0);
            let h_cached = cache.fit_subset(cols, one_day, &ConsistentHead::LAMBDAS, 1.0);
            assert_eq!(h_ref.lambda, h_cached.lambda, "lambda mismatch for one_day={one_day} c={}", cols.len());
            for (a, b) in h_ref.beta().iter().zip(h_cached.beta()) {
                let rel = (a - b).abs() / a.abs().max(1e-12);
                assert!(rel < 1e-10, "beta mismatch: ref={a} cached={b} rel={rel}");
            }
        }
    }

    #[test]
    fn res_costate_bellman_trainer_matches_eager_across_rounds_borrow_impact_and_exits() {
        use tch::nn::OptimizerConfig;
        let dev = Device::cuda_if_available();
        if !dev.is_cuda() {
            return;
        }
        let mut p = synthetic_panel(32, 22, 0.05, -0.2, 131);
        p.w_cap = 0.016; // exercises above-cap forced cuts since W_MAX = 0.03
        for i in 0..p.t * p.n {
            p.c32[i] = 0.008;
            p.borrow[i] = 1.5e-4;
            p.reward[i] = (i as f32 * 0.17).sin() * 5e-4;
            p.kappa[i] = 0.008 + 0.02 * ((i % 5) as f32 / 4.0);
            if i % 9 == 0 && i >= p.n {
                p.elig[i] = false;
            }
        }
        let cols: Vec<usize> = (0..BASE_FEAT).collect();
        let nf = p.n_feat;
        let n_sel = cols.len();
        let (mut xc_v, mut xn_v, mut rn_v, mut kn_v, mut bn_v, mut sn_v, mut dr_v, mut ok_v, mut c1_v, mut c32_v, mut sc_v, mut wc_v) = (
            Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(),
            Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(),
        );
        for t in 0..p.t - 1 {
            for j in 0..p.n {
                let i = t * p.n + j;
                if !p.elig[i] { continue; }
                let nxt = i + p.n;
                for &c in &cols {
                    xc_v.push(p.feats[i * nf + c]);
                    xn_v.push(p.feats[nxt * nf + c]);
                }
                let (g, ok) = match p.drift(t, j) { Some(gv) => (gv, p.elig[nxt]), None => (1.0, false) };
                rn_v.push(p.reward[nxt]);
                kn_v.push(p.kappa[nxt]);
                bn_v.push(p.borrow[nxt]);
                sn_v.push(res_cont_scale(p.cost[nxt], p.c32[nxt], p.w_cap));
                dr_v.push(g);
                ok_v.push(u8::from(ok));
                c1_v.push(p.cost[nxt]);
                c32_v.push(p.c32[nxt]);
                sc_v.push(res_cont_scale(p.cost[i], p.c32[i], p.w_cap));
                wc_v.push(p.w_cap);
            }
        }
        let m = rn_v.len() as i64;
        let f = |v: &[f32]| Tensor::from_slice(v).to_device(dev);
        let (xc_norm, xn_norm) = tch::no_grad(|| {
            let xc = Tensor::from_slice(&xc_v).reshape([m, n_sel as i64]).to_device(dev);
            let xn = Tensor::from_slice(&xn_v).reshape([m, n_sel as i64]).to_device(dev);
            let mean = xc.mean_dim([0].as_slice(), false, Kind::Float);
            let sd = xc.std_dim([0].as_slice(), false, false).clamp_min(1e-6);
            (((&xc - &mean) / &sd).contiguous(), ((&xn - &mean) / &sd).contiguous())
        });
        let (rn, kn, bn, sn, dr, ok_u8, c1, c32, sc, wc) = (
            f(&rn_v), f(&kn_v), f(&bn_v), f(&sn_v), f(&dr_v),
            Tensor::from_slice(&ok_v).to_device(dev), f(&c1_v), f(&c32_v), f(&sc_v), f(&wc_v),
        );

        tch::manual_seed(555);
        let vs_e = nn::VarStore::new(dev);
        let net_e = ResCostateNet::new(&vs_e.root(), &cols, 64);
        let mut vs_f = nn::VarStore::new(dev);
        let _net_f = ResCostateNet::new(&vs_f.root(), &cols, 64);
        vs_f.copy(&vs_e).unwrap();
        let mut vs_tgt = nn::VarStore::new(dev);
        let tgt_e = ResCostateNet::new(&vs_tgt.root(), &cols, 64);

        const ROUNDS: usize = 3;
        const STEPS: usize = 4;
        const BATCH: i64 = 128;
        let round_idx: Vec<Tensor> = (0..ROUNDS)
            .map(|_| Tensor::randint(m, [STEPS as i64, BATCH], (Kind::Int64, dev)))
            .collect();

        // Arm A: eager reference
        let mut opt = nn::AdamW { wd: 1e-2, ..Default::default() }.build(&vs_e, 1e-3).unwrap();
        let w_grid = Tensor::from_slice(&(0..GRID).map(|k| grid_w(k) as f32).collect::<Vec<_>>())
            .to_device(dev)
            .unsqueeze(0);
        let sign_w = w_grid.sign();
        let mut eager_loss = 0.0f64;
        for idx_r in &round_idx {
            vs_tgt.copy(&vs_e).unwrap();
            for s in 0..STEPS {
                let idx = idx_r.select(0, s as i64);
                let y = tch::no_grad(|| {
                    let cont_n = tgt_e.forward_tilde_norm(&xn_norm.index_select(0, &idx))
                        * sn.index_select(0, &idx).unsqueeze(1);
                    let g = dr.index_select(0, &idx).unsqueeze(1);
                    let wg = &w_grid * &g;
                    let c1_b = c1.index_select(0, &idx).unsqueeze(1);
                    let c32_b = c32.index_select(0, &idx).unsqueeze(1);
                    let ok = ok_u8.index_select(0, &idx).ne(0).unsqueeze(1);
                    let cap_b = wc.index_select(0, &idx).unsqueeze(1);
                    let cont = res_impact_exact_marginal(
                        &cont_n,
                        &rn.index_select(0, &idx).unsqueeze(1),
                        &kn.index_select(0, &idx).unsqueeze(1),
                        &bn.index_select(0, &idx).unsqueeze(1),
                        &wg,
                        &c1_b,
                        &c32_b,
                        &cap_b,
                    ) * &g;
                    let exit = -(&c1_b + wg.abs().sqrt() * &c32_b * 1.5) * &g * &sign_w;
                    cont.where_self(&ok, &exit) / sc.index_select(0, &idx).unsqueeze(1)
                });
                let pred = net_e.forward_tilde_norm(&xc_norm.index_select(0, &idx));
                let loss = (pred - y).square().mean(Kind::Float);
                eager_loss = loss.double_value(&[]);
                opt.backward_step(&loss);
            }
        }

        // Arm B: fused ResCostateBellmanTrainer
        let vars_f = vs_f.variables();
        let names = ["l0.weight", "l0.bias", "l1.weight", "l1.bias", "out.weight", "out.bias"];
        let ps: Vec<Tensor> = names.iter().map(|k| vars_f.get(*k).unwrap().shallow_clone()).collect();
        let ms: Vec<Tensor> = ps.iter().map(Tensor::zeros_like).collect();
        let vs_sq: Vec<Tensor> = ps.iter().map(Tensor::zeros_like).collect();
        let mut trainer = fused_kernels::ResCostateBellmanTrainer::new(
            &xc_norm, &xn_norm, &rn, &kn, &bn, &sn, &dr, &ok_u8, &c1, &c32, &sc, &wc,
            [&ps[0], &ps[1], &ps[2], &ps[3], &ps[4], &ps[5]],
            [&ms[0], &ms[1], &ms[2], &ms[3], &ms[4], &ms[5]],
            [&vs_sq[0], &vs_sq[1], &vs_sq[2], &vs_sq[3], &vs_sq[4], &vs_sq[5]],
            GRID as i64, W_MAX, STEPS as i64, BATCH,
            fused_kernels::AdamW { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, wd: 1e-2 },
        );
        let mut fused_loss = 0.0f64;
        for (r, idx_r) in round_idx.iter().enumerate() {
            if let Some(l) = trainer.round(idx_r, 1 + (r * STEPS) as i64, r + 1 == ROUNDS) {
                fused_loss = l;
            }
        }
        assert!(
            (eager_loss - fused_loss).abs() < 5e-4,
            "res-costate eager vs fused loss mismatch: eager={eager_loss} fused={fused_loss}"
        );
        let vars_e = vs_e.variables();
        for name in names {
            let d = (vars_e.get(name).unwrap() - vars_f.get(name).unwrap())
                .abs()
                .max()
                .double_value(&[]);
            assert!(d < 5e-4, "res-costate eager vs fused param {name} max diff {d}");
        }
    }

    #[test]
    fn scan_policy_zero_init_reproduces_gp_and_trains_cleanly() {
        let dev = Device::Cpu;
        let mut p = synthetic_panel(100, 16, 0.05, -0.2, 707);
        let nf = DIST_COL + DIST_FEAT;
        p.n_feat = nf;
        p.feats = vec![0.0f32; p.t * p.n * nf];
        for i in 0..p.t * p.n {
            let s = ((i as f32) * 0.23).sin();
            p.gp_alpha[i] = 2e-4 * s;
            p.c32[i] = 0.004;
            p.borrow[i] = 5e-5;
            p.feats[i * nf + 4] = s * 1.5;
            p.feats[i * nf + 6] = s * 0.8;
            p.feats[i * nf + 8] = 0.1;
            p.feats[i * nf + 9] = 0.15;
            p.feats[i * nf + 11] = 0.2;
            p.feats[i * nf + DIST_COL + 4] = 0.1 * ((i % 5) as f32 - 2.0);
            p.feats[i * nf + DIST_COL + 5] = 0.5;
            p.ret[i] = 0.002 * s + 0.005 * ((i as f32) * 1.3).cos();
            p.ret_res[i] = p.ret[i];
        }
        p.ret[(p.t - 1) * p.n..].fill(f32::NAN);

        // Zero-init reproduces GP-Heff bit-for-bit.
        let vs = nn::VarStore::new(dev);
        let zero_net = ScanPolicyNet::new(&vs.root());
        let (a0, k0, h0) = zero_net.predict_panel(&p, dev);
        for i in 0..p.t * p.n {
            if p.elig[i] {
                assert!((a0[i] - p.gp_alpha[i]).abs() < 1e-8);
                assert!((k0[i] - p.kappa[i]).abs() < 1e-8);
                assert!((h0[i] - p.gp_scale).abs() < 1e-6);
            }
        }

        // Orthonormal Dollar + Beta basis per day [T * N * 2].
        let mut f_hard = vec![0.0f32; p.t * p.n * 2];
        for t in 0..p.t {
            let inv_n = 1.0 / (p.n as f32).sqrt();
            let mut b_norm = 0.0f32;
            for j in 0..p.n {
                let b = (j as f32) - 0.5 * (p.n as f32 - 1.0);
                b_norm += b * b;
            }
            let inv_b = 1.0 / b_norm.sqrt();
            for j in 0..p.n {
                let idx = (t * p.n + j) * 2;
                f_hard[idx] = inv_n;
                f_hard[idx + 1] = ((j as f32) - 0.5 * (p.n as f32 - 1.0)) * inv_b;
            }
        }
        let day_years: Vec<i32> = (0..p.t).map(|t| if t < 50 { 2020 } else { 2021 }).collect();
        let fit = train_scan_policy(&p, &f_hard, &day_years, [0.5, 0.5, 0.0], 1.8, dev, 42, 10);
        let (a1, k1, h1) = fit.net.predict_panel(&p, dev);
        assert!(a1.iter().all(|x| x.is_finite()));
        assert!(k1.iter().all(|x| x.is_finite() && *x > 0.0));
        assert!(h1.iter().all(|x| x.is_finite() && *x >= 1.0));
    }
}
