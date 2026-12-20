# Costate control: an exact decision layer for linear-cost trading

Status: Stages A (certainty-equivalent) and B (assumed-density) are implemented in `costate.rs` and lost to GP on every seed (results below). Stage C, learned decision layers in `costate_learn.rs`, is being built. Dev evidence only; no profit claim.

## Why the decision layer

The audited champion `ntp_mtp_v13b` turns four calibrated return forecasts (5, 20, 60, 120 days) into trades with Gârleanu–Pedersen (GP) horizon scaling: one global autocorrelation per horizon gives an effective horizon `H_eff`, and alpha, risk and borrow are multiplied by it before a one-day cost-aware QP. Liquidity attenuation and active-horizon normalization are layered on top. Each piece is a reasonable approximation, but together they form the kind of hand-tuned scaffolding `AGENTS.md` asks us to replace. The model already forecasts the per-stock term structure of expected returns, so the multi-period problem can be solved exactly instead of approximated with global constants.

## The math

One stock, post-trade weight `w`, daily expected idiosyncratic return `f[k]` (`k` days ahead), daily risk curvature `kappa = gamma * sigma_idio^2`, linear cost `c` (half-spread + commission), short borrow `b` per day:

```
V_k(w_pre) = max_w { -c |w - w_pre| + Q_k(w) },   Q_k(w) = f[k+1] w - kappa w^2 / 2 - b (-w)_+ + V_{k+1}(w)
```

Define the costate `psi_k(w) = Q_k'(w)`, the marginal value of holding one more unit after trading. If you were about to buy, an extra pre-held unit saves `c`; if about to sell, it costs `c`; if holding, it is worth `psi_k`. So the envelope theorem gives `V_k'(w_pre) = clip(psi_k(w_pre), -c, +c)` and the max disappears:

```
psi_k(w) = f[k+1] - kappa w + b 1[w<0] + clip(psi_{k+1}(w), -c, +c)
```

Past the forecast horizon alpha is zero and the position is liquidated, so `psi_H(w) = -kappa w + b 1[w<0] - c sign(w)`. The optimal trade is `w* = clip(w_pre, L, U)` with `psi_0(L) = c` and `psi_0(U) = -c`. Unrolled, the costate is the expected marginal utility collected until the next trade plus `±c` at that trade: an optimal-stopping quantity.

Facts that make this cheap and exact:

- **No rollouts.** Our trades do not move prices, so the forecast path is exogenous. Any policy can be evaluated on logged forecasts, and the recursion is deterministic given the forecast curve.
- **Exact band.** `psi_0` is strictly decreasing in `w`, so each band edge is a 1-D root (bisection, 48 steps, about 120 recursion steps each).
- **Cross-sectional constraints.** Dollar and beta neutrality, the gross cap and factor risk couple stocks, and the existing KKT solver `solve_exact_soft_factor_cost_qp` enforces them. Each stock's costate is mapped onto that solver's per-stock objective `mu w - q w^2/2 + bor min(w, 0) - s (c |dw| + c32 |dw|^1.5)` by `qp_coefficients`. The units matter:
  - Constraint multipliers and the factor-risk gradient are *per-day flows*: they act on every day a position is held. A persistent flow `s` moves the exact edge by `s D / |psi'|`, where `D = d psi / d s` is the stock's expected holding time.
  - So the costate is divided by `D` before entering the solver, and the trade costs, paid once, are amortized as `c / D` (`s = 1/D`). Under certainty equivalence `|psi'| = kappa D`, so every stock's per-day stiffness is exactly `kappa = gamma sigma_idio^2`, the same as GP's.
  - GP is the special case `D = H_eff` for every stock. Costate differs only in *where* each stock's band edges sit (from its own term structure) and in the *exact* holding time over which each stock amortizes its costs.
  - All coefficients, and the factor term, are then multiplied by the same `gamma H_eff` scale GP uses. That leaves the solution unchanged and keeps the solver's numerics identical.
  - The binding edge is known from `w_pre` (buying lands on `L`, selling on `U`) and is pinned exactly. The slope is the harmonic mean of the two one-sided per-day slopes, and `bor = (psi(0-) - psi(0+)) / D` carries the kink at zero from borrow plus the asymmetric future exit. Edges on the kink reproduce `psi(0±)` directly. Inside the band, both edges are pinned.

  An independent check over 400 random curves × 8 starting weights reproduced `clip(w_pre, L, U)` to 5e-13. The response to a ±2e-5 flow had a median ratio to exact of 1.00. A first version used one-period units, with `q` near `2 kappa` against a factor term scaled by `H_eff`. It overweighted factor risk about 16× and let multipliers slosh positions. Its single dev run is recorded below.
- **3/2-power impact** is not in the band recursion. Its marginal cost is zero at zero trade, but at realistic trade sizes in small names it is about half the spread, so bands for illiquid names are somewhat too narrow. GP shares this omission, so it does not bias the comparison. The solver keeps the impact term and uses it to set trade speed outside the band.

Inputs per stock-day: calibrated cumulative expected returns `R_h = cal_h * z_h * sigma * sqrt(h)` at the active horizons. These are piecewise-linear interpolated into daily increments, with zero alpha after the last active horizon. Removed relative to GP: global `rho_h`, `H_eff`, liquidity attenuation and active-horizon normalization. Kept, for a matched comparison: `gamma`, `alpha_shrink`, `max_w`, `max_gross`, and the calibration slopes.

## Verification

- `costate::tests::band_matches_brute_force_dp`: across five term structures (rising, sign-flipping with borrow, negative with heavy borrow, tiny), the band policy `clip(w_pre, L, U)` matches a brute-force grid DP (step 2e-4) with forced terminal liquidation to within 1.5 grid steps for every `w_pre` within 0.01 of the band.
- Zero alpha liquidates (`[L, U] = [0, 0]`); persistent alpha narrows the band.
- `qp_coefficients_reproduce_band_and_multiplier_response`: the scalar version of the solver's objective reproduces `clip(w_pre, L, U)` to 1e-8 from both sides and inside, including borrow and edges on the kink. Under a ±2e-5 multiplier shift its response lies between the exact one-sided responses.
- `adc_tracks_exact_stochastic_dp_and_widens_ce`: on an AR(1) alpha (61-state Tauchen chain, exact stationary DP), the assumed-density band width is within 35% of the exact stochastic band, and it is wider than the certainty-equivalent band. The CE band was 2–4× too narrow in these toys.
- An independent numpy dynamic program on a 3-state Markov alpha confirmed `V' = clip(psi, -c, c)` and the costate Bellman equation to grid precision (0.35% of `c`).
- All 22 `intraday_5m` accounting, causality and solver tests pass with the controller switch in place.

## Stage A experiment (preregistered before any result was read)

Frozen `ntp_mtp_v13b_pw80_intra` checkpoints, Dev 2022–2025, 5 seeds, `Full5m 5mRisk` forecasts, identical calibration, risk model, constraints and `eval_truth` accounting. The only difference is the controller. The frontier covers `gamma` in {10, 20, 40} for three controllers: GP, Costate and Costate-ADC. DSR uses M = 57 (see the trial history). Trial history, all counted:
- Job 1489 was cancelled before producing results, after a red-team review found it scaled factor risk differently for the two controllers.
- Job 1493 ran with the one-period mapping and the first ADC wiring. Its 2022–2023 rows were read before the per-day mapping was written, so that mapping is a post-hoc fix: 9 trials.
- Job 1495 is the corrected run: 9 more trials, for M = 57.
- The comparison also reports the seed-mean daily net-return difference against GP with a Newey–West t-stat, since the five seeds share the same evaluation days and are not independent trials.

```
mlq submit --name costate-frontier-v13b-flow --max-parallel-runs 1 --env RAYON_NUM_THREADS=16 --env NTP_CONTROLLER_DIAG=1 -- ./torch-env.sh ./trading_bot_0_costate_flow ntp-mtp \
  --run ntp_mtp_v13b_pw80_intra --pers-warmup 80 --intraday-surp-only --use-beta15m-qp --active-h-norm --liq-atten \
  --years 2022,2023,2024,2025 --seeds 202,101,303,404,505 --n-trials 57 --eval-only --frontier-gammas 10,20,40
```

Predictions at `gamma = 20`:

- Costate minus GP excess Sharpe in [-0.10, +0.15].
- Costate turnover 10–40% lower; any gain larger at 3× cost than at 1×.
- P(costate wins at least 4 of 5 seeds) about 0.45. GP's flags were selected on these dev years, so the comparison is biased toward GP.
- Costate-ADC (added before any result was read): wider bands than CE costate and lower turnover. Its ExSh is within ±0.10 of CE costate and better at 3× cost. P(ADC beats CE costate on at least 4 of 5 seeds) about 0.5.

Decision rule:
- Costate wins at least 4 of 5 seeds at `gamma = 20` and is no worse at 3× cost: adopt it as the decision layer, keeping GP as the baseline row.
- Within ±0.05 and mixed seeds: the decision layer is not the bottleneck. Keep costate for having fewer parameters and invest in forecast quality.
- Loses on at least 4 of 5 seeds: diagnose. Candidate causes: calibration of the long horizons, which costate relies on more than GP does, or the missing stochastic term below.

## Stage B: stochastic costate

Stage A is certainty-equivalent: it plans on the expected forecast path. With uncertain future forecasts, `E[clip(psi_{t+1})]` is pulled toward zero by Jensen's inequality, which widens bands and adds option value to waiting. On AR(1) toys the CE band was 2–4× narrower than the exact stochastic band, so this is a first-order effect, not a refinement.

**Route 1, implemented (`adc_costate_at`, `Controller::CostateAdc`).** The future costate, seen from today, is treated as Gaussian. Its mean follows the CE recursion with `clip` replaced by `E[clip(X, -c, c)]` (closed form). Its standard deviation is `D_k * sd(alpha_k)`, where:
- the sensitivity follows `D_k = 1 + rho P(hold) D_{k+1}`;
- the revision variance is `Var_0(alpha_k) = sd^2 (1 - rho^(2k))`.

Revision parameters come from the forecasts themselves (`Revision::from_forward_dispersion`). If spot alpha is AR(1) with persistence `phi` and stationary sd `sd0`, then the forecast for day `k` has cross-sectional dispersion `sd0 phi^k`. Each day, one `phi` is fitted to how today's dispersion of segment rates, in units of each stock's volatility, decays along the term structure. Each stock's `sd` is `sd0` times its volatility. Nothing is tuned.

A first wiring used the segment's forward-rate dispersion as the stationary sd, which understates revision variance by a factor of `phi^k`, and used the panel autocorrelation of overlapping h-day scores as `phi`. Review caught both before that version's results were used. Remaining approximation: on AR(1) toys, ADC bands are 9–15% narrower than the exact stochastic DP.

**Route 2, not built.** Fitted iteration on forecast dynamics. Split `psi(x, w) = m(x) - kappa w + C(x, w)`. The continuation `C` is regressed on targets built from tomorrow's actual forecasts, not realized returns, so the target noise is about the size of the spread rather than about 150 bp of daily return noise. Staged in days-to-go `h`, each stage is a plain supervised fit with no moving target. Build it only if ADC shows the stochastic term matters and its Gaussian/AR(1) assumptions look like the binding error.

## Span JEPA: status

The span-DISReg JEPA (LeJEPA with flat SIGReg plus a span encoder whose summary of tokens `t+1..t+K` is predicted from the endpoint latents and `K`) won its matched pair in `parameter-golf` on an arithmetic text task (teacher-forced units 0.349 → 0.811, free-run 0.042 → 0.242; one seed). Its port to 5-minute bar patches here was a matched single pair at 2700 updates and tied the flat baseline: close score 0.976390 vs 0.976095 (lower is better), IC 0.1212 vs 0.1210. The code survives in stash commits `b16f3b3d` (`lewm_span.rs`, `flat_span_compare.rs`, handoff) and `1ae94be4` (`jepa_runner.rs` diff). It is a candidate backbone for the daily forecaster, not a proven one.

## Stage A/B result (job 43388, RTX 5090; dev 2022–2025, 5 seeds, M = 57)

| gamma | GP-Heff ExSh (3×) | Costate (3×) | Costate-ADC (3×) | TO/d GP / CE / ADC | CE − GP paired net, 1× / 3× | ADC − GP paired net, 1× / 3× |
|---|---|---|---|---|---|---|
| 10 | +0.954 ± 0.082 (+0.616) | +0.662 ± 0.123 (+0.272) | +0.682 ± 0.113 (+0.366) | 0.132 / 0.195 / 0.149 | −3.54%/yr (t −2.89) / −4.28% (t −3.50) | −3.35% (t −2.78) / −3.07% (t −2.54) |
| 20 | +0.886 ± 0.073 (+0.424) | +0.672 ± 0.108 (+0.098) | +0.687 ± 0.102 (+0.228) | 0.103 / 0.173 / 0.132 | −1.98% (t −2.42) / −3.16% (t −3.84) | −1.87% (t −2.27) / −1.86% (t −2.22) |
| 40 | +0.724 ± 0.079 (+0.069) | +0.526 ± 0.108 (−0.315) | +0.575 ± 0.097 (−0.074) | 0.058 / 0.113 / 0.083 | −0.89% (t −1.89) / −2.22% (t −4.74) | −0.59% (t −1.16) / −0.78% (t −1.51) |

Paired net is the seed-mean daily net-return difference against GP, annualized, with a Newey–West t-stat (lag 10). GP won all 5 seeds at every gamma. Cross-machine parity: GP rows reproduce the AMD ROCm run to within 0.004 ExSh.

Against the preregistered predictions at gamma = 20: the ExSh difference was −0.215, outside the predicted [−0.10, +0.15], and turnover was 68% *higher*, not 10–40% lower. Both predictions failed. The decision rule says diagnose:
- CE's median holding time `D` is about 5 days, versus GP's `H_eff` of about 31 days. CE plans trades along the forecast term structure that never happen, because the forecasts revise slowly (daily score autocorrelation about 0.98).
- ADC's revision model degenerates on these forecasts. Their per-day alpha dispersion does not decay with horizon (`cal * z_sd / sqrt(h)` is about 0.003–0.005 at all four horizons), so the fitted persistence pins at its 0.9999 cap. The calibrated term structure says alpha is permanent, while the day-to-day revisions say it decays with a half-life of about 35 days.
- ADC narrows the gap most at 3× cost: at gamma = 40 the paired difference is −0.78%/yr, t −1.51.

Conclusion: an analytic decision layer must assume how forecasts evolve, and both assumptions tried here are wrong for this forecaster. GP's single global `H_eff`, measured from realized score autocorrelation, encodes the persistence correctly. The next step learns the dynamics instead of assuming them.

## Stage C: learned decision layers (preregistered)

Two learned controllers, both trained only on out-of-sample forecasts from earlier walk-forward years (eval 2023 trains on 2022; 2024 on 2022–23; 2025 on 2022–24), with the same seed's forecaster. The comparison covers 2023–2025, with GP, CE and ADC rerun on the same days. That is 6 new trials (2 controllers × 3 gammas), so M = 63.

1. **Learned costate (Bellman SSL).** `psi_theta(x, w)` on a 121-point weight grid over ±3%, monotone decreasing by construction (cumulative softplus increments), plus a holding-time head `D_theta(x, w) >= 1`. The target is the costate Bellman equation, with tomorrow's *actual* forecast state as the transition and the calibrated next-day forecast as the reward:
   `psi_t(w) = f_t[1] - kappa w + b 1[w<0] + g clip(psi_{t+1}(g w), -c, c)`
   `D_t(w) = 1 + g 1[|psi_{t+1}(g w)| < c] D_{t+1}(g w)`
   Here `g` is the realized relative drift. Because trades do not move prices, every grid weight is a valid state on every logged day, so the fit uses all 121 weights per stock-day. Training is fitted iteration with a periodically frozen target network. The targets are forecasts, not realized returns, so the noise is revision noise rather than return noise. It is the stochastic costate without a Gaussian or AR(1) assumption, and it enters the solver through the same per-day `qp_coefficients` mapping.
2. **End-to-end band policy through a parallel scan.** A small network maps the same features to bands `(L, U)`. Maps of the form `w -> clip(a w, lo, hi)` compose in closed form, so the whole band-policy path over a year is an associative scan in `log2 T` differentiable steps. The network is trained on realized idiosyncratic net P&L: `w r_res - kappa w^2/2 - c |w - w_pre| - b (-w)_+`. This is the lambda = 1 member of the same costate family, honest but noisy. Its bands enter the solver in GP units, so it shares GP's stiffness and factor scale.

Predictions at gamma = 20, 2023–2025, 5 seeds:
- **Learned costate − GP ExSh in [−0.15, +0.15], central −0.03.** Median `D` 15–40 days, so turnover within ±30% of GP. P(at least 4/5 seed wins) ≈ 0.3. It fixes the measured CE defect, but it learns from only one to three years of forecasts made by *different* fold models.
- **E2E bands − GP in [−0.40, +0.10], central −0.15.** P(at least 4/5 wins) ≈ 0.15. Realized-return training on at most 3 years is noise-limited.
- **Learned costate beats CE on at least 4/5 seeds**, P ≈ 0.8. If it does not, the learned dynamics are not the issue and the CE defect diagnosis above is wrong.

Smoke test (job 43389; eval 2023, seed 202, gamma 20; trained on 2022) and the changes it triggered:

| Controller | ExSh | Gross | TO/day | Cost/yr | Notes |
|---|---|---|---|---|---|
| GP | +0.082 | | | | |
| CE | −0.110 | 1.43 | 0.148 | 2.50% | |
| Learned costate | −0.537 | 0.67 | 0.015 | 0.44% | median D 13.6 d, band width 0.0062 |
| E2E bands | −1.207 | 1.78 | 0.880 | 10.09% | training utility rose from +0.95 to +3.54/yr: overfit |

The smoke exposed two defects, and both are fixed. These changes were made after reading 2023 results, so they count as 2 more trials (M = 65), and the smoke year is not clean evidence for these two controllers.

- **Features were not fold-invariant.** The state used raw score deviations, calibration-scaled forecasts and active-horizon flags. Each fold has its own calibration slopes and active set (2023 dropped the 60-day horizon), so a controller trained on 2022 saw a shifted state in 2023. The state is now the calibrated cumulative expected return at each horizon and the daily forward rate between horizons, both in units of the stock's own volatility, plus volatility, cost, borrow, liquidity and idiosyncratic-variance share. These are quantities the decision layer actually prices, whichever fold produced them.
- **E2E bands overfit realized returns, and bands were unbounded.** Bands are now bounded to the ±3% grid. The gradient uses the first 75% of each training panel's days. The returned weights come from the epoch with the best utility on the last 25%, which is later in time and is run through the same scan, so starting holdings are causal.

Diagnosis with one yardstick (`NTP_BAND_DIAG=1`). Every controller's per-stock solver coefficients imply an isolated band, `(mu -/+ c) / q` with the kink from borrow, which ignores multipliers and factor risk. Two band policies are scored on single-stock net utility: these isolated bands, and the solver's actual weights. Findings (2023, seed 202, gamma 20):

- **Against beta-hedged returns, isolated bands lose for every controller, GP included:** GP's made −1.2%/yr against +3.2%/yr for its QP weights. The forecasts pay only after the solver neutralizes the risk-model factors, so a band policy trained on beta-hedged returns learns factor bets. E2E did exactly that: gross 8.6 at the ±3% bounds, −0.61/yr. Training and scoring now use factor-residual returns, `r - F F^T r` against the day's causal risk model. On those, GP's isolated bands earn +2.9%/yr against +3.2%/yr for its QP weights, so the objective is a faithful proxy.
- **The front-rate reward `rate[0]` (5-day horizon only) is a weak signal:** in-sample IC 0.0066 against factor-residual returns, versus 0.0135 for GP's pooled alpha. A least-squares reward fitted on all features reached in-sample IC 0.019 but reversed out of sample: its band centers agreed in sign with the forecast only 34% of the time, with gross 8 and turnover 1.2/day. It learned 2022 regime premia (volatility, cost, size).
- **E2E with free bands overfits within a year.** Validation utility fell from the first epoch in every variant (MLP, linear, residual), so early stopping kept the initialization. A randomly initialized MLP once scored ExSh +0.51 on 2023. That was initialization luck and is not reported as a result.

The frozen Stage C recipe holds the alpha fixed so that only the decision layer differs:

- **Learned costate:** its reward is GP's own expected next-day return (`GpAlpha::daily_alpha`: each active horizon's calibrated per-day rate times its `H_eff`, liquidity-attenuated, divided by `h_eff_scale`). It learns how that alpha really evolves instead of assuming GP's global `H_eff`.
- **E2E bands:** GP's isolated band plus linear corrections, a center shift and a half-width change, 28 parameters, zero-initialized. They train on factor-residual net utility, with early stopping on the last 25% of each training year. The solver receives GP's own coefficients with `mu += q shift` and `c += q widen`, so zero corrections are GP exactly.

Trials: the smoke iterations (fold-invariant features, early stopping, factor residuals, linear bands, fitted reward, GP-alpha reward, GP-anchored bands) add 7 to Stage C, so M = 70 before the full run. Seed 202's 2023 numbers were read repeatedly, so 2024–2025 and the other seeds carry the evidence.

Before the full run, an independent code review found no lookahead in eval-day decisions and confirmed the GP row is expression-identical to the pre-refactor code. It found training-side defects, all fixed before any frontier result was read, so they are not counted as trials:

- **E2E geometry.** E2E trained on a symmetric correction around GP's already kinked and clamped band, while the solver shifts the unkinked `mu / q`. Training now applies the corrections exactly as the solver does (`alpha + kappa shift`, `c / H_eff + kappa widen`) and keeps the borrow kink and the `max_single_w` cap. A unit test checks that zero corrections give GP's kinked band.
- **Drift.** Drift used `(1 + r) / (1 + r_mkt)`. The evaluator divides by the portfolio return, which is near zero for this book, so drift is now `1 + r`.
- **Delistings.** A missing return is now the evaluator's terminal delisting return, and a name leaving the universe is sold at its last cost instead of for free. The TD exit is `-g c_exit sign(w)`.
- **Purge.** Each training panel's last-day return, which reaches into the evaluation year, is purged.
- **Saved weights.** Per-year controllers are saved under the year, where earlier years used to be overwritten.

Open limit: the grid costate interpolates through `w = 0`, so the learned costate smears the borrow kink over one grid cell instead of carrying it as a jump. An open design question is that `GpAlpha::daily_alpha` weights slow horizons by `H_eff_h / scale`, so the learned costate integrates a reward that already leans toward persistent horizons. An ablation with the calibrated front rate as the reward would test that.

Revised predictions for the full run (2023–2025, 5 seeds, gamma 20), written before it:

- **Learned costate − GP ExSh:** central −0.20, range [−0.45, +0.05], P(at least 4/5 seed wins) ≈ 0.05. On the smoke it traded about a tenth as much as GP, with half the gross.
- **E2E − GP:** central −0.02, range [−0.10, +0.05], P(at least 4/5 wins) ≈ 0.15. It mostly stays at GP.
- **Learned costate beats CE on at least 4/5 seeds:** P ≈ 0.4.

Decisions:
- Learned costate wins at least 4/5 seeds, with a positive paired t at 1× and 3×: it replaces GP as the decision layer, and Stage-2 work continues there with longer histories and a richer state.
- Learned costate ties GP (|paired t| < 1): GP's single measured horizon is enough for this forecaster, so investment shifts to forecasts (span JEPA).
- Both learned controllers lose: same conclusion, and the decision layer is parked at GP.

## Stage C result (job 43404, RTX 5090; eval 2022–2025 with learned controllers on 2023–2025, 5 seeds, M = 76)

Frozen forecasts (`ntp_mtp_v13b_pw80_intra`, `--eval-only`), so every row trades the same alpha. The full frontier summary covers all four years for all rows; the learned controllers fall back to GP in 2022, where they have no training history, so their 4-year gaps to GP understate the 2023–2025 gaps by about a quarter.

| gamma | Controller | ExSh 1× | 2× | 3× | Gross | TO/d | Cost/yr | MaxDD | dExSh vs GP | Seed wins | Paired net diff 1× (NW t) | 3× (NW t) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | **GP-Heff** | **+0.938 ± 0.044** | +0.775 | +0.611 | 1.70 | 0.122 | 1.99% | −8.30% | — | — | — | — |
| 10 | Learned costate | +0.837 ± 0.119 | +0.660 | +0.482 | 1.51 | 0.162 | 2.01% | −7.42% | −0.101 ± 0.086 | 1/5 | −2.27%/yr (−1.26) | −2.31%/yr (−1.29) |
| 10 | E2E bands | +0.845 ± 0.063 | +0.678 | +0.512 | 1.70 | 0.145 | 2.17% | −8.66% | −0.094 ± 0.073 | 0/5 | −0.50%/yr (−0.79) | −0.87%/yr (−1.36) |
| 10 | CE costate | +0.728 ± 0.123 | +0.518 | +0.309 | 1.73 | 0.197 | 2.52% | −8.63% | −0.211 ± 0.131 | 0/5 | −2.36%/yr (−1.76) | −3.42%/yr (−2.54) |
| 10 | ADC costate | +0.753 ± 0.129 | +0.593 | +0.433 | 1.73 | 0.141 | 1.89% | −8.83% | −0.186 ± 0.139 | 0/5 | −2.11%/yr (−1.59) | −1.91%/yr (−1.44) |
| 20 | **GP-Heff** | **+0.901 ± 0.062** | +0.676 | +0.450 | 1.58 | 0.098 | 2.10% | −6.32% | — | — | — | — |
| 20 | Learned costate | +0.828 ± 0.127 | +0.634 | +0.439 | 1.26 | 0.108 | 1.55% | −5.13% | −0.073 ± 0.105 | 2/5 | −1.69%/yr (−1.09) | −0.59%/yr (−0.39) |
| 20 | E2E bands | +0.806 ± 0.092 | +0.573 | +0.339 | 1.61 | 0.110 | 2.23% | −6.28% | −0.095 ± 0.077 | 0/5 | −0.76%/yr (−1.48) | −1.03%/yr (−1.98) |
| 20 | CE costate | +0.733 ± 0.096 | +0.439 | +0.145 | 1.63 | 0.172 | 2.76% | −6.91% | −0.168 ± 0.069 | 0/5 | −1.38%/yr (−1.59) | −2.69%/yr (−3.09) |
| 20 | ADC costate | +0.754 ± 0.086 | +0.532 | +0.310 | 1.63 | 0.125 | 2.06% | −7.10% | −0.147 ± 0.067 | 0/5 | −1.20%/yr (−1.38) | −1.11%/yr (−1.27) |
| 40 | **GP-Heff** | **+0.759 ± 0.083** | +0.441 | +0.122 | 0.93 | 0.056 | 1.69% | −3.15% | — | — | — | — |
| 40 | Learned costate | +0.756 ± 0.234 | +0.592 | +0.429 | 0.63 | 0.032 | 0.64% | −2.49% | −0.004 ± 0.192 | 3/5 | −0.94%/yr (−0.94) | +1.17%/yr (+1.18) |
| 40 | E2E bands | +0.589 ± 0.196 | +0.261 | −0.067 | 1.09 | 0.070 | 1.96% | −5.17% | −0.170 ± 0.168 | 0/5 | −0.64%/yr (−1.12) | −1.18%/yr (−1.99) |
| 40 | CE costate | +0.587 ± 0.114 | +0.163 | −0.262 | 1.09 | 0.115 | 2.46% | −3.75% | −0.173 ± 0.079 | 0/5 | −0.55%/yr (−1.07) | −2.08%/yr (−4.10) |
| 40 | ADC costate | +0.645 ± 0.099 | +0.337 | +0.029 | 1.09 | 0.081 | 1.79% | −3.83% | −0.115 ± 0.053 | 0/5 | −0.17%/yr (−0.30) | −0.36%/yr (−0.63) |

Against the revised predictions (gamma 20):

- **Learned costate − GP: −0.073**, inside [−0.45, +0.05] and better than the central −0.20. It won 2/5 seeds, consistent with P(at least 4/5) ≈ 0.05. Its per-seed results are unstable: seed 505 in 2023 scored −2.32 against GP's −0.94, while it beat GP in 2025 on 3/5 seeds (+1.59 vs +1.31 on seed 202, +1.63 vs +1.28 on seed 404).
- **E2E − GP: −0.095**, at the bottom edge of [−0.10, +0.05]. Early stopping kept zero corrections, so E2E equals GP, in most 2024–2025 folds. All of the loss comes from 2023, the fold trained on 2022 alone.
- **Learned beats CE on at least 4/5 seeds: not met.** The aggregate gap (−0.073 against −0.168) is partly an artifact: in 2022 the learned rows are GP by construction, while CE trades. Year by year over seeds, learned beat CE on 4/5 in 2025 but lost on 4/5 in 2024 and 4/5 in 2023.

Decision, under the preregistered rule: the learned controllers lose, so **the daily decision layer stays at GP**. One reading stands out. At gamma 40 the learned costate is the best row under 3× cost stress (+0.429 vs GP's +0.122, paired 3× t = +1.18). It holds about two thirds of GP's gross and trades about half as much. That is a cost-robustness hint, not evidence: t < 2, one gamma of three, and its 1× result is behind GP. Every learned row is also data-starved. The 2023 controllers learn from one year of out-of-sample forecasts, and that fold is where they lose.

## Known limits and next steps

- **Forward-rate noise.** `AlphaCurve::from_cumulative` differences independently calibrated horizons. A noisy short horizon against a longer one gives sign-flipping segment rates that the costate takes literally, while GP averages across horizons. The principled fix is in the forecaster: emit a joint, consistent term structure rather than four separately calibrated points.
- **Holding-time jumps.** `D` is piecewise constant under certainty equivalence. Where it jumps near an edge, about 5% of stocks respond up to 1.6× too strongly to multipliers. ADC is smooth.
- **Impact in the band** (above).
