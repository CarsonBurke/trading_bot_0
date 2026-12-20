# Latent costate: the costate Bellman decision layer on the backbone's own state

Status: Stage L1 and L2 lost to GP (GPR-IX tied). Stage L3 at weight 1.0 damaged the backbone (GP-Heff −1.0 ExSh vs control). L3b at weight 0.03 kept the backbone but its reward lost to GP alpha (2/4 years); the encoder-for-reward line is closed. Stage L4 (coupled costate, 5 seeds) lost to GP and IX at every gamma (gamma 20: −0.386, 0/5); the decision-layer line is closed with GP-Heff as champion. Dev evidence only; no profit claim.

## Why Stage C was not the design we agreed on

Stage C ([costate_control.md](costate_control.md)) tested a learned costate, but four choices made it a weak test of the idea:

1. **The state was 13 hand-built summaries** of four calibrated horizon forecasts, not the backbone's representation.
2. **The reward was GP's own alpha** (`GpAlpha::daily_alpha`), which already contains GP's `H_eff` persistence weighting. The costate could only re-learn the dynamics of a GP construct. It could not use a better next-day forecast.
3. **It trained only on earlier walk-forward years' out-of-sample forecasts**: one year for 2023, none for 2022. This kept the features fold-invariant. The workaround starved the learner and cost the whole 2022 fold.
4. **It never used the per-bar state.** The bar audit then argued against building it, using the frozen L1 heads' intraday edge.

The agreed design avoids all four. Train the costate head **inside each fold**, on that fold's own backbone, so latent coordinates always mean what the head was trained on. Use the **full training history** of that fold (about 5–8 years of stock-days, not 0–3). Use the noise split, so the reward is a forecast head on the latent and the continuation is learned from forecast transitions.

## Design

State at decision time `t` for stock `j`:

```
x_t = [ h2_t (L2 daily latent, 64) , h1_t (L1 latent at 15:25, 128) , base_t (13 interpretable inputs) ]
```

**Noise split.** `psi(x, w) = m(x) - kappa w + b 1[w<0] + C(x, w)`.

- `m(x)` is the next-day expected factor-residual return. It is a ridge head on `x` with day fixed effects. Its target is `r_res / sigma`, winsorized at ±5 (targets only), and it is rescaled by `sigma`. Ridge strength is picked on the 92-day purge gap. That gap is out of sample for L1, but only partly for L2: L2's 60d and 120d targets for the last training days span the gap's returns (targets are masked at `d + h < eval_start`), so purge-gap IC is partly in-sample. Eval stays clean. All return noise is confined to this head. It is a forecaster and is scored as one, by IC against GP's alpha on the same panels.
- `C(x, w)` is learned by fitted Bellman iteration on the costate equation:
  `psi_t(w) = m_t - kappa w + b 1[w<0] + g clip(psi_{t+1}(g w), -c, c)`.
  The transitions are the backbone's actual day-to-day state changes on the fold's training days. The target noise is forecast-revision noise, bounded by `c`.

**Why in-fold training is allowed.** The per-bar audit found L1 train-tail IC within 1.3× of eval IC. Each run also prints train vs purge-gap vs eval IC of `m`, so in-sample optimism is measured, not assumed. If the train IC is above 1.5× the eval IC, the head is distrusted. Refitting on the purge gap would not fix it, because L2 partly saw that gap.

**Decision.** Unchanged from Stage C: grid costate → band `[L, U]` → flow-unit `qp_coefficients` → the audited KKT solver with dollar and beta neutrality, factor risk, gross and name caps → `eval_truth`.

**Generic transitions.** The trainer takes an explicit successor index per state. The daily panel is one instance (successor = same stock, next day). The per-bar panel (successor = next bar, time-of-day cost `c_t`, overnight-only borrow) is Stage L2 and reuses it unchanged.

## Stage L1 experiment (preregistered before any result was read)

Frozen `ntp_mtp_v13b_pw80_intra` checkpoints (`--eval-only`), dev 2022–2025 (2022 is now evaluable), 5 seeds, gamma in {10, 20, 40}, `Full5m 5mRisk`.

Arms:
- GP-Heff (baseline);
- **Latent-Costate** (latent state, `m` reward);
- **Latent-Costate-GPR** (latent state, GP-alpha reward; isolates the dynamics gain from the forecast gain).

That is 2 new arms × 3 gammas = 6 trials, so M = 82.

Forecast diagnostic (not a trial): the pooled IC of `m` against next-day factor-residual returns, compared with GP alpha. It is computed on the train, purge-gap and eval panels for four feature sets: base13, h2+base, h1+h2+base, and GP alpha itself.

Predictions:

- **`m` IC (h1+h2+base, eval, mean over folds × seeds).** About 0.014, range [0.006, 0.025]. GP alpha is about 0.012 on the same panels. P(`m` beats GP alpha in at least 3 of 4 years, seed-averaged) ≈ 0.45.
- **In-sample optimism.** Train IC / eval IC is about 1.4. P(above 1.5) ≈ 0.4. The L2 head was trained for 700 steps on multi-day targets, so memorization should be modest, but the 205-dim ridge can find in-sample directions.
- **Latent-Costate − GP, ExSh at gamma 20.**
  - Central −0.02, range [−0.25, +0.20].
  - P(at least 4/5 seed wins) ≈ 0.2.
  - P(paired 3× diff > 0) ≈ 0.55.
  - Turnover lower than GP's: P ≈ 0.6.
- **Latent-Costate-GPR − GP, ExSh at gamma 20.** Central −0.03, range [−0.20, +0.12]. Stage C's learned costate scored −0.07 with 0–3 years of data. In-fold training on 5–8 years should help more than the feature change does.

Decision rules:

- **Latent-Costate wins at least 4/5 seeds at gamma 20, with paired t > 1 at 1× and 3×:** it becomes the decision layer. Next are Stage L2 (per-bar state and decisions on `eval_truth_bar`) and Stage L3 (backpropagating the costate and `m` losses into L1 and L2).
- **`m` beats GP alpha on IC but the costate does not beat GP:** the decision layer wastes the better forecast. Test `m` through GP's structure before blaming the forecast.
- **`m` does not beat GP alpha:** the latent carries no extra next-day accuracy through a linear head. Stage L3 (training the encoder for the decision) is then the remaining route, since a frozen latent cannot help.
- **Train/eval IC above 1.5:** refit `m` on purge-gap data only, and count this as one more trial.

### Smoke (job 43406; 2022, seed 202, gamma 20; wiring and timing check, read before the full run)

The full run (job 43407) was queued after this smoke with no code or parameter change, so the smoke adds no trial. Its fold-seed is part of the full run and is not separate evidence.

| | Train IC | Purge IC | Eval IC |
|---|---:|---:|---:|
| GP alpha | +0.0089 | +0.0091 | +0.0139 |
| Ridge, base13 | +0.0160 | +0.0034 | −0.0036 |
| Ridge, h2+base | +0.0115 | +0.0108 | +0.0057 |
| Ridge, h1+h2+base | +0.0094 | +0.0090 | +0.0035 |

| Controller (2022, s202, g20) | ExSh 1× | 3× | Gross | TO/d | Cost/yr |
|---|---:|---:|---:|---:|---:|
| GP-Heff | +0.865 | +0.404 | 1.80 | 0.130 | 2.92% |
| Latent-Costate (ridge reward) | +0.044 | −0.237 | 1.00 | 0.038 | 0.83% |
| Latent-Costate-GPR | +0.931 | +0.713 | 1.78 | 0.074 | 1.42% |

On this one fold-seed, a linear one-day head on the latent forecasts worse than GP's multi-horizon alpha. The in-fold costate on GP's alpha traded about half as much as GP at the same gross.

Independent code review before the full run was read found no path for eval-year or post-decision information into the reward head, the costate or a decision. It flagged two interpretation limits:

- the purge gap is only partly out of sample for L2 (noted above);
- the ridge head gets `alpha_shrink` on top of ridge shrinkage while GP gets it on an OLS slope, so the two rewards' scales are not matched a priori.

Changing that would have been a post-hoc parameter change, so the run keeps the preregistered recipe.

## Stage L1 result (job 43407, RTX 5090; dev 2022–2025, 5 seeds, M = 82)

| gamma | Controller | ExSh 1× | 2× | 3× | Gross | TO/d | Cost/yr | MaxDD | dExSh vs GP | Seed wins | Paired net diff 1× (NW t) | 3× (NW t) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | **GP-Heff** | **+0.954 ± 0.082** | +0.785 | +0.616 | 1.72 | 0.132 | 2.18% | −10.90% | — | — | — | — |
| 10 | Latent-Costate | +0.537 ± 0.133 | +0.330 | +0.124 | 1.50 | 0.167 | 2.10% | −7.89% | −0.417 | 0/5 | −6.76%/yr (−2.37) | −6.60%/yr (−2.31) |
| 10 | Latent-Costate-GPR | +0.817 ± 0.184 | +0.594 | +0.370 | 1.71 | 0.247 | 2.99% | −11.29% | −0.137 | 1/5 | −1.39%/yr (−1.08) | −2.99%/yr (−2.25) |
| 20 | **GP-Heff** | **+0.886 ± 0.073** | +0.655 | +0.424 | 1.62 | 0.103 | 2.27% | −7.86% | — | — | — | — |
| 20 | Latent-Costate | +0.417 ± 0.227 | +0.184 | −0.049 | 1.02 | 0.106 | 1.51% | −5.03% | −0.469 | 0/5 | −6.13%/yr (−2.72) | −4.62%/yr (−2.05) |
| 20 | Latent-Costate-GPR | +0.844 ± 0.116 | +0.663 | +0.481 | 1.50 | 0.110 | 1.68% | −7.16% | −0.042 | 1/5 | −0.80%/yr (−0.79) | +0.38%/yr (+0.36) |
| 40 | **GP-Heff** | **+0.724 ± 0.079** | +0.396 | +0.069 | 0.95 | 0.058 | 1.82% | −4.11% | — | — | — | — |
| 40 | Latent-Costate | +0.232 ± 0.313 | −0.047 | −0.327 | 0.56 | 0.057 | 0.97% | −2.84% | −0.492 | 0/5 | −3.33%/yr (−2.45) | −1.64%/yr (−1.20) |
| 40 | Latent-Costate-GPR | +0.692 ± 0.187 | +0.533 | +0.374 | 0.74 | 0.032 | 0.72% | −3.65% | −0.031 | 2/5 | −0.87%/yr (−1.15) | +1.32%/yr (+1.73) |

Gamma 20 by year (mean over seeds, ExSh 1× / 3×):

| Year | GP-Heff | Latent-Costate | Latent-Costate-GPR | Ridge IC (h1+h2+base) vs GP alpha IC, eval |
|---|---|---|---|---|
| 2022 | +0.85 / +0.34 | −0.16 / −0.57 | +0.82 / +0.58 | +0.0012 vs +0.0114 |
| 2023 | −0.13 / −0.63 | **+0.36 / −0.03** | −0.26 / −0.87 | **+0.0184 vs +0.0037** |
| 2024 | +1.17 / +0.65 | +0.31 / −0.12 | +0.83 / +0.33 | +0.0078 vs +0.0127 |
| 2025 | +1.28 / +0.83 | +0.77 / +0.11 | +1.27 / +0.82 | +0.0082 vs +0.0145 |

Against the predictions:

- **`m` IC.** It was +0.0089, inside [0.006, 0.025], against GP alpha's +0.0106. It beat GP alpha in 1 of 4 years (2023), short of the at-least-3-of-4 call (P ≈ 0.45). The train/eval ratio was erratic, from 0.04 to 53, with no stable in-sample optimism pattern. The year-to-year swings dominate.
- **Latent-Costate − GP: −0.469 at gamma 20**, below the range [−0.25, +0.20]. It lost 0/5 seeds and every gamma (paired t −2.0 to −2.7). Its Sharpe tracks its reward's IC year by year. It beat GP only in 2023, the one year its IC beat GP's.
- **Latent-Costate-GPR − GP: −0.042**, inside [−0.20, +0.12] and close to the central −0.03. It won 1/5 seeds. At 3× cost it is positive at gamma 20 (+0.38%/yr, t +0.36) and gamma 40 (+1.32%/yr, t +1.73). It traded more than GP at gamma 10 and less at gamma 40.
- **The smoke misled.** On 2022/s202 the GPR arm led GP by +0.07 ExSh. Across 20 fold-seeds it trails.

Decision, under the preregistered rules:

- Neither arm wins, so GP stays the decision layer.
- `m` does not beat GP alpha, so a frozen latent read through a linear one-day head carries no reliable extra next-day accuracy. The latent state does not improve the costate's dynamics either: Latent-Costate-GPR (−0.04) is no better than Stage C's 13-feature learned costate (−0.07), despite 5–8× more training data.
- The remaining route is Stage L3: train the encoder for the decision instead of reading a frozen latent. The 2023 row shows the latent can carry a different and sometimes better signal, but a ridge head on 1-day returns cannot tell which years. Recurring hint: costate variants hold up better than GP under 3× cost at high gamma (Stage C gamma 40: t +1.18; here gamma 40: t +1.73). Both are below t = 2, and the same pattern was read twice.

## Stage L2: the full daily costate (preregistered before any result was read)

Stage L1 left four gaps between the theory and its application. Stage L2 closes each one, or measures it where closing it is not yet justified.

1. **Multi-horizon consistent reward** (`ConsistentHead`). The costate integrates its reward along the path it holds, so the reward must satisfy `E_t R_{t,h} = E_t sum_{k<h} m(x_{t+k})` at every horizon, not only at one day.
   - The fit is pooled instrumental variables. The target `Y` is the factor-residual return over `t..t+h` in units of `sigma_t` (winsorized at `±5 sqrt(h)`, target only). The regressor is the summed path state `X = sum_{k<h} sigma_{t+k} x_{t+k} / sigma_t`. The instrument is the start-day state `Z = x_t`. The estimator solves `(Z'WX + lambda I) b = Z'WY`.
   - Why not least squares on `X`: later states react to the returns in `Y` (a score that chases yesterday's move correlates with yesterday's shock), so `X` is correlated with the error and OLS is biased. The moment `E[x_t (Y - X b)] = 0` holds for the true `b`, because each summand's error has conditional mean zero given information at `t`. A unit test plants this feedback and checks that the IV fit recovers the slope.
   - It is pooled over h in {1, 5, 20, 60, 120} with weight 1/h.
   - Each summand has conditional mean zero given its own day's state. So a path stopped when the stock leaves the universe, which is a causal stopping time, stays unbiased. Paths are truncated there rather than dropped, since dropping them would select on survival.
   - One-day returns are mostly noise and partly transient. Multi-day paths fit `m` to the drift that persists over the holding horizon, which is the information GP's per-horizon calibration uses.
   - The arm's head is low-DOF: 5 coefficients on raw daily-rate signals (the four L2 horizons' demeaned scores as per-day rates, plus the L2 next-day head's mean, now extracted). It gets GP's `alpha_shrink` (0.5) once, on top of a ridge (including none) chosen by the out-of-sample moment violation on the purge gap, matching GP's shrink of OLS slopes. That also resolves the double-shrink issue from Stage L1's review.
   - With h = {1} the head is Stage L1's one-day ridge.
2. **Impact-exact continuation** (`impact_exact_marginal`). By the envelope theorem the continuation is `V'(w_pre) = psi(w*)`, where `w*` is the optimal next holding under `c |dw| + c32 |dw|^1.5`.
   - Outside the band, `psi(w*) = ±(c + 1.5 c32 sqrt|w* - w_pre|)` is solved by bisection on the grid costate. It reduces to the linear-cost clip when `c32 = 0`, and a unit test checks both cases.
   - `c32` is the evaluator's `impact_coef` at the $1M book. Universe exits pay the same marginal cost, using the last eligible day's `c` and `c32`.
   - The bisection is capped at the solver's single-name cap, so `V'` at the cap is the marginal cost of reaching it.
   - The band edges are unchanged; the marginal impact of a zero trade is zero.
3. **Out-of-sample dynamics** (measured). The continuation learns forecast persistence from in-fold transitions, where the backbone saw the data. Each fold prints the lag-1 and lag-5 persistence of the reward on the train, purge-gap and eval panels.
   - Rule: if train lag-1 persistence exceeds purge-gap persistence by more than 0.05, the in-fold dynamics are flagged as optimistic. L3 then trains the continuation on purge-gap and later out-of-sample transitions.
   - Fitting on 60 purge days now would starve the learner, as Stage C did.
4. **Coupling** (measured). The costate is per stock; the solver couples stocks through neutrality, factor risk and caps. Each learned arm prints three numbers:
   - `|w_QP - w_own| / |w_QP - w_pre|`, the share of the solver's trading not explained by each stock's own decision. `w_own` is the impact-exact single-name target (where `psi(w) = ±(c + 1.5 c32 sqrt|w - w_pre|)`), so impact-shortened trades are not counted as coupling;
   - the own-target trade relative to the QP trade;
   - opposite-direction trades per day.
   - A portfolio-level costate is a large build. It is justified only if the per-stock band explains little of what the solver does.
5. **Uncertainty** (measured).
   - **Idiosyncratic noise.** In a linear-quadratic problem with exogenous forecasts, certainty equivalence is exact (the separation principle). The posterior mean, a calibrated and shrunk `m`, is then the uncertainty-aware reward, and idiosyncratic forecast noise does not widen bands.
   - **Common slope uncertainty.** The part that survives is uncertainty common across names: a day-level slope `b_t` with variance `s^2` beyond sampling noise. That scales the whole book by `k_t = 1 / (1 + (s/b)^2 q_t)`, with `q_t = sum_j (b m_j)^2 / D_j`, independently of gamma (derivation in `alpha_factor_risk`).
   - **What it would mean.** A k well below 1 that varies over days would call for a time-varying de-leverage, which a fixed `alpha_shrink` cannot express.
   - Each fold prints `k` for the MH reward and for GP alpha on the training panel. It is not yet a trading arm.

The state is now the 13 interpretable inputs, 10 raw rate signals (the 5 above plus 5 Stage L3 heads, which are zero until L3), the L2 latent (64) and the L1 latent (128). Because of the added state columns, the impact-exact trainer and the removed one-day `RidgeHead`, Stage L1's learned rows are no longer reproducible from the working tree. The frozen binary `trading_bot_0_latent` reproduces them.

### Protocol

Same as Stage L1:
- frozen `ntp_mtp_v13b_pw80_intra`, `--eval-only`;
- dev 2022–2025, 5 seeds, gamma in {10, 20, 40}, `Full5m 5mRisk`;
- in-fold training on all of the fold's training days;
- purge gap for the ridge strength.

Arms:
- GP-Heff;
- **MH-Costate** (MH rate5 reward, latent state, impact-exact);
- **GPR-Costate-IX** (GP-alpha reward, same state and trainer). It isolates the reward change from the decision-layer change and is the Stage L1 GPR arm plus impact and rate inputs.

That is 2 arms × 3 gammas = 6 trials, so M = 88; the rerun after the cancelled first attempt (below) is scored at M = 94.

Forecast diagnostics are printed per fold-seed and are not trials. They cover four heads: one-day ridge on all columns, MH rate5, MH rate5+h2 and MH all. GP alpha and the front rate are printed alongside. For each, on the train, purge and eval panels:
- pooled IC at 1 day and at 20 days;
- the path-calibration slope at 5, 20 and 60 days.

### Predictions

- **MH rate5 eval IC (1 day, mean over fold-seeds).** About +0.011, range [+0.007, +0.016], against GP alpha's +0.0106 in Stage L1. P(it beats GP alpha in at least 3 of 4 years, seed-averaged) ≈ 0.40. It uses the same four horizon scores as GP plus the next-day head, and replaces GP's `H_eff` weighting with a fitted one. The gain, if any, is small.
- **MH rate5, 20-day eval IC.** Within ±0.004 of GP alpha's; P(higher) ≈ 0.5.
- **Latent MH heads (rate5+h2, all).** Lower eval IC than MH rate5: P ≈ 0.65. Multi-horizon targets cut target noise, but 70–210 free coefficients on in-sample latents still fit fold-specific directions.
- **Path slopes of MH rate5 on eval, before shrink.** 0.4–1.0 at every horizon, with no trend across horizons (consistency): P ≈ 0.6.
- **Persistence.** Lag-1 of the MH reward about 0.93–0.98. P(train exceeds purge by more than 0.05) ≈ 0.2.
- **Alpha-factor risk.** `k` about 0.2, range [0.05, 0.6], for both rewards. Daily IC dispersion (about 0.09 beyond sampling noise) dwarfs the mean IC (about 0.01).
- **Coupling.** `|QP - own target| / QP trade` about 0.6. P(> 0.3) ≈ 0.85. Neutrality and factor risk move most trades.
- **MH-Costate − GP, ExSh at gamma 20.** Central −0.03, range [−0.25, +0.15]. P(at least 4/5 seed wins) ≈ 0.15. P(paired 3× diff > 0) ≈ 0.55.
- **GPR-Costate-IX − GP, ExSh at gamma 20.** Central −0.03, range [−0.15, +0.10]. P(lower turnover than Stage L1's GPR arm at gamma 20, 0.110/day) ≈ 0.6, since impact makes far-from-band holdings more valuable to keep.

### Decision rules

- **MH-Costate wins at least 4/5 seeds at gamma 20, with paired t > 1 at 1× and 3×.** It becomes the decision layer, and Stage L3 trains the encoder for its reward.
- **MH rate5 beats GP alpha on eval IC in at least 3/4 years, but the costate does not beat GP.** The better reward is not converted into trading. Before more decision-layer work, test the MH reward through GP's own structure.
- **MH rate5 does not beat GP alpha.** The frozen heads' information is already fully used by GP. Stage L3 trains the encoder on the consistent factor-residual target, which no frozen head was trained on, and is judged first on eval IC against GP alpha.
- **Coupling share above 0.5.** The per-stock costate is a weak proxy for the coupled decision. A portfolio-level decision layer then outranks per-bar work.
- **Persistence flag (above).** L3 trains the continuation on out-of-sample transitions.

### Review before the first run (no result read)

An independent red-team of the Stage L2 code found seven issues. Job 43408 was cancelled before it printed any result, so no trial was spent.

1. **High: the consistent fit was biased.** It regressed path returns on realized future states. Fixed with the IV estimator above.
2. Universe exits paid the linear cost but no impact. Fixed.
3. The coupling share counted impact-shortened trades as coupling. Fixed with the impact-exact own target.
4. The arm head picked its ridge on the purge gap, contradicting "unpenalized". First fixed by forcing `lambda = 0`; reverted after the first fold (below).
5. The purge gap is only partly out of sample for L1, whose training windows end before it, but whose labels may reach into it. Kept and documented; persistence on purge vs eval is the check.
6. The continuation's cap was the grid edge (`W_MAX`), not the solver's cap. Fixed.
7. The next-day head's scale is noisy across folds. Minor; it enters only through demeaned, clamped features.

**Job 43409, cancelled after one fold's forecast diagnostics.** On 2022 seed 202, the unpenalized MH rate5 head put +0.046 and −0.056 on the 20-day and 60-day rate scores, which move almost together (lag-1 persistence 0.98–0.99, strongly cross-correlated). It fit the training panel (IC +0.016) and failed out of sample (purge IC −0.001, eval −0.0005). The purge-selected heads did better (MH rate5+h2: purge +0.0024, eval +0.0038; GP alpha: eval +0.0139). "Five coefficients" was not low-DOF in practice. Every head now chooses its ridge, including none, on the purge gap (grid 0 to 30 on standardized columns). No trading row was printed. This read informed a design change, so the 6 Stage L2 trials are counted as spent here and the rerun adds 6 more: M = 94 for the Stage L2 rerun.

**Second review (code only, after the change above).** No eval-year leakage or alignment error. Fixed:

- **L3 targets read the purge gap.** Their paths were masked at the eval year, and the purge gap then chose the MH L3 ridge on returns the encoder had fitted. L3 paths now end before the purge gap.
- **L3 units.** The targets are in `sigma_1d` units and the panel multiplies features by its learned `sigma`, so each name's L3 signal was off by `sigma / sigma_1d` (0.5–2×). The L3 columns are now converted to panel units before the daily demeaning.
- **Above the cap.** A holding drifted past the solver's cap was valued at `+c` inside the continuation. It is now cut back to the cap at least, and its marginal unit is worth minus the forced sale's marginal cost (or `psi(w*)` if the optimum sells further). Unit test added.
- **`horizon_diag`** returns NaN instead of ±1e297 when the slope's denominator vanishes.

Kept and noted:

- `horizon_diag` uses full paths only, so its slopes select on survival and are not the fit's moments. The 60-day slope on the purge panel rests on only a few start days, so it is noise.
- A truncated path of length `k` is weighted `1/k`, not `1/h`: the inverse of its variance, but it gives exits and panel tails more weight than the nominal pooling.
- The coupling share compares the QP with each stock's exact `psi` target. The QP sees a linearization at the band edge, so trades far outside the band count their curvature gap as coupling, which biases the share upward.
- A purge-chosen ridge followed by `alpha_shrink` 0.5 shrinks twice. Kept for scale parity with GP; the gamma frontier absorbs most scale differences.

## Stage L2 result (job 43410; dev 2022–2025, 5 seeds, M = 94)

| gamma | GP-Heff ExSh (3×) | MH-Costate − GP (wins, 1× t, 3× t) | GPR-Costate-IX − GP (wins, 1× t, 3× t) | TO/d GP / MH / GPR-IX |
| --- | --- | --- | --- | --- |
| 10 | +0.954 (+0.616) | −0.645 (0/5, −2.63, −1.86) | −0.138 (1/5, −1.37, −3.50) | 0.132 / 0.039 / 0.318 |
| 20 | +0.886 (+0.424) | −0.747 (0/5, −2.58, −1.46) | −0.036 (2/5, −0.87, −0.29) | 0.103 / 0.025 / 0.134 |
| 40 | +0.724 (+0.069) | −0.761 (0/5, −2.28, −0.59) | +0.012 (3/5, −0.96, +1.44) | 0.058 / 0.013 / 0.039 |

Reward forecasts, eval 1-day IC (seed mean; 20-day IC in brackets):

| | 2022 | 2023 | 2024 | 2025 | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| GP alpha | +0.0129 (+0.044) | +0.0036 (+0.003) | +0.0115 (+0.029) | +0.0145 (+0.055) | +0.0106 (+0.032) |
| MH rate5 | +0.0044 (+0.035) | +0.0035 (+0.007) | +0.0125 (+0.035) | +0.0138 (+0.056) | +0.0086 (+0.033) |
| MH rate5+h2 | +0.0038 | +0.0057 | +0.0132 | +0.0078 | +0.0076 |
| MH all | −0.0011 | +0.0081 | +0.0088 | +0.0091 | +0.0062 |
| 1d all (latent ridge) | +0.0003 | +0.0122 | +0.0129 | +0.0112 | +0.0092 |

Against the predictions:

- **MH rate5 IC** +0.0086, inside [+0.007, +0.016] but below GP alpha. It beat GP alpha in 1 of 4 years (2024); P was 0.40. Its 20-day IC matched GP alpha's (+0.033 vs +0.032), as predicted.
- **Seed instability.** The purge-chosen ridge sometimes moved weight onto the next-day head. MH rate5's persistence then fell to about 0.80 and its eval IC turned negative (2022 seeds: +0.010, −0.002, −0.004, +0.005, +0.013).
- **Latent MH heads** were lower than MH rate5, as predicted (P 0.65). The one-day latent ridge again won 2023 (+0.012 vs +0.004).
- **Path slopes** were mostly above 1 (1.2–2.5 on eval), not 0.4–1.0. The ridge over-shrinks. GP alpha's slopes are about 2 because of its 0.5 shrink.
- **Persistence**: train and purge were within 0.03 in every fold-seed, so no flag. In-fold dynamics are not optimistic.
- **Alpha-factor risk** `k` was 0.07–0.12 for both rewards, at the low end of the prediction. The day-level slope's sd is 15–20× its mean. This scale is γ-independent and would cut the book about tenfold if the slope uncertainty were priced. The γ frontier absorbs most of a constant scale; a *time-varying* `k` is untested.
- **Coupling.** The median share was 0.85–1.07 for MH-Costate and 1.6–2.1 for GPR-Costate-IX, far above the predicted 0.6. The stock's own impact-exact targets ask for 1.4–1.9× the solver's actual trade, and up to 22 trades a day go the opposite way. The linearization bias noted above cannot explain a factor this large.
- **MH-Costate − GP** −0.75, outside the predicted range [−0.25, +0.15]. Its book was tiny (gross 0.35, turnover 0.025): ridge shrinkage plus `alpha_shrink` made its reward too small for the costs it pays. The reward was also weaker than GP alpha.
- **GPR-Costate-IX − GP** −0.036, on the central prediction (−0.03). Its turnover was higher than Stage L1's GPR arm (0.134 vs 0.110), against P 0.6 for lower.

Decisions, as preregistered:

- **MH rate5 did not beat GP alpha.** The frozen heads' information is already used by GP. Stage L3 (encoder trained on the factor-residual path) runs next and is judged first on eval IC.
- **Coupling share above 0.5.** The per-stock costate is a weak proxy for what the coupled solver does, so a portfolio-level decision layer outranks per-bar work. The candidate is a Bellman target taken from the solver's own KKT multipliers along a cheap logged-data rollout (a one-year eval takes under a second). That makes the continuation the coupled policy's, not the stock's own band.
- **Decision layer overall.** Four costate variants are now within ±0.04 of GP or worse. The 3× advantage at γ 40 (t +1.18, +1.73, +1.44) has recurred in three runs but is still below t = 2. The forecast is the binding constraint, not the decision layer.

## Stage L3: train the encoder for the reward (preregistered before any result was read)

Stage L2 reads the reward off frozen heads. None of them was trained on the quantity the factor-neutral solver monetizes: the factor-residual return along the holding path. L3 adds that target to the Level-2 encoder.

- **Heads.** Five linear heads on the L2 latent (`m_res`, zero-initialized) predict, from day `t` alone, the factor-residual return over h in {1, 5, 20, 60, 120} days, in units of `sigma_t`. They use the same causal risk model as the solver.
- **Targets.** The path is stopped at the first day the stock leaves the universe (a causal stopping time, so no survival selection) and winsorized at `±5 sqrt(h)`. Targets whose path reaches the evaluation year are masked, the same rule the MTP targets use.
- **Loss.** Squared error weighted by 1/h, added to the L2 loss with weight `--l3-weight`, through the encoder. A forecast of a path sum from the start-day state has no regressor-feedback bias, so plain squared error is right here. The IV fit is still used for the costate's reward on top.
- **Reward.** "MH L3": the IV consistent head on the five L3 heads as per-day rates, ridge chosen on the purge gap, `alpha_shrink` 0.5.
- **Bellman loss into the encoder: not built.** Under the noise split the Bellman residual carries no return information beyond the reward targets. Into the encoder it acts as a gamma-specific smoothness prior, like the existing persistence loss. It is worth building only if L3's reward beats GP alpha and its persistence is the binding problem.

### Protocol

- L1 frozen (`--l1-from-run ntp_mtp_v13b_pw80_intra`). L2 retrained in-fold with `--l3-weight 1.0` (run `ntp_mtp_v13b_l3`), and a control L2 retrained the same way with `--l3-weight 0` (run `ntp_mtp_v13b_l3c`). The control isolates the L3 loss from L2 retraining noise.
- Dev 2022–2025, seed 202 first, then 5 seeds if the decision rule passes. Frontier gamma in {10, 20, 40}.
- Arms on the L3 run: MH-Costate (MH L3 reward), GPR-Costate-IX, GP-Heff. GP-Heff on the L3 run also tests whether the extra loss changed the MTP heads GP reads. The control adds GP-Heff and MH-Costate (MH rate5).
- Trials: 2 runs × 3 arms × 3 gammas = 18 at seed 202; the GP-Heff rows on the control run match an existing recipe but are counted anyway. M = 94 + 18 = 112.

### Predictions

- **L3 head fit.** In-sample R² of the 1/h-weighted loss about 0.002–0.01. Factor-residual paths are mostly noise.
- **MH L3 eval IC (1 day).** About +0.011, range [+0.005, +0.018]. P(beats GP alpha in at least 3/4 years) ≈ 0.35. P(20-day IC higher than GP alpha's) ≈ 0.45.
- **Memorization.** L3 heads' train IC at least 2× eval IC: P ≈ 0.5. The encoder sees the target directly.
- **GP-Heff on the L3 run vs the control.** Within ±0.1 ExSh at gamma 20: P ≈ 0.75.
- **MH-Costate(L3) − GP-Heff(control), ExSh at gamma 20, seed 202.** Central −0.02, range [−0.3, +0.2].

### Decision rules

- **MH L3 beats GP alpha on eval IC in at least 3/4 years and MH-Costate(L3) beats GP-Heff at gamma 20.** Run 5 seeds; if it holds at 4/5 seeds, it becomes the frozen candidate for forward data.
- **MH L3 beats GP alpha on IC but the costate does not beat GP.** Feed the L3 reward through GP's structure before more decision-layer work.
- **MH L3 does not beat GP alpha.** The backbone's information is already used by GP; the daily learned-reward line stops here, and the next lever is the representation (L1) itself, not the head or the decision layer.


## Stage L3 result (jobs 43411 and 43412; seed 202, dev 2022–2025, M = 112)

The L3 loss at weight 1.0 damaged the backbone. The control (same retraining, no L3 loss) reproduced the champion.

| Seed 202, gamma 20 | GP-Heff ExSh (3×) | TO/d | GP alpha eval IC 2022 / 2023 / 2024 / 2025 |
| --- | --- | ---: | --- |
| Control `ntp_mtp_v13b_l3c` | +0.936 (+0.479) | 0.105 | +0.0136 / +0.0037 / +0.0110 / +0.0149 |
| L3 `ntp_mtp_v13b_l3` | −0.060 (−0.748) | 0.242 | −0.0022 / −0.0008 / +0.0106 / +0.0146 |

- **MH L3 reward eval IC:** −0.0032 / +0.0015 / +0.0133 / +0.0148, mean +0.0066, against the control's GP alpha +0.0108. It beat that only in 2024 (1 of 4; P was 0.35).
- **Memorization, as predicted (P 0.5).** In 2022 and 2023 the L3 run's training IC roughly doubled (GP alpha train +0.020 vs +0.009), while eval IC turned negative.
- **The decisive miss is the GP-Heff prediction.** I gave P 0.75 that the extra loss would leave GP-Heff within ±0.1 of the control. It lost 1.0 ExSh and doubled turnover. The final NTP/MTP losses barely moved (4.096–4.101 vs 4.094), but the in-batch rank IC rose (+0.07 to +0.14 vs +0.06), and the multi-horizon heads became noisier day to day.
- **Diagnosis: loss scale.** The path loss is O(1) per horizon in volatility units. That is about 25 times the 0.04-nat improvement that carries the MTP heads' signal, so its gradient dominated. In-sample R² reached 1.4%, which for return paths is memorization. The run tested "L3 at a weight that overwhelms L2", not L3 itself. Not checking the loss scale before preregistering was my error.

Decision. As preregistered, MH L3 did not beat GP alpha, but the test was confounded by scale. One follow-up is preregistered at a weight sized to the MTP signal. Under the rule above, the daily learned-reward line stops if it fails too.

### Stage L3b (preregistered before any result was read)

- **Weight 0.03.** At this weight the path loss's initial gradient is comparable to the 0.04-nat MTP improvement, not 25 times larger. Run `ntp_mtp_v13b_l3w03`, seed 202, same recipe, frontier gamma 20 only.
- **Trials.** 4 arms (GP-Heff, MH-Costate, GPR-IX, GPR-KKT) = +4, M = 122.
- **Predictions.**
  - GP-Heff within ±0.1 of the control (+0.936): P ≈ 0.6.
  - MH L3 eval IC beats the control's GP alpha in at least 3 of 4 years: P ≈ 0.15.
  - In-sample resR2 below 0.005: P ≈ 0.7.
- **Decision.**
  - If GP-Heff holds and MH L3 beats GP alpha in at least 3 of 4 years, run 5 seeds.
  - Otherwise the encoder-for-reward line closes, and the next lever is the L1 representation.

### Stage L3b result (job 43417, `trading_bot_0_l4c`; seed 202, dev 2022–2025, gamma 20, M = 122)

The weight-0.03 run left the backbone intact, but the L3 reward still does not beat GP alpha. The line closes as preregistered.

| Seed 202, gamma 20 | ExSh 1× (2×, 3×) | Gross | TO/d | vs GP: paired net diff 1× (NW t) |
| --- | --- | ---: | ---: | --- |
| GP-Heff | +0.917 (+0.689, +0.460) | 1.67 | 0.108 | — |
| GPR-Costate-IX | +0.870 (+0.677, +0.484) | 1.58 | 0.123 | −0.88%/yr (−0.68) |
| MH-Costate (L3 reward) | +0.573 (+0.349, +0.124) | 1.07 | 0.152 | −4.10%/yr (−1.56) |
| GPR-Costate-KKT (1/(r+1) loop) | +0.699 (+0.621, +0.543) | 0.87 | 0.017 | −5.54%/yr (−2.05) |

SPY total return: ExSh +0.468. GP-Heff's DSR at M = 122 is 0.32.

Against the predictions:

- **GP-Heff within ±0.1 of the control (+0.936): hit** (+0.917, P 0.6). At this weight the path loss no longer overwhelms the MTP heads.
- **resR2 below 0.005: hit** (0.0010–0.0029 at the end of L2 training, P 0.7).
- **MH L3 eval 1-day IC beats the control's GP alpha in at least 3 of 4 years: miss** (2 of 4, P 0.15).

| Year | MH L3 | Control GP alpha | Win? |
| --- | ---: | ---: | --- |
| 2022 | +0.0009 | +0.0136 | no |
| 2023 | +0.0087 | +0.0037 | yes |
| 2024 | +0.0135 | +0.0110 | yes |
| 2025 | +0.0137 | +0.0149 | no |

Its 20-day IC beats GP alpha in 2023 and 2024 (+0.028 vs +0.006, +0.041 vs +0.029), but its purge-gap IC is negative in 2023 and 2024 (−0.017, −0.025), so the head's horizon fit is unstable.

- **KKT arm.** It used the first-version 1/(r+1) loop, which this run's own in-fold diagnostics showed leaves the book too small (gross 0.87 vs 1.67). Its lower turnover makes it the most cost-robust arm at 3× (+0.543 vs GP +0.460), but at 1× it trails GP by −5.5%/yr (t −2.05). L4 tests the converged loop.

Decision, as preregistered: the encoder-for-reward line closes. The next forecast lever is the L1 representation itself.

## Stage L4: the coupled costate (preregistered before any result was read)

Stage L2 showed that the per-stock costate describes the solver's decisions poorly: each stock's own target asks for 1.4–1.9× the solver's trade. The per-stock Bellman recursion assumes tomorrow's trade follows the stock's own band. The solver instead adds neutrality, factor-risk and gross-cap multipliers to every stock's gradient.

**Exact coupled continuation.** Apply the envelope theorem to the whole portfolio problem: `dV/dw_pre_j` is stock `j`'s marginal trade cost at the *coupled* solution. In a one-day solve whose objective is the costate itself, stock `j`'s stationarity reads `psi_j(w) - s_j(sign w) = ±(c + 1.5 c32 sqrt|dw|)`, inside `±c` for a name that does not trade. Here `s_j = F_j' nu + lam_g sign w` is the solver's multipliers' flow on that day. So the coupled continuation is the impact-exact continuation applied to `psi - s`, with `s` from tomorrow's actual solve. Every later day's coupling reaches `psi` through the recursion.

- **Deployment differs from IX.** The IX arm (like GP) maps the costate to per-day flows over its holding time `D` and scales the solve by `H_eff`. That form already charges today's coupling for `D` days, a stand-in for future coupling. The coupled costate carries the future itself, so its controller solves one day in costate units: `D = 1`, unscaled costs, one day of factor risk (`soft_alpha = gamma eig_var`). Combining the two would count the coupling about `D` times; the second review caught this in the first draft.
- **Mean-field.** One stock's holding does not move `nu` or `lam_g`, which is exact as N grows (about 1,500 names here).
- **Policy iteration on logged data.** The market is exogenous at this size, so a rollout of the deployed coupled controller over the fold's training days is exact. The loop: roll out → record `s` per stock-day → refit the costate with the coupled continuation (warm start) → repeat, 3 rounds (`--kkt-rounds`). Round 0 deploys the uncoupled IX costate in the one-day form.
- **Solver duals.** `solve_exact_soft_factor_cost_qp_duals` returns `nu` and `lam_g`. A unit test checks the per-name stationarity identity, with the gross cap both slack and binding.
- **Known approximation.** The solver sees `qp_coefficients`' linearization of `psi`: a chord inside the band, and the harmonic-mean slope pinned at the binding edge outside it. The continuation uses the full grid. For the coupled arm, the coupling diagnostic compares the solver's trade with each stock's impact-exact target under `psi - s` with that day's flows. It therefore measures this linearization gap plus cap effects, not coupling.

Also changed: the MH head's purge-chosen ridge is its only shrinkage (no second `alpha_shrink`), fixing the double shrink that left Stage L2's MH book at gross 0.35.

### Amendment before any eval result: fictitious play (2026-12-16)

The first L4 job (43413) and the first L3b job (43414) ran out of GPU memory. The fused costate trainer recorded a new CUDA graph every round, and none of those graphs' memory pools were ever reused (about 47 MiB a round). The rerun's in-fold diagnostics (training days of the 2022 fold, gamma 20, the L3b latents) then showed undamped policy iteration cycling instead of settling:

| Round | In-fold ExSh | TO/d | Gross | median \|s\|/c | p90 \|s\|/c |
|---|---:|---:|---:|---:|---:|
| 0 | +0.334 | 0.192 | 1.80 | 1.19 | 2.75 |
| 1 | +0.380 | 0.030 | 0.85 | 0.35 | 0.96 |
| 2 | +0.444 | 0.180 | 1.78 | 1.75 | 3.46 |

This is a best-response two-cycle. Large flows teach a policy that barely trades; its small flows teach one that overtrades. The policy deployed after round 2 would be trained against flows that its own trading contradicts. The prediction "changes after round 1 are smaller" already failed in-fold.

The amendment, made before any eval number of either job was read, went through two versions, both judged only on these in-fold diagnostics.

**First version: running mean, weight `1/(r+1)` (fictitious play).** This is what the L3b rerun, job 43417 on `trading_bot_0_l4c`, uses.

| Round | In-fold ExSh | TO/d | Gross | median \|s\|/c | median \|s − trained shadow\|/c (p90) |
|---|---:|---:|---:|---:|---:|
| 0 | +0.334 | 0.192 | 1.80 | 1.19 | 1.19 (2.75) |
| 1 | +0.380 | 0.030 | 0.85 | 0.35 | 1.37 (3.44) |
| 2 | +0.423 | 0.011 | 0.46 | 0.12 | 0.53 (1.07) |
| 3, deployed | +0.406 | 0.014 | 0.55 | 0.14 | 0.34 (0.61) |

The residual falls, but slowly, and from above. After three rounds the first iterate, from the overtrading IX policy, still holds a third of the weight. The deployed policy is trained against shadows larger than the flows it generates, so it nearly freezes (gross 0.55).

**Second version: Mann relaxation 1/2** (job 43419, cancelled in the first fold). At gamma 10 the measured flows after round 1 were flat at 0.11–0.17 c, so the residual only halved the round-0 outlier (6.66 → 3.33 → 1.66 → 0.80 → 0.42 c).

**Third version: secant (Irons–Tuck) step**, `eta = 1/(1 − k)` from the last two rounds, clamped to [1/4, 1] (job 43420, cancelled after the first fold's KKT lines; no eval line was read). At gamma 20 it settled (deployed residual 0.155 c, gross 1.59). At gamma 10 and 40 it kept jumping: the measured slope swung between 0 and −5.

These traces show the map F from trained shadows to measured flows is a cliff, not a smooth curve. Above a level, the policy barely trades (flows about 0.15 c, gross 0.5–0.9). Below it, the policy overtrades until the gross cap binds at 1.80, and the cap's multiplier `lam_g` jumps (flows 1.4–6.7 c). A discontinuous best response may have no exact fixed point, only an equilibrium at the edge. Any fixed-step or secant scheme jitters across that edge with an amplitude of step × jump.

**Final version, used by L4: fictitious play with burn-in.** `s_1 = F(0)`, then `s_{r+1}` = the mean of `F(s_1), …, F(s_r)`. This is the standard convergent scheme for a discontinuous best response: the jitter shrinks as 1/r. The uncoupled extreme F(0) only initializes; it is left out of the mean. The loop runs up to 12 refits (`--kkt-rounds 12`, `trading_bot_0_l4f`, job 43421). It stops early once the median residual is below 0.05 c, then makes one measuring rollout of the deployed policy.

Every rollout reports the self-consistency residual `|s_measured − s_trained| / c` (median, p90). The last one measures the deployed policy only. The KKT arm's method changed four times, each time on in-fold training diagnostics only, before any eval number was read. The arm still counts as one trial per gamma. L4's DSR uses the cumulative M = 122, since L3b's 4 trials were spent first. L3b's KKT arm uses the first version. L3b's decision rules concern the encoder arms, and its KKT number is not compared with L4's.

### Protocol

- Frozen `ntp_mtp_v13b_pw80_intra`, `--eval-only --frontier-latent`, dev 2022–2025, 5 seeds, gamma in {10, 20, 40}.
- Arms: GP-Heff, MH-Costate (single shrink), GPR-Costate-IX (Stage L2's arm, rerun) and **GPR-Costate-KKT** (same reward and state as IX, coupled continuation, 3 rounds).
- The solver was rewritten for speed (exact active-set Newton, no post-hoc gross rescale), so every arm, GP included, is rerun in the same binary.
- Trials: MH (changed) and KKT, × 3 gammas = 6 new; M = 112 + 6 = 118.

### Predictions

- **Coupling flows.** Median `|s| / c` about 0.3, range [0.05, 1.5], with `s` per day in costate units (no `D`). Factor risk and neutrality are a large share of each name's gradient, given the Stage L2 coupling share.
- **In-fold rollout.** ExSh rises from round 0 to round 2: P ≈ 0.65. Changes after round 1 are smaller than the first change: P ≈ 0.7. Policy iteration should settle quickly. (The undamped loop failed the second prediction in-fold; see the amendment. Added for the relaxed loop: deployed-policy residual median below 0.2 of cost, P ≈ 0.6; deployed gross between 0.8 and 1.8 at gamma 20, P ≈ 0.6.)
- **KKT turnover.** Lower than IX at gamma 20: P ≈ 0.65. The coupled continuation knows the solver will not carry out the stock's full trade.
- **Coupling diagnostic (KKT: solver vs the coupled single-name target).** Median share below 0.5: P ≈ 0.6. Larger values mean the linearization, not the coupling, drives the gap.
- **GPR-Costate-KKT − GPR-Costate-IX at gamma 20.** Central +0.03, range [−0.10, +0.15]. P(KKT ahead in at least 4/5 seeds) ≈ 0.3.
- **GPR-Costate-KKT − GP at gamma 20.** Central 0.00, range [−0.15, +0.15]. P(at least 4/5 seed wins) ≈ 0.2. The decision layer's ceiling is about +0.1.
- **MH-Costate − GP at gamma 20.** Central −0.30, range [−0.60, 0.00]. Its reward is weaker than GP alpha, but its book is no longer tiny.

### Decision rules

- **KKT beats GP in at least 4/5 seeds at gamma 20 with paired t > 1 at 1× and 3×.** It replaces GP as the decision layer, and the costate line continues on the coupled form.
- **KKT beats IX but not GP.** Coupling was a real defect of the per-stock costate, but the decision layer is at its ceiling. Effort moves to forecasts (L3, then L1).
- **KKT does not beat IX.** The per-stock costate's error is not in the continuation. The decision-layer line closes with GP as the champion.

## Stage L4 result (job 43421, `trading_bot_0_l4f`; 5 seeds, dev 2022–2025, M = 122)

The coupled costate lost to both GP and the uncoupled IX costate at every gamma. Its policy-iteration fixed point holds a book about half GP's size and trades a tenth as much. As preregistered, the decision-layer line closes with GP as the champion.

| 5 seeds | gamma 10 | gamma 20 | gamma 40 |
| --- | --- | --- | --- |
| GP-Heff ExSh 1× (3×) | +0.960 ± 0.083 (+0.622) | **+0.888 ± 0.074 (+0.426)** | +0.724 ± 0.080 (+0.069) |
| GPR-Costate-IX | +0.832 ± 0.133 (+0.255) | +0.886 ± 0.130 (+0.485) | +0.743 ± 0.177 (+0.377) |
| GPR-Costate-KKT | +0.545 ± 0.199 (+0.413) | +0.502 ± 0.144 (+0.333) | +0.477 ± 0.137 (+0.283) |
| MH-Costate | +0.656 ± 0.184 (+0.208) | +0.510 ± 0.269 (+0.193) | +0.311 ± 0.240 (+0.011) |
| KKT gross / TO/d (GP) | 0.59 / 0.015 (1.73 / 0.133) | 0.75 / 0.016 (1.62 / 0.103) | 0.49 / 0.009 (0.95 / 0.058) |
| KKT − GP: seed wins, paired 1× (NW t), 3× (NW t) | 0/5, −9.47%/yr (−2.92), −5.83%/yr (−1.80) | 0/5, −6.21%/yr (−2.98), −2.54%/yr (−1.22) | 1/5, −2.60%/yr (−2.32), +0.43%/yr (+0.39) |
| IX − GP | 0/5, −1.79%/yr (−1.60), −4.80%/yr (−4.06) | 2/5, −0.54%/yr (−0.56), +0.32%/yr (+0.32) | 2/5, −0.72%/yr (−0.92), +1.26%/yr (+1.61) |

GP-Heff's DSR at M = 122 is 0.24–0.36 across seeds (ExSh +0.786 to +0.949). SPY total return: +0.468.

**Policy-iteration convergence (deployed policy, 20 folds × seeds per gamma).** The median self-consistency residual `|s − s_trained| / c` averaged 0.236 at gamma 10 (max 0.362), 0.072 at gamma 20 (max 0.111) and 0.047 at gamma 40 (max 0.057). Median `|s| / c` was 0.13–0.14. The gamma 40 fixed point is essentially converged and still loses (1/5 seed wins, t −2.32 at 1×), so slow convergence is not what sinks the arm.

Against the predictions:

- **Coupling flows.** Median `|s| / c` about 0.3, range [0.05, 1.5]. Measured 0.13–0.14: in range, below the center.
- **In-fold rollout.** The predicted rise from round 0 to round 2, and the settling after round 1: miss. Best response cycled across a cliff; see the amendment.
- **KKT turnover lower than IX at gamma 20: hit** (0.016 vs 0.121, P 0.65). It undershot by far more than intended.
- **Coupling diagnostic median below 0.5: miss** (1.98, P 0.6). The solver's trades still differ from each name's coupled target by twice the trade, so the linearization and cap gaps, not coupling, dominate.
- **KKT − IX at gamma 20.** Central +0.03, range [−0.10, +0.15]. Actual −0.384: outside the range.
- **KKT − GP at gamma 20.** Central 0.00, range [−0.15, +0.15]. Actual −0.386: outside the range.
- **MH − GP at gamma 20.** Central −0.30, range [−0.60, 0.00]. Actual −0.377: hit.

**Reading.** The envelope-theorem continuation is exact for the one-day solve, but the equilibrium it reaches is a near-frozen book: the coupled policy trades about 0.015 a day at gross 0.5–0.75. Two plausible causes cannot be separated by this run:

- The gross-cap multiplier priced into every name's continuation makes holding look expensive whenever the book could fill the cap.
- The one-day deployment (`D = 1`, one day of factor risk) gives up the holding-period scaling that lets GP and IX size positions.

Either way, it would take a third layer of machinery to fix. The 3× cost-robust readings (gamma 40: KKT +0.43%/yr, IX +1.26%/yr t 1.61) repeat the pattern that a slower book survives 3× costs. This is the fourth such reading, and none reaches t = 2.

Decision, as preregistered ("KKT does not beat IX"): the per-stock costate's error is not in the continuation. The decision-layer line closes with GP-Heff as the champion. The binding constraint is the forecast. Next lever: the L1 representation, starting with the open question from the per-bar audit of whether the full L1 latent at 15:25, not only the 8 head scalars L2 reads, adds daily forecast accuracy.
