# Top-run ledger

Updated: 2026-12-18. Replace current standings after every completed matched comparison; keep only decision-changing history. Accuracy means observable future-price/return accuracy, never latent JEPA loss. No production promotion or terminal-test claim from these development panels.

## Rollout-free RL-as-SSL (`os-cpi` `v19–v20`, 5-seed confirmation, Jobs 43789–43802, 2026-12-18)

Protocol: frozen `ntp_mtp_v13b_pw80_intra` L1 (`l1_seed_{seed}.safetensors`) + freshly trained L2 `OsBackbone` (`64×2`, `pers_warmup=80`, `intraday_surp_only=true`, `beta_15m`), dev walk-forward 2022–2025 (**2026 LOCKED**), **5 seeds (`202, 101, 303, 404, 505`)**, `eval_truth` (`1×/2×/3×`), gammas `10, 20, 40`, honest cumulative dev trial count **`M = 240`**.
Each backbone is evaluated apples-to-apples with exact `GP-Heff` vs 14-param rollout-free `DirectScan RL` (`O(log T)` `affine_clamp_scan_zero_b`, `theta=0 == GP-Heff`, zero-mean 64-bin distributional risk `q_net` + cost/dispersion Constantinides band `h_net`, exact 1.0× IBKR costs + softened `$0.50` min-ticket).

| 5-Seed Matched Comparison (`g=20`, Dev 2022–2025) | ExSh 1× | 2× | 3× | CAGR | Vol | MaxDD | TO/d | Cost | DS−GP paired net 1× (NW t) | 3× (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen `v13b GP-Heff` (43410 ref, champion) | **+0.886 ± 0.073** | **+0.655** | **+0.424** | — | — | −7.86% | 0.103 | 2.27% | — | — |
| `v19 Base` + `GP-Heff` (43790, fresh L2 seeds) | +0.791 ± 0.098 | +0.539 | +0.288 | +12.10% | 9.9% | −8.42% | 0.115 | 2.48% | — | — |
| `v19 Base` + `DirectScan RL` (43790) | +0.834 ± 0.084 | +0.616 | +0.398 | +12.38% | 9.7% | −8.18% | 0.103 | 2.10% | — | — |
| `v20 CS+Sec14` + `GP-Heff` (43802) | +0.840 ± 0.043 | +0.577 | +0.314 | +12.15% | 9.2% | −7.55% | 0.113 | 2.40% | — | — |
| **`v20 CS+Sec14` + `DirectScan RL` (43802)** | **+0.883 ± 0.060** | +0.635 | +0.388 | +12.28% | **8.9%** | **−6.94%** | 0.109 | **2.19%** | +0.09%/yr (+0.14) | +0.50%/yr (+0.81) |
| `v20 CS+Sec14+L1Lat128` + `GP-Heff` (43801) | +0.680 ± 0.212 | +0.368 | +0.056 | +10.20% | 8.1% | −6.73% | 0.108 | 2.42% | — | — |
| `v20 CS+Sec14+L1Lat128` + `DirectScan RL` (43801) | +0.721 ± 0.132 | +0.427 | +0.132 | +10.21% | 7.9% | −6.67% | 0.106 | 2.25% | −0.00%/yr (−0.01) | +0.34%/yr (+0.69) |

Plain-truth assessment:
- **`CrossStockLatentBlock` + strictly-causal beta-adjusted 14-sector ETFs (`CS+Sec14`)** cleanly beat the matched fresh-seed `Base` backbone across all 5 seeds (`g=20 GP-Heff`: `+0.840 ± 0.043` vs `+0.791 ± 0.098`, winning 4/4 years and cutting 5-seed std 2.3×; `g=40`: `+0.676` vs `+0.603`; `g=10` std `±0.018` vs `±0.113`).
- **Physics-exact 14-param rollout-free `DirectScan RL` (`v20`)** beat `GP-Heff` on all 3 gammas across 5 seeds (`43802`: `g=10 +0.872 vs +0.862`, `g=20 +0.883 vs +0.840`, `g=40 +0.692 vs +0.676`; `3/5` seed wins on each; statistically significant 3× cost-stress gain at `g=40`: `+0.80%/yr`, NW `t=+2.10`, `3× ExSh +0.074 vs −0.076`) and cut MaxDD (`−6.94%` vs `−7.55%`) and annual trade cost (`2.19%` vs `2.40%`), though 1× paired net return diff at `g=20` is small (`+0.09%/yr`, NW `t=+0.14`).
- **Frozen 128-d L1 15:25 latents (`--use-l1-latents`, 43801)** looked promising on 1 seed (`s=202 g=10 +0.967`), but **failed across 5 seeds** (`g=20 +0.680 ± 0.212` vs `+0.840 ± 0.043`), closing that open question. Single-seed ablations of `--econ-ssl` (43781), `--use-style-etfs` (43796), and `--oos-actor` with unlocked `dw_h` (43798) also did not beat `v20 CS+Sec14`.
- **Ceiling check**: Combined `v20 CS+Sec14 + DirectScan RL` (`+0.883 ± 0.060`, `DD −6.94%`, `DSR 0.24` at `M=240`) improves `+0.092` ExSh over matched fresh-seed `Base GP-Heff` (`+0.791 ± 0.098`) and matches frozen `v13b GP-Heff` (`+0.886 ± 0.073`, `DD −7.86%`) with lower seed variance and smaller MaxDD, but does **not** break past the ~`0.9` Sharpe / `12–15%` CAGR pure-OHLCV ceiling. Materially higher net PnL requires genuinely orthogonal non-OHLCV data (e.g., PIT SEC fundamentals / earnings / revisions / options IV, not currently present in `long_data/`).

## Decision layer vNext (1-seed dev exploration, Jobs 43422–43426, 2026-12-16)

Protocol: frozen `ntp_mtp_v13b_pw80_intra` (`--eval-only`, `--frontier-vnext`), dev 2022–2025, **1 seed (`s=202`, unconfirmed)**, `eval_truth`, `--soft-pca-k 0` (except 43423 which tested `--soft-pca-k 8`).
Each job evaluated 3 arms × 3 gammas = 9 trials; honest cumulative dev trial count is **`M = 122 + 45 = 167`** (the job logs incremented `--n-trials` by +1/job instead of +9/job, overstating DSR).

| gamma = 20 (`s=202`, `pca=0`, 1 seed) | ExSh 1× | 2× | 3× | G | TO/d | MaxDD | paired net diff 1× (NW t) | 3× (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GP-Heff (champion)** | **+0.926** | +0.700 | +0.473 | 1.63 | 0.105 | −8.98% | — | — |
| `Exact-ResC` (43422, residual Bellman + exact nonlinear solver) | +0.720 | +0.636 | +0.553 | 1.35 | 0.027 | −8.24% | −3.38%/yr (−2.18) | −0.20%/yr (−0.13) |
| `Exact-CalC-L1` (43424, causal `b_cal`, `wd=1e-4`) | +0.823 | +0.724 | **+0.625** | 1.56 | 0.038 | −7.85% | −1.85%/yr (−1.63) | +0.91%/yr (+0.78) |
| `Scan-E2E` (43425, quadratic utility — leverage collapse) | +0.770 | +0.514 | +0.257 | 0.61 | 0.029 | −3.99% | −6.43%/yr (−2.24) | −3.79%/yr (−1.33) |
| `Scan-Sh12` (43426, pooled-std DRO Net Sharpe, 18 params) | +0.971 | +0.769 | +0.567 | 1.54 | 0.079 | −7.21% | −0.50%/yr (−0.70) | +0.39%/yr (+0.55) |

Plain-truth assessment (confirmed by independent review):
- **GP-Heff remains the champion.** No confirmed multi-seed improvement exists.
- **`Exact-CalC` (`ResCostateNet` + `solve_exact_costate_portfolio`)** is genuinely principled (exact concave multi-stock solver, no linearization or `D` head) and beats GP-Heff at 2×/3× cost stress (`g=40` 3×: `+0.465` vs `+0.103`, `+1.87%/yr`, NW `t=+2.43`, 1 seed), but loses at 1× cost due to cube-root stochastic band widening (`TO/d=0.037` vs `0.105`) and stalled constant-LR TD precision (`RMSE(C) ~ 0.15 c1`).
- **`--soft-pca-k 8` (43423)** hurt both GP-Heff (`+0.926 -> +0.547`) and `Exact-ResC` (`+0.720 -> +0.045`; also compounded by a `qp_unit` bug now fixed). Abandoned.
- **`Scan-Sh12` / `Scan-Sh123` (43426)** lifted 1×/2×/3× ExSh across all 3 gammas (`g=10`: `+1.079` vs `+0.987`, DD `−8.94%` vs `−12.97%`; `g=20`: `+0.971` vs `+0.926`; `g=40`: `+0.814` vs `+0.749`), **but** (a) raw paired net return at 1× was `−0.43%` to `−0.53%/yr` (`t = −0.35..−0.71`, gain comes from 10–15% lower vol/DD), (b) it trains `alpha_w[9]` on in-sample L1/L2 training days with no validation and has a `clamp_scan`-vs-QP mismatch (making it a GP-Heff crutch under `GEMINI.md` §3), and (c) inspecting its learned weights showed `ntp/l1/skew/tail ≈ 0` — the entire effect came from just two non-alpha terms: 64-bin distributional variance scaling (`k_var_rel = +0.34..+0.58`) and wider no-trade bands (`h0 = −0.21..−0.47`).
- **Real bottleneck is the L1→L2 forecaster, not the frozen-`v13b` decision layer**: in `v13b` (`36958/stdout.log`), `MacroDailyNet` (`CrossStock = false`, 8 unsigned 5m scalars) flipped `60d CS_IC` to `−0.0881` in 2023 (vs `DailyOnly +0.1124`) and lost `−0.64 ExSh` to `Factorized 5mRisk` in 2024 (`+1.251` vs `+1.889`). Next priority: principled L1→L2 forecaster upgrade (`CrossStockLatentBlock` + low-rank L1 latent interface + decoupled/coherent heads) evaluated on observable OOS IC/CRPS and net `eval_truth` ExSh.

## Decision layer for the `ntp_mtp` champion: GP-Heff vs costate controllers (2026-12-15)

Protocol: frozen `ntp_mtp_v13b_pw80_intra` forecasts (`--eval-only`); controllers differ only in the decision layer.
Dev walk-forward 2022–2025, seeds 202/101/303/404/505, M = 76, `eval_truth` truth accounting. Learned controllers train
only on out-of-sample forecast panels from earlier walk-forward years. Details, predictions and diagnostics are in
[costate_control.md](costate_control.md) (Stage C). Job 43404.

| gamma = 20 | ExSh 1× | 3× | TO/d | dExSh vs GP | seed wins | paired net diff 1× (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GP-Heff (champion)** | **+0.901 ± 0.062** | +0.450 | 0.098 | — | — | — |
| Learned costate (Bellman SSL) | +0.828 ± 0.127 | +0.439 | 0.108 | −0.073 | 2/5 | −1.69%/yr (−1.09) |
| E2E bands (GP + linear corrections) | +0.806 ± 0.092 | +0.339 | 0.110 | −0.095 | 0/5 | −0.76%/yr (−1.48) |
| Exact CE costate | +0.733 ± 0.096 | +0.145 | 0.172 | −0.168 | 0/5 | −1.38%/yr (−1.59) |

GP stays at every gamma. The best 3× row is the learned costate at gamma 40 (+0.429 vs GP +0.122, paired 3× t = +1.18).
Per-bar control audit (job 43405, [per_bar_costate.md](per_bar_costate.md)): the frozen L1 backbone's intraday forecasts have real but tiny edge (midday rank IC ≈ 0.01, t 5–9). That is only 0.1–1bp per leg against a 5–9bp round trip, so per-bar decisions can only time the daily alpha, worth at most about +0.05 ExSh. Open question: does the full 128-d L1 latent at 15:25, rather than the 8 head scalars L2 reads today, add daily forecast accuracy?

## Decision layer: in-fold latent costate vs GP (2026-12-16)

Protocol: frozen `ntp_mtp_v13b_pw80_intra` (`--eval-only`, `--frontier-latent`), dev 2022–2025, 5 seeds, M = 82, `eval_truth`.
The costate head trains inside each fold on every training day of that fold's backbone (L2 + L1 latents + 13 base inputs).
Details: [latent_costate.md](latent_costate.md). Job 43407.

| gamma = 20 | ExSh 1× | 3× | TO/d | dExSh vs GP | seed wins | paired net diff 1× (NW t) | 3× (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GP-Heff (champion)** | **+0.886 ± 0.073** | +0.424 | 0.103 | — | — | — | — |
| Latent-Costate-GPR (latent state, GP-alpha reward) | +0.844 ± 0.116 | +0.481 | 0.110 | −0.042 | 1/5 | −0.80%/yr (−0.79) | +0.38%/yr (+0.36) |
| Latent-Costate (latent state, ridge 1-day reward) | +0.417 ± 0.227 | −0.049 | 0.106 | −0.469 | 0/5 | −6.13%/yr (−2.72) | −4.62%/yr (−2.05) |

GP stays. The ridge reward on the frozen latent beat GP alpha's IC only in 2023 (+0.018 vs +0.004), the one year its controller beat GP.
Open question: does training the encoder on the decision objective (Stage L3) beat a frozen latent?

## Decision layer: full daily costate (Stage L2) vs GP (2026-12-16)

Protocol: frozen `ntp_mtp_v13b_pw80_intra` (`--eval-only`, `--frontier-latent`), dev 2022–2025, 5 seeds, M = 94, `eval_truth`.
Multi-horizon IV-consistent reward, impact-exact continuation, cap-aware. Details: [latent_costate.md](latent_costate.md) (Stage L2). Job 43410.

| gamma = 20 | ExSh 1× | 3× | TO/d | dExSh vs GP | seed wins | paired net diff 1× (NW t) | 3× (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GP-Heff (champion)** | **+0.886 ± 0.073** | +0.424 | 0.103 | — | — | — | — |
| GPR-Costate-IX (GP-alpha reward, impact-exact) | +0.850 ± 0.197 | +0.420 | 0.134 | −0.036 | 2/5 | −0.86%/yr (−0.87) | −0.29%/yr (−0.29) |
| MH-Costate (multi-horizon reward) | +0.140 ± 0.342 | −0.221 | 0.025 | −0.747 | 0/5 | −8.20%/yr (−2.58) | −4.61%/yr (−1.46) |

GP stays. At gamma 40, GPR-Costate-IX is level with GP (+0.012, 3/5 wins, 3× +1.18%/yr, t +1.44), the third reading of this 3× pattern, still under t = 2.
The multi-horizon reward's eval IC (+0.0086) did not beat GP alpha's (+0.0106) in 3 of 4 years, and its controller held a tiny book (gross 0.35).
The per-stock costate's own targets explain little of the coupled solver's trades (coupling share 0.85–2.1, predicted 0.6).
Stage L3 (jobs 43411–43412, seed 202): adding the factor-residual path loss to L2 at weight 1.0 dropped GP-Heff from +0.936 (control) to −0.060 at gamma 20, through memorization (train IC doubled, 2022–2023 eval IC negative). The control reproduces the champion.
Stage L3b (job 43417, seed 202, weight 0.03): the backbone is intact (GP-Heff +0.917 vs control +0.936), but the L3 reward's eval IC beat GP alpha in only 2 of 4 years. MH-Costate on it: −0.344 vs GP (t −1.56). The encoder-for-reward line is closed.
Stage L4 (job 43421, 5 seeds): the coupled costate from the solver's KKT multipliers (fictitious-play policy iteration, converged to residual 0.05–0.24 c) lost at every gamma. At gamma 20: −0.386 ExSh vs GP, 0/5 seed wins, paired −6.21%/yr at 1× (t −2.98). Its book is near-frozen (gross 0.75, TO/d 0.016). The rerun GP-Heff gives +0.888 ± 0.074 (3× +0.426), DSR 0.24–0.36 at M = 122. The decision-layer line is closed; GP-Heff remains the champion.
Open question: does the L1 representation, e.g. the full 128-d latent at 15:25 instead of 8 head scalars, add daily forecast accuracy?

## L1 objective for the `ntp_mtp` champion: span-JEPA vs NTP (2026-12-15)

Protocol: the champion recipe `ntp_mtp_v13b_pw80_intra` retrained, varying only `--l1-objective`.
Dev walk-forward 2022–2025, seeds 202/101/303/404/505, M = 60, `eval_truth` `Full5m 5mRisk`.
Details, predictions, commands and the single-seed stage are in
[span_jepa_bar5m.md](span_jepa_bar5m.md). Runs are in `training/ntp_mtp_runs/sj_{ntp,span,both}_5s_<yr>/`.

| L1 objective | ExSh 1× | 2× | MaxDD (avg) | TO/d | mean L2 CS-IC (5/20/60/120d) | paired net diff vs ntp (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ntp` (champion; retrain reproduces +0.886)** | **+0.884 ± 0.070** | +0.654 | −7.94% | 0.104 | +0.0429 | — |
| `both` (NTP + 0.25 × span-JEPA) | +0.891 ± 0.063 | +0.659 | −8.04% | 0.106 | +0.0426 | +0.12%/yr (+0.60) |
| `span-jepa` (trunk), probe heads | +0.709 ± 0.175 | +0.486 | −7.79% | 0.103 | +0.0448 | −1.78%/yr (−1.77) |

NTP stays. `span-jepa` loses on 5/5 seeds and gives up about half of NTP's held-out L1 NLL gain.
`both` is indistinguishable from NTP (2/5 seed wins). Open question: L2 reads only NTP-head scalars,
so test span-JEPA through a learned latent interface before calling it dead.

## Current standings

Protocol: `lejepa-fixed1400-20260919`; 1400 updates, batch 256, seed 20260919, full training pool, causal inputs, D512 × 8 layers. Identical 2048 validation origins and 4000 synchronized cross-sectional origins. Close score = equal average of **market-neutral close MSE/persistence** at predefined observed-bar horizons **1, 8, 16, 32, 64, 128, 192**; lower is better, 1 = persistence. Hit rates exclude zero forecasts/targets. One seed; no significance claim.

| Role / model | Close score ↓ | h64 direction ↑ | h64 signed IC ↑ | Run under `training/runs/` |
| --- | ---: | ---: | ---: | --- |
| **Matched aggregate leader: full coupling/no decimation** | **0.975143** | **52.39%** | **0.03563** | `lejepa-full-none1400-20260920-full-none-forecast` |
| Required baseline: decoupled+lattice | 0.978749 | 51.90% | 0.01723 | `lejepa-fixed1400-20260919-forecast` |
| Best learned-target JEPA: anchored+reconstruction | 0.982099 | 52.05% | 0.03309 | `lejepa-fixed1400-20260919-reconstruct` |
| Best JEPA h192 close score: anchored without SIGReg | 0.987293 | 52.20% | 0.03318 | `lejepa-fixed1400-20260919-no-sigreg` |
| Negative control: anchored with SIGReg | 1.000185 | 50.93% | -0.01461 | `lejepa-fixed1400-20260919-anchored` |
| Projected SIGReg placement control | 0.984327 | 52.10% | 0.03967 | `sigreg-projection1400-20260920-projected` |
| Same projector without SIGReg | 0.985620 | 49.51% | 0.03507 | `sigreg-projection1400-20260920-projected-no-sigreg` |
| Conditional return CF, decoupled/lattice | 0.980716 | 50.54% | 0.04137 | `temporal-conditional1400-20260920-conditional` |
| Conditional return CF, full/none | 0.980497 | 51.71% | 0.02468 | `temporal-conditional1400-20260920-conditional-full-none` |
| Reference-sized 16D projected SIGReg | 0.994632 | 50.49% | 0.01979 | `sigreg-small1400-20260920-projected-small` |
| Direct decision-MSE reweighting, 0.125 | 0.976482 | 52.83% | 0.03435 | `temporal-moments1400-20260920-decision-mse` |
| Conditional mean moments, 0.125 | 0.978702 | 52.29% | 0.03956 | `temporal-moments1400-20260920-moment` |
| Conditional mean moments, 0.5 | 0.976320 | 52.44% | 0.03870 | `temporal-moments1400-20260920-moment-strong` |
| Moments + decision MSE, 0.125 each | 0.979404 | 50.88% | 0.05494 | `temporal-moments1400-20260920-moment-plus-mse` |

At h192, no-SIGReg JEPA = **0.997561**, full/none = 1.000512, decoupled/lattice = 1.001884. A horizon-specific win is not a global win. Latent-only one/multi-horizon close scores ≈0.99935/0.99998: not competitive.

### Temporal projected-target matched comparison

Same fixed-1400 full-corpus protocol above; all arms used `future-calendar=false`,
full/none forecast geometry, cumulative targets and the anchored temporal projected target
\(q_{t+k}-q_t\). Lower close score remains primary.

| Temporal treatment | Close score ↓ | h64 direction ↑ | h64 signed IC ↑ | Run / reports |
| --- | ---: | ---: | ---: | --- |
| Temporal projected + per-offset SIGReg | 0.988730 | 50.68% | 0.05031 | [`temporal-projected`](../training/runs/temporal-projected1400-20260921-v2-temporal-projected/) |
| Temporal projected, no SIGReg | 0.986919 | 52.44% | 0.06731 | [`temporal-projected-no-sigreg`](../training/runs/temporal-projected1400-20260921-v2-temporal-projected-no-sigreg/) |
| Temporal projected + sign logistic, weight 0.05 | 0.998657 | 51.07% | 0.08190 | [`temporal-projected-sign`](../training/runs/temporal-projected-sign005-20260921-temporal-projected-sign/) |

The sign arm's h64 IC is highest in this small cohort, but its aggregate close score and
direction are worse than the no-SIGReg temporal control; this is not promotion evidence.
Temporal delta targets are not competitive with the 0.975143 matched leader; adding SIGReg worsens
this cohort's aggregate and h64 direction. The follow-up sign-aligned treatment is documented in
[temporal-projected-sign005](../benchmark_results/lejepa-campaigns/temporal-projected-sign005-20260921/plan.json).
The temporal and sign campaigns are authenticated in their respective
[complete.json](../benchmark_results/lejepa-campaigns/temporal-projected1400-20260921-v2/complete.json)
and [sign completion](../benchmark_results/lejepa-campaigns/temporal-projected-sign005-20260921/complete.json).

### Supervised reader-SIGReg ablation — not an unanchored representation test

Same 1400-step protocol and panels, but **all four fresh arms remove the final reader RMSNorm and receive forecasting gradients in their encoder/trunk**. Total SIGReg weight 0.09, split equally for both sites. The normalized-reader leader above is a separate normalization reference. These results evaluate adding SIGReg to supervised forecasting; they are ineligible as evidence about the user's required unanchored temporal representation learner.

| Reader placement | Close score ↓ | h64 direction | h64 signed IC | Run under `training/runs/` |
| --- | ---: | ---: | ---: | --- |
| **None: cohort leader** | **0.977267** | **52.15%** | **0.04719** | `reader-sigreg1400-20260920-reader-none` |
| Local | 0.984570 | 52.00% | 0.02250 | `reader-sigreg1400-20260920-reader-local` |
| State | 0.991508 | 52.39% | 0.00690 | `reader-sigreg1400-20260920-reader-state` |
| Both | 0.990054 | 51.66% | 0.02231 | `reader-sigreg1400-20260920-reader-both` |

No addition is promoted for this supervised forecaster. Supervised delayed-cue mean paired-effect error also worsens: none **0.004825**, local **0.009954**, state **0.087689**, both **0.073240**; all eight relevant/null tasks completed 1024 updates with exact paired input equality. Those encoders also received forecast gradients, so this is not a clean temporal SIGReg memory test.

### Clean unanchored memory comparison

Fresh attached temporal JEPA + SIGReg only; no forecasting/reconstruction gradients or gradient surgery. Eight relevant/null tasks each complete1024 updates, B64, D128×2, seed20260919, BF16/CUDA graphs. Freeze every parameter, then independently fit train-only ridge readers2048/512, refit2560, score256 held-out paired episodes.

Full-state mean paired-effect error at16/32/64/128/192: **local0.001168**, off0.033061, both0.041104, state0.792244. Local improves96.5% over the JEPA-only control; h64 close MSE/persistence **0.182696**, versus off0.202598 and analytic Bayes0.182086. Recent/local readers have zero paired response; every full store stays bit-identical throughout reader fitting/evaluation. This is controlled-memory evidence, not market accuracy. [Reports/protocol](../benchmark_results/unanchored-sigreg-memory-20260920/), job8752 succeeded; [interpretation](temporal_sigreg.md#completed-clean-delayed-cue-comparison).

### Clean unanchored market comparison — separate frozen-reader protocol

Four fresh 1400-step JEPA-only ±SIGReg arms, B256, D512×8, seed20260919; no downstream pretraining loss. Freeze, fit/select ridge on 4096 training origins (3260 inner + 820 selection after 16-row purge), refit, score 2048 validation origins. Score = mean **raw close-return MSE/persistence at 16/32/64/128/192**, not the supervised seven-horizon market-neutral score above.

| Placement | Frozen full-state score ↓ | h64 direction | h64 pooled correlation | Run under `training/runs/` |
| --- | ---: | ---: | ---: | --- |
| Off: JEPA-only | 0.999643 | 49.36% | 0.03365 | `unanchored-sigreg1400-20260920-v3-unanchored-none` |
| Local | 0.999893 | 49.36% | -0.01264 | `unanchored-sigreg1400-20260920-v3-unanchored-local` |
| **State: full-state cohort leader** | **0.999213** | 49.36% | 0.01555 | `unanchored-sigreg1400-20260920-v3-unanchored-state` |
| Both | 1.001351 | 49.11% | 0.01975 | `unanchored-sigreg1400-20260920-v3-unanchored-both` |

State's advantage over off is only 0.000430; all full-state results remain near persistence. The off arm's recomputed-recent reader scores 0.999063, better than every full-state reader. The large synthetic local-SIGReg gain does not transfer here; no production promotion. Direction has 2032 nonzero targets at h64; zero predictions are misses. [Completed collection](../benchmark_results/lejepa-campaigns/unanchored-sigreg1400-20260920-v3/complete.json), jobs8757–8761 succeeded; [per-horizon reports and interpretation](temporal_sigreg.md#clean-market-protocol-and-operational-evidence).

### Clean unanchored temporal-delta comparison

Fresh representation-only attached projected JEPA, no forecast/reconstruction gradients,
reader normalization `none`, 1400 updates, B256, D512×8, seed20260919. Frozen full-state
ridge readers use the same 4096 train-only origins and 2048 validation origins as the clean
unanchored protocol; score is raw close-return MSE/persistence at 16/32/64/128/192.

| Objective | Frozen full-state score ↓ | h64 direction | h64 pooled correlation | Run |
| --- | ---: | ---: | ---: | --- |
| **Temporal projected + per-offset target SIGReg** | **0.999253** | 49.36% | -0.00618 | [`unanchored-temporal`](../training/runs/unanchored-temporal1400-20260921-v2-unanchored-temporal/) |
| Temporal projected, no target SIGReg | 0.999701 | 49.36% | 0.01801 | [`unanchored-temporal-no-sigreg`](../training/runs/unanchored-temporal1400-20260921-v2-unanchored-temporal-no-sigreg/) |

Target SIGReg improves the temporal control by 0.000448, but remains worse than the
existing unanchored state-SIGReg cohort leader at 0.999213. No promotion. The first
campaign attempt failed during post-run validation because of a driver set-union bug and is
preserved at [`v1`](../benchmark_results/lejepa-campaigns/unanchored-temporal1400-20260921-v1/);
the authenticated successful comparison is [`v2`](../benchmark_results/lejepa-campaigns/unanchored-temporal1400-20260921-v2/).

### Clean unanchored temporal target + reader-state comparison

Fresh matched representation-only runs under the same 1400-update B256/D512×8
protocol, seed20260919, frozen readers, and raw close-return full-state score.
The combined arm splits the fixed aggregate SIGReg budget: target `.045` plus
reader-state `.045`.

| Objective | Frozen full-state score ↓ | h64 direction | h64 pooled correlation | Run |
| --- | ---: | ---: | ---: | --- |
| Temporal projected + target SIGReg `.09` | 0.999754 | 49.36% | 0.01481 | [`target`](../training/runs/unanchored-temporal-combined1400-20260921-v3-unanchored-temporal/) |
| Temporal projected, no SIGReg | **0.999703** | 48.97% | -0.00441 | [`control`](../training/runs/unanchored-temporal-combined1400-20260921-v3-unanchored-temporal-no-sigreg/) |
| Temporal projected + target `.045` + reader-state `.045` | 1.000006 | **49.61%** | 0.00722 | [`combined`](../training/runs/unanchored-temporal-combined1400-20260921-v3-unanchored-temporal-state/) |

The combined arm does not beat the existing clean state-SIGReg leader
`0.999213`, or even its fresh temporal no-SIGReg control. No promotion. The
first corrected campaign attempt preserved two post-training validation failures
caused by runner diagnostic routing; the authenticated v3 comparison is the
[completed collection](../benchmark_results/lejepa-campaigns/unanchored-temporal-combined1400-20260921-v3/complete.json).

## Historical references — not matched treatments

Same scoring observations, but **2500 updates, different seed, frozen calibrated means, future-calendar inputs**. Do not attribute differences solely to model design.
| Model | Close score ↓ | h64 close score ↓ | h64 direction ↑ | h64 signed IC ↑ |
| --- | ---: | ---: | ---: | ---: |
| `timexer-decoupled-lattice-2500` | 0.978768 | 0.985270 | 51.76% | 0.04870 |
| `timexer-full-none-control-2500` | 0.995667 | 0.995200 | 51.03% | 0.05353 |

## Evidence and operational state

- [Latest paired accuracy reports](../benchmark_results/accuracy-reader-sigreg-20260920/): **six checkpoints plus persistence**, 25 registered binary-report bases; job **8646 succeeded**. [Completed reader comparison and interpretation limits](temporal_sigreg.md#completed-causal-reader-comparison). [Earlier 18-checkpoint comparison](../benchmark_results/accuracy-temporal-moments-20260920/) retains the prior matched and historical evidence.
- Evaluation job **8480 succeeded**, nine models in **26.845s**. Original six models: job **8444 succeeded**, each 233–268s. Missing full/none trained in **237.02s**.
- Five new fixed-1400 runs completed: projected ±SIGReg **276.06/280.62s**, conditional CF decoupled/full **243.97/242.36s**, 16D projected **247.11s**. Training jobs **8494/8495/8512/8513/8521**; all old endpoints reused.
- Full/none job **8476** failed only in post-training validation of omitted Serde defaults. Validator corrected; saved endpoint independently authenticated and scored without retraining. Original failed receipt preserved; [reverification provenance](../benchmark_results/accuracy-decoupled-comparison-20260920-assets/control-endpoint-reverification.json).
- Campaigns use one exclusive normal-priority queue job per model and a fixed update budget; reader arms use a 900s watchdog (+30s queue grace). Extending campaigns reuses authenticated historical endpoints, never the differently normalized model as the reader-none control.
- [Frozen residual diagnosis](../benchmark_results/temporal-moment-witness-20260920-full-none/): train-only tuned/refitted fixed instruments and frozen-state corrections worsen the leader's close score to **0.977356 / 0.977343**, from 0.975143. Neither is promoted. Job **8570 succeeded**; all 46 emitted binary report bases are registered for the TUI.
- Four moment/direct-MSE arms completed in **263.60 / 252.23 / 252.04 / 247.32s**, jobs **8574–8577**. Collector **8578** then failed on relocated-validator certificate path resolution; dependent accuracy **8583** was skipped. [Explicit revalidation](../benchmark_results/lejepa-campaigns/temporal-moments1400-20260920/arms/collect-revalidated.json) authenticated all 14 collection endpoints and the corrected validator without retraining or overwriting the original failure; [execution provenance](../benchmark_results/temporal-moments-20260920-assets/execution.json).
- All four treatment witness jobs **8584–8587** succeeded. Both fixed and state corrections worsen every treatment's aggregate validation score; five witness runs each emit the same 46 registered report bases. Exact correction scores and report links are in the completed experiment.
- Reader jobs **8640–8643** completed in **256.07 / 251.17 / 259.49 / 259.14s**; collector **8644** authenticated 18 endpoints. Reference probes **8647**, corrected-provenance diagnostic **8648**, and controlled memory **8649** all succeeded. All five frozen panels emitted ten registered delayed bases, 2048 validation rows at every delay. [Execution provenance](../benchmark_results/reader-sigreg-20260920-assets/execution.json).
- Clean unanchored GPU contracts8743 passed 38/38; market8757–8760, collector8761 and memory8752 succeeded. Prior market8747–8749 warmup OOMs (external26.04GiB process), completed8750, test failures and skipped dependencies are preserved, not silently replaced. [Execution and exact plans](../benchmark_results/unanchored-sigreg-20260920-assets/execution.json).

## Active question

**Retain the measured supervised forecasting leader: 0.975143, `reader_norm=rms`, `sigreg_placement=off`.** The clean tests now establish that local SIGReg improves old-cue accessibility in the controlled task without downstream anchoring, but not market prediction under the matched frozen-reader protocol. State's small market advantage does not establish a robust edge, and splitting SIGReg between temporal targets and reader state worsened the fresh temporal control. The unresolved question is how an unanchored temporal objective preserves weak market-relevant information, rather than merely Gaussian geometry or synthetic memory. [Clean results and limitations](temporal_sigreg.md#clean-combined-targetstate-sigreg-follow-up).
