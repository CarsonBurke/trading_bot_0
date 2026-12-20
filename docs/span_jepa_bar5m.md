# Span-JEPA as the Level-1 objective for `Bar5mNet`

Status: pre-registered 2026-12-15, before any span-JEPA run. Results are appended below the
predictions; the predictions section is not edited after the runs start.

## What was built

`--l1-objective ntp|span-jepa|both` on `ntp-mtp` (default `ntp`, the champion path, unchanged).
Code: `trading_bots/src/torch/intraday_5m/span_jepa.rs` (child module of `ntp_mtp.rs`), plus
small hooks in `ntp_mtp.rs` (`Bar5mNet::heads` split out of `forward`, `Bar5mBatch.ends`, the L1
loss/clip branch, and a per-day L2 IC CSV writer).

- **Context encoder:** the unchanged causal `Bar5mNet` trunk. `h_t` depends only on bars `<= t`.
- **Span encoder (target):** separate weights. One bidirectional pre-norm block (width 128, 4 heads)
  over the raw bars `t+1 .. t+K`, with learned positions and pad, masked mean over the `K` real bars,
  then a LeWM projector (`Linear(128->512) -> BatchNorm -> GELU -> Linear(512->128)`). Calendar
  channels (time-of-day sin/cos, open flag) are dropped and the rolling 4-bar features restart at
  the span start. Without that, the target could encode time of day or copy context bars, which
  the predictor matches trivially.
- **Predictor:** `Linear(128->512) -> LayerNorm -> GELU -> Linear(512->128)` applied to
  `proj_ctx(h_t) + len_emb[K]`.
- **Loss:** `0.5 * MSE(pred, z_span) + 2.0 * SIGReg(z_span) + 0.09 * SIGReg(z_ctx)`. Both sides are
  attached, with no stop-gradient and no EMA teacher. These are the prior span recipe's weights
  (parameter-golf `latent_jepa`, `lewm_span.rs`). SIGReg is the repo's Epps–Pulley implementation
  (`torch/lejepa/sigreg.rs`: 1024 directions, 17 knots on `[0, 3]`), applied flat over all spans
  in the batch.
- **Sampling:** 8 (anchor, K) pairs per context row. `K` is drawn uniformly from
  `{1, 4, 16, 64, end-of-day}`, and the anchor is uniform over the 78 context positions. Every
  target bar is `< train_max_g`, so the walk-forward purge (train ends 92 days before the eval
  year) still holds. The span draws use their own RNG stream.
- **Heads under `span-jepa`:** L2 consumes eight scalars computed from the NTP/MTP/vol heads, not
  raw trunk latents. So under `span-jepa` those heads are trained as an online probe on
  `h.detach()`, with their own gradient-clipping group: the trunk is shaped only by span-JEPA.
  After L1 the heads are refit for 400 steps on the frozen final trunk (`--l1-probe-steps 400`), so
  the probe does not lag the representation. This uses a fresh AdamW over the head tensors only,
  warmup plus cosine schedule, and the same loss and sampler. The NTP arm's heads co-adapt with
  their trunk and get no refit. The asymmetry favours the challenger, which is the fair direction.
- **Pad keys are masked in the span encoder.** Otherwise the EOD span length, and with it the
  exact time of day, would be visible to the target. The volume channels still carry the intraday
  U-shape, as NTP's own `w_vol` target does, so neither arm gets that easy component for free.
  Under `both` the loss is `NTP/MTP loss + jepa_weight * span-JEPA loss`, with one global clip. At
  the logging steps the run prints the trunk gradient norm of each part, so the relative pull of the
  two losses is visible.
- **`both` weight = 0.25.** A 120-step operational smoke test of `both` at weight 1.0 (2022 only;
  its forecast and backtest output was not used) measured the trunk gradient norm of JEPA vs NTP at
  8.7 vs 1.9 at step 1 and 0.41 vs 0.12 at step 120. At 1.0, JEPA would dominate the trunk and
  the global clip. 0.25 roughly equalizes the two pulls, so span-JEPA acts as an auxiliary to NTP,
  which is how span was used in the prior work. Fixed before any 4-year run; not tuned on results.

Deviations from the prior span code, and why:

1. **No future endpoint in the predictor.** The prior predictor read `cat(e_t, e_{t+K})`, where `e`
   was a local (windowed) latent. Here the context encoder is causal, so `h_{t+K}` contains the
   whole span, which would be a direct shortcut. At inference (15:25 ET) there is also no future
   endpoint. The predictor forecasts the span summary from context alone, which is the
   forecasting use case.
2. **No separate next-latent JEPA term.** `K = 1` is the next-bar target, encoded by the span
   encoder.
3. **Fixed horizons.** `K` comes from `{1, 4, 16, 64, EOD}` instead of `{1, 2, 4, 8, 16}`, to cover
   the intraday horizons L2 summarizes (20m, 1h, 1d).

Causality tests are in `span_jepa.rs`:

- `span_jepa_context_is_strictly_causal_and_targets_respect_purge`: the input gradient on future
  bars is exactly zero, a +25 perturbation of the future leaves the context embedding unchanged,
  `heads(encode(x)) == forward(x)`, every span stays inside the purge, EOD spans end at the close,
  and span features do not depend on any bar before the span.
- `span_jepa_loss_trains_trunk_and_detached_probe_does_not`.

Independent code review before the JEPA runs found no blocking bugs. It confirmed:

- the `ntp` path is unchanged: no extra RNG draws, same init order, same clipping, same checkpoint
  keys;
- causality and the purge hold;
- the per-day IC matches the in-run `CS_IC` audit.

Its fixes were applied before any span run: pad-key mask, probe refit, and degenerate IC days
written blank instead of 0. The NTP arm (seed 606) ran on the binary from just before those
JEPA-only edits; its code path is identical, and its IC file has no degenerate days.

Known limitations, not fixed:

- **BatchNorm cross-row path.** In training mode, `proj_ctx` normalizes over all anchors in the
  batch. That creates an O(1/S) path, with S of about 1,500, from later positions of the same
  window to an anchor's context embedding. It exists in training only, and nothing downstream reads
  `proj_ctx`.
- **SIGReg scale.** The statistic scales with the number of spans S, and the 8 anchors per row are
  correlated. The prior weights were tuned at S = 2,048.
- **Shared clip under `both`.** The two losses share one global clip, so a large JEPA gradient also
  shrinks the NTP step.

## Protocol

- Recipe: the champion recipe `ntp_mtp_v13b_pw80_intra`
  (`--pers-warmup 80 --intraday-surp-only --use-beta15m-qp --active-h-norm --liq-atten`), with
  every other flag at its default (L1: 1200 steps, batch 192, D128×4; L2: 700 steps). The only
  change is `--l1-objective`.
- Dev walk-forward 2022–2025. 2026 stays locked.
- Single-seed dev pair uses the fresh seed **606**. The champion seeds took part in selecting the
  recipe, so reusing them would give the NTP arm a winner's-curse edge. If confirmation is
  triggered, both arms run on seeds 202, 101, 303, 404, 505.
- Every arm is retrained under a new `--run` name with the same binary. The frozen champion
  checkpoints are never loaded or written.
- Ranking: observable accuracy and net results only.
  - Accuracy is the per-horizon (5/20/60/120d) out-of-sample cross-sectional IC of the L2
    `Full5mRisk` mean forecast against the realized target, pooled over all eval days, with
    Newey–West SEs and a paired per-day difference. Secondary accuracy measures are the held-out
    L1 audit (NTP NLL vs prior, MTP vol correlation) and the L2 NLL/CRPS vs prior.
  - Net results come from `eval_truth` `Full5m 5mRisk`: ExSh 1×/2×/3×, TO/d, MaxDD, and a paired
    Newey–West t on the daily net-return difference.
  - JEPA losses are logged for diagnosis only and are never used to rank.
- Trial count: M = 57 before this study. Three configurations are pre-registered: `span-jepa`,
  `both`, and an `ntp` replicate at the new seed (counted conservatively). So **M = 60** for every
  run in this study. A 5-seed confirmation of an already-counted configuration adds no new trial.

## Predictions (written before any run)

| Quantity (span-jepa minus ntp, seed 606) | Prediction | Probability |
| --- | --- | --- |
| L1 held-out NTP NLL gain vs prior | worse, by 20–50% of NTP's gain | 80% worse |
| L1 MTP vol correlation (20m/1d/5d) | lower by 0.01–0.05 | 70% lower |
| L2 Full5mRisk pooled CS-IC, mean over 4 horizons | within ±0.005, paired \|t\| < 2 | 75% within noise; 35% span-jepa higher |
| Full5m 5mRisk ExSh 1× (4-yr dev) | −0.15 to +0.05; center −0.06 | 30% span-jepa ≥ ntp |
| `both` vs `ntp` ExSh 1× | within ±0.08 | 45% `both` > ntp |

Reasoning:

- The eight L2 tokens are literally NTP surprise and MTP-distribution spread/vol. A trunk trained
  for those targets has a structural advantage over a frozen JEPA trunk read by linear/residual
  probes. Span summaries do carry future realized volatility, volume and range, which is the risk
  content of the tokens, so the gap should be modest rather than catastrophic.
- The earlier patch-level span port tied flat JEPA, and five-minute SIGReg runs elsewhere in this
  repo never moved frozen-reader accuracy off persistence. So no large upside is expected.
- Single-seed ExSh spread across seeds is about 0.07 (champion 5-seed std 0.066). Any single-seed
  ExSh difference below about 0.10 is noise.

Decision rules:

1. **5-seed confirmation (both arms)** runs for an arm whose single-seed `Full5m 5mRisk` ExSh 1× is
   no more than 0.10 below `ntp` and whose pooled L2 IC is not worse by more than 2 paired SEs.
   Otherwise that arm is rejected at one seed.
2. **`both`** is run at seed 606 regardless of the `span-jepa` outcome. It is the variant with the
   most plausible upside: it keeps NTP and adds span-JEPA as an auxiliary loss, as span was
   auxiliary in the prior work.
3. **Promotion.** A span arm replaces the champion L1 objective only if, on the 5 seeds:
   - mean ExSh 1× and 2× both beat `ntp`;
   - it wins at least 4 of 5 seeds;
   - the pooled L2 IC is not worse;
   - the paired daily net difference has a positive NW t.

   Otherwise NTP stays. "Within noise" alone is not a reason to switch, because the NTP objective
   is simpler and already validated.
4. If `span-jepa` loses clearly but its L1 vol correlation is competitive, the open question
   becomes whether L2 should read trunk latents directly instead of NTP-head scalars. That is a
   separate study and is not run here.

## Commands

Comparison script: `scripts/compare_l1_objectives.py`.

```bash
B=./target/release/trading_bot_0
COMMON="ntp-mtp --pers-warmup 80 --intraday-surp-only --use-beta15m-qp --active-h-norm --liq-atten --years 2022,2023,2024,2025 --n-trials 60"
mlq submit --name sj-ntp-s606  --max-parallel-runs 1 -- ./torch-env.sh $B $COMMON --run sj_ntp_s606  --seeds 606 --l1-objective ntp       --output scratch/span_jepa/sj_ntp_s606.csv
mlq submit --name sj-span-s606 --max-parallel-runs 1 -- ./torch-env.sh $B $COMMON --run sj_span_s606 --seeds 606 --l1-objective span-jepa --output scratch/span_jepa/sj_span_s606.csv
mlq submit --name sj-both-s606 --max-parallel-runs 1 -- ./torch-env.sh $B $COMMON --run sj_both_s606 --seeds 606 --l1-objective both --jepa-weight 0.25 --output scratch/span_jepa/sj_both_s606.csv
```

## Results

### Stage 1: single seed 606 (mlq jobs 43391 `ntp`, 43394 `span-jepa`, 43395 `both`)

Run dirs: `training/ntp_mtp_runs/sj_{ntp,span,both}_s606_{2022..2025}/`. Daily truth CSVs:
`scratch/span_jepa/sj_*_s606.*.csv`. Logs: `scratch/span_jepa/job_<id>.log`.

Sanity check: the `DailyOnly` arm, which does not use L1, is bit-identical across the three runs
(ExSh +0.394, DD −8.75%). L2 seeding and the evaluation are therefore matched exactly, and every
difference below comes from L1.

**L1 held-out audit**, mean over the four eval years:

| Arm | NTP NLL − prior: r_idio / s_rng / w_vol / vwap | MTP vol corr 5m / 20m / 1h / 1d / 5d |
| --- | --- | --- |
| `ntp` | −0.112 / −0.391 / −0.772 / −0.110 | 0.390 / 0.640 / 0.493 / 0.565 / 0.554 |
| `span-jepa` (probe + refit) | −0.056 / −0.195 / −0.356 / −0.060 | 0.307 / 0.489 / 0.329 / 0.451 / 0.428 |
| `both` (w = 0.25) | −0.107 / −0.387 / −0.745 / −0.108 | 0.389 / 0.635 / 0.482 / 0.563 / 0.550 |

The span-JEPA trunk delivers about half of NTP's held-out NLL gain and 0.08–0.16 less vol
correlation. That is worse than the predicted 20–50% shortfall. Span MSE ended at about 0.98
(`z_span` has unit variance per dimension), so the context predicts only about 2% of the span
embedding's variance.

**L2 `Full5mRisk` pooled CS-IC**, 1,003 eval days (± NW SE, lag = h):

| Arm | IC 5d | IC 20d | IC 60d | IC 120d | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ntp` | +0.0199 ± 0.0075 | +0.0396 ± 0.0119 | +0.0648 ± 0.0164 | +0.0855 ± 0.0227 | +0.0524 |
| `span-jepa` | +0.0208 ± 0.0076 | +0.0423 ± 0.0119 | +0.0637 ± 0.0146 | +0.0833 ± 0.0216 | +0.0525 |
| `both` | +0.0198 ± 0.0075 | +0.0394 ± 0.0119 | +0.0639 ± 0.0164 | +0.0852 ± 0.0230 | +0.0521 |

Paired dIC vs `ntp` (t), by horizon 5d / 20d / 60d / 120d:

- `span-jepa`: +0.0008 (+0.45), +0.0027 (+1.03), −0.0010 (−0.21), −0.0021 (−0.39)
- `both`: −0.0001 (−0.21), −0.0002 (−0.19), −0.0009 (−0.75), −0.0003 (−0.19)

**Net, `eval_truth` `Full5m 5mRisk`**, 2022–2025, M = 60:

| Arm | ExSh 1× | 2× | 3× | DSR | CAGR | MaxDD | TO/d | paired daily net diff 1× (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ntp` | +0.955 ± 0.427 | +0.711 | +0.466 | 0.45 | +14.32% | −8.54% | 0.117 | — |
| `span-jepa` | +0.846 ± 0.432 | +0.625 | +0.404 | 0.34 | +13.45% | −8.35% | 0.109 | −0.71%/yr (−0.65) |
| `both` | +0.925 ± 0.424 | +0.677 | +0.428 | 0.42 | +13.78% | −8.52% | 0.117 | −0.49%/yr (−1.41) |

How the decision rules applied:

- **`span-jepa`:** −0.109 ExSh vs `ntp`. That misses the pre-registered 0.10 confirmation threshold
  by 0.009, while its pooled IC is level and the paired net t is −0.65. The task's criterion is
  "competitive (within noise)", and the paired test cannot separate the arms, so `span-jepa` was
  confirmed anyway. This is a deliberate, disclosed deviation from my own rule 1; it adds no trial,
  because the configuration is already counted.
- **`both`:** −0.031 ExSh, IC level, so it qualified for confirmation outright.

### Stage 2: 5-seed confirmation, seeds 202/101/303/404/505 (mlq jobs 43398 `ntp`, 43399 `span-jepa`, 43400 `both`)

Run dirs: `training/ntp_mtp_runs/sj_{ntp,span,both}_5s_{2022..2025}/`. Daily CSVs:
`scratch/span_jepa/sj_*_5s.*.csv`. Logs: `scratch/span_jepa/job_4339{8,9}.log` and `job_43400.log`.
`DailyOnly` is again identical across arms (+0.519 ± 0.082).

The retrained `ntp` arm reproduces the frozen champion: +0.884 ± 0.070 here vs +0.886 ± 0.066
documented. The `ntp` path and the matched protocol are therefore sound.

**Net, `eval_truth` `Full5m 5mRisk`**, 2022–2025, mean ± std over 5 seeds, M = 60:

| Arm | ExSh 1× | 2× | 3× (mean) | CAGR | Avg MaxDD | TO/d | per-seed 1× (202/101/303/404/505) | seed-mean paired daily net diff 1× / 3× (NW t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `ntp` | **+0.884 ± 0.070** | +0.654 ± 0.071 | +0.42 | +13.20% | −7.94% | 0.104 | 0.941 / 0.945 / 0.794 / 0.937 / 0.802 | — |
| `span-jepa` | +0.709 ± 0.175 | +0.486 ± 0.173 | +0.26 | +11.22% | −7.79% | 0.103 | 0.446 / 0.922 / 0.584 / 0.861 / 0.732 | −1.78%/yr (−1.77) / −1.63%/yr (−1.61) |
| `both` (w = 0.25) | +0.891 ± 0.063 | +0.659 ± 0.067 | +0.43 | +13.33% | −8.04% | 0.106 | 0.929 / 0.952 / 0.860 / 0.932 / 0.781 | +0.12%/yr (+0.60) / +0.07%/yr (+0.37) |

Individual-seed details:

- **`span-jepa` worst seed:** s202, ExSh +0.446, 3× +0.03, DD −9.57%, DSR 0.09.
- **`span-jepa` vs `ntp`:** worse on 5/5 seeds. On s202 alone the paired t is −2.19.
- **`both` vs `ntp`:** wins 2/5 seeds (101, 303) and loses 3/5 (202, 404, 505).
- **`Full5m NaiveVol`** shows the same ordering, so the loss is not only in the risk model:
  - `ntp` +0.805 ± 0.070
  - `span-jepa` +0.648 ± 0.161
  - `both` +0.819 ± 0.063

**L2 `Full5mRisk` pooled CS-IC**, seed-averaged per day (± NW SE):

| Arm | IC 5d | IC 20d | IC 60d | IC 120d | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ntp` | +0.0185 ± 0.0071 | +0.0373 ± 0.0114 | +0.0431 ± 0.0111 | +0.0727 ± 0.0207 | +0.0429 |
| `span-jepa` | +0.0179 ± 0.0068 | +0.0378 ± 0.0115 | +0.0471 ± 0.0127 | +0.0765 ± 0.0166 | +0.0448 |
| `both` | +0.0186 ± 0.0071 | +0.0377 ± 0.0115 | +0.0412 ± 0.0109 | +0.0728 ± 0.0204 | +0.0426 |

Paired dIC vs `ntp` (t), by horizon 5d / 20d / 60d / 120d:

- `span-jepa`: −0.0006 (−0.34), +0.0005 (+0.20), +0.0040 (+1.05), +0.0038 (+0.66)
- `both`: +0.0001 (+0.18), +0.0004 (+0.79), −0.0019 (−1.74), +0.0001 (+0.18)

**L1 held-out audit**, mean over 20 seed-years:

| Arm | NTP NLL − prior: r_idio / s_rng / w_vol / vwap | MTP vol corr 5m / 20m / 1h / 1d / 5d |
| --- | --- | --- |
| `ntp` | −0.112 / −0.389 / −0.776 / −0.110 | 0.390 / 0.641 / 0.493 / 0.565 / 0.553 |
| `span-jepa` | −0.059 / −0.208 / −0.390 / −0.063 | 0.311 / 0.494 / 0.338 / 0.461 / 0.438 |
| `both` | −0.107 / −0.384 / −0.748 / −0.108 | 0.388 / 0.637 / 0.481 / 0.563 / 0.550 |

### Verdict against the pre-registered rules

- **`span-jepa` is rejected.**
  - Net: −0.175 ExSh at 1× and −0.168 at 2×; worse on 5/5 seeds; seed-mean paired daily net
    −1.78%/yr (t −1.77); seed std 2.5× NTP's.
  - L1 accuracy: about half of NTP's held-out NLL gain and 0.08–0.16 lower vol correlation, worse
    than the predicted 20–50% shortfall.
  - L2: pooled IC was level or slightly higher (60d/120d +0.004, t ≤ 1.05, not significant). The
    prediction "IC within noise" held, but "ExSh −0.15 to +0.05" was optimistic at the 5-seed mean.

  A level IC with worse net results says the damage reaches the book through the inputs that are
  not directional. The worse 5m vol and surprise tokens degrade L2's calibrated spread/vol and the
  `5mRisk` risk scaling, and they make per-seed calibration (`cal_slope`, `rho_1`) less stable.
  That is a hypothesis; it was not isolated here.
- **`both` is not promoted.**
  - Net: +0.007 ExSh at 1× (+0.891 vs +0.884), seed wins 2/5, paired t +0.60. The promotion rule
    needs at least 4/5 wins and a positive paired t, and it got neither.
  - Accuracy: pooled IC is level (60d −0.0019, t −1.74, every other horizon about 0); L1 accuracy
    is level or slightly worse.

  It is indistinguishable from NTP and adds about 2.5× L1 training compute, so NTP stays.
- **Predictions scorecard.**
  - L1 worse: yes, by more than predicted.
  - L2 IC within noise: yes.
  - `span-jepa` ExSh below NTP: yes, by more than the predicted center (−0.175 vs −0.06).
  - `both` within ±0.08: yes (+0.007).
- **Trial count:** M = 60 after this study (57 + `span-jepa` + `both` + the `ntp` replicate). The
  5-seed confirmations add no new configurations. DSR at M = 60 is 0.30–0.46 for `ntp` and `both`
  seeds and 0.09–0.43 for `span-jepa`. Nothing here is significant on its own.

### Open question

In this hierarchy, L1 reaches L2 only through eight scalars computed from NTP heads. A
self-supervised trunk can only matter through how well probes on it reproduce those NTP-defined
scalars, and the test is therefore stacked toward NTP. The cleaner test of span-JEPA as a
representation is to let L2 read a learned low-dimensional projection of the 15:25 trunk latent,
in place of or alongside the eight head scalars, and compare `ntp` and `span-jepa` trunks under
that interface. That is a separate study (new L2 input layout, new trials). Given that L1 accuracy
fell by about half here, I do not expect it to reverse the result.
