# Per-bar costate control

Goal: move the decision layer from one fill a day (15:30 ET) to every 5-minute bar, with the costate's state being the Level-1 backbone's per-bar latent plus the drifted holding. The daily Stage C result ([costate_control.md](costate_control.md)) left GP-Heff as the daily decision layer, so the per-bar layer must beat GP's daily decisions under per-bar accounting.

## 1. Per-bar accounting (`eval_truth_bar.rs`, `bar_exec.rs`)

One record per day `d`, from the 15:30 fill on `d` to the 15:30 fill on `d + 1`, in 78 steps. Each step fills at its bar's VWAP. The 15:55 → 09:30 segment is the residual that makes each record's product exactly `1 + ret_1d_simple`, so overnight gaps, corporate actions and delisting haircuts come from the audited daily data. A policy that trades only at the 15:30 bar reproduces `run_truth_backtest` to within about 2e-5 per day; a unit test checks this.

Market model, after an independent red-team review:

- **Costs.** The daily half-spread and commission are paid on every fill, with the spread scaled by a time-of-day profile per ADV tier (Abdi–Ranaldo on 2019–2021 bars, normalized to 1 at 15:30, clamped to [1, 10]). The floor of 1 is conservative: on 5-minute bars the estimator reads the 09:30 open as cheaper than 15:30 (×0.5–0.75), because post-open reversal biases it down, so no slot may look cheaper than the daily fill bar.
- **Impact.** The daily 3/2 power law is applied to the parent order. A signed transient-impact state decays with a 30-minute half-life and resets overnight, so slicing an order does not cheapen it. Its time-of-day level is `sqrt(variance share / volume share)`.
- **Fill size.** Each fill is at most 20% of the bar's realized dollar volume.
- **Leverage.** Gross is capped at 4× intraday and forced to 2× at 15:55 (Reg-T).
- **Financing.** Borrow and the cash sweep or margin are charged on the book held overnight only.
- **Tradability.**
  - A name with no 15:30 print on `d` cannot trade until the next open.
  - A name that is not `active` is liquidated at 15:30 and can only shrink after that.
  - The execution cache keeps the record day and the next morning for every point-in-time eligible stock-day. That keep rule uses no future prices.

Known limits:

- **Impact calibration.** The absolute impact level keeps the daily engine's convention, with participation against ADV/12. For a single 5-minute bar this is probably optimistic, and the error is shared with the audited daily engine.
- **Delisting haircut.** The −30% haircut credits shorts in both engines.
- **SPY leg.** There is none in the per-bar engine.

## 2. Per-bar forecast audit (`bar-forecast`, before any per-bar controller)

Question: does the frozen L1 backbone (`ntp_mtp_v13b_pw80_intra`, seed 202) carry intraday edge that survives costs, or is per-bar control only worth better timing of the daily alpha?

Protocol:

- **Forecasts.** At each of the 78 steps, the forecast is the MTP mean of the 78-bar window that ends at the bar before the fill.
- **Target.** It is scored against the VWAP-executable, 15-minute-beta-hedged simple return `VWAP[fill + h] / VWAP[fill] - 1`, for h = 1, 4, 12 and 78 bars.
- **Day sets.** Three sets per fold: the last 120 training days (memorization check), the 92-day purge gap, and the eval year.
- **Metrics.**
  - mean per-timestamp cross-sectional rank IC, with a t-statistic across days;
  - the calibration slope;
  - edge per leg, half the top-minus-bottom decile spread;
  - the per-leg round-trip spread plus commission at the entry and exit slots.

This is a forecast diagnostic, not a trading trial, so M is unchanged at 76.

Predictions, written before the first run (eval sets, pooled over 2022–2025):

- **5-minute horizon (h = 1).** Midday rank IC about +0.010, range [0.00, +0.03]. Edge per leg about 1bp against a round trip of 4–6bp.
- **1-hour horizon (h = 12).** Rank IC about +0.008, range [−0.005, +0.02]. Edge per leg about 2bp.
- **1-day horizon (h = 78).** Rank IC at the 15:30 step about +0.010, range [0.00, +0.025]. Edge per leg about 5bp, close to cost.
- **No intraday horizon beats cost.** P(some bucket with h ≤ 12 has edge per leg above its round-trip cost with t > 3) ≈ 0.15.
- **09:30 open.** Larger |IC| than midday, at two to three times the spread.
- **Memorization.** Train-tail IC at most 1.3× eval IC, P ≈ 0.75. L1 sees about 230k of roughly 75M training windows.

Decision rule:

- **No intraday horizon clears cost.** The per-bar costate's value is execution timing of the daily alpha. Its reward is the daily alpha (as in Stage C), with the per-bar latent as timing and cost state. The expected gain over GP is small, at most +0.1 ExSh.
- **Some bucket clears cost with t > 3.** The per-bar head gets an intraday reward and may run an intraday book.
- **Train-tail IC above 1.5× eval IC.** The costate head trains only on purge-gap and earlier out-of-sample panels, never on training-period latents.

### Result (job 43405; seed 202; eval, purge-gap and train-tail sets of 2022–2025, every second day)

Eval sets pooled over the four years. IC is the mean over years; t is the sum of the yearly t-statistics divided by 2; edge and cost are per leg, in bp.

| Bucket | h (bars) | Rank IC | t | Edge/leg | Round-trip cost |
|---|---:|---:|---:|---:|---:|
| 10:30–14:55 | 1 | +0.0074 | +9.3 | +0.13 | 5.0 |
| 10:30–14:55 | 4 | +0.0097 | +7.4 | +0.25 | 5.0 |
| 10:30–14:55 | 12 | +0.0096 | +5.1 | +0.32 | 5.0 |
| 09:35–10:25 | 4 | +0.0124 | +4.9 | +0.67 | 6.7 |
| 09:35–10:25 | 12 | +0.0115 | +3.6 | +1.02 | 6.1 |
| 09:30 open | 1 | −0.0155 | −2.1 | −2.48 | 8.8 |
| 15:30 fill | 78 | +0.0098 | +2.2 | +2.01 | 6.2 |
| 15:35–15:55 | 78 | +0.0112 | +2.9 | +2.35 | 6.4 |
| 15:35–15:55 | 12 | +0.0057 | +1.6 | +2.93 | 5.9 |

Against the predictions:

- **ICs match.** Midday 5-minute IC was +0.0074, against a predicted +0.010. Midday 1-hour IC was +0.0096 (predicted +0.008). The 1-day IC at 15:30 was +0.0098 (predicted +0.010).
- **Edges are smaller than predicted.** Edge per leg was 0.1–0.3bp midday and about 2bp for the daily horizon, against predictions of 1–5bp. Per-bar return dispersion is small, so an IC of 0.01 buys only tenths of a basis point.
- **No intraday horizon clears cost.** The best h ≤ 12 cell earns 2.9bp per leg against 5.9bp (t = 1.6); midday cells earn 15–40 times less than their round trip.
- **The open is anti-predictive at 5 minutes:** IC −0.016 (t −2.1) against an 8.8bp round trip.
- **No memorization.** Midday train-tail IC is within about 1.3× of eval IC (5 minutes: 0.0097 vs 0.0074), and the purge-gap ICs are similar.

Decision, as preregistered: no intraday horizon clears cost, so a per-bar decision layer on this backbone can only time the daily alpha. That gain has a hard ceiling:

- GP trades about 25 units of book a year (turnover 0.098 a day).
- A timing gain of 1–2bp per unit, the size of the edges above, is worth 0.25–0.5%/yr. That is about +0.03 to +0.05 ExSh at GP's volatility, below the seed noise of the 5-seed frontier (0.06–0.13).
- The cost side offers nothing. The 15:30 bar is already at or near the cheapest spread, and slicing does not cheapen impact.

A learned per-bar head would most likely converge to "trade at 15:30". Building it would measure a null.
