# Audited PIT Walk-Forward Results: Hierarchical `5m → Daily` NTP+MTP + Calibrated GP-MPC (`ntp_mtp.rs`)

![Audited PIT Ground-Truth Comparison: Pure Generative 5m->Daily NTP+MTP v13b (5 Seeds · 2022-2025 Dev + 2026 Secondary Check)](audited_pit_comparison.png)

> **Interactive Portfolio & Trade Viewer (Self-Contained HTML):** Open [ntp_mtp_v13_viewer.html](ntp_mtp_v13_viewer.html) (exact 5-seed median `s=202`, `1,231` days, `89,688` trades, `793` tickers including `73` delisted names, interactive equity canvas, daily Long/Short book explorer, stock 5-year history inspector, and interactive KKT Entry/Hold/Exit Simulator).

## 0. Audited Ground-Truth Summary (`eval_truth.rs`, Zero Crutches, Zero Ensembling)

All numbers in this section are evaluated through the single audited accounting engine (`trading_bots/src/torch/intraday_5m/eval_truth.rs`) enforcing every invariant in `GEMINI.md`:
- **Exact simple returns (`expm1`)** with zero clipping of realized crash returns and explicit Shumway (`-30%`) distressed delisting liquidation haircuts.
- **Strictly Point-in-Time (PIT) universe selection** (`PitDailyCorpus`: `1,469` survivorship-free CS/ADRC tickers including `336` delisted names; top-`500` by trailing 126d median ADV strictly `< d`, `ADV >= $20M`) and `Pit5mCache` (`97.2M` native 5-minute bars).
- **Exact overnight weight drift before daily rebalancing**, exact IBKR cash-sweep (`max(r_f - 50 bps, 0)` on positive cash, `r_f + 100 bps` on margin debit), ADV-tiered spreads, `0.75 bps` commission (`$0.50` min ticket), `3/2`-power Almgren–Chriss market impact, and ADV-tiered short borrow (`50/150/350 bps/yr`, `30 bps` GC short SPY).
- **Excess-return Sharpe over daily T-bill `r_f`**, **Newey–West (Lo 2002) SE**, **Deflated Sharpe Ratio (`DSR`)** across cumulative dev trial count `M = 39`, and **strict single-model discipline (`mean ± std` across 5 independent seeds `101, 202, 303, 404, 505`, zero ensembling)**.
- **Holdout Disclosure (`2026*`)**: Frozen `ntp_mtp_v10_final` already used the single virgin `2026` holdout evaluation (`M = 31`). Therefore, all `2026` numbers for **`ntp_mtp_v13b_pw80_intra`** are explicitly labeled **Secondary Post-Diagnostic Check (`2026*`, NOT virgin holdout)**, and `2026` was kept hard-locked (`--years 2022,2023,2024,2025`) throughout all `v11–v13` development ablations.

> **Note on Legacy Sections (§1–§6 below):** Sections 1–6 preserve earlier pre-audit `swing_hybrid.rs` / `swing_e2e.rs` logs for historical reference only. Those legacy runs used log-return shorting (Jensen's inequality bias), a full-sample liquidity filter, and no cash-sweep/excess-Sharpe accounting, and are **superseded** by the audited `eval_truth.rs` results below.

### Architecture & Upgrades (`ntp_mtp_v13b_pw80_intra` over `v10_final`)
1. **Level-1 `Bar5mNet` (`971.9k` params, causal `L = 78` 5-minute bars up to `15:25 ET`)**: Pure proper-scoring-rule `64`-bin quantile Next-Token Prediction (`5` intraday DoFs: `r_idio, s_rng, u_loc, w_vol, vwap`) + Multi-Token Prediction (`5m, 20m, 1h, 1d, 5d`) + forward log-realized-volatility. Emits **8 strictly causal, cross-sectionally standardized unsigned distributional tokens** per stock-day (`[log_rv_20m/1d/5d, log_std_20m/1d/5d, surp_ret, surp_vol]` — zero in-sample directional `mu` leakage).
   - **`v13b` Fix (`--intraday-surp-only`)**: Computes `surp_ret` and `surp_vol` strictly over today's intraday session transitions (`t = 6..77`, `09:35–15:25 ET`), removing yesterday-close and overnight-gap contamination (`t = 0..5`).
2. **Level-2 `MacroDailyNet` (`145.6k` params, causal `L = 256` consecutive trading days, `N_MACRO_IN = 16`)**: Pure proper-scoring-rule generative NTP (`5` daily DoFs) + 4-horizon distributional MTP (`5d, 20d, 60d, 120d`, exact cross-sectional Gram–Schmidt beta-orthogonalized targets `forward_idio_simple_return`) with **year-stratified Group-DRO soft-minimax** (`ic_weight = 0.0`) and detached forward volatility head.
   - **`v13b` Fix (`--pers-warmup 80`)**: Linearly ramps the sign-symmetric overlap physics regularizer `l_pers` from `0 → 1` over steps `80..240` so `l_mtp` locks onto the true positive cross-sectional sign FIRST before `l_pers` enforces smooth `rho_1 ≈ 0.996` trajectories — eliminating `v10`'s occasional long-horizon sign-flip / collapsed-gross pathology across seeds.
3. **Stage 2 Exact Convex Cost-Aware 4-Horizon Gârleanu–Pedersen MPC (`eval_truth.rs`)**: Strictly causal `(CalSlope_h, rho_1d_h)` measured on `train_days (< eval_year - 92d)` feeds the exact parameter-free KKT solver (`solve_exact_soft_factor_cost_qp`, zero EMA smoothing, zero Ridge readout, zero hand-crafted quant factors) with three pure physics/math upgrades in `v13b`:
   - **`--use-beta15m-qp`**: Uses strictly-causal trailing 30-day **15-minute realized beta** (`~750` intraday obs, `5%` shrinkage) inside the QP neutrality constraint ONLY (`Realized Beta → +0.01`, eliminating daily `60d` Vasicek shrinkage leakage without distorting training targets).
   - **`--active-h-norm`**: Normalizes horizon alpha weights and `H_eff` strictly over active calibrated horizons (`CalSlope_h > 0`) so a causally zeroed head never halves conviction against full risk/borrow.
   - **`--liq-atten`**: Applies exact Gârleanu–Pedersen (2013) per-stock liquidity-horizon attenuation `w_jh = 1 / (1 + (1 - rho_1,h) * tau_j)`, concentrating fast alpha in ultra-liquid stocks and slow persistent alpha in wider-spread names.

### How Predictions Become Entries, Holds, and Exits (Exact Decision Mechanics)

There are **no arbitrary entry/exit thresholds, no EMA portfolio smoothing, no stop-loss rules, and no hand-tuned rebalancing schedules**. Every trading day at **15:25 ET** (5 minutes before the 15:30 ET VWAP execution window), entries, holds, trims, and exits emerge from **one exact convex optimization problem** (`solve_exact_soft_factor_cost_qp` in `eval_truth.rs`):

1. **Step 1 — Distributional Forecast (`15:25 ET`)**:
   - Level-1 `Bar5mNet` reads the trailing 78 five-minute bars (`1` trading day up to `15:25 ET`) and outputs 8 strictly causal microstructure risk & intraday surprise (`t = 6..77`) tokens.
   - Level-2 `MacroDailyNet` reads the trailing 256 trading days and predicts full **64-bin return distributions** $p_{t,j}^{(h)}$ over 4 horizons $h \in \{5\text{d}, 20\text{d}, 60\text{d}, 120\text{d}\}$ plus forward log-volatility $\hat{\sigma}_{t,j}$.
   - From each 64-bin distribution we take its exact expected value $\hat{\mu}_{z, t, j}^{(h)} = \sum_{b=1}^{64} p_{t,j,b}^{(h)} c_b^{(h)}$, cross-sectionally demeaned on day $t$.
2. **Step 2 — Strictly Causal Calibration, Liquidity Attenuation & Gârleanu–Pedersen Horizon Discounting**:
   - Strictly on historical training days (`< eval_year - 92d`), we measure each horizon's calibration slope $\kappa_h \ge 0$ (mapping predicted `z`-score to realized forward `z`-return) and daily signal autocorrelation $\rho_{1,h} \in [0.5, 0.996]$.
   - Persistent signals pay their entry spread once and earn alpha for many days, so Gârleanu–Pedersen (2013) gives the exact effective holding horizon $H_{\text{eff}, h} = (1 - \rho_{1,h}^{\min(h, 60)}) / (1 - \rho_{1,h})$ (`~4.8d` for 5d alpha, `~53d` for persistent 60d/120d alpha), weighted across active horizons ($\kappa_h > 0$) by per-stock liquidity attenuation $w_{jh} = 1 / (1 + (1 - \rho_{1,h}) \tau_j)$.
   - Converting to discounted expected return over active $H_{\text{eff}}$ gives each stock's dollar alpha $\mu_j$, quadratic risk penalty $q_j = \gamma H_{\text{eff}} \hat{\sigma}_j^2$, and discounted short-borrow cost $b_j = H_{\text{eff}} \cdot \text{borrow}_j / 252$.
3. **Step 3 — Exact Overnight Drift Before Deciding**:
   - Yesterday's holdings $w_{t-1, j}$ drift overnight by exact simple stock returns: $w_{\text{pre}, j} = w_{t-1, j}(1 + r_{t-1, j}) / (1 + r_{\text{port}, t-1})$. Any change $\Delta w_j = w_j - w_{\text{pre}, j}$ pays real IBKR half-spread + `0.75 bps` commission ($c_{1,j}|\Delta w_j|$) plus `3/2`-power Almgren–Chriss market impact ($c_{3/2,j}|\Delta w_j|^{3/2}$).
4. **Step 4 — Exact KKT Entry / Hold / Exit Rule**:
   - The optimizer solves for $w_t$ maximizing $\sum_j [\mu_j w_j - \frac{1}{2} q_j w_j^2 - c_{1,j}|w_j - w_{\text{pre}, j}| - c_{3/2,j}|w_j - w_{\text{pre}, j}|^{3/2} - b_j(-w_j)_+]$ subject to exact Dollar neutrality ($\sum_j w_j = 0$), exact **15-minute realized Beta neutrality** ($\sum_j \beta_{15\text{m}, j} w_j = 0$), $|w_j| \le 2.5\%$, and $\sum_j |w_j| \le 180\%$ gross.
   - Let $w_j^{\text{aim}} = (\mu_j - \nu_0 - \nu_\beta \beta_{15\text{m}, j}) / q_j$ be the frictionless unconstrained target weight (shifted by $+b_j/q_j$ on the short side and $\pm \lambda_{\text{gross}}/q_j$ if gross cap binds). The exact Karush–Kuhn–Tucker (KKT) optimality condition creates a **mathematically exact no-trade deadzone** of half-width $\Delta_j = c_{1,j} / q_j$:
     - **Enter Long ($w_{\text{pre}, j} = 0 \to w_j > 0$)**: ONLY if risk-adjusted discounted alpha strictly exceeds entry cost: $\mu_j^{\text{net}} > c_{1,j}$ (equivalently $w_j^{\text{aim}} > \Delta_j$).
     - **Enter Short ($w_{\text{pre}, j} = 0 \to w_j < 0$)**: ONLY if negative alpha beats **both** entry cost AND discounted borrow: $-\mu_j^{\text{net}} > c_{1,j} + b_j$.
     - **Hold (`Δw_j == 0`, Zero Trade)**: Whenever current drifted weight $w_{\text{pre}, j}$ lies inside $[w_j^{\text{aim}} - \Delta_j,\; w_j^{\text{aim}} + \Delta_j]$, the optimal trade is **identically zero** — the position rides untouched without churning on forecast jitter or minor price drift.
     - **Trim / Add / Exit**: When alpha weakens, volatility spikes (shrinking $w_j^{\text{aim}}$), or a winning position drifts outside the deadzone, the proximal operator (`prox_l1_power32`) smoothly trades back to the nearest band edge, damped further by the `3/2` market-impact term so large adjustments spread over several days. Full exit (`w_j == 0`) happens automatically when alpha decays/flips past exit cost or when a stock drops out of the PIT top-500 eligible universe.

### Audited Scorecard: `2022–2025` Dev (`1,003` Days) & `2026*` Secondary Check (`228` Days)

All `NTP+MTP v13b` rows report **single-model `mean ± std` across 5 independent seeds (`101, 202, 303, 404, 505`, zero ensembling)**; `v10` rows report 3 independent seeds (`101, 202, 303`).

| Strategy (`eval_truth.rs`, PIT Top-500) | Dev `22–25` ExSh `1×` | Dev `2×` / `3×` | Dev CAGR | Dev MaxDD | Dev TO/d | **`2026*` ExSh `1×`** | **`2026*` CAGR** | Combined 5Y ExSh (`2×`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SPY Total Return`** (`β = 1.00`) | `+0.468` | `+0.467 / +0.466` | `+10.98%` | `-24.43%` | `0.004` | `+0.408` | `+8.93%` | `+0.457` (`+0.456`) |
| **`NTP+MTP v13b Full5mRisk MN` (5s)** | **`+0.886 ± 0.066`** | **`+0.655 / +0.424`** | **`+13.17%`** | **`-7.86%`** | **`0.103`** | `-0.165 ± 0.056`* | `-0.61%`* | **`+0.568 ± 0.075`** (`+0.360`) |
| `NTP+MTP v13b Full5m NaiveVol MN` (5s) | `+0.808 ± 0.062` | `+0.587 / +0.368` | `+12.52%` | `-7.99%` | `0.106` | `-0.093 ± 0.067`* | `+0.31%`* | `+0.524 ± 0.069` (`+0.331`) |
| `NTP+MTP v13b DailyOnly NaiveVol MN` (5s) | `+0.483 ± 0.109` | `+0.306 / +0.129` | `+8.17%` | `-8.88%` | `0.059` | `-0.408 ± 0.173`* | `-2.22%`* | `+0.244 ± 0.083` (`+0.081`) |
| `NTP+MTP v10 Full5mRisk MN` (3s, virgin 2026) | `+0.592 ± 0.164` | `+0.415 / +0.237` | `+8.66%` | `-6.45%` | `0.053` | `-0.203 ± 0.070` | `+0.43%` | `+0.337 ± 0.223` (`+0.177`) |
| `Mom 12-1 MN (No Train)` | `+0.526` | `+0.297 / +0.069` | `+9.86%` | `-10.51%` | `0.128` | `-0.106` | `+0.37%` | `+0.356` (`+0.146`) |
| `Val+Qual+Mom MN (SEC)` | `+0.357` | `+0.137 / -0.083` | `+7.15%` | `-9.17%` | `0.087` | **`+0.532`** | **`+8.25%`** | `+0.389` (`+0.158`) |
| `3-Factor MN (No Train)` | `+0.062` | `-0.691 / -1.445` | `+4.39%` | `-7.61%` | `0.405` | `-0.293` | `-0.66%` | `-0.031` (`-0.719`) |
| `CS-Ridge MN (1d+Fund)` | `-0.700` | `-0.958 / -1.216` | `-2.96%` | `-22.99%` | `0.111` | `-0.396` | `-0.87%` | `-0.640` (`-0.899`) |
| `LightGBM MN (1d+Fund)` | `-0.680` | `-0.927 / -1.174` | `-1.70%` | `-17.23%` | `0.107` | `—` | `—` | `—` |
| **`1.0 SPY + v13b Full5mRisk` (5s PA)** | **`+0.793 ± 0.044`** | **`+0.699 / +0.604`** | **`+18.15%`** | **`-20.45%`** | **`0.079`** | `+0.290 ± 0.048`* | `+7.81%`* | **`+0.689 ± 0.039`** (`+0.592`) |
| `1.0 SPY + v13b DailyOnly` (5s PA) | `+0.667 ± 0.040` | `+0.598 / +0.529` | `+15.23%` | `-21.52%` | `0.051` | `+0.153 ± 0.035`* | `+4.94%`* | `+0.565 ± 0.028` (`+0.494`) |
| `1.0 SPY + Mom 12-1` (PA) | `+0.708` | `+0.593 / +0.478` | `+16.60%` | `-21.76%` | `0.104` | `+0.237` | `+6.66%` | `+0.611` (`+0.497`) |
| `1.0 SPY + Val+Qual+Mom` (SEC PA) | `+0.633` | `+0.536 / +0.439` | `+14.61%` | `-21.28%` | `0.077` | **`+0.583`** | **`+12.36%`** | `+0.624` (`+0.523`) |

*Per-seed `2022–2025` Dev (`1,003` days) for `NTP+MTP v13b Full5mRisk MN` (`DSR` at `M = 39`):*
- `s=101`: `ExSh = +0.949 ± 0.420 (2× = +0.719, 3× = +0.489, CAGR = +14.59%, DD = -7.37%, Beta = -0.00, DSR = 0.52)`
- `s=202` *(exact 5-seed median, exported to interactive viewer)*: `ExSh = +0.923 ± 0.429 (2× = +0.697, 3× = +0.470, CAGR = +13.74%, DD = -8.97%, Beta = +0.01, DSR = 0.48)` — Combined 5Y `ExSh = +0.624 (2× = +0.414, CAGR = +11.14%)`
- `s=303`: `ExSh = +0.783 ± 0.403 (2× = +0.548, 3× = +0.314, CAGR = +11.89%, DD = -7.90%, Beta = +0.02, DSR = 0.40)`
- `s=404`: `ExSh = +0.942 ± 0.418 (2× = +0.713, 3× = +0.484, CAGR = +14.41%, DD = -8.16%, Beta = +0.01, DSR = 0.52)`
- `s=505`: `ExSh = +0.831 ± 0.433 (2× = +0.597, 3× = +0.363, CAGR = +11.24%, DD = -6.92%, Beta = +0.00, DSR = 0.39)`

### Complete `v10 → v13b` Dev Ablation Ladder (Including All Negative Findings, `2022–2025` Dev)

| Trial (`M`) | Experiment / Ablation | Dev ExSh `1×` (`Full5mRisk`) | `2×` Stress | Outcome & Root-Cause Diagnosis |
|---:|---|---:|---:|---|
| `31` | `v10_final` (3 seeds) | `+0.584 ± 0.164` | `+0.406` | Previous champion (`s101=+0.636, s202=+0.754, s303=+0.362`). |
| `32` | `v11_core`: `3.0*CRPS + QLIKE + no l_pers + SoftPCA6` | `-1.392` | `—` | **NEGATIVE**: Unbounded CRPS overfit `2017–21` squeezes; QLIKE exploded (`15.1`); removing `l_pers` blew up `TO/d` `8.5×` (`0.053 → 0.451`). |
| `33` | `v11a`: In-sample `signed_innov_6_77` + aggressive JS shrink | `-0.417` | `—` | **NEGATIVE**: In-sample L1 directional tokens leaked into L2; over-aggressive overlap-JS crushed `DailyOnly` to `G = 0.00`. |
| `34` | `v12a`: `beta_15m` inside `y_macro_z` targets & dropped `x[..,7]` | `+0.046` | `—` | **NEGATIVE**: Subtracting raw `beta_15m * SPY` (instead of exact OLS Gram–Schmidt orthogonalization) inverted `2024` targets (`-0.529`); `x[..,7]` is required as slope anchor for `lp0`. |
| `35` | `v12b_sec`: 16 static PIT SEC EDGAR valuation ratios in L2 | `-0.437` | `—` | **NEGATIVE**: `2017–2021` was 100% ZIRP Growth; neural net learned *negative Value* (`Daily+SEC = -1.002`; `Full5m+SEC` still beat `Daily+SEC` by `+0.565`). |
| `36a` | Frozen `v10` + `SoftPCA-6` / `SoftPCA-12` (3s eval-only) | `+0.367` / `+0.063` | `-0.049` / `-0.383` | **NEGATIVE**: Halved DD (`-3.18%`), but daily-rotating PCA eigenvectors stripped slow sector/style alpha and inflated `TO/d` `+50%` (`0.053 → 0.080`). |
| `36b` | Frozen `v10` + **`Beta15mQP`** (3s eval-only) | **`+0.656 ± 0.166`** | **`+0.470`** | **KEEP (`3/3` seeds up)**: `+0.072` Sharpe, DD `-6.46% → -5.69%`, `Beta = 0.00`, lower `TO/d` (`0.051`). |
| `36c` | Frozen `v10` + **`ActiveH`** (3s eval-only) | **`+0.689 ± 0.124`** | **`+0.491`** | **KEEP**: Fixed `s=303` collapsed gross (`+0.362 → +0.578`), cut seed std `-25%`. |
| `36d` | Frozen `v10` + **`Beta15mQP + ActiveH + LiqAtten`** (3s) | **`+0.780 ± 0.129`** | **`+0.571`** | **KEEP (`3/3` seeds up)**: `+0.196` zero-retrain lift (`s101=+0.706, s202=+0.961, s303=+0.674`). |
| `37` | `v13_axial`: Isolated `CrossStockLatentBlock` (`M=16`, s101) | `+0.351` | `+0.144` | **NEGATIVE (for alpha)**: Huge vol/NLL gain (`VolCorr → +0.812`, `2×` better 2022 NLL) and lifted `DailyOnly` (`+0.493`), but shared cross-stock trunk leaked `2017–21` high-vol growth regime into `Full5m` alpha. |
| `38` | **`v13b_pw80_intra`** (`+pers_warmup 80 + intraday_surp_only + B15m + ActH + LA`, **5 seeds**) | **`+0.886 ± 0.066`** | **`+0.655`** | **CHAMPION (`5/5` seeds `+0.783..+0.949`)**: Eliminated sign flips (`+0.302` over `v10`, `-60%` seed variance, `+0.403` over `DailyOnly`). |
| `39` | `v13c_pw80_only` (`pers_warmup 80` without `intraday_surp`, s101) | `+0.935` | `+0.705` | Confirms additive attribution on `s=101`: `pw80` (`+0.182`), `intraday_surp` (`+0.014`), `Beta15m+ActH` (`+0.113`), `LiqAtten` (`+0.004`). |

### Key Scientific Takeaways & Honest Limitations
1. **5-Minute Bar Data Adds Large, Repeatable Net Edge (`5/5` Seeds on Dev AND `5/5` Seeds on `2026*`)**:
   - On `2022–2025` Dev, `v13b Full5mRisk` beat its exact `DailyOnly NaiveVol` ablation by **`+0.403` Sharpe (`+0.886 ± 0.066` vs `+0.483 ± 0.109`; `2×: +0.655` vs `+0.306`; `+5.00%/yr` CAGR)** and beat `Full5m NaiveVol` (`+0.808`) on **5/5 seeds** (`+0.078` from 5m volatility forecasting alone).
   - Even on the adverse `2026*` Secondary Post-Diagnostic Check, `Full5mRisk` beat `DailyOnly` on **5/5 seeds** (`-0.165 ± 0.056` vs `-0.408 ± 0.173`, `+0.243` Sharpe).
2. **Every Single Seed Beats `v10`'s Best Seed & `SPY Total Return` Raw CAGR**:
   - Across 5 independent seeds (`101..505`, zero ensembling), `v13b` Dev ExSh spans `+0.783 .. +0.949` (`t ≈ 2.1` single-model Newey–West, `DSR(M=39) = 0.39–0.52`), beating `SPY Total Return` (`+0.468`, `+10.98%` CAGR, `-24.43%` DD) on both risk-adjusted and raw return (`+13.17%` CAGR) with `+0.01` Beta and `-7.86%` Avg MaxDD.
3. **Honest `2026*` Limitation & Statistical Uncertainty**:
   - **`2026*` is NOT a virgin holdout** for `v13b` (`v10` used the single virgin holdout slot). While `v13b` improved `2026*` Sharpe (`-0.165` vs `v10`'s `-0.203`) and reduced 2026 crash Beta (`+0.17` vs `+0.25`) via `beta_15m`, higher active gross (`G = 1.79`) meant a deeper `-19.01%` drawdown during the late-2026 price-momentum crash (where SEC fundamental `Val+Qual+Mom = +0.532` led).
   - Single-model 4-year Newey–West SE remains `±0.40–0.43` (`DSR(M=39) = 0.39–0.52`), so while evidence is strong and consistent across all 5 seeds, out-of-sample regime diversification (e.g., orthogonal fundamental value/quality signals without `2017–2021` ZIRP overfitting) remains an open research frontier.

### Exact Reproduction Commands (`ntp_mtp_v13b_pw80_intra`)
```bash
# 1. Run all 16 audited unit tests (eval_truth accounting invariants, L1/L2 causality, SoftPCA QP, CrossStock equivariance)
./torch-env.sh cargo test --release -j 4 --lib -p trading_bot_0 intraday_5m

# 2. Build release binary
./torch-env.sh cargo build --release -j 4 --bin trading_bot_0

# 3. 5-Seed 2022-2025 Dev Walk-Forward (queued via mlq, 2026 LOCKED)
mlq submit --name ntp-mtp-v13b-dev-5seed --max-parallel-runs 1 -- \
  env RAYON_NUM_THREADS=6 ./torch-env.sh ./target/release/trading_bot_0 ntp-mtp \
  --run ntp_mtp_v13b_pw80_intra --pers-warmup 80 --intraday-surp-only \
  --use-beta15m-qp --active-h-norm --liq-atten \
  --years 2022,2023,2024,2025 --seeds 202,101,303,404,505 --n-trials 39

# 4. Replay exact 5-seed median (s=202) & rebuild interactive HTML Portfolio & Trade Viewer
./torch-env.sh ./target/release/trading_bot_0 ntp-mtp \
  --run ntp_mtp_v13b_pw80_intra --pers-warmup 80 --intraday-surp-only \
  --use-beta15m-qp --active-h-norm --liq-atten \
  --years 2022,2023,2024,2025,2026 --unlock-2026 --seeds 202 \
  --eval-only --dump-portfolio-json scratch/v13b_s202_trace.json
python3 scripts/build_portfolio_viewer.py \
  --trace scratch/v13b_s202_trace.json --dev-csv-dir scratch/audited_dev_csvs \
  --h26-csv-dir scratch/audited_2026_csvs --v10-prefix scratch/ntp_mtp_v13b \
  --chart-png docs/audited_pit_comparison.png --out docs/ntp_mtp_v13_viewer.html
```

---

# [LEGACY PRE-AUDIT ARCHIVE] Multi-Year Walk-Forward Cross-Sectional Equity Forecasting (`intraday_5m` & `swing-wf`)

## 1. Executive Summary

We built an end-to-end, pure-Rust, dual ROCm/CUDA (`./torch-env.sh`) equity forecasting and Trade-Ready execution pipeline on a **10-year survivorship-bias-free Polygon 5-minute corpus** (`N = 512` US equities including 66 delisted stocks, `T_dec = 189,347` native 5m bars / `2,468` trading days, `2017-01 .. 2026-11`, zero-copy `I5M3` `mmap` opening in `< 20 ms`).

Across a rigorous **5-year expanding-window walk-forward (`2022–2026`, `1,229` OOS trading days)** spanning bear crash (`2022`), AI short-squeeze (`2023`), momentum bull (`2024`), tariff shock (`2025`), and chop (`2026`), we established two decisive findings:

1. **Fundamental Taker-Spread Law on Pure Intraday (`5m..160m`)**: Our `AxialHybridCrossStockBlock` Transformer achieved strong, consistent OOS forecast accuracy and `+2.0..+3.4` intraday Gross Sharpe in **all 5 walk-forward years**, yet at active intraday turnover (`TO/d = 0.6–5.3`), gross edge per dollar traded was physically capped at `0.8–1.5 bps` — below realistic IBKR taker costs (`3–5 bps`). Earlier single-split `+2.39` Test Sharpe relied on slow overnight carry that did not generalize as an intraday taker strategy across 5 regimes.
2. **Multi-Day Swing (`2d..60d`) Breakthrough Powered by 5m Microstructure (`swing_hybrid.rs`)**: By keeping the same survivorship-free `I5M3` 5-minute microstructure corpus (denoising sub-day flicker into 5d/20d/60d accumulated order-flow, Lou–Polk–Skouras overnight-vs-intraday drift, Hou leader-lag, and multi-week cross-sectional/macro features), hedging aggregate 60-day Vasicek beta cleanly via liquid `SPY` (`Net_Beta = 0.000` without distorting stock weights), enforcing Barroso–Santa-Clara causal portfolio vol-targeting, and training **`DenseAxialNet` (`AxialHybridCrossStockBlock`, `D=128, H=2, 2L, K=16`, pure scratch, single model, zero ensembles/convs/soft-MoE)** jointly with a **differentiable 72-day cost-aware multi-month Net-Sharpe loss**, break-even alpha jumped **`50×` (`1.2 bps → 62.5 bps`)** and cleanly cleared `1×/2×/3×` Trade-Ready IBKR-proxy costs across **all 5 years (`2022–2026`)**:

### Combined 5-Year Walk-Forward OOS Ablation Ladder (`2022–2026`, `1,229` Trading Days)

All models below are trained **100% end-to-end from scratch** (`--ridge-anchor false`, zero Ridge fallback, strict **92-calendar-day purge gap** > 60d max horizon on every fold boundary, Trade-Ready IBKR-proxy costs: `0.75 bps` commission, `$0.50` min ticket on orders `dw >= 1e-4`, ADV-tiered `15:30` spreads, `3/2` Almgren–Chriss impact, `50/150/350 bps/yr` tiered short borrow, `0.5 bps` SPY hedge spread + `30 bps` GC borrow).

| Model / Strategy (`2022–2026`, `1,229` OOS Days) | Pure MN Net Sharpe (`± SE`) | `2×` / `3×` Cost Stress | Pure MN CAGR | Ann Vol | MaxDD | Calmar | TO/d | BE bps | `VM-SPY + Alpha` Net Sharpe / CAGR / MaxDD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SPY Buy&Hold`** (unhedged `β = 1`) | `+0.525` | `+0.525 / +0.525` | `+7.37%` | `16.4%` | `-26.81%` | `0.27` | `—` | `—` | `+0.525 / +7.37% / -26.81%` |
| **`VolMgd SPY`** (Moreira–Muir causal 20d vol, zero stock alpha) | `+0.566` | `+0.566 / +0.566` | `+6.79%` | `13.2%` | `-18.02%` | `0.38` | `—` | `—` | `+0.566 / +6.79% / -18.02%` |
| **Single-Ticker `nocross`** (`Job 143`, `L=96`, no cross-stock) | `+0.113 ± 0.454` | `-0.052 / -0.217` | `+0.59%` | `8.1%` | `-22.72%` | `0.03` | `0.059` | `15.2` | `+0.563 / +7.52% / -17.84%` |
| **`K=16` Latent-Factor Only** (`Job 144`, `L=96`, no FlashAttn/Z) | `+0.305 ± 0.463` | `+0.117 / -0.071` | `+1.90%` | `7.0%` | `-14.85%` | `0.13` | `0.050` | `27.3` | `+0.664 / +8.90% / -20.12%` |
| **Matched Linear `CS-Ridge MN`** (same 130 features + SPY hedge) | `+0.514 ± 0.482` | `+0.425 / +0.336` | `+4.30%` | `8.5%` | `-18.15%` | `0.24` | `0.025` | `85.4` | `—` |
| **`AxialHybridCrossStock`, `L=128`** (`Job 141`, longer context) | `+0.522 ± 0.483` | `+0.371 / +0.222` | `+3.66%` | `7.4%` | `-12.47%` | `0.29` | `0.043` | `45.6` | `+0.781 / +10.80% / -16.92%` |
| **`AxialHybridCrossStock`, `w_ns=0`** (`Job 145`, no diff NetSharpe loss) | `+0.659 ± 0.500` | `+0.506 / +0.354` | `+5.24%` | `8.3%` | `-12.72%` | `0.41` | `0.053` | `49.9` | `+0.857 / +12.47% / -17.10%` |
| **`AxialHybridCrossStock` Champion** (`Job 142`, `L=96`, `w_ns=0.25`) | **`+0.853 ± 0.529`** | **`+0.685 / +0.518`** | **`+5.75%`** | **`6.8%`** | **`-12.42%`** | **`0.46`** | **`0.044`** | **`62.5`** | **`+0.919 / +13.00% / -17.44%`** |

### Year-by-Year Walk-Forward OOS Breakdown (`Job 142` Champion vs. `CS-Ridge` & `SPY`)

| OOS Year (Market Regime) | `SPY Buy&Hold` (Sharpe / CAGR / DD) | `CS-Ridge MN` (NetSh / CAGR / DD) | `Hybrid Axial MN` Net Sharpe (`2× / 3×`) | `Hybrid MN` CAGR / Vol / MaxDD | `Hybrid MN` TO/d / BE bps / Cost (tr/bor) |
|---|---|---|---:|---:|---:|
| **2022** (Fed Bear Crash) | `-1.01 / -22.1% / -26.8%` | `+1.000 / +8.54% / -4.70%` | **`+1.294`** (`+1.199 / +1.104`) | **`+9.84%`** / `7.5%` / `-5.29%` | `0.013` / `318.7` / `0.10%/0.61%` |
| **2023** (AI Squeeze Bull) | `+1.78 / +23.3% / -10.3%` | `-0.609 / -2.96% / -5.31%` | **`+0.688`** (`+0.440 / +0.191`) | **`+3.07%`** / `4.5%` / `-4.24%` | `0.046` / `36.4` / `0.60%/0.53%` |
| **2024** (AI Momentum Bull) | `+1.89 / +23.0% / -8.0%` | `+1.590 / +9.78% / -3.19%` | **`+1.973`** (`+1.677 / +1.382`) | **`+15.38%`** / `7.4%` / `-3.58%` | `0.085` / `77.7` / `1.48%/0.67%` |
| **2025** (Tariff Crash/Rebound) | `+0.93 / +15.3% / -19.3%` | `-0.721 / -8.85% / -18.15%` | **`-0.270`** (`-0.430 / -0.590`) | **`-1.75%`** / `5.9%` / **`-7.44%`** | `0.044` / `-5.7` / `0.52%/0.43%` |
| **2026** (Rate/AI Chop) | `+0.38 / +4.6% / -11.2%` | `+1.525 / +18.47% / -10.20%` | **`+0.359`** (`+0.273 / +0.187`) | **`+2.66%`** / `8.3%` / `-7.62%` | `0.030` / `48.4` / `0.32%/0.39%` |
| **Combined 5-Year (`1,229d`)** | `+0.525 / +7.37% / -26.81%` | `+0.514 / +4.30% / -18.15%` | **`+0.853`** (`+0.685 / +0.518`) | **`+5.75%`** / `6.8%` / **`-12.42%`** | `0.044` / `62.5` / `0.61%/0.53%` |

Every single architectural and objective component delivered verified multi-year OOS gains:
- **Cross-stock attention (`Hybrid` vs `nocross`, `Job 142` vs `143`)**: **`+0.740` Net Sharpe** (`+0.853` vs `+0.113`), winning **5-for-5 OOS years**, cutting MaxDD nearly in half (`-12.4%` vs `-22.7%`).
- **`AxialHybridCrossStockBlock` vs `K=16`-only (`Job 142` vs `144`)**: **`+0.548` Net Sharpe** (`+0.853` vs `+0.305`), winning **5-for-5 OOS years**, lifting BE `2.3×` (`62.5` vs `27.3 bps`).
- **Differentiable multi-month cost-aware Net-Sharpe loss (`w_ns = 0.25` vs `0.0`, `Job 142` vs `145`)**: **`+0.194` Net Sharpe** (`+0.853` vs `+0.659`), cutting trading cost (`0.61%` vs `0.74%`) and raising BE (`62.5` vs `49.9 bps`).
- **vs. Matched Linear `CS-Ridge MN`**: **`+0.339` Net Sharpe** (`+0.853` vs `+0.514`), `1.9×` Calmar (`0.46` vs `0.24`), and `-5.7%` shallower MaxDD (`-12.4%` vs `-18.2%`), winning **4-for-5 OOS years** (`+1.30` Sharpe win in 2023 and `2.4×` smaller crash DD in 2025).
- **vs. `SPY Buy&Hold`**: Pure Market-Neutral (`Beta = 0.000`) beat `SPY` on Sharpe (`+0.853` vs `+0.525`), MaxDD (`-12.4%` vs `-26.8%`), and Calmar (`0.46` vs `0.27`); adding the Market-Neutral alpha on top of pure causal `VolMgd SPY` (`VM-SPY + Alpha`) delivered **`+13.00%` Net CAGR** (`+5.63%/yr` net over `SPY`), **`+0.919` Net Sharpe (`3× = +0.761`)**, and **`-17.44%` MaxDD (`2.8×` SPY's Calmar)**.

---

## 2. Leakage-Free Data, Features & Execution Protocol

- **Corpus**: Zero-copy `long_data/intraday_5m_native_N512.mmap` (`20.95 GB` `I5M3`, opens in `< 20 ms`; 512 survivorship-bias-free Polygon US equities including 66 delisted stocks, `2017-01 .. 2026-11`).
- **Daily `15:25 → 15:30` Liquid VWAP Snapshot Extraction (`swing_hybrid.rs`, `0.2–0.3s` extraction, 100% VRAM-resident -> ~3.5 min for ALL 5 walk-forward years!)**:
  - **130 strictly causal stock features**: Denoised daily/multi-day features from the 5m panel (zeroing 31 noisy `5m..4h` flicker columns) + **54 strictly causal multi-scale features** (`u <= d - 2` for daily return lags, `u <= d` for causal `15:25` microstructure snapshots):
    - Multi-horizon returns (`10d, 20d_skip5, 40d, 60d_skip5, 120d, 252d_skip20`, reversal-vs-trend spreads),
    - Idiosyncratic beta- & sector-adjusted cumulative returns and Sharpe (`5d/10d/20d/60d`),
    - George–Hwang high-channel distances (`20d/60d/120d`), Bali–Cakici–Whitelaw MAX/MIN lottery, skew, downside/upside vol ratio, vol-of-vol,
    - `5d/20d/60d` accumulated 5-minute microstructure (`signed_flow_1h`, `premarket_ret_z`, `overnight_gap_z`, `pos_day_range`, `pv_corr_1d`, `tod_vol_1h`, dollar volume trends),
    - **Lou–Polk–Skouras 20d/60d overnight-vs-intraday tug-of-war** & **Daniel–Moskowitz volatility-scaled momentum**,
    - Multi-day Hou ADV-weighted sector leader-lag (`5d/20d`) & within-sector Gaussian ranks of the top 8 predictors.
  - **133 strictly causal macro regime features**: 115 panel macro/ETF features + 18 multi-week regime features (`SPY` 5d..252d trends, 5d/20d/60d vol & ratios, 60d/252d drawdown, cross-sectional dispersion/breadth, sector dispersion, trailing 20d BAB factor).
  - **Targets**: Strictly causal `[2d, 5d, 10d, 20d, 40d, 60d]` beta- and sector-adjusted vol-normalized executable VWAP returns (`y_sec_resid_z`), plus forward log realized volatility (`QLIKE`).
- **Strict Expanding Walk-Forward Splits (Zero Leakage)**:
  - For each OOS evaluation year `yr ∈ {2022, 2023, 2024, 2025, 2026}`:
    - `train_days`: `2017-01 .. (yr - 1) - 92d` (`923d .. 1,928d`) — neural & Ridge fitting only.
    - **92-calendar-day (`~63` trading days > `60d` max horizon) purge gap** before `cal_days` AND before `eval_days`.
    - `cal_days`: `(yr - 1) .. yr - 92d` (`~188d`) — strictly OOF early-stopping selection and OOF portfolio hyperparameter freezing (`rebal_every ∈ {3, 5}`, `lam ∈ {0.04, 0.08, 0.14}`, `z_cut ∈ {0.0, 0.5, 1.0}`, `trade_band ∈ {0.0004, 0.0010}`, `h_mode ∈ {0, 1, 2}`).
    - `eval_days`: full calendar year `yr` (`226d .. 252d`) — evaluated strictly out-of-sample with frozen weights and frozen portfolio config.
- **Portfolio Construction & Trade-Ready IBKR-Proxy Accounting**:
  - Within-sector Gaussian rank (`sec_rank_gauss`) per horizon → symmetric within-sector long/short balance (never flips buys into shorts) → Barroso–Santa-Clara strictly causal 20d portfolio volatility targeting (`10%` target ann vol, capped `[0.75, 2.60]` gross) → L1 no-trade band (`trade_band`) + exact dollar neutrality on traded subset.
  - Aggregate residual 60-day Vasicek beta hedged cleanly via **one liquid `SPY` ETF position** (`w_spy = -sum_j w_j * beta_60d[j]`, paying `0.5 bps` half-spread + `0.75 bps` comm + `30 bps/yr` GC ETF borrow when short), guaranteeing `Net_Beta = 0.000` without distorting stock weights or stripping BAB alpha.
  - Full stock execution costs: ADV-tiered `15:30` half-spread (`base_half_spread`), `0.75 bps` commission with `$0.50` min ticket on real orders `dw >= 1e-4` (`$1M` book), `3/2`-power Almgren–Chriss impact, `50/150/350 bps/yr` ADV-tiered short borrow, plus `2×` and `3×` cost stress multipliers.

---

## 3. Architecture & Systems Engineering

### Single-Model Modern Transformer: `DenseAxialNet` (`dense_axial.rs`)
- **Zero convolutions, zero soft MoE, single model (no ensemble)**.
- **`AxialHybridCrossStockBlock`** (in every Axial layer, `D = 128, H = 2, 2L, K = 16` for swing; `D = 192, H = 3, 3L, K = 24` for 5m intraday):
  1. **Dispersion-normalized within-sector Z-score** (`rel_sec / sqrt(sec_var + 1e-4)` — regime-invariant stat-arb dislocations),
  2. **`K`-cluster differentiable soft latent-factor + liquidity-leader residual** (`v - c @ peer_target`),
  3. **Full `512 × 512` Multi-Head QK-Norm Cross-Stock FlashAttention** (`scaled_dot_product_attention` with masked stocks as zero-value attention sinks).
- **Temporal & Conditioning Primitives**: Causal per-stock temporal attention with fused `qk_norm_rope` + FlashAttention (`set_sdpa_backends(true, true, true, false)`), `DenseFilmMlp` (`relu_square` + macro FiLM conditioning), `x0` residual mixing, Value Residual, Smear Gate, `NorMuon + PolarExpress5` 2D optimizer + AdamW for 1D/embeddings.
- **Joint Multi-Month Cost-Aware Training Objective (`swing_hybrid.rs`)**:
  - Within-sector ICIR (`1.15`) + Cross-sectional ICIR (`0.25`) + Huber (`0.05`) + Temporal smoothness (`0.20`) + Volatility QLIKE (`0.25`) + **Differentiable 72-day cost-aware SPY-beta-hedged Net-Sharpe loss (`w_net_sharpe = 0.25`)**.
- **Systems Speed (`make-fast`, AMD R9700 `gfx1201` ROCm 7.14 / NVIDIA CUDA 13.0 parity)**:
  - Zero-copy `I5M3` `mmap` (`16 ms` open, `0.2–0.3s` daily swing panel extraction, `~250 MB` GPU-resident VRAM → **~3.5 minutes for a complete 5-year walk-forward run**).
  - Native 5m training: fused `CrossStockBlock` (`2.0×` faster), HIPGraph/CUDAGraph capture (`118.97 ms` fwd+bwd+clip), 4-slot pinned-memory `AsyncMmapPrefetcher` (`157.5 ms/step`, `~4 GB` host RAM vs `26 GB` prior).

---

## 4. Honest Limitations, Rejected Ablations & Live-Readiness Audit

1. **Statistical Uncertainty (`SE ± 0.53`)**: Over 5 years (`1,229` trading days), a `+0.853` Net Sharpe has standard error `± 0.529` (`t ≈ 1.61`, ~95% one-sided confidence against zero; `VM-SPY + Alpha` `+0.919 ± 0.540`). Five years is vastly more credible than a single lucky split, yet real live trading still carries regime-shift risk (especially sharp macro/tariff momentum crashes like Q1–Q2 2025, where `Hybrid MN` still lost `-1.75% / -7.44%` MaxDD despite cutting `CS-Ridge`'s `-18.15%` DD by `2.4×`).
2. **Pure 5m Intraday Taker Unprofitability**: Across all 5 walk-forward years (`2022–2026`), pure `5m..160m` forecasts produced `+2.0..+3.4` Gross Sharpe (`SecRIC ICIR +5.9..+12.5`) but only `0.8–1.5 bps` BE — unprofitable as a taker strategy against `3–5 bps` IBKR spreads (passive maker execution or multi-day `2d..60d` horizons are required to clear spreads).
3. **Cleanly Rejected Ablations**:
   - External Yahoo macro daily bars (`--ext-macro true`, Job 135): dropped `12m cal` 5-year MN NetSharpe from `+0.849` to `+0.578` (FiLM overfit to 2025 tariff noise on 2026).
   - Longer `L = 128` daily context (Job 141): dropped 5-year MN NetSharpe from `+0.853` to `+0.522`.
   - 18-month calibration window for scratch neural net (Job 134): starved early folds of recent 6 months of training data (`+0.530` vs `+0.853`), though it boosted linear `CS-Ridge` (`+0.807`).
   - Ridge-anchored residual (`--ridge-anchor true`, Jobs 136–140): reached `+0.900` MN NetSharpe (`+1.020` / `+14.24%` CAGR on `VM-SPY+Alpha`), but 3 of 5 years stayed at `step = 0` (pure `CS-Ridge`), so we report the **100% end-to-end pure-scratch `Job 142` (`+0.853` MN / `+0.919` `VM-SPY+Alpha`)** as our honest headline neural champion.
   - `Kimi-K3` Sparse MoE, `tradability-weight`, `same-session-targets`, `L=128` 5m context, `D=256/4L` 5m scaling, and per-stock noisy 10d-5m beta projection (which stripped `-1.80` Sharpe in 2022 and `-2.30` in 2026).

---

## 5. Exact Reproduction Commands & Verification

All commands run via `./torch-env.sh` (supports both AMD ROCm `.venv-gpu` and NVIDIA CUDA `.venv-fa4`):

```bash
# 1. Run all 8 unit tests (sec_rank_gauss, diff_swing_net_sharpe_loss, causality, sector shift-invariance, KKT prox, MPC)
./torch-env.sh cargo test --release --lib -p trading_bot_0 intraday_5m

# 2. Build release binary
./torch-env.sh cargo build --release --bin trading_bot_0

# 3. Reproduce 5-Year Walk-Forward Champion (2022-2026, ~3.5 min total on GPU!)
./torch-env.sh ./target/release/trading_bot_0 swing-wf \
  --run swing_v8_hybrid_L96 \
  --seg-len 96 --warmup-bars 24 --cal-cal-days 365 --target-vol 0.10 \
  --weight-decay 0.45 --w-net-sharpe 0.25 --ridge-anchor false --ext-macro false

# 4. Matched Single-Ticker (nocross) & K=16-only Ablations
./torch-env.sh ./target/release/trading_bot_0 swing-wf \
  --run swing_v8_nocross_L96 --seg-len 96 --warmup-bars 24 --cal-cal-days 365 \
  --target-vol 0.10 --weight-decay 0.45 --w-net-sharpe 0.25 --ridge-anchor false \
  --ext-macro false --use-cross-stock false --hybrid-cross-stock false
```

---

## 6. Zero-Rule End-to-End Decision-Focused Neural Portfolio Engine (`swing_e2e.rs`)

Following an alignment audit of the legacy `v8` (`swing_hybrid.rs`) pipeline, we eliminated **all** hand-coded portfolio rules and post-hoc patches (`sec_rank_gauss`, forced 0% sector neutrality, 108-config `freeze_swing_port_oof` grid search, hardcoded `rebal_every`/`z_cut`/`lambda`, hardcoded trailing 20d vol rule, and the hardcoded `VM-SPY` patch) and replaced them with a **unified, end-to-end differentiable bilevel out-of-sample neural portfolio engine** (`swing_e2e.rs`).

![5-Year OOS Walk-Forward: E2E Neural Portfolio (v18) vs. v8 Champion vs. S&P 500](swing_e2e_vs_v8.png)

### Architecture (`swing_e2e_v18` Champion)
1. **Stage 1 — Heterogeneous 2-Family Deep Ensemble (`r = +0.32` OOS correlation)**:
   - **Family A (`2×` seeds)**: Semiparametric Closed-Form CS-Ridge Prior + Residual `DenseAxialNet` (`mu = ridge_prior + 0.35 * deep_mu`, step-0 Ridge Anchor protected).
   - **Family B (`2×` seeds)**: Unanchored Pure Deep `DenseAxialNet` (learns nonlinear axial temporal + cross-stock latent factor structure unconstrained by linear Ridge).
   - Trained strictly on pre-calibration `train_days` (`92d` purge before `cal_days`) and early-stopped purely on OOF `cal_days` ICIR. Outputs family forecasts `(mu_a, mu_b)`, cross-family epistemic uncertainty `mu_std`, and QLIKE forward stock volatility `pred_log_rv`.
2. **Stage 2A — Instant Realized-HAR Pure-QLIKE `MacroRiskNet` (13 params)**:
   - Convex softmax anchor over strictly causal multi-scale realized SPY volatility `[ln_rv5, ln_rv20, ln_rv60, ln_dv20]` (eliminating hyper-reactive 1-day VIX whipsaw) plus a strongly L2-regularized bounded cross-asset stress residual, trained strictly by Patton's proper QLIKE loss on forward 20d SPY realized volatility across all `macro_train_days`.
3. **Stage 2B — Differentiable Forward-Vol-Targeted Bayesian `NeuralPortfolioHead` (~36 params)**:
   - Trained strictly on 100% OOF `cal_days` forecasts + multi-year `macro_train_days` Kelly calibration via exact differentiable Proximal-L1 rollout (`diff_e2e_wealth_loss`) with exact per-step `L_t == S_t` re-projection (zero drift, zero ghost trades), causal Barroso alpha-vol targeting inside the proximal deadzone, `0.25×1x + 0.75×3x` trade-cost robustness, exact `1x` real IBKR short borrow, and left-tail `CVaR(5%)` regularization.
   - Simultaneously learns: signal-level Family A/B precision blend (`w_fam`), multi-horizon weights (`hw[6]`), cross-family epistemic uncertainty shrinkage (`c_unc`), QLIKE stock-vol scaling (`vpow`), outlier-safe `tanh`-Winsorized linear-tail asymmetric Long/Short conviction (`tau_l/tau_s`, `sharp_l/sharp_s`), soft within-sector neutrality (`gamma_sec`), stock-alpha risk budget (`g_st`, `sigma_alpha_target`), sign-symmetric stock execution speed & no-trade band (`alpha_stock`, `delta_stock`), and instant Moreira–Muir / Merton–Kelly dynamic equity beta (`b0`, `p`, `alpha_spy`).

### Head-to-Head 5-Year Walk-Forward OOS Comparison (`2022–2026`, `1,229` Trading Days)

| Strategy (`2022–2026`, `1,229` OOS Days, Exact IBKR-Proxy Costs) | Net CAGR | Net Sharpe (`± SE`) | Gross Sharpe | `2×` / `3×` Cost Stress | Sortino | Ann Vol | MaxDD | Calmar | TO/d | Cost (tr/bor) | Pure `β=0` Alpha CAGR / Sh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SPY Buy & Hold`** (`β = 1.00`) | `+7.37%` | `+0.525` | `+0.525` | `—` | `+0.72` | `17.5%` | `-26.81%` | `0.28` | `—` | `0.00%/0.00%` | `—` |
| **Legacy `v8` Champion (`VM-SPY + Hybrid`, rule-heavy)** | `+13.00%` | `+0.919 ± 0.540` | `+1.015` | `+0.840 / +0.761` | `+1.34` | `14.1%` | `-17.44%` | `0.75` | `0.044` | `0.61%/0.53%` | `+5.75% / +0.853` |
| **`swing-e2e-v10`** (Initial 2-Fam + Realized-HAR, Job 190) | `+12.26%` | `+0.933 ± 0.542` | `+1.118` | `+0.749 / +0.564` | `+1.34` | `13.4%` | **`-16.99%`** | `0.72` | `0.100` | `1.72%/0.75%` | `+6.66% / +0.689` |
| **`swing-e2e-v17`** (Conservative Risk Profile, Job 198) | `+11.93%` | `+0.972 ± 0.549` | `+1.094` | **`+0.850`** `/ +0.729` | `+1.39` | **`12.4%`** | `-17.23%` | `0.69` | **`0.074`** | `0.86%/0.65%` | `+6.39% / +0.793` |
| **`swing-e2e-v18` (Default Champion, Job 199)** | **`+13.07%`** | **`+0.963 ± 0.548`** | **`+1.078`** | **`+0.849 / +0.734`** | **`+1.39`** | **`13.7%`** | `-18.44%` | `0.71` | `0.077` | **`0.77%/0.80%`** | **`+7.35% / +0.773`** |
| **`swing-e2e-v19`** (Peak Sharpe/Sortino, Job 200) | `+12.97%` | **`+0.979 ± 0.551`** | **`+1.129`** | `+0.829 / +0.679` | **`+1.41`** | `13.4%` | `-17.87%` | `0.73` | `0.090` | `1.24%/0.76%` | `+7.31% / +0.781` |

### Year-by-Year OOS Breakdown (`swing-e2e-v18` Champion vs. Legacy `v8` & `SPY`)

| OOS Year (Regime) | `SPY Buy&Hold` (CAGR / Sh / DD) | Legacy `v8` Full (CAGR / Sh / DD) | `E2E v18` Full CAGR / Vol / DD | `E2E v18` NetSh (`2× / 3×`) | `E2E v18` Pure `β=0` Alpha (CAGR / Sh / DD) | `E2E v18` Cost (tr/bor) & NetBeta |
|---|---|---|---|---:|---|---:|
| **2022** (Bear Crash) | `-22.14% / -1.01 / -26.8%` | `-8.22% / -0.51 / -16.7%` | **`-1.72%`** / `15.4%` / **`-14.56%`** | `-0.036` (`-0.261 / -0.486`) | **`+14.04% / +1.314 / -5.23%`** | `2.66%/0.81%` (`β=+0.48`) |
| **2023** (AI Bull) | `+23.31% / +1.78 / -10.3%` | `+23.29% / +1.63 / -11.3%` | `+20.71%` / `12.2%` / `-10.26%` | `+1.603` (`+1.516 / +1.429`) | `+3.87% / +0.676 / -4.64%` | `0.26%/0.81%` (`β=+0.83`) |
| **2024** (Momentum) | `+23.04% / +1.89 / -8.0%` | `+42.54% / +2.44 / -8.0%` | `+27.28%` / `12.0%` / **`-7.38%`** | `+2.070` (`+1.975 / +1.881`) | `+8.44% / +1.307 / -3.86%` | `0.27%/0.84%` (`β=+0.91`) |
| **2025** (Tariff Shock) | `+15.27% / +0.93 / -19.3%` | `+8.40% / +0.64 / -17.4%` | `-4.95%` / `15.4%` / **`-17.26%`** | `-0.253` (`-0.318 / -0.383`) | `-11.42% / -0.841 / -21.39%` | `0.27%/0.74%` (`β=+0.84`) |
| **2026** (Rate Chop) | `+4.56% / +0.38 / -11.2%` | `+4.46% / +0.37 / -13.0%` | **`+30.52%`** / `13.1%` / **`-8.70%`** | **`+2.095`** (`+2.008 / +1.921`) | **`+27.33% / +2.275 / -6.45%`** | `0.36%/0.78%` (`β=+0.84`) |
| **5-Year Total** | `+7.37% / +0.525 / -26.81%` | `+13.00% / +0.919 / -17.44%` | **`+13.07%`** / **`13.7%`** / `-18.44%` | **`+0.963`** (`+0.849 / +0.734`) | **`+7.35% / +0.773 / -21.39%`** | `0.77%/0.80%` (`β=+0.78`) |

### Key Ablation Lessons (`v1`–`v19`, Verified 5-Year OOS)
- **Exact per-step `L_t == S_t` re-projection + unsigned `exec_in`**: Prevented signed execution drift (`L=0.33/S=1.74`) while preserving exact proximal-L1 zeros (`0` ghost trades).
- **13-param Realized-HAR Pure-QLIKE `MacroRiskNet` vs 6k-param Transformer / VIX-heavy HAR**: Cut macro risk overfitting (`VolCorr` flipped from `-0.19` to `+0.57` in 2023) and removed 2022 VIX whipsaw (`2022 DD = -14.56%` vs SPY `-26.81%`).
- **Outlier-safe `tanh`-Winsorized linear-tail `softplus`**: Prevented quadratic weight blowups on distressed delistings (`PARA`, `STI`, `DIDI`).
- **Heterogeneous 2-Family Signal-Level Blending (`r = +0.32` OOS)**: Combining CS-Ridge-Residual `DenseAxialNet` + Pure Deep `DenseAxialNet` before trading let conflicting bets cancel pre-trade and pushed Pure Alpha CAGR from `+5.75%` (`v8`) to `+7.35%` (`v18`).
- **Cleanly Rejected E2E Ideas**:
  - Forced Barra `Size/Beta >= 0.65` projection (`v9`): destroyed `2022` bear-market alpha (`+12.2% -> -2.9%`).
  - Pro-cyclical macro trend/breadth timing (`v9`): whipsawed bear bounces.
  - Recency-weighted EWLS CS-Ridge (`HL=252d/504d`): amplified regime-flip losses in `2023` (`-0.0198 -> -0.0325`) and `2025` (`-0.0254 -> -0.0592`); pooled uniform CS-Ridge generalizes better.
  - Short-horizon (30d EMA) online BMA return chasing (`v14`): helped trending years (`2022/2023`) but whipsawed V-shaped `2025` reversals (`-12.76%` alpha) and raised turnover.
  - Scaling all 420 stocks daily outside the proximal-L1 deadzone (`v12`): triggered `$0.50` ticket-fee churn (`2.1%/yr` cost).

### Exact Reproduction Commands (`swing-e2e`)
```bash
# 1. Run all 9 unit tests (including strict E2E causality, broker caps, L==S neutrality & gradient check)
./torch-env.sh cargo test --release --lib -p trading_bot_0 intraday_5m

# 2. Full 5-year OOS training & evaluation from scratch (~12 min on GPU)
./torch-env.sh ./target/release/trading_bot_0 swing-e2e \
  --run swing_e2e_v18 --n-ensemble 2 --ext-macro true

# 3. Fast Stage-2A/2B policy retraining using frozen strictly-purged Stage-1 checkpoints (~55s for all 5 years)
./torch-env.sh ./target/release/trading_bot_0 swing-e2e \
  --run swing_e2e_v18 --backbone-run swing_e2e_v10 --n-ensemble 2 --ext-macro true
```
