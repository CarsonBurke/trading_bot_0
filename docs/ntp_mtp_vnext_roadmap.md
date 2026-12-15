# Technical Audit & Zero-Crutch Research Roadmap (`ntp_mtp_v10_final` → `vNext`)

> Internal research notes audited strictly against [`GEMINI.md`](../GEMINI.md) priors (zero crutches, zero EMA smoothing, zero Ridge anchors, zero ensembling, faithful `DSR(M)`, and strict holdout hygiene).

## 1. Concrete Bugs Discovered in `ntp_mtp_v10_final` & `eval_truth.rs`

1. **`r_1d_idio` is NOT beta-adjusted** (`eval_truth.rs:559` → `ntp_mtp.rs:734, 804–814`): computes `(ret1 - 1.0 * spy_past_1d) / sig20` instead of subtracting `beta * spy_past_1d`, leaking `(beta - 1) * r_SPY` directly into `lp_idio_cs`.
2. **Vasicek shrinkage toward `1.0` mechanically leaks `+0.25..+0.28` beta** (`eval_truth.rs:522`): `beta60 = 0.70 * b_raw + 0.30 * 1.0` understates high-beta longs (`1.8 -> 1.56`) and overstates low-beta shorts (`0.5 -> 0.65`), causing exact `beta60`-neutrality to leak `~+0.27` realized beta on a `1.4G` book (matching the observed `+0.25..+0.28` realized beta in `2026`).
3. **In-sample calibration + `/ 4.0` vs. `h_eff_avg` mismatch** (`ntp_mtp.rs:2326–2426, 2572–2578, 2719–2721`): `cal_slopes` is estimated in-sample on `readout_tr_days ⊂ train_days` (requiring `alpha_shrink = 0.50`), and when `l_pers` flips 1–2 heads so `cal_slopes[h]` clamps to `0`, `mu_buf` is still divided by `N_MTP_DAY = 4.0` while `q_buf`/`bor_buf` still use `h_eff_avg` including dead slow heads.
4. **L1 surprise window bug & unmasked/RoPE artifacts**:
   - `ntp_mtp.rs:1875–1886`: narrows `0..77` instead of `6..77` (mixing yesterday's close, overnight gap, and today's intraday session into one unsigned scalar).
   - `ntp_mtp.rs:1480–1490`: `l_pers` is unmasked over zero-padded early days (`back > d_end`).
   - `ntp_mtp.rs:1616`: `x_out[dst + 7]` injects a redundant linear time ramp that breaks RoPE translation invariance.

---

## 2. Ranked Highest-Leverage Zero-Crutch Improvements

| Rank | Improvement | Exact Root Cause | Principled Fix | Expected Dev Gain & Generalization | Minimal Ablation Cost |
|---:|---|---|---|---|---|
| **1** | **Proper Ordered Scoring (`CRPS` + Excess-Risk Group-DRO), Delete `l_pers`, Purged OOF Calibration** | Unordered 64-bin CE is permutation-invariant & variance-dominated; `1/std` `l_pers` is sign-symmetric (`~30-40%` fold flips -> `s=303 G=0.24`); in-sample `CalSlope` + `/4.0` mismatch. | Differentiable 64-bin **CRPS** (`sum_b Δc_b (F_b - 1[y≤c_b])^2`), prior-centered excess-risk Group-DRO (`L_k - L_k^prior`), delete `1/std` `l_pers`, strictly purged OOF Empirical-Bayes calibration + single composite `H_eff`. | Eliminates sign-flip collapse, halves seed std (`±0.164 -> ±0.07`), `+0.10..+0.20` Dev ExSh across all regimes. | `~3.5 min` GPU (1 seed, Dev `2022–2025`) |
| **2** | **5m/15m Realized Beta + True Beta-Adjusted `r_1d_idio` + Soft Low-Rank PCA-$K$ Covariance QP** | Lagged 60d daily beta shrunk 30% to `1.0`; unadjusted `r_1d_idio`; diagonal QP (`M=2`, 48 steepest-ascent steps) ignores sector/factor covariance. | Causal 20–40d 15m realized `beta_5m` (`<= 5%` shrinkage); soft Markowitz factor risk $\Sigma_d = B_d \Omega_d B_d^\top + D_d$ (`K=6..10` PCA eigenvalues) via exact `(2+K)×(2+K)` Newton/Cholesky dual QP (`< 1 μs`). | Eliminates `+0.25..+0.28` beta leakage (`|Beta| < 0.04`), cuts factor-crash MaxDD `30–50%`, `+0.10..+0.20` Dev ExSh. | `< 30s` CPU on frozen panels; `~3.5 min` GPU retrain |
| **3** | **Strictly PIT SEC EDGAR Fundamentals + Filing-Event Modality in `MacroDailyNet`** | `MacroDailyNet` (`N_MODEL_IN = 16`) is 100% blind to the 16 PIT SEC ratios already loaded in `eval_truth.rs:798–871`. | Drop redundant `x[..,7]` ramp, append 16 PIT SEC ratios + `has_fund_mask` (`32` ch, RDNA4 BF16-aligned), add modality dropout (`p=0.15`). | Orthogonal value/quality + PEAD + leverage/accruals risk across value/momentum rotations; `+0.15..+0.25` Dev ExSh. | `~4 min` GPU per arm (2×2 `Daily/5m × ±SEC`) |
| **4** | **Strictly Causal Axial Cross-Stock Attention in `MacroDailyNet`** | Batches are already day-aligned `[K, S, L, C]` (`ntp_mtp.rs:1655–1754`), yet `MacroDailyNet` flattens `K*S` with zero cross-stock interaction. | Add causal-in-time `M=16` Latent-Factor Bottleneck + QK-Norm Cross-Stock Attention (`[K*L, S, D]`, masked by `active[d, j]`, optional PIT 2-digit SIC pairwise bias); day-aligned inference (`B ≈ 500`). | Endogenous peer-relative valuation/momentum, industry-neutral surprise, crowding detection; `+0.15..+0.30` Dev ExSh. | `~5–6 min` GPU (1 seed, Dev `2022–2025`) |
| **5** | **Fix L1→L2 Bottleneck: `t=6..77` Fix, Signed/Skew 5m Tokens, LOYO Cross-Fitting, 2-Scale Multi-Day L1 Context** | `0..77` window bug mixes overnight + intraday; unsigned surprise discards direction; in-sample L1 forced dropping `mu_1d/5d`; 1-day `L=78` L1 context. | Fix `6..77`, separate overnight gap vs signed intraday innovation & 64-bin downside semi-var/skew; Leave-One-Year-Out cross-fitting of `Bar5mNet` (`~60s`) to safely expose OOS `mu_1d/5d` + `d=8` latent; 2-scale 3-day L1 context (`52×15m + 72×5m = 124`). | Amplifies proven 5m edge (`+0.237` Dev / `+0.214` 2026 over DailyOnly); `+0.08..+0.15` Dev ExSh. | `~3.5–6 min` GPU (1 seed, Dev `2022–2025`) |
| **6** | **Exact Multi-Horizon GP-2013 Liquidity-Aware Allocation + `$0.50` Ticket Physics (+ Future Policy Frontier)** | Single `h_eff_avg` treats 5d & 120d identically across mega/mid-caps; QP ignores discrete `$0.50` IBKR min ticket on tiny drift trades. | Exact GP attenuation $w_{j,h} = 1 / (1 + (1 - \rho_{1,h})\tau_j)$ where $\tau_j \propto c_{1,j}/(\gamma\sigma_j^2)$ + exact post-QP `$0.50` marginal-utility filter. *(Later: differentiable state-conditioned policy $\pi_\theta$ on exact `eval_truth` wealth.)* | Cuts `TO/d` & trade costs `20–35%`, `+0.06..+0.12` on `2×/3×` cost-stress Sharpe. | `< 30s` CPU on frozen Dev panels |
| **7** | **Strictly Proper `QLIKE` Vol Loss + Distributional Tail Variance + Expanded `2021–2025` Dev Protocol** | Symmetric Huber on `log_rv` under-forecasts crash variance (Jensen's inequality); discards 64-bin variance `vv`; `±0.7` arbitrary vol clamp; 4-yr Dev SE `±0.43`. | Patton's strictly proper `QLIKE` ($\exp(2\delta) - 2\delta - 1$) + distributional downside variance in $D_d$; expand pre-2026 Dev to `2021–2025` (`~1,255d`, includes 2021 meme/value momentum crash while keeping `2026` locked). | Lower crash MaxDD, tighter Dev SE (`±0.43 -> ±0.38`), pre-2026 momentum-crash stress test. | `~4 min` GPU (1 seed, Dev `2021–2025`) |

---

## 3. Anti-P-Hacking & `2026` Holdout Integrity Protocol

1. **Hard-Lock `2026` During All Development**: Every Rank 1–7 ablation MUST run strictly on pre-2026 Dev (`2022–2025` or `2021–2025`), NEVER passing `--unlock-2026`.
2. **Zero Post-Hoc Factor Weighting**: Never tune a manual price-vs-SEC blend; feed raw PIT SEC ratios into the same proper-scoring-rule generative model.
3. **1-Seed Dev + Faithful `DSR(M)` Accounting**: Run 1 seed per ablation during Dev, incrementing cumulative trials `M = 31 + k`. Run 5-seed validation (`101..505`, `mean ± std`, zero ensembling) only on the single frozen `vNext` candidate.
4. **Honest Labeling**: Because `2026` has been evaluated once on `v10`, any eventual `vNext` check on `2026` must be explicitly labeled **Secondary Post-Diagnostic Validation (not virgin holdout)**, reserving **2027+ forward data** as the only truly untouched future holdout.

## 4. Recommended Execution Order
1. **Zero-retrain CPU diagnostic (`< 1 min`)**: Rank 2A (`beta_5m` + soft PCA-$K$ Newton QP) + Rank 6A (GP-2013 liquidity attenuation + `$0.50` ticket filter) on frozen `v10` Dev `2022–2025` panels.
2. **Core generative/risk fix (`~4 min` GPU, 1 seed)**: Rank 1 (`CRPS` + excess-risk DRO + delete `l_pers` + purged OOF calibration) + Rank 2B (true `beta_5m`-adjusted `r_1d_idio`) + Rank 7 (`QLIKE` + drop `x[..,7]` ramp).
3. **Modality & Architecture Leap (`~5–6 min` GPU each, 1 seed)**: Rank 3 (PIT SEC fundamentals + modality dropout) → Rank 4 (Causal Axial Cross-Stock Attention) → Rank 5 (L1 `t=6..77` fix + signed/skew tokens + LOYO cross-fitting + 2-scale multi-day L1 context).
4. **Final Freeze & 5-Seed Audit**: Verify all unit tests, freeze `vNext`, and report 5-seed single-model `mean ± std` + faithful `DSR(M)`.
