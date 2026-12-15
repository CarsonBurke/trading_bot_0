//! Bilevel Out-of-Fold End-to-End Decision-Focused Neural Portfolio Engine (`swing_e2e`).
//!
//! Eliminates ALL hand-coded portfolio rules and post-hoc patches (`sec_rank_gauss`, forced
//! 0% sector neutrality, 108-config OOF grid search, hardcoded `z_cut`/`rebal_every`/`lambda`/
//! `borrow_mult`, hardcoded trailing 20d vol rule, and hardcoded `VM-SPY` patch).
//!
//! Architecture (`swing_e2e_v10` — Heterogeneous 2-Family Deep Ensemble + Instant Realized-HAR QLIKE
//! Macro Risk Engine + Differentiable Forward-Vol-Targeted Bayesian Portfolio Head):
//!   - **Stage 1 (Heterogeneous 2-Family Deep Ensemble)**:
//!     Combines two genuinely low-correlation (`r = +0.32` OOS) model families trained strictly on
//!     pre-cal `train_days` (`92d` purge before `cal_days`) and checkpointed purely on OOF `cal_days` ICIR:
//!       * Family A (`M_a` members): Semiparametric Closed-Form CS-Ridge Prior + Residual `DenseAxialNet`
//!         (`mu = ridge_prior + 0.35 * deep_mu`, step-0 Ridge Anchor protected),
//!       * Family B (`M_b` members): Unanchored Pure Deep `DenseAxialNet` (learns regime-conditioned
//!         nonlinear axial temporal + cross-stock latent factor patterns unconstrained by linear Ridge!).
//!     Outputs BOTH family forecasts `(mu_a, mu_b)`, cross-family epistemic std `mu_std`, and QLIKE `pred_log_rv`.
//!   - **Stage 2A (Instant Realized-HAR Pure-QLIKE `MacroRiskNet`, 13 params)**:
//!     Convex softmax anchor over strictly causal multi-scale realized volatility
//!     `[ln_rv5, ln_rv20, ln_rv60, ln_dv20]` (NO hyper-reactive 1-day VIX panic whipsaw!) plus a
//!     strongly L2-regularized bounded cross-asset stress residual, trained strictly by Patton's
//!     proper QLIKE loss on forward 20d SPY realized volatility across ALL `macro_train_days`.
//!   - **Stage 2B (Differentiable Forward-Vol-Targeted Bayesian `NeuralPortfolioHead`, ~36 params)**:
//!     Trained strictly on 100% OOF `cal_days` forecasts + full multi-year `macro_train_days` Kelly calibration:
//!       1. Learned precision-weighted blend `w_fam` between Family A & Family B at the SIGNAL LEVEL
//!          (conflicting bets cancel BEFORE trading!), multi-horizon blend `hw[6]`, Bayesian epistemic
//!          uncertainty shrinkage `1 / (1 + c_unc * mu_std)`, and Markowitz forward-vol scaling,
//!       2. Outlier-safe `tanh`-Winsorized linear-tail `softplus` asymmetric Long/Short conviction,
//!          soft within-sector neutrality (`gamma_sec in [0.85, 1.0]`), and differentiable Barroso-style
//!          forward-vol stock-book risk targeting (`g_eff_t` up to `max_stock_gross`),
//!       3. Strictly sign-symmetric swing-horizon Proximal L1 execution (`alpha_stock in [0.02, 0.14]`)
//!          with exact per-step differentiable `L_t == S_t` re-projection (zero drift, zero ghost trades,
//!          `0.4*1x + 0.6*3x` trade-cost robustness, exact `1x` real IBKR borrow),
//!       4. Instant Moreira-Muir / Merton-Kelly dynamic equity beta `b0 * (0.16 / pred_sig)^p` (`p in [0.80, 1.25]`,
//!          fast SPY execution `alpha_spy in [0.65, 1.00]`) calibrated across ALL multi-year `macro_train_days`.

use anyhow::{bail, Result};
use clap::Args;
use rand::Rng;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use super::dataset::{N_HORIZONS_5M, SECTOR_ETFS};
use super::dense_axial::{
    hw_block_smoothness_loss, hw_qlike_vol_loss, seg_cs_icir_loss, seg_within_sector_icir_loss,
    set_sdpa_backends, utc_year_start_ms, DenseAxialConfig, DenseAxialNet,
};
use super::mmap_store::MmapIntraday5m;
use super::mpc::base_half_spread;
use super::swing_hybrid::{
    diff_swing_net_sharpe_loss, eval_swing_ic, extract_daily_swing_panel, run_swing_ridge_fold,
    DailySwingPanel, LOSS_HW_SWING, SWING_LABELS,
};
use crate::torch::optim::muon::{Muon, MuonConfig, Orthogonalizer, StepKind};

#[derive(Clone, Debug, Args)]
pub struct SwingE2eArgs {
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("intraday_5m_native_N512.cache"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value = "swing_e2e_v18")]
    pub run: String,
    /// Optional frozen Stage-1 backbone run name (skips Stage-1 retraining; trains Stage 2A & 2B fresh!)
    #[arg(long)]
    pub backbone_run: Option<String>,
    #[arg(long, default_value_t = 96)]
    pub seg_len: i64,
    #[arg(long, default_value_t = 24)]
    pub warmup_bars: i64,
    #[arg(long, default_value_t = 4)]
    pub n_seq: i64,
    #[arg(long, default_value_t = 128)]
    pub d_model: i64,
    #[arg(long, default_value_t = 2)]
    pub n_heads: i64,
    #[arg(long, default_value_t = 2)]
    pub n_layers: usize,
    #[arg(long, default_value_t = 16)]
    pub n_latent_factors: i64,
    #[arg(long, default_value_t = 0.45)]
    pub dropout: f64,
    /// Number of independent seeds PER model family (total = `2 * n_ensemble`, default `2` -> 2 Ridge-Res + 2 Pure-Deep!)
    #[arg(long, default_value_t = 2)]
    pub n_ensemble: usize,
    /// Stage 1 backbone max steps per ensemble member (early-stopped purely on OOF cal ICIR)
    #[arg(long, default_value_t = 280)]
    pub steps: usize,
    #[arg(long, default_value_t = 40)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 4)]
    pub patience: usize,
    /// Stage 2B OOF policy optimization steps (~3s/year!)
    #[arg(long, default_value_t = 120)]
    pub policy_steps: usize,
    #[arg(long, default_value_t = 2.0e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 1.0e-3)]
    pub muon_lr: f64,
    #[arg(long, default_value_t = 1.2e-2)]
    pub policy_lr: f64,
    #[arg(long, default_value_t = 0.45)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.08)]
    pub feat_noise: f64,
    #[arg(long, default_value_t = 0.20)]
    pub feat_drop: f64,
    /// Purged OOF calibration window length in calendar days (`455` ~= 250 trading days + 92d purge)
    #[arg(long, default_value_t = 455)]
    pub cal_cal_days: i64,
    /// Fractional-Kelly risk aversion gamma (`E[log(1+r)] - 0.5*gamma*Var(r)`)
    #[arg(long, default_value_t = 2.1)]
    pub kelly_gamma: f64,
    /// Left-tail CVaR(5%) crash penalty weight
    #[arg(long, default_value_t = 0.28)]
    pub cvar_weight: f64,
    /// Sortino efficiency bonus weight
    #[arg(long, default_value_t = 0.30)]
    pub sortino_weight: f64,
    /// Hedged Beta=0 stock-alpha book gross budget (`3.20` = 1.60L / 1.60S, <50% of IBKR Portfolio Margin!)
    #[arg(long, default_value_t = 3.20)]
    pub max_stock_gross: f64,
    /// Smooth single-stock broker concentration cap (`0.05` = 5% of equity)
    #[arg(long, default_value_t = 0.05)]
    pub max_single_w: f64,
    /// Load all 8 external macro indices/ETFs (`VIX, TLT, SHY, HYG, LQD, GLD, USO, UUP`)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub ext_macro: bool,
    #[arg(long, default_value_t = 20261221)]
    pub seed: i64,
    #[arg(long, default_value = "2022,2023,2024,2025,2026")]
    pub years: String,
    #[arg(long, default_value_t = false)]
    pub eval_only: bool,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long)]
    pub export_trades: Option<PathBuf>,
}

fn linear_init(path: nn::Path, inp: i64, out: i64, zero_w: bool, bias_init: Option<f64>) -> nn::Linear {
    let mut cfg = nn::LinearConfig {
        bias: bias_init.is_some(),
        ..Default::default()
    };
    if zero_w {
        cfg.ws_init = nn::Init::Const(0.0);
    }
    if let Some(b) = bias_init {
        cfg.bs_init = Some(nn::Init::Const(b));
    }
    nn::linear(path, inp, out, cfg)
}

/// Exact differentiable `L_t == S_t` dollar-neutral projection that preserves exact proximal zeros!
#[inline]
fn project_exact_dollar_neutral(w_raw: &Tensor) -> Tensor {
    let pos = w_raw.relu();
    let neg = w_raw.neg().relu();
    let lg = pos.sum_dim_intlist(-1, true, Kind::Float);
    let sg = neg.sum_dim_intlist(-1, true, Kind::Float);
    let half_g = (&lg + &sg) * 0.5;
    &pos * (&half_g / lg.clamp_min(1e-6)) - &neg * (&half_g / sg.clamp_min(1e-6))
}

/// Output of `NeuralPortfolioHead` at every day `t in 0..L` (100% causal).
pub struct NeuralPolicyOut {
    pub w_aim_stock: Tensor,        // [B, L, N] f32 (exact L == S dollar-neutral stock alpha book)
    pub w_aim_spy: Tensor,          // [B, L] f32 (`target_beta - stock_beta`)
    pub target_beta: Tensor,        // [B, L] f32 (Moreira-Muir / Merton-Kelly equity beta)
    pub pred_spy_lvol: Tensor,      // [B, L] f32 (predicted forward 20d SPY realized log volatility)
    pub alpha_stock: Tensor,        // [B, L, N] f32 in [0.015, 0.12], strictly sign-symmetric
    pub delta_stock: Tensor,        // [B, L, N] f32 in [0, 0.0060], strictly sign-symmetric
    pub alpha_spy: Tensor,          // [B, L] f32 in [0.65, 1.00] (instant low-cost SPY scaling!)
    pub sigma_alpha_target: Tensor, // [1] f32 learned Barroso target ann vol for stock-alpha book in [0.06, 0.14]
}

/// Principled Realized-HAR Pure-QLIKE Forward Volatility Model (`MacroRiskNet`, 13 params).
/// Uses ONLY smooth realized HAR volatility scales `[ln_rv5, ln_rv20, ln_rv60, ln_dv20]` in its
/// convex anchor (eliminating 1-day VIX panic whipsaw!) + a tiny bounded cross-asset stress residual.
pub struct MacroRiskNet {
    theta_har: Tensor,      // [4] softmax over [ln_rv5, ln_rv20, ln_rv60, ln_dv20]
    bias: Tensor,           // [1] log-vol calibration offset
    stress_lin: nn::Linear, // [8 -> 1] zero-init strongly L2-regularized stress residual
}

impl MacroRiskNet {
    pub const N_HAR: i64 = 4;
    pub const N_STRESS: i64 = 8;

    pub fn new(path: &nn::Path) -> Self {
        let dev = path.device();
        let theta_har = path.var("theta_har", &[Self::N_HAR], nn::Init::Const(0.0));
        tch::no_grad(|| {
            // Balanced realized HAR prior centered on 20d realized vol
            let init_w = Tensor::from_slice(&[-0.4f32, 0.8, 0.1, 0.2]).to_device(dev);
            let mut th = theta_har.shallow_clone();
            let _ = th.copy_(&init_w);
        });
        Self {
            theta_har,
            bias: path.var("bias", &[1], nn::Init::Const(0.0)),
            stress_lin: linear_init(path / "stress_lin", Self::N_STRESS, 1, true, None),
        }
    }

    /// Returns `pred_spy_lvol [B, L]` strictly causally (pointwise in `t`, zero lookahead!).
    pub fn forward(&self, har_4: &Tensor, stress_8: &Tensor) -> Tensor {
        let w_har = self.theta_har.softmax(0, Kind::Float); // [4] >= 0, sum == 1
        let har_anchor = (har_4 * w_har).sum_dim_intlist(-1, false, Kind::Float);
        let stress_res = stress_8.apply(&self.stress_lin).squeeze_dim(-1).tanh() * 0.12;
        (har_anchor + &self.bias + stress_res).clamp(-2.8, -0.2)
    }

    pub fn har_weights(&self) -> Vec<f64> {
        let _g = tch::no_grad_guard();
        Vec::try_from(self.theta_har.softmax(0, Kind::Float).to_device(Device::Cpu))
            .unwrap_or_else(|_| vec![0.25; 4])
    }
}

/// Lean, Forward-Vol-Targeted, Heterogeneous-Ensemble Bayesian Portfolio Head (~36 params!).
pub struct NeuralPortfolioHead {
    max_stock_gross: f64,
    max_single_w: f64,
    // Heterogeneous signal-level blend + horizon & sector neutrality
    theta_fam: Tensor,       // [1] blend weight in [0.25, 0.75] on Family A vs Family B (unbiased 50/50 prior!)
    theta_h: Tensor,         // [6] learned multi-horizon blend
    theta_rho_sec: Tensor,   // [1] learned within-sector vs cross-sector blend
    theta_sec_proj: Tensor,  // [1] learned soft sector-neutrality strength in [0.85, 1.0]
    theta_unc: Tensor,       // [1] learned Bayesian cross-family epistemic uncertainty shrinkage
    theta_vol_mix: Tensor,   // [1] learned pred_log_rv vs trailing sigma blend
    theta_vol_pow: Tensor,   // [1] learned stock-level Markowitz vol scaling in [0.0, 0.65]
    // Outlier-safe asymmetric conviction & differentiable Barroso stock-book vol targeting
    theta_tau_l: Tensor,     // [1] learned Long entry hurdle
    theta_tau_s: Tensor,     // [1] learned Short entry hurdle
    theta_sharp_l: Tensor,   // [1] learned Long tail sharpness
    theta_sharp_s: Tensor,   // [1] learned Short tail sharpness
    theta_g_stock: Tensor,   // [1] learned baseline Stock-Alpha book gross scale
    theta_vt_pow: Tensor,    // [1] learned Barroso target ann vol for stock-alpha book in [0.06, 0.14]
    // Instant Moreira-Muir / Merton-Kelly dynamic equity beta (calibrated on ALL multi-year macro history!)
    theta_b0_kelly: Tensor,  // [1] calm-16%-vol target beta in [0.55, 1.15] (~0.75..0.85 equilibrium!)
    theta_p_kelly: Tensor,   // [1] inverse-vol exponent in [0.80, 1.25] (Moreira-Muir p=1.0 prior!)
    // Strictly sign-symmetric linear swing-horizon execution head (18 params + 1 fast SPY speed!)
    alpha_stock_lin: nn::Linear, // [8 -> 1]
    delta_stock_lin: nn::Linear, // [8 -> 1]
    theta_alpha_spy: Tensor,     // [1] in [0.65, 1.00] (no 5-day lag!)
}

impl NeuralPortfolioHead {
    pub const N_ECON: i64 = 5;

    pub fn new(
        path: &nn::Path,
        max_stock_gross: f64,
        max_single_w: f64,
    ) -> Self {
        let dev = path.device();
        let theta_h = path.var("theta_h", &[6], nn::Init::Const(0.0));
        tch::no_grad(|| {
            let init_h = Tensor::from_slice(&[-1.0f32, -0.2, 0.2, 0.4, 0.5, 0.5]).to_device(dev);
            let mut th = theta_h.shallow_clone();
            let _ = th.copy_(&init_h);
        });
        let exec_in_dim = Self::N_ECON + 3; // unsigned [econ(5), |score_rob|, lrv_blend, |w_aim|] = 8
        Self {
            max_stock_gross,
            max_single_w,
            theta_fam: path.var("theta_fam", &[1], nn::Init::Const(0.7)),           // ~0.65 Family A / 0.35 Family B prior
            theta_h,
            theta_rho_sec: path.var("theta_rho_sec", &[1], nn::Init::Const(1.6)),   // ~0.83 within-sector start
            theta_sec_proj: path.var("theta_sec_proj", &[1], nn::Init::Const(1.5)), // ~0.97 soft sector balance
            theta_unc: path.var("theta_unc", &[1], nn::Init::Const(-0.8)),          // ~0.37 Bayesian shrinkage
            theta_vol_mix: path.var("theta_vol_mix", &[1], nn::Init::Const(0.2)),   // ~55% pred_log_rv
            theta_vol_pow: path.var("theta_vol_pow", &[1], nn::Init::Const(-0.8)),  // ~0.20 gentle Markowitz scaling
            theta_tau_l: path.var("theta_tau_l", &[1], nn::Init::Const(-0.4)),      // ~0.51 sigma long hurdle
            theta_tau_s: path.var("theta_tau_s", &[1], nn::Init::Const(-0.2)),      // ~0.60 sigma short hurdle
            theta_sharp_l: path.var("theta_sharp_l", &[1], nn::Init::Const(0.0)),
            theta_sharp_s: path.var("theta_sharp_s", &[1], nn::Init::Const(0.2)),
            theta_g_stock: path.var("theta_g_stock", &[1], nn::Init::Const(0.4)),   // ~2.55x base gross
            theta_vt_pow: path.var("theta_vt_pow", &[1], nn::Init::Const(0.2)),     // ~11.9% target realized alpha vol
            // Moreira-Muir prior: b0 in [0.55, 1.15], init ~0.83 at 16% vol (~13.3% calm target vol), p ~ 1.00!
            theta_b0_kelly: path.var("theta_b0_kelly", &[1], nn::Init::Const(-0.1)),
            theta_p_kelly: path.var("theta_p_kelly", &[1], nn::Init::Const(-0.2)),
            // Sign-symmetric swing-horizon execution: live-gradient init (`alpha` ~0.04, `delta` ~0.0015)
            alpha_stock_lin: linear_init(path / "alpha_stock_lin", exec_in_dim, 1, true, Some(-1.2)),
            delta_stock_lin: linear_init(path / "delta_stock_lin", exec_in_dim, 1, true, Some(-0.4)),
            theta_alpha_spy: path.var("theta_alpha_spy", &[1], nn::Init::Const(1.2)), // ~0.92 fast SPY response!
        }
    }

    /// Exact Moreira-Muir / Merton-Kelly Realized-HAR Dynamic Equity Beta (zero lag, zero VIX whipsaw!).
    pub fn target_beta_from_vol(&self, pred_spy_lvol: &Tensor) -> Tensor {
        let pred_sig = pred_spy_lvol.detach().exp().clamp(0.06, 0.80);
        let b0 = self.theta_b0_kelly.sigmoid() * 0.60 + 0.55; // [0.55, 1.15] at 16% vol (~8.8%..18.4% target vol)
        let pk = self.theta_p_kelly.sigmoid() * 0.45 + 0.80;  // [0.80, 1.25] smooth Moreira-Muir exponent
        (&b0 * (pred_sig.reciprocal() * 0.16).pow(&pk)).clamp(0.25, 1.45)
    }

    pub fn diagnostics(&self) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, Vec<f64>) {
        let _g = tch::no_grad_guard();
        let w_fam = f64::try_from(self.theta_fam.sigmoid().squeeze() * 0.60 + 0.25).unwrap_or(0.65);
        let rho = f64::try_from(self.theta_rho_sec.sigmoid().squeeze()).unwrap_or(0.5);
        let sproj = f64::try_from(self.theta_sec_proj.sigmoid().squeeze() * 0.15 + 0.85).unwrap_or(0.97);
        let vpow = f64::try_from(self.theta_vol_pow.sigmoid().squeeze() * 0.65).unwrap_or(0.20);
        let sig_at = f64::try_from(self.theta_vt_pow.sigmoid().squeeze() * 0.09 + 0.07).unwrap_or(0.12);
        let tau_l = f64::try_from(self.theta_tau_l.softplus().squeeze().clamp(0.05, 1.8)).unwrap_or(0.5);
        let tau_s = f64::try_from(self.theta_tau_s.softplus().squeeze().clamp(0.05, 1.8)).unwrap_or(0.6);
        let g_st = f64::try_from(self.theta_g_stock.sigmoid().squeeze() * (self.max_stock_gross - 1.60) + 1.60).unwrap_or(2.5);
        let b0 = f64::try_from(self.theta_b0_kelly.sigmoid().squeeze() * 0.60 + 0.55).unwrap_or(0.79);
        let pk = f64::try_from(self.theta_p_kelly.sigmoid().squeeze() * 0.45 + 0.80).unwrap_or(1.00);
        let hw: Vec<f64> = Vec::try_from(self.theta_h.softmax(0, Kind::Float).to_device(Device::Cpu))
            .unwrap_or_else(|_| vec![0.167; 6]);
        (w_fam, rho, sproj, vpow, sig_at, tau_l, tau_s, g_st, b0, pk, hw)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        mu_a: &Tensor,          // [B, L, N, 6+] f32 (Family A: Semiparametric CS-Ridge Residual Ensemble)
        mu_b: &Tensor,          // [B, L, N, 6+] f32 (Family B: Unanchored Pure Deep DenseAxialNet Ensemble)
        mu_std: &Tensor,        // [B, L, N, 6+] f32 (Full ensemble epistemic std >= 0)
        pred_log_rv: &Tensor,   // [B, L, N, 6+] f32 (QLIKE forward stock log-vol)
        econ: &Tensor,          // [B, L, N, 5] f32
        beta: &Tensor,          // [B, L, N] f32
        sec_onehot: &Tensor,    // [1, 1, N, S] f32
        pred_spy_lvol: &Tensor, // [B, L] f32 (from Realized-HAR Pure-QLIKE MacroRiskNet, DETACHED!)
        liq_mask: &Tensor,      // [B, L, N] bool
        train: bool,
    ) -> NeuralPolicyOut {
        let sz = mu_a.size();
        let (b, l, n) = (sz[0], sz[1], sz[2]);
        let bl = b * l;

        let liq_f = liq_mask.to_kind(Kind::Float).reshape([bl, n, 1]);
        let liq_2d = liq_f.squeeze_dim(-1);
        let n_liq = liq_f.sum_dim_intlist(1, true, Kind::Float).clamp_min(1.0);
        let n_liq_2d = n_liq.squeeze_dim(-1);

        let oh = sec_onehot.reshape([1, n, -1]).expand([bl, n, -1], false);
        let oh_m = &oh * &liq_f;
        let oh_t = oh_m.transpose(1, 2);
        let s_cnt = oh_m.sum_dim_intlist(1, false, Kind::Float).clamp_min(1.0).unsqueeze(-1);

        // Normalize each heterogeneous family cleanly BEFORE signal-level blending!
        let norm_family = |raw: &Tensor| -> (Tensor, Tensor, Tensor) {
            let m6 = raw.narrow(-1, 0, 6).reshape([bl, n, 6]) * &liq_f;
            let cm = m6.sum_dim_intlist(1, true, Kind::Float) / &n_liq;
            let cc = (&m6 - &cm) * &liq_f;
            let cs = (cc.square().sum_dim_intlist(1, true, Kind::Float) / &n_liq + 1e-5).sqrt();
            let z_cs = (&cc / &cs).clamp(-4.0, 4.0) * &liq_f;

            let sm = oh_t.bmm(&m6) / &s_cnt;
            let sc = (&m6 - oh_m.bmm(&sm)) * &liq_f;
            let sv = oh_t.bmm(&sc.square()) / &s_cnt;
            let ss = (sv + 1e-5).sqrt();
            let z_sec = (&sc / oh_m.bmm(&ss).clamp_min(1e-3)).clamp(-4.0, 4.0) * &liq_f;
            (z_sec, z_cs, cs)
        };
        let (za_sec, za_cs, cs_a) = norm_family(mu_a);
        let (zb_sec, zb_cs, _cs_b) = norm_family(mu_b);

        // Signal-level heterogeneous family blend (`w_fam in [0.25, 0.85]`): conflicting signals cancel BEFORE trading!
        let w_fam = self.theta_fam.sigmoid() * 0.60 + 0.25;
        let one_m_wf = &w_fam * (-1.0) + 1.0;
        let mu_sec_z = &za_sec * &w_fam + &zb_sec * &one_m_wf;
        let mu_cs_z = &za_cs * &w_fam + &zb_cs * &one_m_wf;

        let hw = self.theta_h.softmax(0, Kind::Float).reshape([1, 1, 6]);
        let rho_sec = self.theta_rho_sec.sigmoid();
        let base_sec = (&mu_sec_z * &hw).sum_dim_intlist(-1, false, Kind::Float);
        let base_cs = (&mu_cs_z * &hw).sum_dim_intlist(-1, false, Kind::Float);
        let mut score = (&base_sec * &rho_sec + &base_cs * (&rho_sec * (-1.0) + 1.0)) * &liq_2d;

        // Cross-family + within-family Bayesian epistemic precision weighting!
        let std6 = mu_std.narrow(-1, 0, 6).reshape([bl, n, 6]).clamp_min(0.0) * &liq_f;
        let fam_disagree = (&za_sec - &zb_sec).abs();
        let std_rel = ((&std6 / (&cs_a + 1e-4)) + fam_disagree * 0.35).clamp(0.0, 3.0);
        let unc_blend = (&std_rel * &hw).sum_dim_intlist(-1, false, Kind::Float) * &liq_2d;
        let c_unc = self.theta_unc.softplus().clamp(0.0, 1.5);
        let unc_scale = (unc_blend * c_unc + 1.0).reciprocal();
        score = &score * unc_scale * &liq_2d;
        if train {
            score = &score + Tensor::randn_like(&score) * 0.08 * &liq_2d;
        }

        // Gentle Markowitz forward-vol scaling (`vpow in [0, 0.65]`, uses QLIKE `pred_log_rv`!)
        let econ_bl = econ.reshape([bl, n, Self::N_ECON]);
        let lrv6 = pred_log_rv.narrow(-1, 0, 6).reshape([bl, n, 6]) * &liq_f;
        let lrv_blend = (&lrv6 * &hw).sum_dim_intlist(-1, false, Kind::Float);
        let log_sig_tr = econ_bl.select(-1, 3);
        let vmix = self.theta_vol_mix.sigmoid();
        let vol_comb = &lrv_blend * &vmix + &log_sig_tr * (&vmix * (-1.0) + 1.0);
        let vpow = self.theta_vol_pow.sigmoid() * 0.65;
        let vol_scale = (vol_comb.neg() * vpow).clamp(-0.9, 0.9).exp();
        let score_adj = &score * vol_scale * &liq_2d;

        // Outlier-Safe Sparse-Continuous Asymmetric Conviction (`tanh` Winsorized linear-tail `softplus`!)
        let score_rob = (&score_adj / 2.5).tanh() * 2.5;
        let tau_l = self.theta_tau_l.softplus().clamp(0.05, 1.8);
        let tau_s = self.theta_tau_s.softplus().clamp(0.05, 1.8);
        let sharp_l = self.theta_sharp_l.softplus().clamp(0.8, 4.0) + 1.5;
        let sharp_s = self.theta_sharp_s.softplus().clamp(0.8, 4.0) + 1.5;
        let raw_long = ((&score_rob - &tau_l) * &sharp_l).softplus() / &sharp_l * &liq_2d;
        let raw_short = ((score_rob.neg() - &tau_s) * &sharp_s).softplus() / &sharp_s * &liq_2d;

        let p_long = &raw_long / (raw_long.sum_dim_intlist(1, true, Kind::Float) + 1e-5);
        let p_short = &raw_short / (raw_short.sum_dim_intlist(1, true, Kind::Float) + 1e-5);
        let w_ls = (&p_long - &p_short) * &liq_2d;

        // Differentiable soft within-sector risk projection (`gamma_sec in [0.85, 1.0]`)
        let gamma_sec = self.theta_sec_proj.sigmoid() * 0.15 + 0.85;
        let w_ls_3d = w_ls.unsqueeze(-1);
        let sec_w_mean = oh_t.bmm(&w_ls_3d) / &s_cnt;
        let w_sec_adj = (&w_ls_3d - oh_m.bmm(&sec_w_mean) * gamma_sec).squeeze_dim(-1) * &liq_2d;

        // Exact smooth projection onto {sum(w) == 0, ||w||_inf <= max_single_w, ||w||_1 <= g_st}
        // (Dynamic correlation-aware Barroso vol targeting is applied causally in the rollout via `sigma_alpha_target`!)
        let w_unit = &w_sec_adj / (w_sec_adj.abs().sum_dim_intlist(1, true, Kind::Float) + 1e-4);
        let g_st = self.theta_g_stock.sigmoid() * (self.max_stock_gross - 1.60) + 1.60;
        let max_feas_g = &n_liq_2d * (self.max_single_w * 0.50);
        let g_st_eff = g_st.minimum(&max_feas_g);

        let cap_pre = self.max_single_w * 0.85;
        let w_pre = &w_unit * &g_st_eff;
        let w_cap = (w_pre / cap_pre).tanh() * cap_pre * &liq_2d;
        let w_bal = (&w_cap - w_cap.sum_dim_intlist(1, true, Kind::Float) / &n_liq_2d) * &liq_2d;
        let s_gross = &g_st_eff / (w_bal.abs().sum_dim_intlist(1, true, Kind::Float) + 1e-4);
        let s_cap = (self.max_single_w * 0.9999) / w_bal.abs().amax(1, true).clamp_min(1e-6);
        let w_aim_stock_bl = (&w_bal * s_gross.minimum(&s_cap)) * &liq_2d;

        // Instant Moreira-Muir / Merton-Kelly dynamic equity beta strictly from DETACHED Realized-HAR QLIKE vol!
        let target_beta_bl = self.target_beta_from_vol(&pred_spy_lvol.reshape([bl]));

        let beta_bl = beta.reshape([bl, n]);
        let stock_beta = (&w_aim_stock_bl * &beta_bl).sum_dim_intlist(1, false, Kind::Float);
        let w_aim_spy_bl = (&target_beta_bl - stock_beta).clamp(-1.5, 1.8);

        // STRICTLY SIGN-SYMMETRIC swing-horizon execution layer: sees ONLY unsigned magnitudes!
        let exec_in = Tensor::cat(
            &[
                &econ_bl,
                &score_rob.abs().unsqueeze(-1),
                &lrv_blend.unsqueeze(-1),
                &w_aim_stock_bl.abs().unsqueeze(-1),
            ],
            -1,
        );
        let alpha_stock_bl = exec_in.apply(&self.alpha_stock_lin).squeeze_dim(-1).sigmoid() * 0.105 + 0.015;
        let delta_stock_bl = exec_in.apply(&self.delta_stock_lin).squeeze_dim(-1).softplus().clamp_max(2.0) * 0.0030;
        let alpha_spy_val = self.theta_alpha_spy.sigmoid() * 0.35 + 0.65; // [0.65, 1.00] fast SPY vol-targeting!
        let alpha_spy_bl = alpha_spy_val.expand([bl], false);
        let sigma_alpha_target = self.theta_vt_pow.sigmoid() * 0.09 + 0.07; // [0.07, 0.16] learned Barroso target vol!

        NeuralPolicyOut {
            w_aim_stock: w_aim_stock_bl.reshape([b, l, n]),
            w_aim_spy: w_aim_spy_bl.reshape([b, l]),
            target_beta: target_beta_bl.reshape([b, l]),
            pred_spy_lvol: pred_spy_lvol.shallow_clone(),
            alpha_stock: alpha_stock_bl.reshape([b, l, n]),
            delta_stock: delta_stock_bl.reshape([b, l, n]),
            alpha_spy: alpha_spy_bl.reshape([b, l]),
            sigma_alpha_target,
        }
    }
}

/// Exact Differentiable Proximal L1 Rollout with True Causal Realized Alpha-Vol Targeting (Barroso & Santa-Clara 2015),
/// Per-Step Exact `L_t == S_t` Re-Projection, and IBKR Cost-Robust Wealth Loss (`0.20*1x + 0.80*3x` trade cost, `1x` borrow)!
#[allow(clippy::too_many_arguments)]
pub fn diff_e2e_wealth_loss(
    w_aim_stock: &Tensor,        // [B, T, N] f32
    target_beta: &Tensor,        // [B, T] f32
    alpha_stock: &Tensor,        // [B, T, N] f32
    delta_stock: &Tensor,        // [B, T, N] f32
    alpha_spy: &Tensor,          // [B, T] f32
    sigma_alpha_target: &Tensor, // [1] f32 learned target ann vol for stock-alpha book
    elig: &Tensor,               // [B, T, N] bool
    ret_1d: &Tensor,             // [B, T, N] f32
    spy_1d: &Tensor,             // [B, T] f32
    beta: &Tensor,               // [B, T, N] f32
    cost_rate: &Tensor,          // [B, T, N] f32
    impact_c: &Tensor,           // [B, T, N] f32
    bor_day: &Tensor,            // [B, T, N] f32
    kelly_gamma: f64,
    cvar_weight: f64,
    sortino_weight: f64,
) -> (Tensor, f64, f64) {
    let sz = w_aim_stock.size();
    let (b_sz, t_len, _n) = (sz[0], sz[1], sz[2]);
    let dev = w_aim_stock.device();
    let mf = elig.to_kind(Kind::Float);

    let mut w_list: Vec<Tensor> = Vec::with_capacity(t_len as usize);
    let mut tb_list: Vec<Tensor> = Vec::with_capacity(t_len as usize);
    let mut w_prev = project_exact_dollar_neutral(&(w_aim_stock.select(1, 0) * mf.select(1, 0)));
    let mut tb_prev = target_beta.select(1, 0);
    // Strictly causal EMA variance of the stock-alpha book's own past returns (zero daily re-scale churn!)
    let init_var = (sigma_alpha_target.detach().square() / 252.0).expand([b_sz, 1], false);
    let mut alpha_var_ema = init_var.to_device(dev);
    w_list.push(w_prev.shallow_clone());
    tb_list.push(tb_prev.shallow_clone());
    for t in 1..t_len {
        let r_prev = ret_1d.select(1, t - 1);
        let sp_prev = spy_1d.select(1, t - 1);
        let bt_prev = beta.select(1, t - 1);
        let st_b_prev = (&w_prev * &bt_prev).sum_dim_intlist(-1, false, Kind::Float);
        let r_alpha_prev = ((&w_prev * &r_prev).sum_dim_intlist(-1, false, Kind::Float) - st_b_prev * sp_prev)
            .detach()
            .unsqueeze(-1);
        alpha_var_ema = &alpha_var_ema * 0.90 + r_alpha_prev.square() * 0.10;
        let alpha_rv_t = (&alpha_var_ema * 252.0).sqrt().clamp(0.03, 0.40);
        let vt_mult_t = (sigma_alpha_target / alpha_rv_t).clamp(0.50, 1.35);

        let a_t = alpha_stock.select(1, t);
        let del_t = delta_stock.select(1, t);
        let aim_t = w_aim_stock.select(1, t) * &vt_mult_t;
        let d_t = (aim_t - &w_prev) * a_t;
        let d_abs = (d_t.square() + 1e-12).sqrt();
        let dw_t = (&d_t / &d_abs) * (d_abs - del_t).relu();
        let w_raw = (&w_prev + dw_t) * mf.select(1, t);
        let wt = project_exact_dollar_neutral(&w_raw);

        let as_t = alpha_spy.select(1, t);
        let one_m_as = &as_t * (-1.0) + 1.0;
        let tbt = &tb_prev * one_m_as + target_beta.select(1, t) * &as_t;

        w_list.push(wt.shallow_clone());
        tb_list.push(tbt.shallow_clone());
        w_prev = wt;
        tb_prev = tbt;
    }
    let w_seq = Tensor::stack(&w_list, 1);
    let tb_seq = Tensor::stack(&tb_list, 1);
    let st_beta_seq = (&w_seq * beta).sum_dim_intlist(-1, false, Kind::Float);
    let ws_seq = (&tb_seq - &st_beta_seq).clamp(-1.5, 1.8);

    let t_tr = t_len - 1;
    let w_t1 = w_seq.narrow(1, 1, t_tr);
    let w_t0 = w_seq.narrow(1, 0, t_tr);
    let ws_t1 = ws_seq.narrow(1, 1, t_tr);
    let ws_t0 = ws_seq.narrow(1, 0, t_tr);

    let dw_sq = (&w_t1 - &w_t0).square();
    let dw_abs = (&dw_sq + 1e-12).sqrt();
    let dw_p32 = (dw_sq + 1e-10).pow_tensor_scalar(0.75);

    let cr = cost_rate.narrow(1, 1, t_tr);
    let ic = impact_c.narrow(1, 1, t_tr);
    let bd = bor_day.narrow(1, 1, t_tr);
    let r1 = ret_1d.narrow(1, 1, t_tr);
    let sp = spy_1d.narrow(1, 1, t_tr);

    let gross_stock = (&w_t1 * &r1).sum_dim_intlist(-1, false, Kind::Float);
    let tr_stock = (&dw_abs * &cr + &dw_p32 * &ic).sum_dim_intlist(-1, false, Kind::Float);
    let bor_stock = (w_t1.neg().relu() * &bd).sum_dim_intlist(-1, false, Kind::Float);

    let k5 = ((t_tr as f64 * 0.05).ceil() as i64).clamp(1, t_tr);
    let kelly_util = |net_r: &Tensor| -> (Tensor, Tensor) {
        let ann_cagr = (net_r + 1.0).clamp_min(0.50).log().mean_dim(1, false, Kind::Float) * 252.0;
        let mean_r = net_r.mean_dim(1, false, Kind::Float);
        let var_r = net_r.var_dim(1, false, false) * 252.0;
        let cvar = net_r.neg().topk(k5, 1, true, false).0.mean_dim(1, false, Kind::Float) * 252.0_f64.sqrt();
        let down = net_r.neg().relu().square().mean_dim(1, false, Kind::Float).clamp_min(1e-7).sqrt();
        let sortino = (&mean_r / down * 252.0_f64.sqrt()).clamp(-6.0, 6.0);
        let u = (&ann_cagr - var_r * (0.5 * kelly_gamma) - cvar * cvar_weight).clamp(-2.0, 2.0)
            + &sortino * sortino_weight;
        (u, ann_cagr)
    };

    // Stream A: Full Unified Portfolio (`0.4*1x + 0.6*3x` trade cost, exact `1x` borrow!)
    let dw_spy = ((&ws_t1 - &ws_t0).square() + 1e-12).sqrt();
    let tr_spy = dw_spy * 1.25e-4;
    let bor_spy = ws_t1.neg().relu() * (30.0e-4 / 252.0);
    let gr_a = &gross_stock + &ws_t1 * &sp - &bor_stock - bor_spy;
    let tr_a = &tr_stock + tr_spy;
    let (util_a1, ann_cagr_a) = kelly_util(&(&gr_a - &tr_a));
    let (util_a3, _) = kelly_util(&(&gr_a - &tr_a * 3.0));
    let util_a = &util_a1 * 0.25 + &util_a3 * 0.75;

    // Stream B: Pure Beta-Neutral Stock Alpha (`Beta == 0.000`, `0.25*1x + 0.75*3x` trade cost, exact `1x` borrow!)
    let wh_seq = (-st_beta_seq).clamp(-1.5, 1.5);
    let wh_t1 = wh_seq.narrow(1, 1, t_tr);
    let wh_t0 = wh_seq.narrow(1, 0, t_tr);
    let dw_h = ((&wh_t1 - &wh_t0).square() + 1e-12).sqrt();
    let tr_h = dw_h * 1.25e-4;
    let bor_h = wh_t1.neg().relu() * (30.0e-4 / 252.0);
    let gr_b = gross_stock + wh_t1 * sp - bor_stock - bor_h;
    let tr_b = tr_stock + tr_h;
    let alpha_util = |net_r: &Tensor| -> (Tensor, Tensor) {
        let mean_b = net_r.mean_dim(1, false, Kind::Float);
        let std_b = net_r.std_dim(1, false, false).clamp_min(5e-4);
        let sh = (mean_b / std_b * 252.0_f64.sqrt()).clamp(-5.0, 5.0);
        let cg = (net_r + 1.0).clamp_min(0.50).log().mean_dim(1, false, Kind::Float) * 252.0;
        let cvar_b = net_r.neg().topk(k5, 1, true, false).0.mean_dim(1, false, Kind::Float) * 252.0_f64.sqrt();
        (&sh * 0.65 + cg.clamp(-1.5, 1.5) - cvar_b * 0.25, sh)
    };
    let (util_b1, sharpe_b) = alpha_util(&(&gr_b - &tr_b));
    let (util_b3, _) = alpha_util(&(&gr_b - &tr_b * 3.0));
    let util_b = &util_b1 * 0.25 + &util_b3 * 0.75;

    let loss = -(util_a.mean(Kind::Float) * 0.35 + util_b.mean(Kind::Float) * 1.00);
    let m_cagr = f64::try_from(ann_cagr_a.mean(Kind::Float)).unwrap_or(0.0);
    let m_ash = f64::try_from(sharpe_b.mean(Kind::Float)).unwrap_or(0.0);
    (loss, m_cagr, m_ash)
}

#[derive(Clone, Debug, Default)]
struct E2eBtSummary {
    n_days: usize,
    gross_sharpe: f64,
    net_sharpe: f64,
    net_sharpe_se: f64,
    net_sharpe_2x: f64,
    net_sharpe_3x: f64,
    sortino: f64,
    net_cagr_pct: f64,
    ann_vol_pct: f64,
    max_dd_pct: f64,
    calmar: f64,
    daily_turnover: f64,
    avg_gross: f64,
    avg_long_g: f64,
    avg_short_g: f64,
    avg_spy_w: f64,
    avg_net_beta: f64,
    avg_n_long: f64,
    avg_n_short: f64,
    breakeven_bps: f64,
    trade_cost_ann_pct: f64,
    borrow_cost_ann_pct: f64,
    alpha_net_sharpe: f64,
    alpha_net_sharpe_2x: f64,
    alpha_net_sharpe_3x: f64,
    alpha_cagr_pct: f64,
    alpha_dd_pct: f64,
    spy_sharpe: f64,
    spy_cagr_pct: f64,
    spy_dd_pct: f64,
}

struct E2eDayLog {
    ts_ms: i64,
    spy: f64,
    e2e_g: f64,
    e2e_n1: f64,
    e2e_n2: f64,
    e2e_n3: f64,
    alpha_n1: f64,
    alpha_n2: f64,
    alpha_n3: f64,
    long_g: f64,
    short_g: f64,
    w_spy: f64,
    net_beta: f64,
    n_long: usize,
    n_short: usize,
    turnover: f64,
    tr_cost: f64,
    bor_cost: f64,
}

fn summarize_e2e(logs: &[E2eDayLog]) -> E2eBtSummary {
    if logs.is_empty() {
        return E2eBtSummary::default();
    }
    let nd = logs.len() as f64;
    let sh_of = |xs: &[f64]| -> (f64, f64) {
        let m = xs.iter().sum::<f64>() / nd;
        let v = xs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / nd;
        if v > 1e-18 {
            (m / v.sqrt() * 252.0_f64.sqrt(), v.sqrt() * 252.0_f64.sqrt())
        } else {
            (0.0, 0.0)
        }
    };
    let eq_stats = |xs: &[f64]| -> (f64, f64) {
        let mut eq = 1.0;
        let mut pk = 1.0;
        let mut dd = 0.0f64;
        for &r in xs {
            eq *= (1.0 + r).max(0.01);
            if eq > pk { pk = eq; }
            dd = dd.min(eq / pk - 1.0);
        }
        let cagr = (eq.powf(252.0 / nd) - 1.0) * 100.0;
        (cagr, dd * 100.0)
    };

    let dg: Vec<f64> = logs.iter().map(|x| x.e2e_g).collect();
    let dn1: Vec<f64> = logs.iter().map(|x| x.e2e_n1).collect();
    let dn2: Vec<f64> = logs.iter().map(|x| x.e2e_n2).collect();
    let dn3: Vec<f64> = logs.iter().map(|x| x.e2e_n3).collect();
    let da1: Vec<f64> = logs.iter().map(|x| x.alpha_n1).collect();
    let da2: Vec<f64> = logs.iter().map(|x| x.alpha_n2).collect();
    let da3: Vec<f64> = logs.iter().map(|x| x.alpha_n3).collect();
    let dspy: Vec<f64> = logs.iter().map(|x| x.spy).collect();

    let (gsh, _) = sh_of(&dg);
    let (nsh, ann_vol) = sh_of(&dn1);
    let (n2sh, _) = sh_of(&dn2);
    let (n3sh, _) = sh_of(&dn3);
    let (ash1, _) = sh_of(&da1);
    let (ash2, _) = sh_of(&da2);
    let (ash3, _) = sh_of(&da3);
    let (spy_sh, _) = sh_of(&dspy);

    let m1 = dn1.iter().sum::<f64>() / nd;
    let ddv = (dn1.iter().map(|&r| if r < 0.0 { r * r } else { 0.0 }).sum::<f64>() / nd).sqrt();
    let sortino = if ddv > 1e-12 { m1 / ddv * 252.0_f64.sqrt() } else { 0.0 };

    let (cagr, max_dd) = eq_stats(&dn1);
    let (acagr, add) = eq_stats(&da1);
    let (spy_cagr, spy_dd) = eq_stats(&dspy);
    let se = ((1.0 + 0.5 * nsh * nsh) / (nd / 252.0).max(0.1)).sqrt();

    let sum_to: f64 = logs.iter().map(|x| x.turnover).sum();
    let sum_g: f64 = dg.iter().sum();
    let be = if sum_to > 1e-9 { (sum_g / sum_to) * 1e4 } else { 0.0 };

    E2eBtSummary {
        n_days: logs.len(),
        gross_sharpe: gsh,
        net_sharpe: nsh,
        net_sharpe_se: se,
        net_sharpe_2x: n2sh,
        net_sharpe_3x: n3sh,
        sortino,
        net_cagr_pct: cagr,
        ann_vol_pct: ann_vol * 100.0,
        max_dd_pct: max_dd,
        calmar: if max_dd.abs() > 1e-6 { cagr / max_dd.abs() } else { 0.0 },
        daily_turnover: sum_to / nd,
        avg_gross: logs.iter().map(|x| x.long_g + x.short_g + x.w_spy.abs()).sum::<f64>() / nd,
        avg_long_g: logs.iter().map(|x| x.long_g).sum::<f64>() / nd,
        avg_short_g: logs.iter().map(|x| x.short_g).sum::<f64>() / nd,
        avg_spy_w: logs.iter().map(|x| x.w_spy).sum::<f64>() / nd,
        avg_net_beta: logs.iter().map(|x| x.net_beta).sum::<f64>() / nd,
        avg_n_long: logs.iter().map(|x| x.n_long as f64).sum::<f64>() / nd,
        avg_n_short: logs.iter().map(|x| x.n_short as f64).sum::<f64>() / nd,
        breakeven_bps: be,
        trade_cost_ann_pct: logs.iter().map(|x| x.tr_cost).sum::<f64>() / nd * 25200.0,
        borrow_cost_ann_pct: logs.iter().map(|x| x.bor_cost).sum::<f64>() / nd * 25200.0,
        alpha_net_sharpe: ash1,
        alpha_net_sharpe_2x: ash2,
        alpha_net_sharpe_3x: ash3,
        alpha_cagr_pct: acagr,
        alpha_dd_pct: add,
        spy_sharpe: spy_sh,
        spy_cagr_pct: spy_cagr,
        spy_dd_pct: spy_dd,
    }
}

/// Strictly-causal sliding-window backbone inference (works for BOTH Family A Ridge-Res and Family B Pure Deep!).
#[allow(clippy::too_many_arguments)]
fn infer_backbone_tensors_gpu(
    backbone: &DenseAxialNet,
    x_all: &Tensor,
    m_bb_all: &Tensor,
    elig_all: &Tensor,
    sec_row: &Tensor,
    ridge_prior: Option<&Tensor>,
    days: &[usize],
    seg_len: i64,
    warmup_bars: i64,
    dev: Device,
) -> (Tensor, Tensor) {
    let n_out = days.len();
    let sl = seg_len as usize;
    let wb = warmup_bars as usize;
    let sup = (sl - wb).max(1);
    let is_ov_1 = Tensor::zeros([1, seg_len], (Kind::Bool, dev));
    let sec_1 = sec_row.expand([1, seg_len, -1], false).contiguous();
    let mut mu_chunks: Vec<Tensor> = Vec::new();
    let mut lrv_chunks: Vec<Tensor> = Vec::new();

    let _g = tch::no_grad_guard();
    let mut pos = 0usize;
    while pos < n_out {
        let take = (n_out - pos).min(sup);
        let end_day = days[pos + take - 1];
        let start_day = end_day.saturating_sub(sl - 1);
        let mut idx_v: Vec<i64> = Vec::with_capacity(sl);
        let pad = (sl - 1).saturating_sub(end_day - start_day);
        for _ in 0..pad {
            idx_v.push(start_day as i64);
        }
        for di in start_day..=end_day {
            idx_v.push(di as i64);
        }
        let idx_t = Tensor::from_slice(&idx_v).to_device(dev);
        let xb = x_all.index_select(0, &idx_t).unsqueeze(0);
        let mb = m_bb_all.index_select(0, &idx_t).unsqueeze(0);
        let eb = elig_all.index_select(0, &idx_t).unsqueeze(0);
        let out = backbone.forward(&xb, &mb, &is_ov_1, &sec_1, &eb, false);
        let mu_full = if let Some(rp) = ridge_prior {
            &out.mu_z * 0.35 + rp.index_select(0, &idx_t).unsqueeze(0)
        } else {
            out.mu_z.shallow_clone()
        };
        let keep = take as i64;
        let off = seg_len - keep;
        mu_chunks.push(mu_full.narrow(1, off, keep).squeeze_dim(0).contiguous());
        lrv_chunks.push(out.pred_log_rv.narrow(1, off, keep).squeeze_dim(0).contiguous());
        pos += take;
    }
    (Tensor::cat(&mu_chunks, 0), Tensor::cat(&lrv_chunks, 0))
}

/// Exact zero-rule OOS evaluator: executes the EXACT learned sign-symmetric proximal L1 recurrence
/// with causal realized Barroso alpha-vol targeting, per-step exact `L_t == S_t`, synchronized SPY beta, and IBKR costs!
#[allow(clippy::too_many_arguments)]
fn evaluate_e2e_oos(
    panel: &DailySwingPanel,
    days: &[usize],
    w_aim_s: &[f32],
    tb_aim: &[f32],
    alpha_s: &[f32],
    delta_s: &[f32],
    alpha_spy: &[f32],
    sigma_alpha_target: f64,
    mut stock_pnl_acc: Option<&mut Vec<(f64, f64, f64, f64, usize, usize, usize)>>,
) -> Vec<E2eDayLog> {
    let n = panel.n_stocks;
    let book_notional = 1_000_000.0;
    let min_tkt_frac = 0.50 / book_notional;
    let mut w_cur = vec![0.0f64; n];
    let mut tb_cur = 0.0f64;
    let mut w_spy_cur = 0.0f64;
    let mut w_hedge_cur = 0.0f64;
    let mut alpha_var_ema = (sigma_alpha_target * sigma_alpha_target) / 252.0;
    let mut logs = Vec::with_capacity(days.len());

    for (di, &d) in days.iter().enumerate() {
        let base = d * n;
        let elig = &panel.eligible[base..base + n];
        let betas = &panel.beta_mkt[base..base + n];
        let advs = &panel.daily_adv[base..base + n];
        let sigs = &panel.sigma_1d[base..base + n];

        let alpha_rv_t = (alpha_var_ema * 252.0).sqrt().clamp(0.03, 0.40);
        let vt_mult_t = if di == 0 { 1.0 } else { (sigma_alpha_target / alpha_rv_t).clamp(0.50, 1.35) };

        let mut w_new = vec![0.0f64; n];
        for j in 0..n {
            if !elig[j] {
                w_new[j] = 0.0;
            } else if di == 0 {
                w_new[j] = f64::from(w_aim_s[di * n + j]);
            } else {
                let a = f64::from(alpha_s[di * n + j]).clamp(0.015, 1.0);
                let del = f64::from(delta_s[di * n + j]).max(0.0);
                let aim = f64::from(w_aim_s[di * n + j]) * vt_mult_t;
                let desired_dw = a * (aim - w_cur[j]);
                let mag = (desired_dw.abs() - del).max(0.0);
                w_new[j] = w_cur[j] + desired_dw.signum() * mag;
            }
        }
        let (mut lg_raw, mut sg_raw) = (0.0f64, 0.0f64);
        for &wj in &w_new {
            if wj > 0.0 { lg_raw += wj; } else if wj < 0.0 { sg_raw += -wj; }
        }
        if lg_raw > 1e-9 && sg_raw > 1e-9 {
            let half_g = 0.5 * (lg_raw + sg_raw);
            let sl = half_g / lg_raw;
            let ss = half_g / sg_raw;
            for wj in &mut w_new {
                if *wj > 0.0 { *wj *= sl; } else if *wj < 0.0 { *wj *= ss; }
            }
        }

        let a_sp = f64::from(alpha_spy[di]).clamp(0.02, 1.0);
        let aim_tb = f64::from(tb_aim[di]);
        let tb_new = if di == 0 { aim_tb } else { (1.0 - a_sp) * tb_cur + a_sp * aim_tb };

        let (mut to_st, mut tr_st, mut bor_st, mut gr_st) = (0.0, 0.0, 0.0, 0.0);
        let (mut lg_d, mut sg_d, mut nl_d, mut ns_d, mut st_beta) = (0.0, 0.0, 0usize, 0usize, 0.0);

        for j in 0..n {
            let dw = (w_new[j] - w_cur[j]).abs();
            let d_adv = f64::from(advs[j]).max(1e6);
            let mut cj = 0.0;
            if dw > 1e-12 {
                to_st += dw;
                let sp = base_half_spread(d_adv) * dw;
                let comm = if dw >= 1e-4 { (0.75e-4 * dw).max(min_tkt_frac) } else { 0.75e-4 * dw };
                let sig = f64::from(sigs[j]).clamp(0.005, 0.10);
                let imp = 0.12 * sig * (book_notional / (d_adv / 12.0).max(5e5)).sqrt() * dw.powf(1.5);
                cj += sp + comm + imp;
                tr_st += sp + comm + imp;
            }
            if w_new[j] < 0.0 {
                let b_bps = if d_adv >= 200e6 { 50.0 } else if d_adv >= 30e6 { 150.0 } else { 350.0 };
                let bc = (-w_new[j]) * (b_bps * 1e-4) / 252.0;
                cj += bc;
                bor_st += bc;
            }
            let r = f64::from(panel.ret_1d[base + j]);
            let gpj = if r.is_finite() { w_new[j] * r } else { 0.0 };
            gr_st += gpj;
            if w_new[j] > 1e-4 { lg_d += w_new[j]; nl_d += 1; }
            else if w_new[j] < -1e-4 { sg_d += -w_new[j]; ns_d += 1; }
            st_beta += w_new[j] * f64::from(betas[j]);

            if let Some(ref mut acc) = stock_pnl_acc {
                let net_j = gpj - cj;
                acc[j].0 += net_j;
                if w_new[j] > 1e-4 { acc[j].1 += net_j; acc[j].4 += 1; }
                else if w_new[j] < -1e-4 { acc[j].2 += net_j; acc[j].5 += 1; }
                acc[j].3 += w_new[j].abs();
                if dw >= 0.002 { acc[j].6 += 1; }
            }
        }

        let w_spy_new = (tb_new - st_beta).clamp(-1.5, 1.8);
        let r_spy = f64::from(panel.spy_1d[d]);
        let r_spy_ok = if r_spy.is_finite() { r_spy } else { 0.0 };

        let dw_spy = (w_spy_new - w_spy_cur).abs();
        let tr_spy = if dw_spy > 1e-6 { 1.25e-4 * dw_spy } else { 0.0 };
        let bor_spy = if w_spy_new < 0.0 { (-w_spy_new) * (30.0e-4 / 252.0) } else { 0.0 };
        let gr_full = gr_st + w_spy_new * r_spy_ok;
        let tr_full = tr_st + tr_spy;
        let bor_full = bor_st + bor_spy;
        let c_full = tr_full + bor_full;

        let w_hedge_new = (-st_beta).clamp(-1.5, 1.5);
        let dw_h = (w_hedge_new - w_hedge_cur).abs();
        let tr_h = if dw_h > 1e-6 { 1.25e-4 * dw_h } else { 0.0 };
        let bor_h = if w_hedge_new < 0.0 { (-w_hedge_new) * (30.0e-4 / 252.0) } else { 0.0 };
        let gr_alpha = gr_st + w_hedge_new * r_spy_ok;
        let c_alpha = tr_st + bor_st + tr_h + bor_h;

        logs.push(E2eDayLog {
            ts_ms: panel.day_ts_ms[d],
            spy: r_spy_ok,
            e2e_g: gr_full,
            e2e_n1: gr_full - c_full,
            e2e_n2: gr_full - 2.0 * c_full,
            e2e_n3: gr_full - 3.0 * c_full,
            alpha_n1: gr_alpha - c_alpha,
            alpha_n2: gr_alpha - 2.0 * c_alpha,
            alpha_n3: gr_alpha - 3.0 * c_alpha,
            long_g: lg_d,
            short_g: sg_d,
            w_spy: w_spy_new,
            net_beta: st_beta + w_spy_new,
            n_long: nl_d,
            n_short: ns_d,
            turnover: to_st + dw_spy,
            tr_cost: tr_full,
            bor_cost: bor_full,
        });

        let r_alpha_gross = gr_st - st_beta * r_spy_ok;
        alpha_var_ema = 0.90 * alpha_var_ema + 0.10 * (r_alpha_gross * r_alpha_gross);

        w_cur = w_new;
        tb_cur = tb_new;
        w_spy_cur = w_spy_new;
        w_hedge_cur = w_hedge_new;
    }
    logs
}

/// Train one Stage 1 `DenseAxialNet` ensemble member (either Family A with Ridge Prior or Family B Pure Deep!).
#[allow(clippy::too_many_arguments)]
fn train_stage1_member(
    tag: &str,
    ckpt_path: &Path,
    seed: i64,
    mcfg: &DenseAxialConfig,
    args: &SwingE2eArgs,
    panel: &DailySwingPanel,
    x_gpu: &Tensor,
    macro_bb_gpu: &Tensor,
    elig_gpu: &Tensor,
    y_res_gpu: &Tensor,
    y_ex_gpu: &Tensor,
    y_val_gpu: &Tensor,
    y_lrv_gpu: &Tensor,
    ret_1d_gpu: &Tensor,
    spy_1d_gpu: &Tensor,
    beta_gpu: &Tensor,
    cost_rate_gpu: &Tensor,
    bor_day_gpu: &Tensor,
    sec_row: &Tensor,
    sec_onehot: &Tensor,
    sec_batch: &Tensor,
    is_ov_batch: &Tensor,
    hw_norm_1d: &Tensor,
    hw_norm_3d: &Tensor,
    hw_norm_4d: &Tensor,
    ridge_prior_gpu: Option<&Tensor>,
    train_days: &[usize],
    cal_days: &[usize],
    eval_days: &[usize],
    t_yr: Instant,
    dev: Device,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    use rand::SeedableRng;
    let n = panel.n_stocks as i64;
    let f_in = panel.f_in as i64;
    let f_macro_bb = mcfg.f_macro;
    let nh = N_HORIZONS_5M as i64;
    let sl = args.seg_len as usize;
    let sup_bars = (args.seg_len - args.warmup_bars).max(2);
    let b_sup = args.n_seq * sup_bars;
    let max_st = train_days.len().saturating_sub(sl).max(1);
    let warmup_steps = (args.steps / 10).min(30);

    tch::manual_seed(seed);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed as u64);

    let bb_vs = nn::VarStore::new(dev);
    let mut ema_bb_vs = nn::VarStore::new(dev);
    let backbone = DenseAxialNet::new(&bb_vs.root(), mcfg);
    let ema_backbone = DenseAxialNet::new(&ema_bb_vs.root(), mcfg);
    ema_bb_vs.copy(&bb_vs)?;
    ema_bb_vs.freeze();

    if !args.eval_only && args.backbone_run.is_none() {
        let bb_vars: Vec<(String, Tensor)> = bb_vs.variables().into_iter().collect();
        let ema_bb_map = ema_bb_vs.variables();
        let ema_pairs: Vec<(Tensor, Tensor)> = bb_vars
            .iter()
            .map(|(k, r)| (ema_bb_map[k].shallow_clone(), r.shallow_clone()))
            .collect();
        let mut mc = MuonConfig {
            lr: args.muon_lr,
            use_muon_for_2d: true,
            momentum: 0.95,
            nesterov: true,
            beta2: 0.95,
            weight_decay: args.weight_decay * 0.25,
            adamw_lr: args.lr,
            adamw_betas: (0.9, 0.99),
            adamw_eps: 1e-8,
            adamw_wd: args.weight_decay,
            orthogonalizer: Orthogonalizer::PolarExpress5,
            cautious_weight_decay: true,
            capture_step_graphs: false,
            force_adamw_name_substrings: vec!["wide_".into(), "sector_emb".into(), "deep_mu_o".into(), "vol_o".into()],
            quiet: true,
            ..Default::default()
        };
        mc.adamw_no_weight_decay_name_substrings = vec!["lambdas".into(), "val_lambda".into(), "smear".into(), "bs".into()];
        let mut opt_bb = Muon::new_named(&bb_vars, mc);

        let mut best_sel = f64::NEG_INFINITY;
        let mut best_step = 0usize;
        let mut no_imp = 0usize;

        if ridge_prior_gpu.is_some() {
            let (mu0, _) = infer_backbone_tensors_gpu(
                &ema_backbone, x_gpu, macro_bb_gpu, elig_gpu, sec_row,
                ridge_prior_gpu, cal_days, args.seg_len, args.warmup_bars, dev,
            );
            let cp0: Vec<f32> = Vec::try_from(mu0.to_device(Device::Cpu).reshape([-1])).unwrap();
            let (_, csric0, csicir0) = eval_swing_ic(panel, cal_days, &cp0);
            best_sel = (0..6)
                .map(|hi| f64::from(LOSS_HW_SWING[hi]) * (120.0 * csric0[hi] + 0.30 * csicir0[hi]))
                .sum();
            ema_bb_vs.save(ckpt_path)?;
        }

        for step in 1..=args.steps {
            let lr_mult = if step <= warmup_steps {
                step as f64 / warmup_steps.max(1) as f64
            } else {
                let p = (step - warmup_steps) as f64 / (args.steps - warmup_steps).max(1) as f64;
                0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())
            };
            opt_bb.set_lr(args.muon_lr * lr_mult);
            opt_bb.set_adamw_lr(args.lr * lr_mult);

            let mut idx_v: Vec<i64> = Vec::with_capacity((args.n_seq * args.seg_len) as usize);
            for _ in 0..args.n_seq {
                let st = rng.random_range(0..max_st);
                for k in 0..sl {
                    idx_v.push(train_days[st + k] as i64);
                }
            }
            let idx_t = Tensor::from_slice(&idx_v).to_device(dev);
            let mut xb = x_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, f_in]);
            if args.feat_noise > 0.0 {
                xb = &xb + Tensor::randn_like(&xb) * args.feat_noise;
            }
            if args.feat_drop > 0.0 {
                let fmask = Tensor::rand([1, 1, 1, f_in], (Kind::Float, dev))
                    .gt(args.feat_drop)
                    .to_kind(Kind::BFloat16);
                xb = xb * fmask;
            }
            let mb = macro_bb_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, f_macro_bb]);
            let eb = elig_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]);
            let yr_b = y_res_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
            let ye_b = y_ex_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
            let yv_b = y_val_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
            let yl_b = y_lrv_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);

            opt_bb.zero_grad();
            let out = backbone.forward(&xb, &mb, is_ov_batch, sec_batch, &eb, true);
            let mu_full = if let Some(rp) = ridge_prior_gpu {
                let rp_b = rp.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n, nh]);
                let rp_sc: f64 = rng.random_range(0.75..1.15);
                &out.mu_z * 0.35 + rp_b * rp_sc
            } else {
                out.mu_z.shallow_clone()
            };
            let mu_s = mu_full.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, nh]);
            let lrv_s = out.pred_log_rv.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, nh]);
            let yr_s = yr_b.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n, nh]);
            let ye_s = ye_b.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n, nh]);
            let yv_s = yv_b.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n, nh]);
            let yl_s = yl_b.narrow(1, args.warmup_bars, sup_bars).to_kind(Kind::Float).reshape([b_sup, n, nh]);
            let sec_s = sec_batch.narrow(1, args.warmup_bars, sup_bars).reshape([b_sup, n]);

            let l_sec = seg_within_sector_icir_loss(&mu_s, &yr_s, &sec_s, &yv_s, panel.n_sectors, args.n_seq, sup_bars, hw_norm_1d, 0.5, None);
            let (l_cs, _) = seg_cs_icir_loss(&mu_s, &ye_s, &yv_s, args.n_seq, sup_bars, hw_norm_1d, 0.5, None);
            let mf = yv_s.to_kind(Kind::Float) * hw_norm_3d;
            let l_hub = (mu_s.huber_loss(&yr_s, tch::Reduction::None, 2.0) * &mf).sum(Kind::Float) / mf.sum(Kind::Float).clamp_min(1.0);
            let l_sm = hw_block_smoothness_loss(&mu_s, &yv_s, args.n_seq, sup_bars, hw_norm_4d);
            let l_vol = hw_qlike_vol_loss(&lrv_s, &yl_s, &yv_s, hw_norm_3d);

            let mu_4d = mu_full.narrow(1, args.warmup_bars, sup_bars);
            let eb_3d = eb.narrow(1, args.warmup_bars, sup_bars);
            let r1_3d = ret_1d_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
            let sp_2d = spy_1d_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len]).narrow(1, args.warmup_bars, sup_bars);
            let bt_3d = beta_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
            let cr_3d = cost_rate_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
            let bd_3d = bor_day_gpu.index_select(0, &idx_t).reshape([args.n_seq, args.seg_len, n]).narrow(1, args.warmup_bars, sup_bars);
            let l_ns = diff_swing_net_sharpe_loss(&mu_4d, &eb_3d, sec_onehot, &r1_3d, &sp_2d, &bt_3d, &cr_3d, &bd_3d, hw_norm_1d, 0.15);

            let loss = l_sec * 1.15 + l_cs * 0.25 + l_hub * 0.05 + l_sm * 0.20 + l_vol * 0.25 + l_ns * 0.25;
            loss.backward();

            tch::no_grad(|| {
                let mut sq_t = Tensor::zeros([], (Kind::Float, dev));
                for (_, p) in &bb_vars {
                    let g = p.grad();
                    if g.defined() { sq_t += g.square().sum(Kind::Float); }
                }
                let sc = (sq_t.sqrt().clamp_min(1e-6).reciprocal() * 1.5).clamp_max(1.0);
                for (_, p) in &bb_vars {
                    let mut g = p.grad();
                    if g.defined() { let _ = g.g_mul_(&sc); }
                }
            });
            opt_bb.step(StepKind::Primary);
            let dec = 0.96_f64.min((1.0 + step as f64) / (8.0 + step as f64));
            tch::no_grad(|| {
                for (pe, pr) in &ema_pairs {
                    let _ = pe.shallow_clone().lerp_(pr, 1.0 - dec);
                }
            });

            if step % args.eval_every == 0 || step == args.steps {
                let (mu_cal_t, _) = infer_backbone_tensors_gpu(
                    &ema_backbone, x_gpu, macro_bb_gpu, elig_gpu, sec_row,
                    ridge_prior_gpu, cal_days, args.seg_len, args.warmup_bars, dev,
                );
                let cp: Vec<f32> = Vec::try_from(mu_cal_t.to_device(Device::Cpu).reshape([-1])).unwrap();
                let (_, csric, csicir) = eval_swing_ic(panel, cal_days, &cp);
                let sel: f64 = (0..6)
                    .map(|hi| f64::from(LOSS_HW_SWING[hi]) * (120.0 * csric[hi] + 0.30 * csicir[hi]))
                    .sum();
                if sel > best_sel {
                    best_sel = sel;
                    best_step = step;
                    no_imp = 0;
                    ema_bb_vs.save(ckpt_path)?;
                } else {
                    no_imp += 1;
                    if no_imp >= args.patience && step >= args.eval_every * 2 {
                        break;
                    }
                }
            }
        }
        println!(
            "    [S1 {tag} ({:5.1}s)] best_step={best_step:3} cal_sel={best_sel:+.3}",
            t_yr.elapsed().as_secs_f64()
        );
    }

    ema_bb_vs.load(ckpt_path)?;
    let (mc, lc) = infer_backbone_tensors_gpu(
        &ema_backbone, x_gpu, macro_bb_gpu, elig_gpu, sec_row,
        ridge_prior_gpu, cal_days, args.seg_len, args.warmup_bars, dev,
    );
    let (me, le) = infer_backbone_tensors_gpu(
        &ema_backbone, x_gpu, macro_bb_gpu, elig_gpu, sec_row,
        ridge_prior_gpu, eval_days, args.seg_len, args.warmup_bars, dev,
    );
    Ok((mc, lc, me, le))
}

pub fn run_swing_e2e(args: SwingE2eArgs) -> Result<()> {
    use rand::SeedableRng;
    let dev = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        bail!("GPU required for swing-e2e");
    };
    let _ = set_sdpa_backends(true, true, true, false);

    let mmap = MmapIntraday5m::open_or_convert(&args.cache_path)?;
    let panel = extract_daily_swing_panel(&mmap, true, true, args.ext_macro);
    let n = panel.n_stocks as i64;
    let f_in = panel.f_in as i64;
    let f_macro_all = panel.f_macro as i64;
    let n_aug = if args.ext_macro { 34usize } else { 18usize };
    let f_macro_bb = if args.ext_macro && f_macro_all > 16 {
        f_macro_all - 16
    } else {
        f_macro_all
    };
    let nh = N_HORIZONS_5M as i64;
    let t_d = panel.n_days as i64;

    let x_gpu = {
        let tmp = Tensor::empty([t_d, n, f_in], (Kind::BFloat16, Device::Cpu));
        unsafe {
            std::ptr::copy_nonoverlapping(panel.x_fused.as_ptr(), tmp.data_ptr() as *mut u16, panel.x_fused.len());
        }
        tmp.to_device(dev)
    };
    let macro_all_gpu = Tensor::from_slice(&panel.macro_feat).reshape([t_d, f_macro_all]).to_device(dev);
    let macro_bb_gpu = macro_all_gpu.narrow(-1, 0, f_macro_bb).to_kind(Kind::BFloat16).contiguous();
    let elig_gpu = Tensor::from_slice(&panel.eligible).reshape([t_d, n]).to_device(dev);
    let liq_vec: Vec<bool> = panel
        .eligible
        .iter()
        .zip(panel.daily_adv.iter())
        .map(|(&e, &a)| e && f64::from(a) >= 20e6)
        .collect();
    let liq_gpu = Tensor::from_slice(&liq_vec).reshape([t_d, n]).to_device(dev);

    let y_res_gpu = {
        let tmp = Tensor::empty([t_d, n, nh], (Kind::BFloat16, Device::Cpu));
        unsafe { std::ptr::copy_nonoverlapping(panel.y_sec_resid_z.as_ptr(), tmp.data_ptr() as *mut u16, panel.y_sec_resid_z.len()); }
        tmp.to_device(dev)
    };
    let y_ex_gpu = {
        let tmp = Tensor::empty([t_d, n, nh], (Kind::BFloat16, Device::Cpu));
        unsafe { std::ptr::copy_nonoverlapping(panel.y_exec_z.as_ptr(), tmp.data_ptr() as *mut u16, panel.y_exec_z.len()); }
        tmp.to_device(dev)
    };
    let y_val_gpu = Tensor::from_slice(&panel.y_valid).reshape([t_d, n, nh]).to_device(dev);
    let y_lrv_gpu = {
        let tmp = Tensor::empty([t_d, n, nh], (Kind::BFloat16, Device::Cpu));
        unsafe { std::ptr::copy_nonoverlapping(panel.y_fwd_log_rv.as_ptr(), tmp.data_ptr() as *mut u16, panel.y_fwd_log_rv.len()); }
        tmp.to_device(dev)
    };

    let sec_row = Tensor::from_slice(&panel.sector_ids).to_device(dev).reshape([1, 1, n]);
    let sec_onehot = sec_row.one_hot(panel.n_sectors).to_kind(Kind::Float);
    let sec_batch = sec_row.expand([args.n_seq, args.seg_len, n], false).contiguous();
    let is_ov_batch = Tensor::zeros([args.n_seq, args.seg_len], (Kind::Bool, dev));

    let ret_1d_gpu = Tensor::from_slice(&panel.ret_1d).reshape([t_d, n]).to_device(dev);
    let spy_1d_gpu = Tensor::from_slice(&panel.spy_1d).reshape([t_d]).to_device(dev);
    let beta_gpu = Tensor::from_slice(&panel.beta_mkt).reshape([t_d, n]).to_device(dev);

    // Strictly causal Realized-HAR [ln_rv5, ln_rv20, ln_rv60, ln_dv20] + 8 bounded cross-asset stress signals!
    let mut har_vec = vec![-1.83f32; panel.n_days * MacroRiskNet::N_HAR as usize];
    let mut stress_vec = vec![0.0f32; panel.n_days * MacroRiskNet::N_STRESS as usize];
    let aug_base_col = panel.f_macro.saturating_sub(n_aug);
    for d in 0..panel.n_days {
        let hi = d.saturating_sub(1); // strictly `u <= d - 2`, ZERO same-day lookahead!
        let win_vol = |w: usize, downside_only: bool| -> f64 {
            let lo = hi.saturating_sub(w);
            let cnt = (hi - lo).max(1) as f64;
            let mut acc = 0.0f64;
            for u in lo..hi {
                let r = f64::from(panel.spy_1d[u]);
                if r.is_finite() {
                    if downside_only {
                        let dn = (-r).max(0.0);
                        acc += 0.35 * r * r + 1.30 * dn * dn;
                    } else {
                        acc += r * r;
                    }
                }
            }
            ((acc / cnt) * 252.0).max(0.05_f64.powi(2)).sqrt().clamp(0.06, 0.85).ln()
        };
        let ho = d * 4;
        har_vec[ho] = win_vol(5, false) as f32;
        har_vec[ho + 1] = win_vol(20, false) as f32;
        har_vec[ho + 2] = win_vol(60, false) as f32;
        har_vec[ho + 3] = win_vol(20, true) as f32;

        let aug = &panel.macro_feat[d * panel.f_macro + aug_base_col..(d + 1) * panel.f_macro];
        let so = d * 8;
        if aug.len() >= 18 {
            stress_vec[so] = aug[1];
            stress_vec[so + 1] = aug[10];
            stress_vec[so + 2] = aug[11];
            stress_vec[so + 3] = aug[13];
            if args.ext_macro && aug.len() >= 34 {
                stress_vec[so + 4] = aug[21];
                stress_vec[so + 5] = aug[26];
                stress_vec[so + 6] = aug[27];
                stress_vec[so + 7] = aug[32];
            } else {
                stress_vec[so + 4] = aug[8];
                stress_vec[so + 5] = aug[12];
                stress_vec[so + 6] = aug[15];
                stress_vec[so + 7] = aug[16];
            }
        }
    }
    let har_gpu = Tensor::from_slice(&har_vec).reshape([t_d, MacroRiskNet::N_HAR]).to_device(dev);
    let stress_gpu = Tensor::from_slice(&stress_vec).reshape([t_d, MacroRiskNet::N_STRESS]).to_device(dev);

    // Forward 20-day SPY annualized realized log volatility target (strictly purged by 92d > 20d!)
    let mut spy_fwd_lvol_vec = vec![-1.83f32; panel.n_days];
    for d in 0..panel.n_days {
        let hi = (d + 20).min(panel.n_days);
        let cnt = (hi - d).max(1) as f64;
        let mut v_acc = 0.0f64;
        for u in d..hi {
            let r = f64::from(panel.spy_1d[u]);
            if r.is_finite() { v_acc += r * r; }
        }
        let ann_v = ((v_acc / cnt) * 252.0).max(0.05_f64.powi(2)).sqrt().clamp(0.05, 0.85);
        spy_fwd_lvol_vec[d] = ann_v.ln() as f32;
    }
    let spy_fwd_lvol_gpu = Tensor::from_slice(&spy_fwd_lvol_vec).reshape([t_d]).to_device(dev);

    let total_cells = panel.n_days * panel.n_stocks;
    let mut econ_vec = vec![0.0f32; total_cells * NeuralPortfolioHead::N_ECON as usize];
    let mut cost_rate_vec = vec![0.0f32; total_cells];
    let mut impact_c_vec = vec![0.0f32; total_cells];
    let mut bor_day_vec = vec![0.0f32; total_cells];
    let book_notional = 1_000_000.0;
    for i in 0..total_cells {
        let adv = f64::from(panel.daily_adv[i]).max(1e6);
        let sig = f64::from(panel.sigma_1d[i]).clamp(0.005, 0.10);
        let beta = f64::from(panel.beta_mkt[i]).clamp(-0.5, 3.0);
        let hs = base_half_spread(adv);
        let bor_bps: f64 = if adv >= 200e6 { 50.0 } else if adv >= 30e6 { 150.0 } else { 350.0 };
        cost_rate_vec[i] = (hs + 0.75e-4) as f32;
        impact_c_vec[i] = (0.12 * sig * (book_notional / (adv / 12.0).max(5e5)).sqrt()) as f32;
        bor_day_vec[i] = ((bor_bps * 1e-4) / 252.0) as f32;

        let e_off = i * NeuralPortfolioHead::N_ECON as usize;
        econ_vec[e_off] = ((adv.ln() - 18.5) / 1.5).clamp(-3.0, 3.0) as f32;
        econ_vec[e_off + 1] = (hs * 1e4 / 5.0).clamp(0.0, 4.0) as f32;
        econ_vec[e_off + 2] = (bor_bps / 150.0).clamp(0.0, 3.0) as f32;
        econ_vec[e_off + 3] = ((sig.ln() + 3.9) / 0.6).clamp(-3.0, 3.0) as f32;
        econ_vec[e_off + 4] = (beta - 1.0).clamp(-1.5, 2.0) as f32;
    }
    let econ_gpu = Tensor::from_slice(&econ_vec).reshape([t_d, n, NeuralPortfolioHead::N_ECON]).to_device(dev);
    let cost_rate_gpu = Tensor::from_slice(&cost_rate_vec).reshape([t_d, n]).to_device(dev);
    let impact_c_gpu = Tensor::from_slice(&impact_c_vec).reshape([t_d, n]).to_device(dev);
    let bor_day_gpu = Tensor::from_slice(&bor_day_vec).reshape([t_d, n]).to_device(dev);

    let hw_sum: f32 = LOSS_HW_SWING.iter().sum();
    let hw_norm: Vec<f32> = LOSS_HW_SWING.iter().map(|&w| w / hw_sum.max(1e-6)).collect();
    let hw_norm_1d = Tensor::from_slice(&hw_norm).to_device(dev);
    let hw_norm_3d = hw_norm_1d.reshape([1, 1, nh]);
    let hw_norm_4d = hw_norm_1d.reshape([1, 1, 1, nh]);

    let years: Vec<i32> = args.years.split(',').filter_map(|s| s.trim().parse::<i32>().ok()).collect();
    let purge_ms: i64 = 92 * 86_400 * 1000;
    let cal_span_ms: i64 = args.cal_cal_days * 86_400 * 1000;
    let n_ens = args.n_ensemble.max(1);

    let mut all_logs: Vec<E2eDayLog> = Vec::new();
    let mut stock_pnl_acc = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize, 0usize, 0usize); panel.n_stocks];

    for &yr in &years {
        let t_yr = Instant::now();
        let eval_start = utc_year_start_ms(yr);
        let eval_end = utc_year_start_ms(yr + 1);
        let cal_end = eval_start - purge_ms;
        let cal_start = eval_start - cal_span_ms;
        let train_end = cal_start - purge_ms;

        let train_days: Vec<usize> = (0..panel.n_days).filter(|&d| panel.day_ts_ms[d] < train_end).collect();
        let cal_days: Vec<usize> = (0..panel.n_days)
            .filter(|&d| panel.day_ts_ms[d] >= cal_start && panel.day_ts_ms[d] < cal_end)
            .collect();
        let macro_train_days: Vec<usize> = (0..panel.n_days).filter(|&d| panel.day_ts_ms[d] < cal_end).collect();
        let eval_days: Vec<usize> = (0..panel.n_days)
            .filter(|&d| panel.day_ts_ms[d] >= eval_start && panel.day_ts_ms[d] < eval_end)
            .collect();
        if train_days.len() < (args.seg_len as usize + 60) || cal_days.len() < 100 || eval_days.len() < 40 {
            continue;
        }
        println!(
            "\n==================== BILEVEL OOF E2E YEAR {} (2-fam x {}) | train={}d | cal_oof={}d | macro={}d | eval={}d ====================",
            yr, n_ens, train_days.len(), cal_days.len(), macro_train_days.len(), eval_days.len()
        );

        let mcfg = DenseAxialConfig {
            f_in,
            f_macro: f_macro_bb,
            n_sectors: panel.n_sectors,
            seg_len: args.seg_len,
            warmup_bars: args.warmup_bars,
            d_model: args.d_model,
            n_heads: args.n_heads,
            n_layers: args.n_layers,
            n_latent_factors: args.n_latent_factors,
            dropout: args.dropout,
            dual_overnight: false,
            latent_moe: false,
            n_experts: 8,
            use_cross_stock: true,
            cross_stock_attn: false,
            hybrid_cross_stock: true,
        };

        let run_dir = Path::new(shared::paths::TRAINING_PATH)
            .join("swing_e2e_runs")
            .join(format!("{}_{yr}", args.run));
        std::fs::create_dir_all(&run_dir)?;
        let bb_dir = if let Some(ref b_run) = args.backbone_run {
            Path::new(shared::paths::TRAINING_PATH)
                .join("swing_e2e_runs")
                .join(format!("{b_run}_{yr}"))
        } else {
            run_dir.clone()
        };

        // ================= STAGE 0: Strictly-Purged Closed-Form CS-Ridge Prior (`train_days` only!) =================
        let (_r_cal_p, r_ev_p, r_all_p) = run_swing_ridge_fold(&panel, &train_days, &cal_days, &eval_days);
        let ridge_prior_gpu = {
            let mut scaled = r_all_p;
            let nu = panel.n_stocks;
            let nhu = N_HORIZONS_5M;
            for hi in 0..6 {
                let (mut s, mut s2, mut c) = (0.0f64, 0.0f64, 0.0f64);
                for &d in &train_days {
                    for j in 0..nu {
                        if panel.eligible[d * nu + j] {
                            let v = f64::from(scaled[(d * nu + j) * nhu + hi]);
                            if v.is_finite() { s += v; s2 += v * v; c += 1.0; }
                        }
                    }
                }
                let sd = if c > 100.0 {
                    let m = s / c;
                    (s2 / c - m * m).max(1e-8).sqrt()
                } else { 0.1 };
                let mult = (0.25 / sd) as f32;
                for d in 0..panel.n_days {
                    for j in 0..nu {
                        scaled[(d * nu + j) * nhu + hi] *= mult;
                    }
                }
            }
            Tensor::from_slice(&scaled).reshape([t_d, n, nh]).to_device(dev)
        };
        let (_, r_esric, _) = eval_swing_ic(&panel, &eval_days, &r_ev_p);
        println!(
            "    [S0 yr={yr} CS-Ridge Prior ({:4.1}s)] eval 2d/20d/40d/60d SecRIC={:+.4}/{:+.4}/{:+.4}/{:+.4}",
            t_yr.elapsed().as_secs_f64(), r_esric[0], r_esric[3], r_esric[4], r_esric[5]
        );

        // ================= STAGE 1: Heterogeneous 2-Family Deep Ensemble (`n_ens` Ridge-Res + `n_ens` Pure-Deep!) =================
        let mut cal_a_list: Vec<Tensor> = Vec::with_capacity(n_ens);
        let mut cal_b_list: Vec<Tensor> = Vec::with_capacity(n_ens);
        let mut ev_a_list: Vec<Tensor> = Vec::with_capacity(n_ens);
        let mut ev_b_list: Vec<Tensor> = Vec::with_capacity(n_ens);
        let mut cal_lrv_list: Vec<Tensor> = Vec::with_capacity(2 * n_ens);
        let mut ev_lrv_list: Vec<Tensor> = Vec::with_capacity(2 * n_ens);

        for ei in 0..n_ens {
            // Family A: Semiparametric Ridge-Residual DenseAxialNet
            let (mc_a, lc_a, me_a, le_a) = train_stage1_member(
                &format!("yr={yr} famA={ei}/{n_ens}"),
                &bb_dir.join(format!("famA_ema_{ei}.safetensors")),
                args.seed + yr as i64 * 17 + ei as i64 * 1009,
                &mcfg, &args, &panel,
                &x_gpu, &macro_bb_gpu, &elig_gpu, &y_res_gpu, &y_ex_gpu, &y_val_gpu, &y_lrv_gpu,
                &ret_1d_gpu, &spy_1d_gpu, &beta_gpu, &cost_rate_gpu, &bor_day_gpu,
                &sec_row, &sec_onehot, &sec_batch, &is_ov_batch, &hw_norm_1d, &hw_norm_3d, &hw_norm_4d,
                Some(&ridge_prior_gpu), &train_days, &cal_days, &eval_days, t_yr, dev,
            )?;
            cal_a_list.push(mc_a);
            ev_a_list.push(me_a);
            cal_lrv_list.push(lc_a);
            ev_lrv_list.push(le_a);

            // Family B: Unanchored Pure Deep DenseAxialNet
            let (mc_b, lc_b, me_b, le_b) = train_stage1_member(
                &format!("yr={yr} famB={ei}/{n_ens}"),
                &bb_dir.join(format!("famB_ema_{ei}.safetensors")),
                args.seed + yr as i64 * 17 + ei as i64 * 1009 + 5003,
                &mcfg, &args, &panel,
                &x_gpu, &macro_bb_gpu, &elig_gpu, &y_res_gpu, &y_ex_gpu, &y_val_gpu, &y_lrv_gpu,
                &ret_1d_gpu, &spy_1d_gpu, &beta_gpu, &cost_rate_gpu, &bor_day_gpu,
                &sec_row, &sec_onehot, &sec_batch, &is_ov_batch, &hw_norm_1d, &hw_norm_3d, &hw_norm_4d,
                None, &train_days, &cal_days, &eval_days, t_yr, dev,
            )?;
            cal_b_list.push(mc_b);
            ev_b_list.push(me_b);
            cal_lrv_list.push(lc_b);
            ev_lrv_list.push(le_b);
        }

        let mu_a_cal = Tensor::stack(&cal_a_list, 0).mean_dim(0, false, Kind::Float);
        let mu_b_cal = Tensor::stack(&cal_b_list, 0).mean_dim(0, false, Kind::Float);
        let mut all_cal_mu: Vec<Tensor> = Vec::with_capacity(2 * n_ens);
        all_cal_mu.extend(cal_a_list.iter().map(|t| t.shallow_clone()));
        all_cal_mu.extend(cal_b_list.iter().map(|t| t.shallow_clone()));
        let std_cal = Tensor::stack(&all_cal_mu, 0).std_dim(0, false, false);
        let lrv_cal = Tensor::stack(&cal_lrv_list, 0).mean_dim(0, false, Kind::Float);

        let mu_a_ev = Tensor::stack(&ev_a_list, 0).mean_dim(0, false, Kind::Float);
        let mu_b_ev = Tensor::stack(&ev_b_list, 0).mean_dim(0, false, Kind::Float);
        let mut all_ev_mu: Vec<Tensor> = Vec::with_capacity(2 * n_ens);
        all_ev_mu.extend(ev_a_list.iter().map(|t| t.shallow_clone()));
        all_ev_mu.extend(ev_b_list.iter().map(|t| t.shallow_clone()));
        let std_ev = Tensor::stack(&all_ev_mu, 0).std_dim(0, false, false);
        let lrv_ev = Tensor::stack(&ev_lrv_list, 0).mean_dim(0, false, Kind::Float);

        // ================= STAGE 2A: Instant Realized-HAR Pure-QLIKE MacroRiskNet (13 params, ~0.1s!) =================
        tch::manual_seed(args.seed + yr as i64 * 31);
        let mut mac_vs = nn::VarStore::new(dev);
        let mac_net = MacroRiskNet::new(&mac_vs.root());
        let mut pol_vs = nn::VarStore::new(dev);
        let policy = NeuralPortfolioHead::new(&pol_vs.root(), args.max_stock_gross, args.max_single_w);

        let mac_idx_v: Vec<i64> = macro_train_days.iter().map(|&d| d as i64).collect();
        let mac_idx_t = Tensor::from_slice(&mac_idx_v).to_device(dev);
        let har_mac = har_gpu.index_select(0, &mac_idx_t);
        let str_mac = stress_gpu.index_select(0, &mac_idx_t);
        let tv_mac = spy_fwd_lvol_gpu.index_select(0, &mac_idx_t);
        let sp_mac = spy_1d_gpu.index_select(0, &mac_idx_t);

        let cal_idx_v: Vec<i64> = cal_days.iter().map(|&d| d as i64).collect();
        let cal_idx_t = Tensor::from_slice(&cal_idx_v).to_device(dev);
        let har_cal = har_gpu.index_select(0, &cal_idx_t);
        let str_cal = stress_gpu.index_select(0, &cal_idx_t);

        let ev_idx_v: Vec<i64> = eval_days.iter().map(|&d| d as i64).collect();
        let ev_idx_t = Tensor::from_slice(&ev_idx_v).to_device(dev);
        let har_ev = har_gpu.index_select(0, &ev_idx_t);
        let str_ev = stress_gpu.index_select(0, &ev_idx_t);

        if !args.eval_only {
            let mut opt_mac = nn::AdamW { beta1: 0.9, beta2: 0.98, wd: 0.30, ..Default::default() }
                .build(&mac_vs, 2.5e-2)?;
            for mstep in 1..=150usize {
                let p = mstep as f64 / 150.0;
                opt_mac.set_lr(2.5e-2 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())));
                opt_mac.zero_grad();
                let pv = mac_net.forward(&har_mac, &str_mac);
                let diff = (&tv_mac - &pv).clamp(-2.5, 2.5);
                let l_q = ((&diff * 2.0).exp() - &diff * 2.0 - 1.0).mean(Kind::Float);
                l_q.backward();
                opt_mac.step();
            }
            mac_vs.save(run_dir.join("macro_risk.safetensors"))?;

            // ================= STAGE 2B: Heterogeneous Signal-Level OOF NeuralPortfolioHead =================
            let pv_cal = tch::no_grad(|| mac_net.forward(&har_cal, &str_cal));
            let pv_mac = tch::no_grad(|| mac_net.forward(&har_mac, &str_mac));
            let econ_cal = econ_gpu.index_select(0, &cal_idx_t);
            let beta_cal = beta_gpu.index_select(0, &cal_idx_t);
            let elig_cal = elig_gpu.index_select(0, &cal_idx_t);
            let liq_cal = liq_gpu.index_select(0, &cal_idx_t);
            let r1_cal = ret_1d_gpu.index_select(0, &cal_idx_t);
            let sp_cal = spy_1d_gpu.index_select(0, &cal_idx_t);
            let cr_cal = cost_rate_gpu.index_select(0, &cal_idx_t);
            let ic_cal = impact_c_gpu.index_select(0, &cal_idx_t);
            let bd_cal = bor_day_gpu.index_select(0, &cal_idx_t);

            let mut opt_pol = nn::AdamW { beta1: 0.9, beta2: 0.98, wd: 0.04, ..Default::default() }
                .build(&pol_vs, args.policy_lr)?;
            let mut rng_p = rand_chacha::ChaCha8Rng::seed_from_u64((args.seed as u64) + yr as u64 * 199);
            let n_cal = cal_days.len();
            let crop_l = n_cal.min(128);
            let max_crop_st = n_cal.saturating_sub(crop_l).max(1);
            let n_mac = macro_train_days.len() as i64;

            for pstep in 1..=args.policy_steps {
                let p = pstep as f64 / args.policy_steps.max(1) as f64;
                opt_pol.set_lr(args.policy_lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())));
                opt_pol.zero_grad();

                let mut c_idx: Vec<i64> = Vec::with_capacity(2 * crop_l);
                for _ in 0..2 {
                    let st = if max_crop_st > 1 { rng_p.random_range(0..max_crop_st) } else { 0 };
                    for k in 0..crop_l {
                        c_idx.push((st + k) as i64);
                    }
                }
                let ci = Tensor::from_slice(&c_idx).to_device(dev);
                let cl = crop_l as i64;
                let ma_t = mu_a_cal.index_select(0, &ci).reshape([2, cl, n, nh]);
                let mb_t = mu_b_cal.index_select(0, &ci).reshape([2, cl, n, nh]);
                let sc_t = std_cal.index_select(0, &ci).reshape([2, cl, n, nh]);
                let lc_t = lrv_cal.index_select(0, &ci).reshape([2, cl, n, nh]);
                let ec_t = econ_cal.index_select(0, &ci).reshape([2, cl, n, NeuralPortfolioHead::N_ECON]);
                let bt_t = beta_cal.index_select(0, &ci).reshape([2, cl, n]);
                let pv_t = pv_cal.index_select(0, &ci).reshape([2, cl]);
                let liq_t = liq_cal.index_select(0, &ci).reshape([2, cl, n]);
                let el_t = elig_cal.index_select(0, &ci).reshape([2, cl, n]);
                let r1_t = r1_cal.index_select(0, &ci).reshape([2, cl, n]);
                let sp_t = sp_cal.index_select(0, &ci).reshape([2, cl]);
                let cr_t = cr_cal.index_select(0, &ci).reshape([2, cl, n]);
                let ic_t = ic_cal.index_select(0, &ci).reshape([2, cl, n]);
                let bd_t = bd_cal.index_select(0, &ci).reshape([2, cl, n]);

                let pol = policy.forward(&ma_t, &mb_t, &sc_t, &lc_t, &ec_t, &bt_t, &sec_onehot, &pv_t, &liq_t, true);
                let tb_det = pol.target_beta.detach();
                let (mut l_pol, cal_cagr, cal_ash) = diff_e2e_wealth_loss(
                    &pol.w_aim_stock, &tb_det, &pol.alpha_stock, &pol.delta_stock, &pol.alpha_spy,
                    &pol.sigma_alpha_target,
                    &el_t, &r1_t, &sp_t, &bt_t, &cr_t, &ic_t, &bd_t,
                    args.kelly_gamma, args.cvar_weight, args.sortino_weight,
                );

                // Multi-year Moreira-Muir / Merton-Kelly calibration over ALL `macro_train_days`!
                let tb_all = policy.target_beta_from_vol(&pv_mac);
                let dtb = (&tb_all.narrow(0, 1, n_mac - 1) - &tb_all.narrow(0, 0, n_mac - 1)).abs();
                let net_m = &tb_all.narrow(0, 1, n_mac - 1) * &sp_mac.narrow(0, 1, n_mac - 1) - dtb * 1.25e-4;
                let m_cagr = (&net_m + 1.0).clamp_min(0.50).log().mean(Kind::Float) * 252.0;
                let m_var = net_m.var(false) * 252.0;
                let km5 = (((n_mac - 1) as f64 * 0.05).ceil() as i64).clamp(1, n_mac - 1);
                let m_cvar = net_m.neg().topk(km5, 0, true, false).0.mean(Kind::Float) * 252.0_f64.sqrt();
                let m_down = net_m.neg().relu().square().mean(Kind::Float).clamp_min(1e-7).sqrt();
                let m_sort = (net_m.mean(Kind::Float) / m_down * 252.0_f64.sqrt()).clamp(-4.0, 4.0);
                let l_kelly = -(m_cagr - m_var * (0.5 * args.kelly_gamma) - m_cvar * args.cvar_weight + m_sort * 0.25);
                l_pol = l_pol + l_kelly * 1.50;

                l_pol.backward();
                opt_pol.step();

                if pstep == args.policy_steps {
                    println!(
                        "    [S2 yr={yr} ({:5.1}s)] OOF policy converged: calCAGR={:+.1}% calAlphaSh={:+.2}",
                        t_yr.elapsed().as_secs_f64(), cal_cagr * 100.0, cal_ash
                    );
                }
            }
            pol_vs.save(run_dir.join("policy_oof.safetensors"))?;
        } else {
            mac_vs.load(run_dir.join("macro_risk.safetensors"))?;
            pol_vs.load(run_dir.join("policy_oof.safetensors"))?;
        }

        // ================= STRICTLY OUT-OF-SAMPLE EVALUATION ON `eval_days` =================
        let pv_ev = tch::no_grad(|| mac_net.forward(&har_ev, &str_ev));
        let tv_ev_v: Vec<f32> = Vec::try_from(spy_fwd_lvol_gpu.index_select(0, &ev_idx_t).to_device(Device::Cpu)).unwrap();
        let pv_ev_v: Vec<f32> = Vec::try_from(pv_ev.to_device(Device::Cpu)).unwrap();
        let vol_corr = {
            let m1: f64 = pv_ev_v.iter().map(|&v| f64::from(v)).sum::<f64>() / pv_ev_v.len().max(1) as f64;
            let m2: f64 = tv_ev_v.iter().map(|&v| f64::from(v)).sum::<f64>() / tv_ev_v.len().max(1) as f64;
            let (mut num, mut d1, mut d2) = (0.0, 0.0, 0.0);
            for (&a, &b) in pv_ev_v.iter().zip(tv_ev_v.iter()) {
                let da = f64::from(a) - m1;
                let db = f64::from(b) - m2;
                num += da * db; d1 += da * da; d2 += db * db;
            }
            if d1 > 1e-12 && d2 > 1e-12 { num / (d1 * d2).sqrt() } else { 0.0 }
        };

        let n_ev = eval_days.len() as i64;
        let liq_ev = liq_gpu.index_select(0, &ev_idx_t);
        let beta_ev = beta_gpu.index_select(0, &ev_idx_t);
        let pol_ev = tch::no_grad(|| {
            policy.forward(
                &mu_a_ev.unsqueeze(0),
                &mu_b_ev.unsqueeze(0),
                &std_ev.unsqueeze(0),
                &lrv_ev.unsqueeze(0),
                &econ_gpu.index_select(0, &ev_idx_t).unsqueeze(0),
                &beta_ev.unsqueeze(0),
                &sec_onehot,
                &pv_ev.unsqueeze(0),
                &liq_ev.unsqueeze(0),
                false,
            )
        });
        let w_aim_s: Vec<f32> = Vec::try_from(pol_ev.w_aim_stock.reshape([n_ev * n]).to_device(Device::Cpu)).unwrap();
        let tb_aim: Vec<f32> = Vec::try_from(pol_ev.target_beta.reshape([n_ev]).to_device(Device::Cpu)).unwrap();
        let a_s: Vec<f32> = Vec::try_from(pol_ev.alpha_stock.reshape([n_ev * n]).to_device(Device::Cpu)).unwrap();
        let d_s: Vec<f32> = Vec::try_from(pol_ev.delta_stock.reshape([n_ev * n]).to_device(Device::Cpu)).unwrap();
        let a_spy: Vec<f32> = Vec::try_from(pol_ev.alpha_spy.reshape([n_ev]).to_device(Device::Cpu)).unwrap();

        let har_w = mac_net.har_weights();
        let (w_fam, rho, sproj, vpow, sig_at, tau_l, tau_s, g_st, b0, pk, hw_l) = policy.diagnostics();
        let mu_blend_ev = (&mu_a_ev * w_fam + &mu_b_ev * (1.0 - w_fam)).reshape([n_ev * n * nh]).to_device(Device::Cpu);
        let mu_ev: Vec<f32> = Vec::try_from(mu_blend_ev).unwrap();
        let (ric, sric, sicir) = eval_swing_ic(&panel, &eval_days, &mu_ev);
        let yr_logs = evaluate_e2e_oos(&panel, &eval_days, &w_aim_s, &tb_aim, &a_s, &d_s, &a_spy, sig_at, Some(&mut stock_pnl_acc));
        let bt = summarize_e2e(&yr_logs);

        println!(
            "  [E2E {yr}] ({:.1}s) | VolCorr={:+.2} HAR=[{:.2},{:.2},{:.2},{:.2}] | wA={:.2} rho={:.2} sp={:.2} vp={:.2} sat={:.1}% tau={:.2}/{:.2} g={:.2} b0={:.2} p={:.2} hw=[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}]",
            t_yr.elapsed().as_secs_f64(), vol_corr, har_w[0], har_w[1], har_w[2], har_w[3],
            w_fam, rho, sproj, vpow, sig_at * 100.0, tau_l, tau_s, g_st, b0, pk,
            hw_l[0], hw_l[1], hw_l[2], hw_l[3], hw_l[4], hw_l[5]
        );
        for hi in 0..6 {
            println!("    {:3}: RankIC={:+.5} | SecRIC={:+.5} (ICIR={:+.2})", SWING_LABELS[hi], ric[hi], sric[hi], sicir[hi]);
        }
        println!(
            "  [E2E {yr} FULL]  CAGR={:+.2}% | NetSh={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | Sortino={:+.2} | Vol={:.1}% | DD={:.2}% | Calmar={:.2}",
            bt.net_cagr_pct, bt.net_sharpe, bt.net_sharpe_se, bt.gross_sharpe, bt.net_sharpe_2x, bt.net_sharpe_3x,
            bt.sortino, bt.ann_vol_pct, bt.max_dd_pct, bt.calmar
        );
        println!(
            "  [E2E {yr} BOOK]  Gross={:.2} (L={:.2}/S={:.2}/SPY={:+.2}) | NetBeta={:+.2} | Tickers={:.0}L/{:.0}S | TO/d={:.3} | BE={:.1}bps | Cost={:.2}%/{:.2}%",
            bt.avg_gross, bt.avg_long_g, bt.avg_short_g, bt.avg_spy_w, bt.avg_net_beta,
            bt.avg_n_long, bt.avg_n_short, bt.daily_turnover, bt.breakeven_bps, bt.trade_cost_ann_pct, bt.borrow_cost_ann_pct
        );
        println!(
            "  [E2E {yr} ALPHA] Pure Beta=0 Stock Alpha: NetSh={:+.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}%",
            bt.alpha_net_sharpe, bt.alpha_net_sharpe_2x, bt.alpha_net_sharpe_3x, bt.alpha_cagr_pct, bt.alpha_dd_pct
        );

        all_logs.extend(yr_logs);
    }

    let tot = summarize_e2e(&all_logs);
    println!("\n==================== COMBINED {}-YEAR BILEVEL OOF E2E NEURAL PORTFOLIO ({} TRADING DAYS) ====================", years.len(), tot.n_days);
    println!(
        "  SPY Buy&Hold  : Sharpe={:+.3} | CAGR={:+.2}% | MaxDD={:.2}%",
        tot.spy_sharpe, tot.spy_cagr_pct, tot.spy_dd_pct
    );
    println!(
        "  E2E PureAlpha : NetSharpe={:+.3} (2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | MaxDD={:.2}% (Beta=0.000 stock-selection alpha)",
        tot.alpha_net_sharpe, tot.alpha_net_sharpe_2x, tot.alpha_net_sharpe_3x, tot.alpha_cagr_pct, tot.alpha_dd_pct
    );
    println!(
        "  E2E FULL BOOK : NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | Sortino={:+.2} | CAGR={:+.2}% | Vol={:.1}% | MaxDD={:.2}% | Calmar={:.2}",
        tot.net_sharpe, tot.net_sharpe_se, tot.gross_sharpe, tot.net_sharpe_2x, tot.net_sharpe_3x,
        tot.sortino, tot.net_cagr_pct, tot.ann_vol_pct, tot.max_dd_pct, tot.calmar
    );
    println!(
        "  E2E BOOK META : Gross={:.2} (L={:.2}/S={:.2}/SPY={:+.2}) | NetBeta={:+.2} | Active={:.0}L/{:.0}S | TO/d={:.3} | BE={:.1}bps | Cost(tr/bor)={:.2}%/{:.2}%",
        tot.avg_gross, tot.avg_long_g, tot.avg_short_g, tot.avg_spy_w, tot.avg_net_beta,
        tot.avg_n_long, tot.avg_n_short, tot.daily_turnover, tot.breakeven_bps, tot.trade_cost_ann_pct, tot.borrow_cost_ann_pct
    );

    if let Some(ref out_path) = args.output {
        if let Some(p) = out_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut s = String::from("ts_ms,spy,e2e_g,e2e_n1,e2e_n2,e2e_n3,alpha_n1,long_g,short_g,w_spy,net_beta,n_long,n_short,turnover\n");
        for r in &all_logs {
            s.push_str(&format!(
                "{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.5},{:.5},{:.5},{:.5},{},{},{:.6}\n",
                r.ts_ms, r.spy, r.e2e_g, r.e2e_n1, r.e2e_n2, r.e2e_n3, r.alpha_n1,
                r.long_g, r.short_g, r.w_spy, r.net_beta, r.n_long, r.n_short, r.turnover
            ));
        }
        std::fs::write(out_path, s)?;
        println!("Saved E2E daily OOS CSV ({} days) -> {}", all_logs.len(), out_path.display());
    }

    if let Some(ref exp_dir) = args.export_trades {
        std::fs::create_dir_all(exp_dir)?;
        let mut order: Vec<usize> = (0..panel.n_stocks).collect();
        order.sort_by(|&a, &b| stock_pnl_acc[b].0.partial_cmp(&stock_pnl_acc[a].0).unwrap_or(std::cmp::Ordering::Equal));
        let nd_f = all_logs.len().max(1) as f64;
        let mut s = String::from("stock_idx,symbol,sector,total_net_pnl,long_pnl,short_pnl,avg_abs_w,days_long,days_short,n_trades\n");
        for j in order {
            let (tp, lp, sp, aw, dl, ds, nt) = stock_pnl_acc[j];
            let sec = SECTOR_ETFS.get(panel.sector_ids[j] as usize).copied().unwrap_or("UNK");
            s.push_str(&format!(
                "{},{},{},{:.6},{:.6},{:.6},{:.6},{},{},{}\n",
                j, mmap.hdr.symbols[j], sec, tp, lp, sp, aw / nd_f, dl, ds, nt
            ));
        }
        std::fs::write(exp_dir.join("e2e_stock_summary.csv"), s)?;
    }

    Ok(())
}
