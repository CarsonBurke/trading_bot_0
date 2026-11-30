//! Pure-Rust GPU-resident full-universe native 5-minute trainer and multi-family ensemble
//! evaluator wired directly into the train-frozen Boyd–GP Convex MPC Optimizer (`mpc.rs`).

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use super::backtest::{evaluate_predictions_5m, HorizonMetrics5m, IntradayBacktestSummary};
use super::baselines::{
    fit_cs_ridge_5m_on, load_or_freeze_mpc_settings, predict_cs_ridge_5m, FrozenMpcSettings,
};
use super::dataset::{GpuIntraday5mStore, Intraday5mPanel, HORIZONS_5M, N_HORIZONS_5M};
use super::model::{
    block_smoothness_loss, cs_icir_loss, qlike_vol_loss_5m, within_sector_icir_loss,
    Intraday5mArch, Intraday5mModelConfig, Intraday5mNet,
};
use super::mpc::{run_mpc_backtest_5m, subsample_keeping_overnight, ReturnCalibrator5m};
use crate::torch::optim::muon::{Muon, MuonConfig, Orthogonalizer, StepKind};

/// Balanced multi-horizon weights across `[5m, 10m, 20m, 40m, 80m, 160m, 1d, 2d]`.
const LOSS_HW_BALANCED: [f32; N_HORIZONS_5M] = [0.05, 0.07, 0.10, 0.13, 0.15, 0.17, 0.18, 0.15];
/// Short/intraday-focused horizon weights (94% weight on pure exploitable `5m..160m` microstructure,
/// keeping `1d/2d` as light decay-curve auxiliary heads so capacity isn't wasted on macro/sentiment!).
const LOSS_HW_INTRADAY: [f32; N_HORIZONS_5M] = [0.08, 0.12, 0.18, 0.22, 0.20, 0.14, 0.04, 0.02];

#[derive(Clone, Debug, Args)]
pub struct Intraday5mTrainArgs {
    #[arg(long)]
    pub run: String,
    #[arg(long, default_value_os_t = crate::data::ingest::bars_dir())]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub daily_meta_path: PathBuf,
    #[arg(long, default_value_t = 512)]
    pub max_equities: usize,
    #[arg(long, default_value_t = 1)]
    pub decision_stride: usize,
    #[arg(long, default_value_t = 2017)]
    pub start_year: i32,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("intraday_5m_native_N512.cache"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_frozen_mpc.json"))]
    pub mpc_settings_path: PathBuf,
    #[arg(long, value_enum, default_value_t = Intraday5mArch::NeuralTrees)]
    pub arch: Intraday5mArch,
    #[arg(long, default_value_t = 16)]
    pub seq_len: i64,
    #[arg(long, default_value_t = 128)]
    pub d_model: i64,
    #[arg(long, default_value_t = 1)]
    pub n_cross_layers: usize,
    #[arg(long, default_value_t = 3)]
    pub n_dcn_layers: usize,
    #[arg(long, default_value_t = 6)]
    pub n_experts: i64,
    #[arg(long, default_value_t = 20)]
    pub n_latent_factors: i64,
    #[arg(long, default_value_t = 128)]
    pub n_trees: i64,
    #[arg(long, default_value_t = 5)]
    pub tree_depth: usize,
    #[arg(long, default_value_t = 0.30)]
    pub dropout: f64,
    #[arg(long, default_value_t = 12)]
    pub n_blocks: i64,
    #[arg(long, default_value_t = 2)]
    pub block_len: i64,
    #[arg(long, default_value_t = 3500)]
    pub steps: usize,
    #[arg(long, default_value_t = 350)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 6)]
    pub patience: usize,
    #[arg(long, default_value_t = 8.0e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 0.12)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.05)]
    pub feat_noise: f64,
    #[arg(long, default_value_t = 0.10)]
    pub feat_drop: f64,
    #[arg(long, default_value_t = 0.50)]
    pub icir_weight: f64,
    #[arg(long, default_value_t = 1.0)]
    pub w_sec_ic: f64,
    #[arg(long, default_value_t = 0.6)]
    pub w_cs_ic: f64,
    #[arg(long, default_value_t = 0.30)]
    pub w_huber: f64,
    #[arg(long, default_value_t = 0.06)]
    pub w_smooth: f64,
    #[arg(long, default_value_t = 0.25)]
    pub w_vol: f64,
    /// Horizon loss profile: "intraday" (94% weight on 5m..160m) or "balanced" (equalized through 2d).
    #[arg(long, default_value = "intraday")]
    pub horizon_profile: String,
    /// Optional causal liquidity weighting strength in ICIR loss (`0.0` = uniform, `1.0` = up-weight liquid low-spread names).
    #[arg(long, default_value_t = 0.0)]
    pub liq_loss_weight: f64,
    /// `0.0` = strictly uniform sampling across all 7.75 training years (prevents single-regime overfit!).
    #[arg(long, default_value_t = 0.0)]
    pub recency_halflife_frac: f64,
    #[arg(long, default_value_t = 0.993)]
    pub ema_decay: f64,
    #[arg(long, default_value_t = 20261201)]
    pub seed: i64,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub dual_overnight: bool,
    /// Enable Kimi-K3-style compressed-latent sparse Top-2 MoE for `NanoTransformer` (default: dense ReLU^2).
    #[arg(long, default_value_t = false)]
    pub latent_moe: bool,
    /// Use NorMuon + PolarExpress5 (modded-nanogpt optimizer) for 2D Transformer weights + AdamW for 1D/heads.
    #[arg(long, default_value_t = false)]
    pub use_muon: bool,
    /// Muon matrix learning rate when `--use-muon` is enabled (AdamW uses `--lr`).
    #[arg(long, default_value_t = 6.0e-3)]
    pub muon_lr: f64,
}

#[derive(Clone, Debug, Args)]
pub struct Intraday5mEnsembleArgs {
    #[arg(long, value_delimiter = ',')]
    pub runs: Vec<PathBuf>,
    #[arg(long, default_value_os_t = crate::data::ingest::bars_dir())]
    pub bars_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe.json"))]
    pub universe_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub daily_meta_path: PathBuf,
    #[arg(long, default_value_t = 512)]
    pub max_equities: usize,
    #[arg(long, default_value_t = 1)]
    pub decision_stride: usize,
    #[arg(long, default_value_t = 2017)]
    pub start_year: i32,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("intraday_5m_native_N512.cache"))]
    pub cache_path: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::TRAINING_PATH).join("intraday_5m_frozen_mpc.json"))]
    pub mpc_settings_path: PathBuf,
    /// Split to evaluate: "val" or "test".
    #[arg(long, default_value = "val")]
    pub split: String,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, default_value_t = 0.0)]
    pub uncertainty_shrink: f64,
    #[arg(long, default_value_t = 0.0)]
    pub ridge_blend: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Eval5mMpcReport {
    pub split: String,
    pub mean_rank_ic: f64,
    pub mean_sec_rank_ic: f64,
    pub mean_vol_qlike_ratio: f64,
    pub pred: Vec<HorizonMetrics5m>,
    pub calibrator: Option<ReturnCalibrator5m>,
    pub bt_mpc_causal_vol: Option<IntradayBacktestSummary>,
    pub bt_mpc_neural_vol: Option<IntradayBacktestSummary>,
    pub frozen_mpc: Option<FrozenMpcSettings>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Step5mRecord {
    step: usize,
    lr: f64,
    ms_per_step: f64,
    train_loss: f64,
    train_ic: f64,
    train_qlike: f64,
    mean_rank_ic: f64,
    mean_sec_rank_ic: f64,
    mean_vol_qlike_ratio: f64,
    sel_score: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Saved5mMeta {
    pub run: String,
    pub step: usize,
    pub params: usize,
    pub model_config: Intraday5mModelConfig,
    pub val_summary: Eval5mMpcReport,
}

fn gpu_device() -> Result<Device> {
    if !tch::Cuda::is_available() {
        bail!("GPU (ROCm/CUDA) required for intraday_5m GPU training/eval");
    }
    Ok(Device::Cuda(0))
}

struct Split5mPredictions {
    mu_z: Vec<f32>,   // [T * N * H]
    log_rv: Vec<f32>, // [T * N * H]
}

fn predict_split_5m(
    model: &Intraday5mNet,
    store: &GpuIntraday5mStore,
    dec_indices: &[usize],
    seq_len: i64,
    chunk_times: usize,
) -> Split5mPredictions {
    let n_t = dec_indices.len();
    let n_s = store.n_stocks as usize;
    let mut pred_mu = vec![0.0f32; n_t * n_s * N_HORIZONS_5M];
    let mut pred_lrv = vec![0.0f32; n_t * n_s * N_HORIZONS_5M];

    tch::no_grad(|| {
        for start in (0..n_t).step_by(chunk_times.max(1)) {
            let end = (start + chunk_times.max(1)).min(n_t);
            let ids: Vec<i64> = dec_indices[start..end].iter().map(|&v| v as i64).collect();
            let id_t = Tensor::from_slice(&ids).to_device(store.device);
            let batch = store.gather_dec_batch(&id_t, seq_len);
            let out = model.forward(
                &batch.x_stock,
                &batch.x_seq,
                &batch.x_macro,
                &batch.is_overnight,
                &batch.sector_ids,
                &batch.stock_mask,
                false,
            );
            let mu_cpu: Vec<f32> = Vec::try_from(out.mu_z.to_device(Device::Cpu).reshape([-1])).unwrap();
            let lv_cpu: Vec<f32> = Vec::try_from(out.pred_log_rv.to_device(Device::Cpu).reshape([-1])).unwrap();
            pred_mu[start * n_s * N_HORIZONS_5M..end * n_s * N_HORIZONS_5M].copy_from_slice(&mu_cpu);
            pred_lrv[start * n_s * N_HORIZONS_5M..end * n_s * N_HORIZONS_5M].copy_from_slice(&lv_cpu);
        }
    });

    Split5mPredictions {
        mu_z: pred_mu,
        log_rv: pred_lrv,
    }
}

/// Extract per-5m-bar predicted volatility from the `40m–80m` (horizon index 4 = 16 bars) vol head.
fn extract_pred_vol(panel: &Intraday5mPanel, dec_indices: &[usize], log_rv: &[f32]) -> Vec<f64> {
    let n_t = dec_indices.len();
    let n_s = panel.n_stocks;
    let hi_vol = HORIZONS_5M.iter().position(|&h| h >= 16).unwrap_or(0);
    let mut out = vec![0.0f64; n_t * n_s];
    for (k, &dec_i) in dec_indices.iter().enumerate() {
        let base = dec_i * n_s;
        for j in 0..n_s {
            let lrv = f64::from(log_rv[(k * n_s + j) * N_HORIZONS_5M + hi_vol]).clamp(-1.5, 1.5);
            out[k * n_s + j] = f64::from(panel.sigma_bar[base + j]) * lrv.exp();
        }
    }
    out
}

pub fn run_train(args: Intraday5mTrainArgs) -> Result<()> {
    let dev = gpu_device()?;
    tch::manual_seed(args.seed);

    let run_dir = Path::new(shared::paths::TRAINING_PATH)
        .join("intraday_5m_runs")
        .join(&args.run);
    std::fs::create_dir_all(&run_dir)?;

    let panel = Intraday5mPanel::load_or_build(
        &args.bars_dir,
        &args.universe_path,
        Some(&args.daily_meta_path),
        args.max_equities,
        args.decision_stride,
        args.start_year,
        Some(&args.cache_path),
    )?;
    // Train strictly on `panel.inner_train_idx` (2017-01 .. 2023-06, 1,605d) so `panel.inner_cal_idx`
    // (2023-07 .. 2024-09, 304d) stays 100% unseen out-of-fold for unbiased ReturnCalibrator5m fitting!
    let store = GpuIntraday5mStore::new(&panel, dev, args.recency_halflife_frac, true);

    let mcfg = Intraday5mModelConfig {
        f_stock: store.f_stock,
        f_macro: store.f_macro,
        n_sectors: panel.n_sectors,
        seq_len: args.seq_len,
        d_model: args.d_model,
        n_cross_layers: args.n_cross_layers,
        n_dcn_layers: args.n_dcn_layers,
        n_experts: args.n_experts,
        n_latent_factors: args.n_latent_factors,
        n_trees: args.n_trees,
        tree_depth: args.tree_depth,
        dropout: args.dropout,
        arch: args.arch,
        dual_overnight: args.dual_overnight,
        latent_moe: args.latent_moe,
    };

    let vs = nn::VarStore::new(dev);
    let model = Intraday5mNet::new(&vs.root(), &mcfg);
    let mut ema_vs = nn::VarStore::new(dev);
    let ema_model = Intraday5mNet::new(&ema_vs.root(), &mcfg);
    ema_vs.copy(&vs)?;
    ema_vs.freeze();

    let raw_vars: Vec<(String, Tensor)> = vs.variables().into_iter().collect();
    let ema_map = ema_vs.variables();
    let ema_pairs: Vec<(Tensor, Tensor)> = raw_vars
        .iter()
        .map(|(k, r)| (ema_map[k].shallow_clone(), r.shallow_clone()))
        .collect();
    let n_params: usize = raw_vars.iter().map(|(_, t)| t.numel()).sum();
    let batch_times = args.n_blocks * args.block_len.max(1);
    println!(
        "=== Rust Native-5m Train: {} | arch={:?} | params={n_params} | N={} x B={} ({}x{}) | L={} | H={N_HORIZONS_5M} | steps={} ===",
        args.run, args.arch, store.n_stocks, batch_times, args.n_blocks, args.block_len, args.seq_len, args.steps
    );

    enum Opt5m {
        AdamW(nn::Optimizer),
        Muon(Muon),
    }
    let mut opt = if args.use_muon {
        let mut mcfg_opt = MuonConfig {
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
            force_adamw_name_substrings: vec![
                "wide_".into(),
                "sector_emb".into(),
                "deep_mu_o".into(),
                "deep_alpha_o".into(),
                "vol_o".into(),
                "router".into(),
            ],
            quiet: true,
            ..Default::default()
        };
        mcfg_opt.adamw_no_weight_decay_name_substrings = vec![
            "lambdas".into(),
            "alphas".into(),
            "smear".into(),
            "bs".into(),
        ];
        Opt5m::Muon(Muon::new_named(&raw_vars, mcfg_opt))
    } else {
        Opt5m::AdamW(
            nn::AdamW {
                beta1: 0.9,
                beta2: 0.99,
                wd: args.weight_decay,
                eps: 1e-8,
                amsgrad: false,
            }
            .build(&vs, args.lr)?,
        )
    };

    // Fast periodic validation subset during training (every 6th bar of 1-year Val = ~3,200 bars;
    // ZERO Validation Sharpe used in checkpoint selection — pure forecast quality only!).
    let val_step = if panel.decision_stride == 1 { 6 } else { 1 };
    let val_fast_idx: Vec<usize> = panel.val_idx.iter().step_by(val_step).copied().collect();

    let warmup = (args.steps / 10).min(150);
    let lr_at = |step: usize| -> f64 {
        if step < warmup {
            args.lr * (step + 1) as f64 / warmup.max(1) as f64
        } else {
            let prog = (step - warmup) as f64 / (args.steps - warmup).max(1) as f64;
            args.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()))
        }
    };

    let loss_hw: [f32; N_HORIZONS_5M] = match args.horizon_profile.as_str() {
        "balanced" => LOSS_HW_BALANCED,
        _ => LOSS_HW_INTRADAY,
    };
    let mut acc = Tensor::zeros([3], (Kind::Float, dev));
    let mut acc_n = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_step = 0usize;
    let mut no_improve = 0usize;
    let mut history: Vec<Step5mRecord> = Vec::new();
    let mut t_int = Instant::now();

    for step in 1..=args.steps {
        let cur_lr = lr_at(step - 1);
        let lr_ratio = (cur_lr / args.lr.max(1e-12)).clamp(0.0, 2.0);
        match &mut opt {
            Opt5m::AdamW(o) => o.set_lr(cur_lr),
            Opt5m::Muon(m) => {
                m.set_lr(args.muon_lr * lr_ratio);
                m.set_adamw_lr(cur_lr);
            }
        }

        let batch = store.sample_full_batch(args.n_blocks, args.block_len, args.seq_len);
        let liq_loss_w = if args.liq_loss_weight > 0.0 && store.f_stock >= 49 {
            let s = (batch.x_stock.select(-1, 48).to_kind(Kind::Float) * 1.5).sigmoid();
            Some(((&s - 0.5) * args.liq_loss_weight + 1.0).clamp_min(0.25).unsqueeze(-1))
        } else {
            None
        };
        let mut x_stock = if args.feat_noise > 0.0 {
            &batch.x_stock + Tensor::randn_like(&batch.x_stock) * args.feat_noise
        } else {
            batch.x_stock
        };
        if args.feat_drop > 0.0 {
            let keep = Tensor::rand([1, 1, store.f_stock], (Kind::Float, dev))
                .ge(args.feat_drop)
                .to_kind(x_stock.kind());
            x_stock = x_stock * keep * (1.0 / (1.0 - args.feat_drop));
        }

        match &mut opt {
            Opt5m::AdamW(o) => o.zero_grad(),
            Opt5m::Muon(m) => m.zero_grad(),
        }
        let out = model.forward(
            &x_stock,
            &batch.x_seq,
            &batch.x_macro,
            &batch.is_overnight,
            &batch.sector_ids,
            &batch.stock_mask,
            true,
        );

        let l_sec = within_sector_icir_loss(
            &out.mu_z,
            &batch.y_resid,
            &batch.sector_ids,
            &batch.y_valid,
            panel.n_sectors,
            &loss_hw,
            args.icir_weight,
            liq_loss_w.as_ref(),
        );
        let (l_cs, tr_ic) = cs_icir_loss(
            &out.mu_z,
            &batch.y_exec_z,
            &batch.y_valid,
            &loss_hw,
            args.icir_weight,
            liq_loss_w.as_ref(),
        );

        let mf = batch.y_valid.to_kind(Kind::Float);
        let l_huber = (out.mu_z.huber_loss(&batch.y_resid, tch::Reduction::None, 2.0) * &mf)
            .sum(Kind::Float)
            / mf.sum(Kind::Float).clamp_min(1.0);
        let l_smooth = block_smoothness_loss(&out.mu_z, &batch.y_valid, args.block_len);
        let l_vol = qlike_vol_loss_5m(&out.pred_log_rv, &batch.y_log_rv, &batch.y_valid);

        let loss = &l_sec * args.w_sec_ic
            + &l_cs * args.w_cs_ic
            + &l_huber * args.w_huber
            + &l_smooth * args.w_smooth
            + &l_vol * args.w_vol;

        loss.backward();
        match &mut opt {
            Opt5m::AdamW(o) => {
                o.clip_grad_norm(1.5);
                o.step();
            }
            Opt5m::Muon(m) => {
                // Clip global gradient norm across trainable vars before NorMuon + PolarExpress5 step
                tch::no_grad(|| {
                    let mut sq = 0.0f64;
                    for (_, p) in &raw_vars {
                        let g = p.grad();
                        if g.defined() {
                            sq += g.to_kind(Kind::Float).square().sum(Kind::Float).double_value(&[]);
                        }
                    }
                    let gn = sq.sqrt();
                    if gn > 1.5 && gn.is_finite() {
                        let sc = 1.5 / gn;
                        for (_, p) in &raw_vars {
                            let mut g = p.grad();
                            if g.defined() {
                                let _ = g.g_mul_scalar_(sc);
                            }
                        }
                    }
                });
                m.step(StepKind::Primary);
            }
        }

        let decay = args.ema_decay.min((1.0 + step as f64) / (10.0 + step as f64));
        tch::no_grad(|| {
            for (pe, pr) in &ema_pairs {
                let _ = pe.shallow_clone().lerp_(pr, 1.0 - decay);
            }
            acc += Tensor::stack(&[loss.detach(), tr_ic.detach(), l_vol.detach()], 0);
        });
        acc_n += 1;

        if step % args.eval_every == 0 || step == args.steps {
            tch::Cuda::synchronize(0);
            let ms_per_step = t_int.elapsed().as_secs_f64() / acc_n.max(1) as f64 * 1e3;
            let means: Vec<f32> = Vec::try_from((&acc / acc_n.max(1) as f64).to_device(Device::Cpu)).unwrap();
            let _ = acc.zero_();
            acc_n = 0;

            let val_preds = predict_split_5m(&ema_model, &store, &val_fast_idx, args.seq_len, 48);
            let metrics = evaluate_predictions_5m(&panel, &val_fast_idx, &val_preds.mu_z, Some(&val_preds.log_rv));
            let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
            let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
            let hw_sum: f64 = loss_hw.iter().map(|&w| f64::from(w)).sum::<f64>().max(1e-8);
            let w_ric: f64 = metrics
                .iter()
                .zip(loss_hw.iter())
                .map(|(m, &w)| m.rank_ic * f64::from(w))
                .sum::<f64>()
                / hw_sum;
            let w_sric: f64 = metrics
                .iter()
                .zip(loss_hw.iter())
                .map(|(m, &w)| m.sec_rank_ic * f64::from(w))
                .sum::<f64>()
                / hw_sum;
            let mean_ql = metrics
                .iter()
                .map(|m| m.vol_qlike_ratio.unwrap_or(1.0))
                .sum::<f64>()
                / metrics.len() as f64;
            // Pure forecast-quality selection aligned to horizon profile (100% immune to Validation Sharpe peeking!)
            let sel_score = 120.0 * w_sric + 80.0 * w_ric - 0.15 * mean_ql;

            let m_80m = &metrics[4]; // 16 bars = 80m
            let m_1d = &metrics[6];  // 78 bars = 1d
            let m_2d = &metrics[7];  // 156 bars = 2d
            println!(
                "[step {:4}/{}] {:5.1} ms/step | tr_loss={:.3} tr_ic={:+.4} | VAL mean_RIC={:+.5} SecRIC={:+.5} | 80m/1d/2d SecRIC={:+.4}/{:+.4}/{:+.4} | mean_QL={:.4} | sel={:+.3}",
                step, args.steps, ms_per_step, means[0], means[1],
                mean_ric, mean_sric,
                m_80m.sec_rank_ic, m_1d.sec_rank_ic, m_2d.sec_rank_ic,
                mean_ql, sel_score
            );

            let rec = Step5mRecord {
                step,
                lr: cur_lr,
                ms_per_step,
                train_loss: f64::from(means[0]),
                train_ic: f64::from(means[1]),
                train_qlike: f64::from(means[2]),
                mean_rank_ic: mean_ric,
                mean_sec_rank_ic: mean_sric,
                mean_vol_qlike_ratio: mean_ql,
                sel_score,
            };
            history.push(rec);
            if sel_score > best_score {
                best_score = sel_score;
                best_step = step;
                no_improve = 0;
                ema_vs.save(run_dir.join("best.safetensors"))?;
            } else {
                no_improve += 1;
                if no_improve >= args.patience && step >= args.eval_every * 3 {
                    println!("Early stopping at step {step} (no forecast IC improvement for {no_improve} evals).");
                    break;
                }
            }
            std::fs::write(run_dir.join("history.json"), serde_json::to_string_pretty(&history)?)?;
            t_int = Instant::now();
        }
    }

    // Final full native-5m Validation evaluation of best checkpoint through train-frozen Boyd-GP MPC!
    // Calibrate STRICTLY OUT-OF-FOLD on `panel.inner_cal_idx` (304 unseen days) — ZERO in-sample optimism!
    ema_vs.load(run_dir.join("best.safetensors"))?;
    let frozen = load_or_freeze_mpc_settings(&panel, &args.mpc_settings_path, false)?;
    let oof_cal_idx = subsample_keeping_overnight(
        &panel,
        &panel.inner_cal_idx,
        if panel.decision_stride == 1 { 2 } else { 1 },
    );
    let oof_preds = predict_split_5m(&ema_model, &store, &oof_cal_idx, args.seq_len, 48);
    let cal = ReturnCalibrator5m::fit(&panel, &oof_cal_idx, &oof_preds.mu_z, frozen.shrink_kappa);

    let val_preds = predict_split_5m(&ema_model, &store, &panel.val_idx, args.seq_len, 48);
    let metrics = evaluate_predictions_5m(&panel, &panel.val_idx, &val_preds.mu_z, Some(&val_preds.log_rv));
    let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_ql = metrics.iter().map(|m| m.vol_qlike_ratio.unwrap_or(1.0)).sum::<f64>() / metrics.len() as f64;

    let (bt_causal, _) = run_mpc_backtest_5m(&panel, &panel.val_idx, &val_preds.mu_z, None, &cal, &frozen.mpc, "val");
    let pvol = extract_pred_vol(&panel, &panel.val_idx, &val_preds.log_rv);
    let (bt_nvol, _) = run_mpc_backtest_5m(&panel, &panel.val_idx, &val_preds.mu_z, Some(&pvol), &cal, &frozen.mpc, "val");

    println!(
        "\n=== Best {} (step={best_step}) Full Native-5m VAL | mean_RIC={mean_ric:+.5} mean_SecRIC={mean_sric:+.5} mean_QL={mean_ql:.4} ===",
        args.run
    );
    for (hi, m) in metrics.iter().enumerate() {
        println!(
            "  {:4} ({:3}b): RankIC={:+.5} (ICIR={:+.2}) | SecRIC={:+.5} (ICIR={:+.2}) | QL={:.4} | cal_beta={:+.4} (t={:+.1})",
            m.label, m.horizon_bars, m.rank_ic, m.rank_icir, m.sec_rank_ic, m.sec_rank_icir,
            m.vol_qlike_ratio.unwrap_or(1.0), cal.global_beta[hi], cal.global_tstat[hi]
        );
    }
    println!(
        "  MPC (causal vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_causal.net_sharpe, bt_causal.net_sharpe_se, bt_causal.gross_sharpe, bt_causal.intraday_gross_sharpe, bt_causal.overnight_gross_sharpe,
        bt_causal.net_sharpe_2x, bt_causal.net_sharpe_3x, bt_causal.net_cagr_pct, bt_causal.max_dd_pct, bt_causal.daily_turnover, bt_causal.avg_gross, bt_causal.breakeven_bps
    );
    println!(
        "  MPC (neural vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_nvol.net_sharpe, bt_nvol.net_sharpe_se, bt_nvol.gross_sharpe, bt_nvol.intraday_gross_sharpe, bt_nvol.overnight_gross_sharpe,
        bt_nvol.net_sharpe_2x, bt_nvol.net_sharpe_3x, bt_nvol.net_cagr_pct, bt_nvol.max_dd_pct, bt_nvol.daily_turnover, bt_nvol.avg_gross, bt_nvol.breakeven_bps
    );

    let val_rep = Eval5mMpcReport {
        split: "val".into(),
        mean_rank_ic: mean_ric,
        mean_sec_rank_ic: mean_sric,
        mean_vol_qlike_ratio: mean_ql,
        pred: metrics,
        calibrator: Some(cal),
        bt_mpc_causal_vol: Some(bt_causal),
        bt_mpc_neural_vol: Some(bt_nvol),
        frozen_mpc: Some(frozen),
    };
    let meta = Saved5mMeta {
        run: args.run.clone(),
        step: best_step,
        params: n_params,
        model_config: mcfg,
        val_summary: val_rep,
    };
    std::fs::write(run_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

/// Cross-sectionally standardize and combine ensemble member predictions in parallel across timestamps.
fn combine_member_preds(
    panel: &Intraday5mPanel,
    dec_indices: &[usize],
    member_mus: &[Vec<f32>],
    member_lrvs: &[Vec<f32>],
    uncertainty_shrink: f64,
    ridge_preds: Option<&[f32]>,
    ridge_blend: f64,
) -> (Vec<f32>, Vec<f32>) {
    let n_t = dec_indices.len();
    let n_s = panel.n_stocks;
    let m_cnt = member_mus.len();
    let stride = n_s * N_HORIZONS_5M;
    let mut ens_mu = vec![0.0f32; n_t * stride];
    let mut ens_lrv = vec![0.0f32; n_t * stride];

    ens_mu
        .par_chunks_mut(stride)
        .zip(ens_lrv.par_chunks_mut(stride))
        .enumerate()
        .for_each(|(k, (dst_mu, dst_lv))| {
            let base_el = dec_indices[k] * n_s;
            let mut sum_m = vec![0.0f64; n_s];
            let mut sq_m = vec![0.0f64; n_s];
            for hi in 0..N_HORIZONS_5M {
                sum_m.fill(0.0);
                sq_m.fill(0.0);
                for m in 0..m_cnt {
                    let (mut mu_cs, mut cnt) = (0.0, 0usize);
                    for j in 0..n_s {
                        if panel.eligible[base_el + j] {
                            mu_cs += f64::from(member_mus[m][k * stride + j * N_HORIZONS_5M + hi]);
                            cnt += 1;
                        }
                    }
                    let mean = mu_cs / cnt.max(1) as f64;
                    let mut var = 0.0;
                    for j in 0..n_s {
                        if panel.eligible[base_el + j] {
                            let d = f64::from(member_mus[m][k * stride + j * N_HORIZONS_5M + hi]) - mean;
                            var += d * d;
                        }
                    }
                    let sd = (var / cnt.max(1) as f64).sqrt().max(1e-6);
                    for j in 0..n_s {
                        let z = (f64::from(member_mus[m][k * stride + j * N_HORIZONS_5M + hi]) - mean) / sd;
                        sum_m[j] += z;
                        sq_m[j] += z * z;
                    }
                }
                for j in 0..n_s {
                    let mean = sum_m[j] / m_cnt as f64;
                    let std = ((sq_m[j] / m_cnt as f64) - mean * mean).max(0.0).sqrt();
                    let shrunk = if uncertainty_shrink > 0.0 && m_cnt > 1 {
                        mean / (1.0 + uncertainty_shrink * std)
                    } else {
                        mean
                    };
                    dst_mu[j * N_HORIZONS_5M + hi] = shrunk as f32;
                    let mut lv = 0.0;
                    for m in 0..m_cnt {
                        lv += f64::from(member_lrvs[m][k * stride + j * N_HORIZONS_5M + hi]);
                    }
                    dst_lv[j * N_HORIZONS_5M + hi] = (lv / m_cnt as f64) as f32;
                }
                if let Some(rp) = ridge_preds {
                    let rb = ridge_blend.clamp(0.0, 0.9);
                    let (mut sr, mut cr) = (0.0, 0usize);
                    for j in 0..n_s {
                        if panel.eligible[base_el + j] {
                            sr += f64::from(rp[k * stride + j * N_HORIZONS_5M + hi]);
                            cr += 1;
                        }
                    }
                    let mr = sr / cr.max(1) as f64;
                    let mut vr = 0.0;
                    for j in 0..n_s {
                        if panel.eligible[base_el + j] {
                            let d = f64::from(rp[k * stride + j * N_HORIZONS_5M + hi]) - mr;
                            vr += d * d;
                        }
                    }
                    let sdr = (vr / cr.max(1) as f64).sqrt().max(1e-6);
                    for j in 0..n_s {
                        let zr = (f64::from(rp[k * stride + j * N_HORIZONS_5M + hi]) - mr) / sdr;
                        let oi = j * N_HORIZONS_5M + hi;
                        dst_mu[oi] = ((1.0 - rb) * f64::from(dst_mu[oi]) + rb * zr) as f32;
                    }
                }
            }
        });
    (ens_mu, ens_lrv)
}

pub fn run_ensemble_eval(args: Intraday5mEnsembleArgs) -> Result<()> {
    let dev = gpu_device()?;
    ensure!(!args.runs.is_empty(), "provide at least one --runs entry");

    let panel = Intraday5mPanel::load_or_build(
        &args.bars_dir,
        &args.universe_path,
        Some(&args.daily_meta_path),
        args.max_equities,
        args.decision_stride,
        args.start_year,
        Some(&args.cache_path),
    )?;
    let frozen = load_or_freeze_mpc_settings(&panel, &args.mpc_settings_path, false)?;
    let store = GpuIntraday5mStore::new(&panel, dev, 0.0, true);
    let dec_indices: &[usize] = match args.split.as_str() {
        "val" => &panel.val_idx,
        "test" => &panel.test_idx,
        other => bail!("unknown split `{other}`; expected val or test"),
    };
    // Strictly OUT-OF-FOLD calibration window (`inner_cal_idx`, 304 unseen days)!
    let cal_train_idx = subsample_keeping_overnight(
        &panel,
        &panel.inner_cal_idx,
        if panel.decision_stride == 1 { 2 } else { 1 },
    );

    let mut tr_mus: Vec<Vec<f32>> = Vec::with_capacity(args.runs.len());
    let mut tr_lrvs: Vec<Vec<f32>> = Vec::with_capacity(args.runs.len());
    let mut ev_mus: Vec<Vec<f32>> = Vec::with_capacity(args.runs.len());
    let mut ev_lrvs: Vec<Vec<f32>> = Vec::with_capacity(args.runs.len());
    let mut member_names: Vec<String> = Vec::with_capacity(args.runs.len());

    for r in &args.runs {
        let dir = if r.is_dir() {
            r.clone()
        } else {
            Path::new(shared::paths::TRAINING_PATH)
                .join("intraday_5m_runs")
                .join(r)
        };
        let meta: Saved5mMeta = serde_json::from_str(
            &std::fs::read_to_string(dir.join("meta.json"))
                .with_context(|| format!("read {}", dir.join("meta.json").display()))?,
        )?;
        let mut vs = nn::VarStore::new(dev);
        let model = Intraday5mNet::new(&vs.root(), &meta.model_config);
        vs.load(dir.join("best.safetensors"))?;
        let ptr = predict_split_5m(&model, &store, &cal_train_idx, meta.model_config.seq_len, 48);
        let pev = predict_split_5m(&model, &store, dec_indices, meta.model_config.seq_len, 48);
        member_names.push(meta.run);
        tr_mus.push(ptr.mu_z);
        tr_lrvs.push(ptr.log_rv);
        ev_mus.push(pev.mu_z);
        ev_lrvs.push(pev.log_rv);
    }

    let (ridge_tr, ridge_ev) = if args.ridge_blend > 0.0 {
        let (w, _) = fit_cs_ridge_5m_on(&panel, &panel.inner_train_idx);
        (
            Some(predict_cs_ridge_5m(&panel, &cal_train_idx, &w)),
            Some(predict_cs_ridge_5m(&panel, dec_indices, &w)),
        )
    } else {
        (None, None)
    };

    let (ens_tr_mu, _) = combine_member_preds(
        &panel,
        &cal_train_idx,
        &tr_mus,
        &tr_lrvs,
        args.uncertainty_shrink,
        ridge_tr.as_deref(),
        args.ridge_blend,
    );
    let (ens_ev_mu, ens_ev_lrv) = combine_member_preds(
        &panel,
        dec_indices,
        &ev_mus,
        &ev_lrvs,
        args.uncertainty_shrink,
        ridge_ev.as_deref(),
        args.ridge_blend,
    );

    // Strictly train-only Empirical-Bayes calibration!
    let cal = ReturnCalibrator5m::fit(&panel, &cal_train_idx, &ens_tr_mu, frozen.shrink_kappa);
    let metrics = evaluate_predictions_5m(&panel, dec_indices, &ens_ev_mu, Some(&ens_ev_lrv));
    let mean_ric = metrics.iter().map(|m| m.rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_sric = metrics.iter().map(|m| m.sec_rank_ic).sum::<f64>() / metrics.len() as f64;
    let mean_ql = metrics.iter().map(|m| m.vol_qlike_ratio.unwrap_or(1.0)).sum::<f64>() / metrics.len() as f64;

    let (bt_causal, day_ret_causal) =
        run_mpc_backtest_5m(&panel, dec_indices, &ens_ev_mu, None, &cal, &frozen.mpc, &args.split);
    let pvol = extract_pred_vol(&panel, dec_indices, &ens_ev_lrv);
    let (bt_nvol, day_ret_nvol) =
        run_mpc_backtest_5m(&panel, dec_indices, &ens_ev_mu, Some(&pvol), &cal, &frozen.mpc, &args.split);

    println!(
        "\n=== Native-5m MPC Ensemble [{}] ({}) | ridge_blend={:.2} unc_shrink={:.2} | frozen gamma={:.1} kappa={:.1} ===",
        member_names.join(" + "),
        args.split,
        args.ridge_blend,
        args.uncertainty_shrink,
        frozen.mpc.risk_aversion,
        frozen.shrink_kappa,
    );
    println!(
        "  mean_RankIC={mean_ric:+.5} | mean_SecRankIC={mean_sric:+.5} | mean_VolQLIKE/pers={mean_ql:.4}"
    );
    for (hi, m) in metrics.iter().enumerate() {
        println!(
            "  {:4} ({:3}b): RankIC={:+.5} (ICIR={:+.2}) | SecRIC={:+.5} (ICIR={:+.2}) | QL={:.4} | cal_beta={:+.4} (t={:+.1})",
            m.label, m.horizon_bars, m.rank_ic, m.rank_icir, m.sec_rank_ic, m.sec_rank_icir,
            m.vol_qlike_ratio.unwrap_or(1.0), cal.global_beta[hi], cal.global_tstat[hi]
        );
    }
    println!(
        "  MPC (causal vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_causal.net_sharpe, bt_causal.net_sharpe_se, bt_causal.gross_sharpe, bt_causal.intraday_gross_sharpe, bt_causal.overnight_gross_sharpe,
        bt_causal.net_sharpe_2x, bt_causal.net_sharpe_3x, bt_causal.net_cagr_pct, bt_causal.max_dd_pct, bt_causal.calmar, bt_causal.daily_turnover, bt_causal.avg_gross, bt_causal.breakeven_bps
    );
    println!(
        "  MPC (neural vol): NetSharpe={:+.3}±{:.3} (Gross={:+.3} [in={:+.2} ov={:+.2}], 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | DD={:.2}% | Calmar={:.2} | TO/d={:.3} | GrossW={:.2} | BE={:.1}bps",
        bt_nvol.net_sharpe, bt_nvol.net_sharpe_se, bt_nvol.gross_sharpe, bt_nvol.intraday_gross_sharpe, bt_nvol.overnight_gross_sharpe,
        bt_nvol.net_sharpe_2x, bt_nvol.net_sharpe_3x, bt_nvol.net_cagr_pct, bt_nvol.max_dd_pct, bt_nvol.calmar, bt_nvol.daily_turnover, bt_nvol.avg_gross, bt_nvol.breakeven_bps
    );

    // Honest half-split stability diagnostic (first half vs second half of the evaluation split!)
    let half = day_ret_causal.len() / 2;
    if half >= 20 {
        let sh = |rs: &[f64]| -> f64 {
            let m = rs.iter().sum::<f64>() / rs.len() as f64;
            let v = rs.iter().map(|&r| (r - m).powi(2)).sum::<f64>() / rs.len() as f64;
            if v > 1e-16 { m / v.sqrt() * 252.0_f64.sqrt() } else { 0.0 }
        };
        println!(
            "  Half-split NetSharpe stability ({}d / {}d): causal_vol=({:+.2} / {:+.2}) | neural_vol=({:+.2} / {:+.2})",
            half,
            day_ret_causal.len() - half,
            sh(&day_ret_causal[..half]),
            sh(&day_ret_causal[half..]),
            sh(&day_ret_nvol[..half]),
            sh(&day_ret_nvol[half..]),
        );
    }

    let rep = Eval5mMpcReport {
        split: args.split,
        mean_rank_ic: mean_ric,
        mean_sec_rank_ic: mean_sric,
        mean_vol_qlike_ratio: mean_ql,
        pred: metrics,
        calibrator: Some(cal),
        bt_mpc_causal_vol: Some(bt_causal),
        bt_mpc_neural_vol: Some(bt_nvol),
        frozen_mpc: Some(frozen),
    };
    if let Some(out_path) = args.output {
        if let Some(p) = out_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(&out_path, serde_json::to_string_pretty(&rep)?)?;
        println!("Saved native 5m MPC ensemble report -> {}", out_path.display());
    }
    Ok(())
}
