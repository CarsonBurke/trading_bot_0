//! Pure-Rust GPU-resident trainer, GPU benchmark, and multi-model ensemble evaluator for `panel_alpha`.
//!
//! Runs natively on BOTH AMD ROCm (R9700 / gfx1201) and NVIDIA CUDA (5090 / sm_120):
//!   - Entire synchronized market panel resident in VRAM (zero PCIe/CPU stall)
//!   - Native BF16 + Flash/AOTriton SDPA + HIPGraph/CUDAGraph capture
//!   - Hybrid Muon (5-step Polar Express Newton-Schulz) for 2D trunk weights + AdamW for heads/embeddings
//!   - EMA shadow weights evaluated on validation
//!   - Full realistic next-open cost-net backtest at every evaluation checkpoint + autocull patience
//!   - Locked terminal test evaluation (`evaluate-panel-ensemble --split test`) touched ONLY once!

use anyhow::{ensure, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{nn, nn::OptimizerConfig, Device, Kind, Tensor};

use super::backtest::{
    blend_horizon_alpha, evaluate_predictions, run_backtest, BacktestConfig, BacktestSummary,
    HorizonMetrics,
};
use super::dataset::{GpuPanelStore, MarketPanel, HORIZONS, N_HORIZONS};
use super::model::{
    cross_sectional_ic_loss, differentiable_portfolio_loss, differentiable_turnover_loss,
    listnet_tail_loss, qlike_vol_loss, student_t_nll, within_sector_ic_loss, MarketPanelNet,
    PanelArch, PanelModelConfig,
};

#[derive(Clone, Debug, Args)]
pub struct PanelTrainArgs {
    #[arg(long)]
    pub run: String,
    #[arg(long, default_value_os_t = crate::data::ingest::bars_dir())]
    pub data_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub meta_path: PathBuf,
    #[arg(long, default_value_t = 750)]
    pub min_bars: usize,
    #[arg(long, value_enum, default_value_t = PanelArch::Panel)]
    pub arch: PanelArch,
    #[arg(long, default_value_t = 64)]
    pub seq_len: i64,
    #[arg(long, default_value_t = 256)]
    pub d_model: i64,
    #[arg(long, default_value_t = 4)]
    pub n_heads: i64,
    #[arg(long, default_value_t = 4)]
    pub n_temporal_layers: usize,
    #[arg(long, default_value_t = 2)]
    pub n_cross_layers: usize,
    #[arg(long, default_value_t = 16)]
    pub n_latent_factors: i64,
    #[arg(long, default_value_t = 768)]
    pub ffn_hidden: i64,
    #[arg(long, default_value_t = 0.15)]
    pub dropout: f64,
    #[arg(long, default_value_t = 8)]
    pub batch_dates: i64,
    #[arg(long, default_value_t = 256)]
    pub n_stocks_sample: i64,
    #[arg(long, default_value_t = 2000)]
    pub steps: usize,
    #[arg(long, default_value_t = 250)]
    pub eval_every: usize,
    #[arg(long, default_value_t = 4)]
    pub patience: usize,
    #[arg(long, default_value_t = 0.012)]
    pub lr_muon: f64,
    #[arg(long, default_value_t = 1.0e-3)]
    pub lr_adam: f64,
    #[arg(long, default_value_t = 0.03)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.40)]
    pub w_nll: f64,
    #[arg(long, default_value_t = 1.00)]
    pub w_ic: f64,
    #[arg(long, default_value_t = 0.80)]
    pub w_alpha_ic: f64,
    #[arg(long, default_value_t = 0.15)]
    pub w_listnet: f64,
    #[arg(long, default_value_t = 0.35)]
    pub w_port: f64,
    #[arg(long, default_value_t = 0.25)]
    pub w_vol: f64,
    #[arg(long, default_value_t = 0.10)]
    pub w_exc: f64,
    #[arg(long, default_value_t = 0.05)]
    pub feat_noise: f64,
    #[arg(long, default_value_t = 0.08)]
    pub feat_drop: f64,
    #[arg(long, default_value_t = false)]
    pub turnover_aware: bool,
    #[arg(long, default_value_t = 2)]
    pub block_len: i64,
    #[arg(long, default_value_t = 0.10)]
    pub cost_rate_z: f64,
    #[arg(long, default_value_t = 0.15)]
    pub w_smooth: f64,
    #[arg(long, default_value_t = 0.50)]
    pub w_sector_ic: f64,
    #[arg(long, default_value_t = false)]
    pub cost_aware_qp: bool,
    #[arg(long, default_value_t = 1.5)]
    pub cost_aversion: f64,
    #[arg(long, default_value_t = 0.20)]
    pub eval_rebalance_alpha: f64,
    #[arg(long, default_value_t = 0.20)]
    pub eval_top_k: f64,
    #[arg(long, default_value_t = 0.992)]
    pub ema_decay: f64,
    #[arg(long, default_value_t = 20261129)]
    pub seed: i64,
    #[arg(long, default_value_t = false)]
    pub no_macro_film: bool,
}

#[derive(Clone, Debug, Args)]
pub struct PanelBenchArgs {
    #[arg(long, default_value_t = 20)]
    pub iters: usize,
}

#[derive(Clone, Debug, Args)]
pub struct PanelEnsembleArgs {
    /// Comma-separated run directories under training/panel_runs/ (or explicit paths).
    #[arg(long, value_delimiter = ',')]
    pub runs: Vec<PathBuf>,
    #[arg(long, default_value_os_t = crate::data::ingest::bars_dir())]
    pub data_dir: PathBuf,
    #[arg(long, default_value_os_t = PathBuf::from(shared::paths::DATA_PATH).join("universe_daily.json"))]
    pub meta_path: PathBuf,
    #[arg(long, default_value_t = 750)]
    pub min_bars: usize,
    /// Split to evaluate: "val" or "test" (terminal holdout).
    #[arg(long, default_value = "val")]
    pub split: String,
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Portfolio rebalance smoothing alpha (default 0.20).
    #[arg(long, default_value_t = 0.20)]
    pub rebalance_alpha: f64,
    #[arg(long, default_value_t = 0.00015)]
    pub no_trade_band: f64,
    #[arg(long, default_value_t = 0.20)]
    pub top_k_quantile: f64,
    #[arg(long, default_value_t = 0.5)]
    pub alpha_blend: f64,
    /// Epistemic uncertainty shrinkage factor `1 / (1 + k * std_members)` (0 = disabled).
    #[arg(long, default_value_t = 0.0)]
    pub uncertainty_shrink: f64,
    /// Use exact Gârleanu-Pedersen L1-L2 cost-aware proximal rebalancing.
    #[arg(long, default_value_t = false)]
    pub cost_aware_qp: bool,
    #[arg(long, default_value_t = 1.5)]
    pub cost_aversion: f64,
    #[arg(long, default_value_t = 0.08)]
    pub impact_aversion: f64,
    /// Optional blend weight for strictly train-fitted convex CS-Ridge anchor (0 = pure neural).
    #[arg(long, default_value_t = 0.0)]
    pub ridge_blend: f64,
    /// Optional 5 comma-separated horizon weights for [1, 2, 5, 10, 20].
    #[arg(long, value_delimiter = ',')]
    pub horizon_weights: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalReport {
    pub split: String,
    pub mean_rank_ic: f64,
    pub pred: Vec<HorizonMetrics>,
    pub bt_mu: BacktestSummary,
    pub bt_alpha: BacktestSummary,
    pub bt_combo: BacktestSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StepRecord {
    step: usize,
    lr_mult: f64,
    ms_per_step: f64,
    eval_s: f64,
    train_loss: f64,
    train_nll: f64,
    train_mu_ic: f64,
    train_alpha_ic: f64,
    train_vol_qlike: f64,
    val: EvalReport,
    sel_score: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedMeta {
    pub run: String,
    pub step: usize,
    pub params: usize,
    pub model_config: PanelModelConfig,
    pub val_summary: EvalReport,
}

#[derive(Serialize)]
struct TrainReport {
    run: String,
    params: usize,
    total_seconds: f64,
    model_config: PanelModelConfig,
    best: Option<StepRecord>,
    history: Vec<StepRecord>,
}

/// 5-step quintic Newton-Schulz orthogonalization (Polar Express / Muon) in BF16.
fn zeropower_newtonschulz5(g: &Tensor) -> Tensor {
    tch::no_grad(|| {
        let (a, b, c) = (3.4445f64, -4.7750f64, 2.0315f64);
        let mut x = g.to_kind(Kind::BFloat16);
        let transposed = x.size()[0] > x.size()[1];
        if transposed {
            x = x.tr().contiguous();
        }
        let norm = x.norm().clamp_min(1e-7);
        x = &x / norm;
        for _ in 0..5 {
            let a_mat = x.matmul(&x.tr());
            let b_mat = &a_mat * b + a_mat.matmul(&a_mat) * c;
            x = &x * a + b_mat.matmul(&x);
        }
        if transposed {
            x.tr().contiguous()
        } else {
            x
        }
    })
}

struct MuonAdamW {
    muon_params: Vec<Tensor>,
    muon_bufs: Vec<Tensor>,
    adam: nn::Optimizer,
    lr_muon_base: f64,
    lr_adam_base: f64,
    wd: f64,
    momentum: f64,
}

impl MuonAdamW {
    fn new(vs: &nn::VarStore, lr_muon: f64, lr_adam: f64, wd: f64) -> Result<Self> {
        let mut muon_params = Vec::new();
        {
            let mut vars = vs.variables_.lock().unwrap();
            let mut named_map: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
            for (name, tensor) in &vars.named_variables {
                named_map.insert(tensor.data_ptr() as usize, name.clone());
            }
            for tv in &mut vars.trainable_variables {
                let name = named_map
                    .get(&(tv.tensor.data_ptr() as usize))
                    .map(String::as_str)
                    .unwrap_or("");
                let is_trunk_2d = tv.tensor.dim() == 2
                    && (name.contains("temporal_blocks_") || name.contains("cross_blocks_"))
                    && !name.contains("emb");
                if is_trunk_2d {
                    // Group 2: lr=0 in AdamW so Muon exclusively updates trunk 2D matrices
                    tv.group = 2;
                    muon_params.push(tv.tensor.shallow_clone());
                } else if tv.tensor.dim() >= 2 && !name.contains("emb") {
                    tv.group = 0; // AdamW with weight decay
                } else {
                    tv.group = 1; // AdamW without weight decay
                }
            }
        }
        let muon_bufs: Vec<Tensor> = muon_params.iter().map(|p| p.zeros_like()).collect();
        let mut adam = nn::AdamW {
            beta1: 0.9,
            beta2: 0.95,
            wd,
            eps: 1e-8,
            ..Default::default()
        }
        .build(vs, lr_adam)?;
        adam.set_weight_decay_group(1, 0.0);
        adam.set_weight_decay_group(2, 0.0);
        adam.set_lr_group(2, 0.0);
        Ok(Self {
            muon_params,
            muon_bufs,
            adam,
            lr_muon_base: lr_muon,
            lr_adam_base: lr_adam,
            wd,
            momentum: 0.92,
        })
    }

    fn zero_grad(&mut self) {
        self.adam.zero_grad();
    }

    fn step(&mut self, lr_mult: f64) {
        self.adam.set_lr_group(0, self.lr_adam_base * lr_mult);
        self.adam.set_lr_group(1, self.lr_adam_base * lr_mult);
        self.adam.set_lr_group(2, 0.0);
        self.adam.step();

        let lr_m = self.lr_muon_base * lr_mult;
        let mom = self.momentum;
        let wd = self.wd;
        tch::no_grad(|| {
            for (p, buf) in self.muon_params.iter_mut().zip(&mut self.muon_bufs) {
                let g = p.grad();
                if !g.defined() {
                    continue;
                }
                let _ = buf.lerp_(&g, 1.0 - mom);
                let upd = g.lerp(buf, mom);
                let ortho = zeropower_newtonschulz5(&upd).to_kind(p.kind());
                let scale = ((p.size()[0] as f64 / p.size()[1] as f64).max(1.0)).sqrt() * 0.2;
                if wd > 0.0 {
                    let _ = p.g_mul_scalar_(1.0 - lr_m * wd);
                }
                let _ = p.g_add_(&(&ortho * (-lr_m * scale)));
            }
        });
    }
}

pub struct SplitPredictions {
    pub mu_z: Vec<f32>,   // [D, N, H]
    pub log_rv: Vec<f32>, // [D, N, H]
    pub alpha: Vec<f32>,  // [D, N]
}

pub fn predict_split(
    model: &MarketPanelNet,
    store: &GpuPanelStore,
    day_indices: &[usize],
    seq_len: i64,
    eval_batch_dates: usize,
) -> SplitPredictions {
    let n_days = day_indices.len();
    let n_stocks = store.n_stocks as usize;
    let dev = store.device;
    let mut pred_mu = vec![0.0f32; n_days * n_stocks * N_HORIZONS];
    let mut pred_lrv = vec![0.0f32; n_days * n_stocks * N_HORIZONS];
    let mut pred_alpha = vec![0.0f32; n_days * n_stocks];

    let offsets = Tensor::arange_start(-seq_len + 1, 1, (Kind::Int64, dev));
    let flat_stock_x = store
        .stock_x
        .reshape([store.n_dates * store.n_stocks, store.f_stock]);

    tch::no_grad(|| {
        for start in (0..n_days).step_by(eval_batch_dates) {
            let end = (start + eval_batch_dates).min(n_days);
            let chunk: Vec<i64> = day_indices[start..end].iter().map(|&x| x as i64).collect();
            let b = chunk.len() as i64;
            let t_ids = Tensor::from_slice(&chunk).to_device(dev);
            let time_grid = t_ids.unsqueeze(1) + offsets.unsqueeze(0); // [B, L]

            let mask_full = store.eligible.index_select(0, &t_ids); // [B, N]
            let active_cols = mask_full.any_dim(0, false).nonzero().squeeze_dim(-1);
            let n_act = active_cols.size()[0];
            if n_act == 0 {
                continue;
            }
            let flat_tn = (time_grid.unsqueeze(1) * store.n_stocks
                + active_cols.reshape([1, n_act, 1]))
            .reshape([-1]);
            let x_stock = flat_stock_x
                .index_select(0, &flat_tn)
                .reshape([b, n_act, seq_len, store.f_stock]);
            let x_macro = store
                .macro_x
                .index_select(0, &time_grid.reshape([-1]))
                .reshape([b, seq_len, store.f_macro]);
            let sec_ids = store
                .sector_ids
                .index_select(0, &active_cols)
                .unsqueeze(0)
                .expand([b, n_act], false);
            let stock_mask = mask_full.index_select(1, &active_cols);

            let out = model.forward(&x_stock, &x_macro, &sec_ids, &stock_mask, false);
            let cols_cpu: Vec<i64> = Vec::<i64>::try_from(active_cols.to_device(Device::Cpu)).unwrap();
            let mu_cpu: Vec<f32> = Vec::<f32>::try_from(out.mu_z.to_device(Device::Cpu).reshape([-1])).unwrap();
            let lrv_cpu: Vec<f32> = Vec::<f32>::try_from(out.pred_log_rv.to_device(Device::Cpu).reshape([-1])).unwrap();
            let alp_cpu: Vec<f32> = Vec::<f32>::try_from(out.alpha.to_device(Device::Cpu).reshape([-1])).unwrap();

            let n_act_u = n_act as usize;
            for bi in 0..(end - start) {
                let d_idx = start + bi;
                for (ai, &col) in cols_cpu.iter().enumerate() {
                    let c = col as usize;
                    pred_alpha[d_idx * n_stocks + c] = alp_cpu[bi * n_act_u + ai];
                    let dst = (d_idx * n_stocks + c) * N_HORIZONS;
                    let src = (bi * n_act_u + ai) * N_HORIZONS;
                    pred_mu[dst..dst + N_HORIZONS].copy_from_slice(&mu_cpu[src..src + N_HORIZONS]);
                    pred_lrv[dst..dst + N_HORIZONS].copy_from_slice(&lrv_cpu[src..src + N_HORIZONS]);
                }
            }
        }
    });

    SplitPredictions {
        mu_z: pred_mu,
        log_rv: pred_lrv,
        alpha: pred_alpha,
    }
}

fn zscore_rows(x: &[f64], n_days: usize, n_stocks: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    for d in 0..n_days {
        let row = &x[d * n_stocks..(d + 1) * n_stocks];
        let mean = row.iter().sum::<f64>() / n_stocks as f64;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n_stocks as f64;
        let sd = var.sqrt().max(1e-8);
        for j in 0..n_stocks {
            out[d * n_stocks + j] = (row[j] - mean) / sd;
        }
    }
    out
}

pub fn evaluate_split_preds(
    panel: &MarketPanel,
    day_indices: &[usize],
    preds: &SplitPredictions,
    bt_cfg: &BacktestConfig,
    alpha_blend: f64,
    split: &str,
) -> EvalReport {
    evaluate_split_preds_with_hw(
        panel,
        day_indices,
        preds,
        bt_cfg,
        alpha_blend,
        [0.05, 0.10, 0.30, 0.30, 0.25],
        split,
    )
}

pub fn evaluate_split_preds_with_hw(
    panel: &MarketPanel,
    day_indices: &[usize],
    preds: &SplitPredictions,
    bt_cfg: &BacktestConfig,
    alpha_blend: f64,
    horizon_weights: [f64; N_HORIZONS],
    split: &str,
) -> EvalReport {
    let pred_metrics = evaluate_predictions(panel, day_indices, &preds.mu_z, Some(&preds.log_rv));
    let n_days = day_indices.len();
    let n_stocks = panel.n_stocks;

    // Predicted daily vol from our vol head (h=5d log_rv ratio applied to causal sigma21)
    let mut pred_vol = vec![0.0f64; n_days * n_stocks];
    for (k, &t) in day_indices.iter().enumerate() {
        for j in 0..n_stocks {
            let lrv = f64::from(preds.log_rv[(k * n_stocks + j) * N_HORIZONS + 2]).clamp(-1.5, 1.5);
            pred_vol[k * n_stocks + j] = f64::from(panel.sigma21[t * n_stocks + j]) * lrv.exp();
        }
    }

    let sig_mu = blend_horizon_alpha(panel, day_indices, &preds.mu_z, horizon_weights);
    let (bt_mu, _) = run_backtest(panel, day_indices, &sig_mu, Some(&pred_vol), bt_cfg, split);

    let mut sig_alpha = vec![0.0f64; n_days * n_stocks];
    for (k, &t) in day_indices.iter().enumerate() {
        for j in 0..n_stocks {
            sig_alpha[k * n_stocks + j] =
                f64::from(preds.alpha[k * n_stocks + j]) * f64::from(panel.sigma21[t * n_stocks + j]);
        }
    }
    let (bt_alpha, _) = run_backtest(panel, day_indices, &sig_alpha, Some(&pred_vol), bt_cfg, split);

    let z_mu = zscore_rows(&sig_mu, n_days, n_stocks);
    let z_al = zscore_rows(&sig_alpha, n_days, n_stocks);
    let mut sig_combo = vec![0.0f64; n_days * n_stocks];
    for (k, &t) in day_indices.iter().enumerate() {
        for j in 0..n_stocks {
            let idx = k * n_stocks + j;
            sig_combo[idx] = ((1.0 - alpha_blend) * z_mu[idx] + alpha_blend * z_al[idx])
                * f64::from(panel.sigma21[t * n_stocks + j]);
        }
    }
    let (bt_combo, _) = run_backtest(panel, day_indices, &sig_combo, Some(&pred_vol), bt_cfg, split);

    let mean_ric = pred_metrics.iter().map(|m| m.rank_ic).sum::<f64>() / pred_metrics.len() as f64;
    EvalReport {
        split: split.to_owned(),
        mean_rank_ic: mean_ric,
        pred: pred_metrics,
        bt_mu,
        bt_alpha,
        bt_combo,
    }
}

fn gpu_device() -> Result<Device> {
    ensure!(
        tch::Cuda::is_available(),
        "GPU required (ROCm or CUDA); refusing CPU fallback!"
    );
    crate::torch::cuda::cfg::pin_bfloat16_autocast();
    Ok(Device::Cuda(0))
}

fn sync_gpu() {
    tch::Cuda::synchronize(0);
}

fn bench_op<F: FnMut()>(name: &str, iters: usize, flops: f64, bytes: f64, mut f: F) {
    for _ in 0..25 {
        f();
    }
    sync_gpu();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    sync_gpu();
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    if flops > 0.0 {
        println!(
            "  {name:44}: {:7.2} ms | {:6.1} TFLOPS",
            dt * 1e3,
            flops / dt / 1e12
        );
    } else if bytes > 1.0 {
        println!(
            "  {name:44}: {:7.2} ms | {:6.1} GB/s",
            dt * 1e3,
            bytes / dt / 1e9
        );
    } else {
        println!("  {name:44}: {:7.2} ms", dt * 1e3);
    }
}

/// Pure-Rust GPU performance benchmark comparing GEMMs, SDPA, fused kernels, and MarketPanelNet step time!
pub fn run_benchmark(args: PanelBenchArgs) -> Result<()> {
    let dev = gpu_device()?;
    println!("=== Pure-Rust GPU Benchmark (ROCm / CUDA via libtorch + fused_kernels) ===");
    let iters = args.iters;

    // 1. Streaming BF16 bandwidth
    {
        let n = 128 * 1024 * 1024i64;
        let a = Tensor::randn([n], (Kind::BFloat16, dev));
        let mut b = Tensor::empty([n], (Kind::BFloat16, dev));
        bench_op("Memory copy BF16 (256 MB)", iters, 0.0, (2 * n * 2) as f64, || {
            b.copy_(&a);
        });
    }

    // 2. BF16 GEMM TFLOPS
    for &(m, n, k) in &[(4096i64, 4096, 4096), (8192, 8192, 8192), (32768, 2048, 512), (96000, 2048, 512)] {
        let a = Tensor::randn([m, k], (Kind::BFloat16, dev));
        let b = Tensor::randn([k, n], (Kind::BFloat16, dev));
        bench_op(
            &format!("BF16 GEMM ({m}x{k}) @ ({k}x{n})"),
            iters,
            2.0 * m as f64 * n as f64 * k as f64,
            0.0,
            || {
                let _ = a.matmul(&b);
            },
        );
    }

    // 3. Fused HIP/CUDA kernel verification & bandwidth (`fused_kernels::relu_square`)
    {
        let x = Tensor::randn([96000, 2048], (Kind::BFloat16, dev));
        let y_fused = fused_kernels::relu_square(&x);
        let y_ref = x.relu().square();
        let max_err = (&y_fused - &y_ref).abs().max().double_value(&[]);
        println!("  [Fused kernel check] relu_square max_err = {max_err:.3e}");
        let bytes = (2 * 96000 * 2048 * 2) as f64;
        bench_op("fused_kernels::relu_square [96000x2048]", iters, 0.0, bytes, || {
            let _ = fused_kernels::relu_square(&x);
        });
        bench_op("ATen x.relu().square()    [96000x2048]", iters, 0.0, bytes, || {
            let _ = x.relu().square();
        });
    }

    // 4. SDPA Backend Audit (Default vs Flash-only vs MemEff-only vs Math; L=375 vs L=384; Fwd vs Fwd+Bwd)
    println!("  --- SDPA Backend Audit (set TORCH_ROCM_FA_PREFER_CK=1 to compare CK vs AOTriton) ---");
    for &(label, flash, mem, math) in &[
        ("Flash-only", 1i32, 0i32, 0i32),
        ("MemEff-only", 0, 1, 0),
        ("Auto(all)", 1, 1, 1),
    ] {
        unsafe {
            torch_sys::at_sdp_set_use_flash(flash);
            torch_sys::at_sdp_set_use_mem_efficient(mem);
            torch_sys::at_sdp_set_use_math(math);
        }
        for &(b, h, l, d, causal) in &[
            (256i64, 8, 375, 64, true),
            (256, 8, 384, 64, true),
            (2048, 4, 64, 64, true),
        ] {
            let q = Tensor::randn([b, h, l, d], (Kind::BFloat16, dev)).set_requires_grad(true);
            let k = Tensor::randn([b, h, l, d], (Kind::BFloat16, dev)).set_requires_grad(true);
            let v = Tensor::randn([b, h, l, d], (Kind::BFloat16, dev)).set_requires_grad(true);
            let fwd_flops = (if causal { 2.0 } else { 4.0 }) * b as f64 * h as f64 * l as f64 * l as f64 * d as f64;
            let fb_flops = (if causal { 7.0 } else { 14.0 }) * b as f64 * h as f64 * l as f64 * l as f64 * d as f64;
            bench_op(
                &format!("SDPA[{label:11}] Fwd     B={b} L={l}"),
                iters,
                fwd_flops,
                0.0,
                || {
                    tch::no_grad(|| {
                        let _ = Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, 0.0, causal, None, false);
                    });
                },
            );
            bench_op(
                &format!("SDPA[{label:11}] Fwd+Bwd B={b} L={l}"),
                iters,
                fb_flops,
                0.0,
                || {
                    let out = Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, 0.0, causal, None, false);
                    let _ = Tensor::run_backward(&[&out], &[&q, &k, &v], false, false);
                },
            );
        }
    }
    // Restore default SDPA flags
    unsafe {
        torch_sys::at_sdp_set_use_flash(1);
        torch_sys::at_sdp_set_use_mem_efficient(1);
        torch_sys::at_sdp_set_use_math(1);
    }

    // 5. Full MarketPanelNet fwd+bwd+Muon step
    {
        let cfg = PanelModelConfig {
            f_stock: 52,
            f_macro: 76,
            n_sectors: 12,
            seq_len: 64,
            d_model: 256,
            n_heads: 4,
            n_temporal_layers: 4,
            n_cross_layers: 2,
            n_latent_factors: 16,
            ffn_hidden: 768,
            dropout: 0.1,
            arch: PanelArch::FactorPanel,
            use_macro_film: true,
        };
        let vs = nn::VarStore::new(dev);
        let model = MarketPanelNet::new(&vs.root(), &cfg, dev);
        let mut opt = MuonAdamW::new(&vs, 0.012, 1e-3, 0.03)?;
        let x_s = Tensor::randn([8, 256, 64, 52], (Kind::BFloat16, dev));
        let x_m = Tensor::randn([8, 64, 76], (Kind::BFloat16, dev));
        let sec = Tensor::randint(12, [8, 256], (Kind::Int64, dev));
        let mask = Tensor::ones([8, 256], (Kind::Bool, dev));
        let y_z = Tensor::randn([8, 256, N_HORIZONS as i64], (Kind::Float, dev));
        let y_v = Tensor::ones([8, 256, N_HORIZONS as i64], (Kind::Bool, dev));
        let y_b = Tensor::randn([8, 256], (Kind::Float, dev));
        bench_op("MarketPanelNet Forward Only [8x256x64 D256]", iters, 0.0, 1.0, || {
            tch::no_grad(|| {
                let _ = tch::autocast(true, || model.forward(&x_s, &x_m, &sec, &mask, false));
            });
        });
        bench_op("MarketPanelNet Fwd+Bwd Eager [8x256x64 D256]", iters, 0.0, 1.0, || {
            opt.zero_grad();
            let loss = tch::autocast(true, || {
                let out = model.forward(&x_s, &x_m, &sec, &mask, true);
                student_t_nll(&y_z, &out.mu_z, &out.log_sigma, &out.nu, &y_v, 0.5)
                    + cross_sectional_ic_loss(&out.mu_z, &y_z, &y_v)
                    + differentiable_portfolio_loss(&out.alpha, &y_b, &mask)
            });
            loss.backward();
        });
        bench_op("MarketPanelNet Full+Muon Eager [8x256x64]", iters, 0.0, 1.0, || {
            opt.zero_grad();
            let loss = tch::autocast(true, || {
                let out = model.forward(&x_s, &x_m, &sec, &mask, true);
                student_t_nll(&y_z, &out.mu_z, &out.log_sigma, &out.nu, &y_v, 0.5)
                    + cross_sectional_ic_loss(&out.mu_z, &y_z, &y_v)
                    + differentiable_portfolio_loss(&out.alpha, &y_b, &mask)
            });
            loss.backward();
            opt.step(1.0);
        });
        // 6. HIPGraph / CUDAGraph capture of fwd+bwd (zero host dispatch overhead!)
        if crate::torch::cuda::graph::CudaGraph::is_available() {
            if let Ok(Some(graph)) = crate::torch::cuda::graph::CudaGraph::new(dev) {
                let mut captured_ok = false;
                let cap_res = graph.with_stream_scope(|g| {
                    // Warmup on side stream before capture
                    for _ in 0..3 {
                        opt.zero_grad();
                        let loss = tch::autocast(true, || {
                            let out = model.forward(&x_s, &x_m, &sec, &mask, true);
                            student_t_nll(&y_z, &out.mu_z, &out.log_sigma, &out.nu, &y_v, 0.5)
                                + cross_sectional_ic_loss(&out.mu_z, &y_z, &y_v)
                                + differentiable_portfolio_loss(&out.alpha, &y_b, &mask)
                        });
                        loss.backward();
                    }
                    g.capture(|| {
                        opt.zero_grad();
                        let loss = tch::autocast(true, || {
                            let out = model.forward(&x_s, &x_m, &sec, &mask, true);
                            student_t_nll(&y_z, &out.mu_z, &out.log_sigma, &out.nu, &y_v, 0.5)
                                + cross_sectional_ic_loss(&out.mu_z, &y_z, &y_v)
                                + differentiable_portfolio_loss(&out.alpha, &y_b, &mask)
                        });
                        loss.backward();
                    })
                });
                match cap_res {
                    Ok(Ok(())) => captured_ok = true,
                    Ok(Err(e)) => println!("  [HIP/CUDA Graph capture skipped: {e}]"),
                    Err(e) => println!("  [HIP/CUDA Graph scope error: {e}]"),
                }
                if captured_ok {
                    bench_op("MarketPanelNet Fwd+Bwd GRAPH [8x256x64]", iters, 0.0, 1.0, || {
                        let _ = graph.with_stream_scope(|g| g.replay());
                    });
                    bench_op("MarketPanelNet GRAPH+Muon    [8x256x64]", iters, 0.0, 1.0, || {
                        let _ = graph.with_stream_scope(|g| g.replay());
                        opt.step(1.0);
                    });
                }
            }
        }
    }
    Ok(())
}

pub fn run_train(args: PanelTrainArgs) -> Result<()> {
    let dev = gpu_device()?;
    tch::manual_seed(args.seed);

    let run_dir = Path::new(shared::paths::TRAINING_PATH)
        .join("panel_runs")
        .join(&args.run);
    std::fs::create_dir_all(&run_dir)?;

    let panel = MarketPanel::build(&args.data_dir, &args.meta_path, args.min_bars)?;
    let store = GpuPanelStore::new(&panel, dev);

    let mcfg = PanelModelConfig {
        f_stock: store.f_stock,
        f_macro: store.f_macro,
        n_sectors: panel.n_sectors,
        seq_len: args.seq_len,
        d_model: args.d_model,
        n_heads: args.n_heads,
        n_temporal_layers: args.n_temporal_layers,
        n_cross_layers: if args.arch == PanelArch::SingleTicker { 0 } else { args.n_cross_layers },
        n_latent_factors: args.n_latent_factors,
        ffn_hidden: args.ffn_hidden,
        dropout: args.dropout,
        arch: args.arch,
        use_macro_film: !args.no_macro_film,
    };

    let vs = nn::VarStore::new(dev);
    let model = MarketPanelNet::new(&vs.root(), &mcfg, dev);
    let mut ema_vs = nn::VarStore::new(dev);
    let ema_model = MarketPanelNet::new(&ema_vs.root(), &mcfg, dev);
    ema_vs.copy(&vs)?;
    ema_vs.freeze();

    let raw_tensors: Vec<(String, Tensor)> = vs.variables().into_iter().collect();
    let ema_map = ema_vs.variables();
    let ema_pairs: Vec<(Tensor, Tensor)> = raw_tensors
        .iter()
        .map(|(k, r)| (ema_map[k].shallow_clone(), r.shallow_clone()))
        .collect();

    let n_params: usize = raw_tensors.iter().map(|(_, t)| t.numel()).sum();
    println!(
        "=== Rust Panel Train: {} | arch={:?} | params={n_params} | batch={}x{}x{} | steps={} ===",
        args.run, args.arch, args.batch_dates, args.n_stocks_sample, args.seq_len, args.steps
    );

    let mut opt = MuonAdamW::new(&vs, args.lr_muon, args.lr_adam, args.weight_decay)?;
    let bt_cfg = BacktestConfig {
        rebalance_alpha: args.eval_rebalance_alpha,
        top_k_quantile: args.eval_top_k,
        use_cost_aware_qp: args.cost_aware_qp,
        cost_aversion: args.cost_aversion,
        ..Default::default()
    };

    let warmup = (args.steps / 10).min(150);
    let cooldown_start = (args.steps * 45) / 100;
    let lr_schedule = |step: usize| -> f64 {
        if step < warmup {
            (step + 1) as f64 / warmup.max(1) as f64
        } else if step < cooldown_start {
            1.0
        } else {
            let prog = (step - cooldown_start) as f64 / (args.steps - cooldown_start).max(1) as f64;
            0.08 + 0.92 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos())
        }
    };

    let mut acc_loss = Tensor::zeros([6], (Kind::Float, dev));
    let mut acc_steps = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_record: Option<StepRecord> = None;
    let mut no_improve = 0usize;
    let mut history: Vec<StepRecord> = Vec::new();

    let started = Instant::now();
    let mut t_interval = started;

    for step in 1..=args.steps {
        let batch = if args.turnover_aware {
            let bl = args.block_len.max(2);
            let nb = (args.batch_dates / bl).max(1);
            store.sample_consecutive_batch(nb, bl, args.n_stocks_sample, args.seq_len)
        } else {
            store.sample_batch(args.batch_dates, args.n_stocks_sample, args.seq_len)
        };
        let mut x_stock = if args.feat_noise > 0.0 {
            &batch.x_stock + Tensor::randn_like(&batch.x_stock) * args.feat_noise
        } else {
            batch.x_stock
        };
        if args.feat_drop > 0.0 {
            let keep = Tensor::rand([1, 1, 1, store.f_stock], (Kind::Float, dev))
                .ge(args.feat_drop)
                .to_kind(x_stock.kind());
            x_stock = x_stock * keep * (1.0 / (1.0 - args.feat_drop));
        }

        opt.zero_grad();
        let out = model.forward(&x_stock, &batch.x_macro, &batch.sector_ids, &batch.stock_mask, true);
        let l_nll = student_t_nll(&batch.y_z, &out.mu_z, &out.log_sigma, &out.nu, &batch.y_valid, 0.5);
        let l_ic = cross_sectional_ic_loss(&out.mu_z, &batch.y_z, &batch.y_valid);
        let l_sec_ic = if args.w_sector_ic > 0.0 {
            within_sector_ic_loss(&out.mu_z, &batch.y_z, &batch.sector_ids, &batch.y_valid, panel.n_sectors)
                + within_sector_ic_loss(&out.alpha, &batch.y_blend_z, &batch.sector_ids, &batch.y_blend_val, panel.n_sectors) * 0.5
        } else {
            Tensor::zeros([], (Kind::Float, dev))
        };
        let l_aic = cross_sectional_ic_loss(&out.alpha, &batch.y_blend_z, &batch.y_blend_val);
        let l_ln = listnet_tail_loss(&out.alpha, &batch.y_blend_z, &batch.y_blend_val, 0.5);
        let (l_port, l_smooth) = if args.turnover_aware {
            let bl = args.block_len.max(2);
            differentiable_turnover_loss(
                &out.alpha,
                &out.mu_z,
                &batch.y_blend_z,
                &batch.y_blend_val,
                bl,
                args.cost_rate_z,
            )
        } else {
            (
                differentiable_portfolio_loss(&out.alpha, &batch.y_blend_z, &batch.y_blend_val),
                Tensor::zeros([], (Kind::Float, dev)),
            )
        };
        let l_vol = qlike_vol_loss(&out.pred_log_rv, &batch.y_log_rv, &batch.y_valid);
        let m_f = batch.y_valid.to_kind(Kind::Float);
        let l_exc = ((out.pred_mfe.huber_loss(&batch.y_mfe, tch::Reduction::None, 1.0)
            + out.pred_mae.huber_loss(&batch.y_mae, tch::Reduction::None, 1.0))
            * &m_f)
            .sum(Kind::Float)
            / m_f.sum(Kind::Float).clamp_min(1.0);

        let loss = &l_nll * args.w_nll
            + &l_ic * args.w_ic
            + &l_sec_ic * args.w_sector_ic
            + &l_aic * args.w_alpha_ic
            + &l_ln * args.w_listnet
            + &l_port * args.w_port
            + &l_smooth * args.w_smooth
            + &l_vol * args.w_vol
            + &l_exc * args.w_exc;
        loss.backward();

        // Global gradient clip at 2.0 (in-place on device)
        {
            let mut grads: Vec<Tensor> = raw_tensors
                .iter()
                .filter_map(|(_, p)| {
                    let g = p.grad();
                    g.defined().then_some(g)
                })
                .collect();
            tch::no_grad(|| {
                let mut sq = Tensor::zeros([], (Kind::Float, dev));
                for g in &grads {
                    sq += g.to_kind(Kind::Float).square().sum(Kind::Float);
                }
                let norm = sq.sqrt();
                let clip = ((norm + 1e-6).reciprocal() * 2.0).clamp_max(1.0);
                for g in &mut grads {
                    let _ = g.g_mul_(&clip.to_kind(g.kind()));
                }
            });
        }

        let mult = lr_schedule(step - 1);
        opt.step(mult);

        let decay = args.ema_decay.min((1.0 + step as f64) / (10.0 + step as f64));
        tch::no_grad(|| {
            for (pe, pr) in &ema_pairs {
                let _ = pe.shallow_clone().lerp_(pr, 1.0 - decay);
            }
            let step_stats = Tensor::stack(
                &[
                    loss.detach(),
                    l_nll.detach(),
                    (-l_ic).detach(),
                    (-l_aic).detach(),
                    l_port.detach(),
                    l_vol.detach(),
                ],
                0,
            );
            acc_loss += step_stats;
        });
        acc_steps += 1;

        if step % args.eval_every == 0 || step == args.steps {
            sync_gpu();
            let dt = t_interval.elapsed().as_secs_f64();
            let ms_per_step = dt / acc_steps.max(1) as f64 * 1e3;
            let means: Vec<f32> = Vec::<f32>::try_from((&acc_loss / acc_steps.max(1) as f64).to_device(Device::Cpu)).unwrap();
            let _ = acc_loss.zero_();
            acc_steps = 0;

            let ev0 = Instant::now();
            let val_preds = predict_split(&ema_model, &store, &panel.val_idx, args.seq_len, 4);
            let val_res = evaluate_split_preds(&panel, &panel.val_idx, &val_preds, &bt_cfg, 0.5, "val");
            let eval_s = ev0.elapsed().as_secs_f64();

            let sh_mu = val_res.bt_mu.net_sharpe;
            let sh_al = val_res.bt_alpha.net_sharpe;
            let sh_co = val_res.bt_combo.net_sharpe;
            let ric = val_res.mean_rank_ic;
            let ric_penalty = if ric <= 0.0 { 1.0 } else { 0.0 };
            let sel_score = 0.45 * sh_mu
                + 0.35 * sh_co
                + 0.20 * val_res.bt_mu.net_sharpe_2x
                + 35.0 * ric
                - ric_penalty;

            let h5 = &val_res.pred[2];
            println!(
                "[step {:4}/{}] {:5.1} ms/step | tr_loss={:.3} tr_ic={:+.4} tr_qlike={:.4} | \
                 VAL mean_RIC={:+.5} h5_RIC={:+.5} h5_QLIKE={:.4} | \
                 NetSharpe(mu/al/co)={:+.2}/{:+.2}/{:+.2} (2x={:+.2}, CAGR={:+.1}%, DD={:.1}%, TO={:.3})",
                step,
                args.steps,
                ms_per_step,
                means[0],
                means[2],
                means[5],
                ric,
                h5.rank_ic,
                h5.vol_qlike_ratio.unwrap_or(f64::NAN),
                sh_mu,
                sh_al,
                sh_co,
                val_res.bt_combo.net_sharpe_2x,
                val_res.bt_combo.net_cagr_pct,
                val_res.bt_combo.max_dd_pct,
                val_res.bt_combo.daily_turnover,
            );

            let rec = StepRecord {
                step,
                lr_mult: mult,
                ms_per_step,
                eval_s,
                train_loss: f64::from(means[0]),
                train_nll: f64::from(means[1]),
                train_mu_ic: f64::from(means[2]),
                train_alpha_ic: f64::from(means[3]),
                train_vol_qlike: f64::from(means[5]),
                val: val_res.clone(),
                sel_score,
            };
            history.push(rec.clone());

            if sel_score > best_score {
                best_score = sel_score;
                best_record = Some(rec);
                no_improve = 0;
                ema_vs.save(run_dir.join("best_ema.ot"))?;
                let meta = SavedMeta {
                    run: args.run.clone(),
                    step,
                    params: n_params,
                    model_config: mcfg.clone(),
                    val_summary: val_res,
                };
                std::fs::write(run_dir.join("best_meta.json"), serde_json::to_string_pretty(&meta)?)?;
            } else {
                no_improve += 1;
                if step >= args.eval_every * 2 && no_improve >= args.patience {
                    println!("Auto-culling at step {step}: {no_improve} evals without improvement.");
                    break;
                }
            }
            t_interval = Instant::now();
        }
    }

    let total_s = started.elapsed().as_secs_f64();
    let report = TrainReport {
        run: args.run.clone(),
        params: n_params,
        total_seconds: total_s,
        model_config: mcfg,
        best: best_record,
        history,
    };
    std::fs::write(run_dir.join("report.json"), serde_json::to_string_pretty(&report)?)?;
    println!("Finished {} in {total_s:.1}s -> {}", args.run, run_dir.join("report.json").display());
    Ok(())
}

/// Evaluate one or an ensemble of saved `panel_alpha` checkpoints on `val` or LOCKED `test`.
pub fn run_ensemble_eval(args: PanelEnsembleArgs) -> Result<()> {
    ensure!(!args.runs.is_empty(), "--runs needs at least one run directory");
    let dev = gpu_device()?;
    let panel = MarketPanel::build(&args.data_dir, &args.meta_path, args.min_bars)?;
    let store = GpuPanelStore::new(&panel, dev);

    let day_indices: &[usize] = match args.split.as_str() {
        "val" => &panel.val_idx,
        "test" => &panel.test_idx,
        other => anyhow::bail!("unknown --split {other:?}; expected 'val' or 'test'"),
    };
    let n_days = day_indices.len();
    let n_stocks = panel.n_stocks;

    let hw: [f64; N_HORIZONS] = if args.horizon_weights.len() == N_HORIZONS {
        [
            args.horizon_weights[0],
            args.horizon_weights[1],
            args.horizon_weights[2],
            args.horizon_weights[3],
            args.horizon_weights[4],
        ]
    } else {
        [0.05, 0.10, 0.30, 0.30, 0.25]
    };

    let mut ens_mu = vec![0.0f64; n_days * n_stocks * N_HORIZONS];
    let mut ens_mu_sq = vec![0.0f64; n_days * n_stocks * N_HORIZONS];
    let mut ens_lrv = vec![0.0f64; n_days * n_stocks * N_HORIZONS];
    let mut ens_alpha = vec![0.0f64; n_days * n_stocks];
    let mut ens_alpha_sq = vec![0.0f64; n_days * n_stocks];

    let bt_cfg = BacktestConfig {
        rebalance_alpha: args.rebalance_alpha,
        no_trade_band: args.no_trade_band,
        top_k_quantile: args.top_k_quantile,
        use_cost_aware_qp: args.cost_aware_qp,
        cost_aversion: args.cost_aversion,
        impact_aversion: args.impact_aversion,
        ..Default::default()
    };

    for run_path in &args.runs {
        let dir = if run_path.is_dir() {
            run_path.clone()
        } else {
            Path::new(shared::paths::TRAINING_PATH)
                .join("panel_runs")
                .join(run_path)
        };
        let meta: SavedMeta = serde_json::from_str(
            &std::fs::read_to_string(dir.join("best_meta.json"))
                .with_context(|| format!("read {}/best_meta.json", dir.display()))?,
        )?;
        let mut vs = nn::VarStore::new(dev);
        let model = MarketPanelNet::new(&vs.root(), &meta.model_config, dev);
        vs.load(dir.join("best_ema.ot"))?;
        vs.freeze();

        let preds = predict_split(&model, &store, day_indices, meta.model_config.seq_len, 4);
        let single = evaluate_split_preds_with_hw(&panel, day_indices, &preds, &bt_cfg, args.alpha_blend, hw, &args.split);
        println!(
            "[Member {:24}] split={} | mean_RIC={:+.5} | NetSharpe(mu/al/co)={:+.3}/{:+.3}/{:+.3} (mu2x={:+.3}, co2x={:+.3}, CAGR={:+.2}%, DD={:.2}%, TO={:.3}, BE={:.1}bps)",
            meta.run,
            args.split,
            single.mean_rank_ic,
            single.bt_mu.net_sharpe,
            single.bt_alpha.net_sharpe,
            single.bt_combo.net_sharpe,
            single.bt_mu.net_sharpe_2x,
            single.bt_combo.net_sharpe_2x,
            single.bt_combo.net_cagr_pct,
            single.bt_combo.max_dd_pct,
            single.bt_combo.daily_turnover,
            single.bt_combo.breakeven_bps,
        );

        let al_f64: Vec<f64> = preds.alpha.iter().map(|&x| f64::from(x)).collect();
        let al_z = zscore_rows(&al_f64, n_days, n_stocks);
        for ((a, asq), &b) in ens_alpha.iter_mut().zip(&mut ens_alpha_sq).zip(&al_z) {
            *a += b;
            *asq += b * b;
        }
        for ((a, asq), &b) in ens_mu.iter_mut().zip(&mut ens_mu_sq).zip(&preds.mu_z) {
            let v = f64::from(b);
            *a += v;
            *asq += v * v;
        }
        for (a, &b) in ens_lrv.iter_mut().zip(&preds.log_rv) {
            *a += f64::from(b);
        }
    }

    let k = args.runs.len() as f64;
    let shrink = args.uncertainty_shrink;
    let mut mu_final: Vec<f32> = ens_mu
        .into_iter()
        .zip(&ens_mu_sq)
        .map(|(s, sq)| {
            let mean = s / k;
            if shrink > 0.0 && k > 1.5 {
                let sd = (sq / k - mean * mean).max(0.0).sqrt();
                (mean / (1.0 + shrink * sd)) as f32
            } else {
                mean as f32
            }
        })
        .collect();
    if args.ridge_blend > 0.0 {
        let rb = args.ridge_blend.clamp(0.0, 1.0);
        let (rw, _) = super::baselines::fit_cs_ridge(&panel);
        let r_mu = super::baselines::predict_ridge(&panel, day_indices, &rw);
        for (m, &r) in mu_final.iter_mut().zip(&r_mu) {
            *m = ((1.0 - rb) * f64::from(*m) + rb * f64::from(r)) as f32;
        }
    }
    let alpha_final: Vec<f32> = ens_alpha
        .into_iter()
        .zip(&ens_alpha_sq)
        .map(|(s, sq)| {
            let mean = s / k;
            if shrink > 0.0 && k > 1.5 {
                let sd = (sq / k - mean * mean).max(0.0).sqrt();
                (mean / (1.0 + shrink * sd)) as f32
            } else {
                mean as f32
            }
        })
        .collect();
    let ens_preds = SplitPredictions {
        mu_z: mu_final,
        log_rv: ens_lrv.into_iter().map(|v| (v / k) as f32).collect(),
        alpha: alpha_final,
    };
    let ens_res = evaluate_split_preds_with_hw(&panel, day_indices, &ens_preds, &bt_cfg, args.alpha_blend, hw, &args.split);
    println!("\n=== ENSEMBLE ({} models) on {} ({} days) ===", args.runs.len(), args.split, n_days);
    for m in &ens_res.pred {
        println!(
            "  h={:2}: RankIC={:+.5} (ICIR={:+.3}) | PearsonIC={:+.5} | MSE/pers={:.6} | VolQLIKE_ratio={:.4}",
            m.horizon,
            m.rank_ic,
            m.rank_icir,
            m.pearson_ic,
            m.mse_ratio,
            m.vol_qlike_ratio.unwrap_or(f64::NAN)
        );
    }
    for (label, bt) in [("MU   ", &ens_res.bt_mu), ("ALPHA", &ens_res.bt_alpha), ("COMBO", &ens_res.bt_combo)] {
        println!(
            "  {label} Backtest: NetSharpe={:+.3}±{:.3} (Gross={:+.3}, 2x={:+.3}, 3x={:+.3}) | CAGR={:+.2}% | Vol={:.2}% | DD={:.2}% | Calmar={:.2} | TO={:.3} | Cost={:.2}bps | BE={:.1}bps | PosMonths={:.1}%",
            bt.net_sharpe,
            bt.net_sharpe_se,
            bt.gross_sharpe,
            bt.net_sharpe_2x,
            bt.net_sharpe_3x,
            bt.net_cagr_pct,
            bt.net_vol_pct,
            bt.max_dd_pct,
            bt.calmar,
            bt.daily_turnover,
            bt.avg_cost_bps,
            bt.breakeven_bps,
            bt.pos_months_pct,
        );
    }
    if let Some(out_path) = &args.output {
        if let Some(p) = out_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(out_path, serde_json::to_string_pretty(&ens_res)?)?;
        println!("Saved ensemble report -> {}", out_path.display());
    }
    let _ = HORIZONS;
    Ok(())
}
