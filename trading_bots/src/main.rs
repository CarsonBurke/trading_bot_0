use clap::{Parser, Subcommand, ValueEnum};
use colored::{self, Colorize};
use shared::{paths::RUNS_PATH, run_dir::RunDir};
use trading_bot_0::torch::model::ModelVariant;
use trading_bot_0::torch::planner::PlannerDataSplit;
use trading_bot_0::torch::train::{PretrainArgs, PretrainOptimizerAblation};
use trading_bot_0::{genetic, torch};

/// Symbols to paper/live trade when the operator names none.
///
/// Resolved when the `paper` subcommand actually runs, never while clap builds the command
/// tree: this reads the whole packed-bar corpus, which `--help` and every other subcommand
/// have no business doing. Picks the deepest corpus histories rather than whatever happens
/// to sort first alphabetically.
fn default_paper_symbols() -> Vec<String> {
    trading_bot_0::data::universe::deepest_symbols(torch::constants::TICKERS_COUNT as usize)
}

/// `--split-bounds <b0>,<b1>` in epoch millis.
///
/// Two instants rather than a duration or a date: the split is defined by exact wall-clock
/// millis in the corpus, and a run that pins them must reproduce the derived pair to the
/// millisecond or it is scoring different windows.
fn parse_split_bounds(raw: &str) -> Result<(i64, i64), String> {
    let (first, second) = raw
        .split_once(',')
        .ok_or_else(|| format!("expected `<train_val_ms>,<val_test_ms>`, got `{raw}`"))?;
    let parse = |text: &str| -> Result<i64, String> {
        text.trim()
            .parse::<i64>()
            .map_err(|err| format!("`{text}` is not an epoch-millis instant: {err}"))
    };
    let bounds = (parse(first)?, parse(second)?);
    if bounds.0 >= bounds.1 {
        return Err(format!(
            "split bounds must ascend: {} is not before {}",
            bounds.0, bounds.1
        ));
    }
    Ok(bounds)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
#[value(rename_all = "kebab-case")]
enum StreamingModelVariant {
    #[value(
        name = "uniform-stream",
        alias = "uniform-256-stream",
        alias = "uniform256-stream"
    )]
    UniformStream,
}

impl From<StreamingModelVariant> for ModelVariant {
    fn from(value: StreamingModelVariant) -> Self {
        match value {
            StreamingModelVariant::UniformStream => Self::UniformStream,
        }
    }
}

#[derive(Parser)]
#[command(name = "trading_bot")]
#[command(about = "Single-ticker segment forecasting and trading model tools", long_about = None)]
struct Cli {
    /// Reuse `bar_market_supports.<res>.json` even when the proxy's history no longer
    /// reproduces the fit recorded in it.
    ///
    /// Global rather than per-subcommand because every corpus-opening entry point — the
    /// planner, the horizon and portfolio panels, the universe rebuild — consults the same
    /// artifact, and after a legitimate proxy backfill they all need the same escape hatch.
    /// Without one, the only way forward is deleting the artifact, which refits the buckets
    /// and re-means every market conditioning row mid-campaign.
    #[arg(long, global = true, default_value_t = false)]
    freeze_market_supports: bool,
    /// Explicitly authorize an evaluation whose static work estimate exceeds its
    /// fail-closed minute-scale budget. Applies only to this one CLI invocation.
    #[arg(long, global = true, default_value_t = false)]
    allow_long_eval: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Pure-Rust Yahoo Finance + S&P 1500 daily OHLCV ingestion into PackedBar files.
    IngestDailyYahoo(trading_bot_0::data::yahoo_ingest::YahooIngestArgs),
    /// Benchmark GPU BF16 GEMM, Flash SDPA, and MarketPanelNet throughput on ROCm or CUDA.
    BenchmarkPanelGpu(torch::panel_alpha::runner::PanelBenchArgs),
    /// Run strict-chronological quantitative baselines (SPY, HAR-RV, factors, CS-Ridge) on validation.
    PanelBaselines(torch::panel_alpha::baselines::BaselinesArgs),
    /// Train cross-sectional MarketPanelNet or SingleTicker ablation on GPU (ROCm/CUDA).
    TrainPanelAlpha(torch::panel_alpha::runner::PanelTrainArgs),
    /// Evaluate a single checkpoint or diverse multi-model ensemble on validation or locked test.
    EvaluatePanelEnsemble(torch::panel_alpha::runner::PanelEnsembleArgs),
    /// Run strict-chronological 5-minute intraday baselines (SPY, factors, CS-Ridge, ToD-Ridge).
    Intraday5mBaselines(torch::intraday_5m::baselines::Intraday5mBaselinesArgs),
    /// Train full-universe 5-minute cross-sectional intraday alpha models on GPU (ROCm/CUDA).
    TrainIntraday5m(torch::intraday_5m::runner::Intraday5mTrainArgs),
    /// Evaluate a 5-minute intraday checkpoint or multi-family ensemble on validation or locked test.
    EvaluateIntraday5mEnsemble(torch::intraday_5m::runner::Intraday5mEnsembleArgs),
    /// Train Dense-in-Time Axial Spatiotemporal 5-minute Transformer (`[B_seq, L, N, D]`).
    TrainDenseAxial(torch::intraday_5m::dense_axial::DenseAxialTrainArgs),
    /// Evaluate a Dense-in-Time Axial Spatiotemporal checkpoint on validation or locked test.
    EvaluateDenseAxial(torch::intraday_5m::dense_axial::DenseAxialEvalArgs),
    /// Micro-profile DenseAxialNet SDPA backends, component latencies, and HIPGraph/CUDAGraph speedup.
    BenchmarkDenseAxial(torch::intraday_5m::dense_axial::DenseAxialBenchArgs),
    /// Run 5-year expanding walk-forward (`2022–2026`) multi-day swing (`1d..20d`) Hybrid DenseAxialNet using 5m microstructure features.
    SwingWf(torch::intraday_5m::swing_hybrid::SwingWfArgs),
    /// Run 5-year expanding walk-forward (`2022–2026`) End-to-End Decision-Focused Neural Portfolio Engine (zero rules/patches).
    SwingE2e(torch::intraday_5m::swing_e2e::SwingE2eArgs),
    /// Run audited Point-in-Time ground-truth baselines (`SPY TR`, `3-Factor`, `CS-Ridge`, `LightGBM`, `DailyOnly`).
    PitBaselines(torch::intraday_5m::eval_truth::PitBaselinesArgs),
    /// Run Bitter-Lesson zero-crutch state-conditioned End-to-End Neural Trader on audited PIT corpus (5 seeds).
    PureE2e(torch::intraday_5m::pure_e2e::PureE2eArgs),
    /// Run native 5-minute bar NTP + multi-horizon MTP Foundation Model, forecast audit, and calibrated MPC trader.
    NtpMtp(torch::intraday_5m::ntp_mtp::NtpMtpArgs),
    /// Per-bar forecast audit of frozen L1 checkpoints against VWAP-executable returns.
    BarForecast(torch::intraday_5m::ntp_mtp::bar_forecast::BarForecastArgs),
    /// Unified Rollout-Free RL-as-SSL: Optimal-Stopping Costate Policy Iteration + Pure Neural Clamp-Scan Actor.
    OsCpi(torch::intraday_5m::ntp_mtp::os_cpi::OsCpiArgs),
    /// Benchmark complete long-history TimeXer training steps and GPU occupancy.
    BenchmarkTimexerSegment(torch::timexer_segment::benchmark::BenchmarkArgs),
    /// Attribute host batch assembly cost component by component, on the real corpus, CPU only.
    AuditTimexerSegmentLoader(torch::timexer_segment::benchmark::LoaderAuditArgs),
    /// Train upstream-style TimeXer on complete same-ticker OHLC segments.
    TrainTimexerSegment(torch::timexer_segment::runner::TrainArgs),
    /// Evaluate an authenticated OHLC segment checkpoint on held-out validation.
    EvaluateTimexerSegment(torch::timexer_segment::runner::EvaluateArgs),
    /// Probe a frozen checkpoint's trunk latent for long-horizon information the head misses.
    ProbeTimexerSegment(torch::timexer_segment::runner::ProbeArgs),
    /// Re-evaluate authenticated fixed-step LeJEPA research weights and their frozen panel.
    EvaluateJepa(torch::timexer_segment::jepa_runner::EvaluateArgs),
    /// Diagnose temporal SIGReg geometry and patch gradients on authenticated held-out sources.
    DiagnoseTemporalSigreg(torch::timexer_segment::jepa_diagnostics::DiagnoseArgs),
    /// Fit train-only frozen residual witnesses and score unchanged final-origin validation.
    DiagnoseTemporalMoments(torch::timexer_segment::temporal_moment_eval::DiagnoseArgs),
    /// Compare actual forecast accuracy on identical authenticated held-out research panels.
    CompareTimexerAccuracy(torch::timexer_segment::accuracy::CompareArgs),
    /// Measure delayed-cue memory against known futures and an irrelevant-cue null.
    BenchmarkJepaMemory(torch::timexer_segment::jepa_memory::MemoryArgs),
    /// Authenticate the research corpus and fixed panels without loading a model.
    PrepareJepa(torch::timexer_segment::runner::TrainArgs),
    /// Measure the per-horizon predictable-information ceiling and the gap to a checkpoint.
    CeilingTimexerSegment(torch::timexer_segment::runner::CeilingArgs),
    /// Fit the per-coefficient target-basis statistics an orthonormal-basis arm needs.
    BasisStatsTimexerSegment(torch::timexer_segment::runner::BasisStatsArgs),
    /// Evaluate a continuous synchronized account on validation; terminal test remains locked.
    EvaluateTimexerPortfolio(torch::timexer_segment::runner::PortfolioEvaluateArgs),
    /// Run the un-gained forecast path as an overlapping-tranche market-neutral book through a
    /// realistic IBKR Pro account, swept over AUM, commission tier and the aggregation and
    /// weighting choices; terminal test remains locked.
    EvaluateTimexerBook(torch::timexer_segment::book_data::BookEvaluateArgs),
    /// Render direct-horizon forecasts against observed validation candles.
    TimexerCandles(torch::single_ticker_timexer::candles::CandleArgs),
    /// Measure TimeXer batch and training throughput with numerical equivalence checks.
    BenchmarkTimexer(torch::single_ticker_timexer::benchmark::BenchmarkArgs),
    /// Train the probabilistic single-ticker direct cumulative-return forecaster.
    TrainTimexer(torch::single_ticker_timexer::runner::TrainArgs),
    /// Score direct horizon probabilities on an authenticated partition.
    EvaluateTimexer(torch::single_ticker_timexer::runner::EvaluateArgs),
    /// Freeze a selected architecture and checkpoint before terminal evaluation.
    FreezeTimexer(torch::single_ticker_timexer::runner::FreezeArgs),
    /// Apply all replacement gates to three frozen, paired initialization seeds.
    CompareTimexer(torch::single_ticker_timexer::runner::CompareArgs),
    /// Forecast six cumulative-return distributions from the latest completed bar.
    ForecastTimexer(torch::single_ticker_timexer::runner::ForecastArgs),
    Genetic {
        #[arg(long, value_enum, default_value_t = genetic::GeneticFamily::TrendBreakout)]
        family: genetic::GeneticFamily,

        #[arg(long)]
        run: Option<String>,

        #[arg(long, default_value_t = 600)]
        generations: usize,

        #[arg(long, default_value_t = 192)]
        population: usize,

        #[arg(long, default_value_t = 0.25)]
        survivor_ratio: f64,

        #[arg(long, value_enum, default_value_t = genetic::TickerSet::Train)]
        train_tickers: genetic::TickerSet,

        #[arg(long, value_enum, default_value_t = genetic::TickerSet::Validation)]
        validation_tickers: genetic::TickerSet,

        #[arg(long, value_enum, default_value_t = genetic::TickerSet::Test)]
        test_tickers: genetic::TickerSet,

        #[arg(long, default_value_t = 5)]
        heavy_report_every: usize,

        #[arg(long, default_value_t = 7)]
        seed: u64,

        #[arg(long, default_value_t = false)]
        skip_additional_downloads: bool,

        #[arg(long, default_value_t = 1.0)]
        mutation_entropy: f64,
    },
    Train {
        #[arg(short, long)]
        weights: Option<String>,

        #[arg(long, value_enum, default_value_t = StreamingModelVariant::UniformStream)]
        model_size: StreamingModelVariant,

        #[arg(long)]
        run: Option<String>,

        /// Reproducible environment, action-sampling, and minibatch seed.
        #[arg(long, default_value_t = 20260811)]
        seed: u64,
    },
    /// Pretrain the discrete distributional bar world model with Hard categorical NLL and
    /// NextLat dynamics/KL. Raw-payoff growth is a detached training-batch diagnostic;
    /// held-out promotion evidence is computed separately.
    Pretrain {
        /// Initialize from an existing pretrain checkpoint. Weights only: training
        /// restarts at step zero with a fresh optimizer and schedule.
        #[arg(short, long, conflicts_with = "resume_checkpoint")]
        weights: Option<String>,

        /// Continue model, optimizer, deterministic data cursor, and schedule state from an
        /// interrupted primary-resolution run. Requires the checkpoint's `.optimizer.ot` and
        /// `.metadata.json` sidecars. The new run starts a fresh reporting/promotion ledger.
        #[arg(
            long,
            conflicts_with_all = ["weights", "auxiliary_resolutions"]
        )]
        resume_checkpoint: Option<String>,

        #[arg(long)]
        run: Option<String>,

        /// Passes over the training split. One epoch is one pass: the ramp stages own DISJOINT
        /// shares of the corpus and `CoverageAudit::require_full_pass` fails the run when any
        /// assigned window went unissued, so every reachable bar is a prediction target exactly
        /// once per epoch. (The "stage 0 covers only ~27%" shortfall this comment used to
        /// describe belonged to the pre-partition sampler and is gone; all three bardist_v2
        /// gens read stage coverage 1/1/1 at every completed pass.)
        ///
        /// ABOVE ONE MEANS MULTI-EPOCH REUSE, AND NO PER-PASS PANEL CAN SHOW IT.
        /// `pretrain_stage_coverage` and `pretrain_pass_multiplicity` are PER-PASS censuses, so
        /// on the third pass they read "every stage 1.0, every bar exactly once, twice: 0" just
        /// as they do on the first. That is correct within a pass and it was read as a claim
        /// about the run for an entire analysis session, against `pretrain_unique_bar_reuse`
        /// showing 2.85 on the same screen. The RUN-scoped series are `cover_effective_epochs`
        /// and `cover_run_bar_exposure`; those are the ones that answer how many times the model
        /// has seen a bar.
        ///
        /// DEFAULT IS ONE, AND IT IS A MEASURED CHOICE RATHER THAN A CONSERVATIVE ONE.
        /// `bardist_v2` ran this at 3 and its 366,163,264 bars per pass are NOT 366M
        /// independent observations: the corpus is 5,297 symbols over ONE shared wall-clock
        /// grid of 197,916 five-minute instants, and same-instant returns across symbols
        /// correlate at rho = 0.176 (95% CI 0.158..0.201, measured pairwise-complete on the
        /// run's own unfiltered universe). The cross-sectional design effect is
        /// 1 + (1850 - 1) * rho = 327, against a within-symbol serial inflation of only 1.10,
        /// so the effective sample size is 366,163,264 / (327 * 1.10) = 1.0M, interval
        /// [0.57M, 1.13M] — 320x to 640x below the nominal bar count. Against 31.8M
        /// parameters that is 31 parameters per effective observation, where the nominal count
        /// suggests a comfortable 0.087. A second and third pass add ZERO new market-factor
        /// realizations — they re-present the same 1,031 sessions — while adding fitting
        /// pressure, so passes above one buy optimization, never information.
        #[arg(long, default_value_t = 1)]
        epochs: usize,

        /// Override the corpus-derived step count. Diagnostic use only: it decouples
        /// the learning-rate and ramp schedules from the corpus size.
        #[arg(long)]
        steps: Option<usize>,

        /// Fraction of the run held at the FLAT learning-rate plateau, before the linear decay
        /// to the 0.15x floor. Must lie strictly inside `(0, 1)`.
        ///
        /// THIS IS THE ONE KNOB THAT DECIDES WHETHER A RUN'S PASSES AND ITS LEARNING RATE ARE
        /// SEPARABLE. Past the plateau `lr_multiplier` is exactly affine in the step index, so
        /// `d(passes)/d(lr_mult) = -epochs * (1 - F) / (P - L)` is a constant of the recipe:
        /// "saw the data again" and "trained at a lower rate" are the SAME variable there, at
        /// any precision. Only inside the plateau, where the rate is clipped flat, can anything
        /// be attributed to a pass.
        ///
        /// At the default `F = 0.40` a one-epoch run's plateau ends at 0.4 passes, so it always
        /// finishes fully annealed. That matters because the two measurements bracketing this
        /// campaign's open question are one full pass at PEAK rate (`bardist_v2` step 10364,
        /// re-decoded Mincer-Zarnowitz mean slope 1.0058 +/- 0.0355) against one full pass fully
        /// ANNEALED (`bardist_v3_rfirst_1ep` step 10817, 0.6653 +/- 0.0286, which excludes 1.0),
        /// and under a one-epoch budget the first of those operating points is unreachable at
        /// the default. Raising this toward 1.0 makes it reachable. The value is printed in the
        /// startup banner, written into the checkpoint metadata sidecar and charted in the run's
        /// test-split report, because a schedule nobody recorded explains no number later.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::LR_PLATEAU_FRACTION)]
        lr_plateau_fraction: f64,
        /// Enable signed-delta row-wise learned learning rates on Muon-routed matrices.
        /// Off by default. AdamW parameters and auxiliary-resolution updates remain static.
        #[arg(long, default_value_t = false)]
        sdlr: bool,
        /// Strictly opt-in matched optimizer experiment. Absence preserves production
        /// NorMuon + AdamW exactly.
        #[arg(
            long,
            value_enum,
            conflicts_with_all = ["sdlr", "auxiliary_resolutions"],
            requires = "exact_batch"
        )]
        optimizer_ablation: Option<PretrainOptimizerAblation>,
        /// Absolute initial learning rate for both fixed-SGD and SMD-IDBD.
        #[arg(long, default_value_t = 1e-3)]
        ablation_lr: f64,
        /// Schraudolph SMD meta learning rate, used only by `--optimizer-ablation smd-idbd`.
        #[arg(long, default_value_t = 0.05)]
        smd_meta_lr: f64,

        /// Batch size at the first ramp stage. The declared ceiling for the later stages is
        /// 2x and 3x, but the ramp that RUNS is derived from a device capacity probe taken
        /// before the first step, and this value is CLAMPED at startup if it does not fit at
        /// the deployed context. The banner prints the measured bytes per bar-token, the
        /// resulting ceiling and the achievable batch at each of several contexts.
        #[arg(long, default_value_t = 24)]
        batch_size: usize,

        /// Seeds the TRAINING sampler, support fitting and the torch/CUDA RNGs. It does NOT
        /// move the pinned evaluation windows or the PIT draws — those are pinned by the
        /// campaign constant `EVAL_WINDOW_SEED` — so seed replicates measure training noise
        /// on an unchanged bench and every run stays paired on identical windows.
        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        /// Bar resolution to train on, in seconds.
        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        /// Drop symbols with fewer bars than this. The default guarantees every
        /// symbol contributes at least one full-context window to each split, and is
        /// shared with `ingest --min-bars` so the universe and the split agree on
        /// which files exist.
        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Extra bar resolutions, in seconds, to train on ALONGSIDE `--resolution-secs`.
        ///
        /// EMPTY BY DEFAULT, so the daily corpus enters a run only when named. `--auxiliary-resolutions 86400`
        /// adds `long_data/bars/*.86400.bars`: 4,748 symbols and 21.5M bars back to 1970-01-02, of which
        /// 74.9% predate the 5-minute corpus and therefore carry the 2000, 2008 and 2020 crash regimes the
        /// deployment corpus does not contain. Each auxiliary resolution gets its OWN fitted supports and
        /// its own ramp; the resolution is a trunk conditioning id, and selection and promotion stay on the
        /// deployment resolution's held-out NLL.
        #[arg(long, value_delimiter = ',', num_args = 0..)]
        auxiliary_resolutions: Vec<u32>,

        /// Training-split bars drawn to fit the equal-mass bin supports.
        #[arg(long, default_value_t = 4_000_000)]
        support_samples: usize,

        /// Learnable latent-dynamics horizon. NextLat trains its one-step transition;
        /// recursive rollout diagnostics still evaluate that transition at long horizons.
        #[arg(long, default_value_t = 1)]
        dyn_horizon: usize,

        /// Base weight on direct complete-bar t+2 Hard categorical NLL. The fixed 0.5
        /// multiplier remains active through every context stage. Zero is the control default.
        #[arg(long, default_value_t = 0.0)]
        direct_t2_weight: f64,

        /// Base weight on direct complete-bar t+3 Hard categorical NLL. The fixed 0.25
        /// multiplier remains active through every context stage. Zero is the control default.
        #[arg(long, default_value_t = 0.0)]
        direct_t3_weight: f64,

        /// Weight on the NextLat hidden-state term, i.e. the reference's `lambda_mse`.
        ///
        /// `1.0` paired with a mean reduction over every element of `[B, T, BAR_MODEL_DIM]`
        /// is the NextLat reference configuration (`models/model_nextlat.py:303-308` and
        /// `defaults.yaml: lambda_mse: 1.0`, arXiv 2511.05963), and it is what this repo
        /// originally ran.
        ///
        /// It briefly became a landmine: the reduction was changed to SUM the 512-wide
        /// feature axis on the theory that the term was inert, which multiplied it by 512
        /// while the default stayed at `1.0`. At that strength `dyn` measured 28 against
        /// `nll` 17 — 62% of the objective — and `nll` ROSE from 16.34 to 17.19 over 4000
        /// steps. Lowering the default to `1e-2` was then proposed, but `1e-2` under a
        /// summed reduction is `5.12` in reference units, i.e. five times the paper rather
        /// than a hundredth of it. The reduction is fixed instead, so this weight is once
        /// again the reference's and is width-independent.
        ///
        /// Every training line prints each term's share of the objective's magnitude and
        /// the run warns when an auxiliary term holds more than 25% of it for 100
        /// consecutive steps, so a repeat cannot go unnoticed for 4000 steps again.
        #[arg(long, default_value_t = 1.0)]
        lambda_dyn: f64,

        /// Weight on the NextLat categorical-KL term, i.e. the reference's `lambda_kl`.
        #[arg(long, default_value_t = 1.0)]
        lambda_kl: f64,

        /// Held-out windows in each pinned evaluation set. Pinned by the campaign constant
        /// `EVAL_WINDOW_SEED`, so they are identical across runs, seeds and ablations.
        #[arg(long, default_value_t = 4096)]
        validation_windows: usize,

        /// Context of the across-run diagnostic evaluation. Promotion always
        /// evaluates at the full deployed context instead.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START)]
        diagnostic_context: i64,

        /// Pinned windows carried into the candle-rollout snapshot reports.
        #[arg(long, default_value_t = 8)]
        snapshot_windows: usize,

        /// Ancestral draws behind each snapshot window's quantile fan.
        ///
        /// The rollout is linear in this and now runs at EVERY epoch boundary, so it is
        /// the knob to turn down on a shared card. Lowering it widens every band's own
        /// error bar as `1/sqrt(n)`, which the chart states rather than hides.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain_reports::SNAPSHOT_SAMPLES)]
        snapshot_samples: usize,

        /// Validate every N optimizer steps. Validation also always runs at every
        /// epoch boundary and at the end of the run.
        #[arg(long, default_value_t = 1000)]
        validate_every: usize,

        /// Use the historical global second-order surrogate `f = E[R]/E[R^2]` instead of
        /// the default second-cumulant expected-log rule.
        ///
        /// This opt-out exists for exact reproduction of pre-A1 decision artifacts. It changes
        /// no gradient or weight, only the reduction of the predictive law that decides the
        /// position. The active rule and its same-bars comparison are recorded in
        /// `pretrain_sizing_rule.report.bin`.
        #[arg(long, default_value_t = false)]
        quadratic_kelly: bool,

        /// Size the traded book on the out-of-sample recalibrated conditional mean instead of
        /// the raw one.
        ///
        /// Default off, for the same reason. The Mincer-Zarnowitz recalibration is refitted at
        /// every validation on 256 validation windows sharing no `(symbol, calendar month)`
        /// block with the prefix the bench trades, so the slope is never fitted and spent on
        /// the same data; a degenerate regression is a hard error rather than a silent fall
        /// back to the identity.
        ///
        /// Its effect is a function of how far the run annealed. The slope measured
        /// `0.6653 +/- 0.0286` fully annealed on a full-length one-epoch run, `1.0058 +/-
        /// 0.0355` at peak learning rate, and `0.9734` on a 3000-step screen budget — so a
        /// short screening run will show this arm doing almost nothing, which is a fact about
        /// the budget and not about the rule. Judge it at full length. The applied slope and
        /// the independently measured one are both drawn in
        /// `pretrain_sizing_rule.report.bin`, so an inert arm is distinguishable from a
        /// mis-wired one.
        #[arg(long, default_value_t = false)]
        mean_shrink: bool,

        /// Write a step-tagged crash-recovery checkpoint every N optimizer steps (0 disables).
        ///
        /// The 2048-step production default is about 7.6 minutes at the observed 4.5 step/s,
        /// inside the 5–10 minute recovery target. Each event serializes one canonical bundle;
        /// `pretrain_last` payloads are atomically replaced hardlink aliases, with metadata
        /// committed last. Three periodic tagged bundles plus an off-grid final are retained.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::DEFAULT_CHECKPOINT_EVERY)]
        checkpoint_every: usize,

        /// Print a training line every N optimizer steps (0 disables).
        #[arg(long, default_value_t = 20)]
        log_every: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the campaign
        /// pin `ingest::PINNED_SPLIT_BOUNDS`.
        ///
        /// Ingest appends continuously and the bounds are percentiles of the trading-time
        /// axis, so a derived boundary moves with the corpus — after the survivorship
        /// expansion it lands 26 days EARLIER, which drops universe-ranking sessions into
        /// validation and reopens the selection leak. Pinning is therefore the default, and
        /// the pin is checked against the instant the symbol universe was ranked as of.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus instead of the campaign
        /// pin. Diagnostic use only: such a run is comparable to nothing, and
        /// `pretrain-compare` refuses to pair it with anything else.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Explicit path to the bin supports, instead of the corpus default.
        #[arg(long)]
        supports: Option<String>,

        /// Reuse cached supports whose recorded provenance does not match this corpus.
        /// Without it a mismatch is a hard error. Freezing is right mid-campaign — the
        /// supports define the nll_bar scale — but it must be a stated decision, and it is
        /// written into the checkpoint metadata.
        #[arg(long, default_value_t = false)]
        freeze_supports: bool,

        /// Train only on symbols clearing this median dollar volume; 0 uses every file on
        /// disk. The split instants are derived before the filter, so both arms of the
        /// ablation are scored over the same wall-clock held-out window.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,

        /// Fit the bin supports on, and train the head against, VOLATILITY-STANDARDIZED
        /// targets: `z_r = r / sigma_t` and `z_s = s / (1.665 * sigma_t)` for a causal
        /// Garman-Klass HAR sigma measured from bars <= t only.
        ///
        /// CHANGES THE BIN GEOMETRY. `supports_sha256` differs from the control's, the default
        /// supports cache is a different file (`bar_supports.volstd.<res>.json`), and no NLL,
        /// CRPS, PIT or bin-occupancy figure is comparable against a raw-target run: pair the
        /// arms with `pretrain-compare --allow-geometry-change`, under which only
        /// `model_growth_difference` survives. The realized-return economics remain comparable
        /// because they are arithmetic on prices, not on bins.
        #[arg(long, default_value_t = false)]
        vol_standardize_targets: bool,

        /// Refuse to start if measured capacity would REDUCE --batch-size, instead of
        /// clamping to what fits.
        ///
        /// Set this on every arm of a controlled comparison. The capacity probe reads free
        /// VRAM at startup, so otherwise identically configured runs on a shared card can
        /// land on different base batches and step counts. Clamping is right for a production
        /// run and wrong for a controlled comparison; only the caller knows which this is.
        #[arg(long, default_value_t = false)]
        exact_batch: bool,

        /// Complete training, validation, promotion, and checkpoint publication without
        /// constructing or scoring the protected test split.
        ///
        /// Intended for campaign recovery and model selection before the one authorized
        /// terminal Test read. The canonical report set is still finalized, with
        /// `pretrain_test` explicitly marked deferred/unmeasured. This does not alter the
        /// objective, schedule, optimizer, deterministic cursor, or recovery lineage.
        #[arg(long, default_value_t = false)]
        defer_test: bool,
    },
    /// Train a c277 MSE-JEPA/LeJEPA core. Emission CE shapes causal beliefs by default;
    /// `--emission-gradient detached` is retained only for matched ablations.
    PretrainMseJepa {
        #[arg(long)]
        run: Option<String>,

        #[arg(long, default_value_t = 1)]
        epochs: usize,

        #[arg(long)]
        steps: Option<usize>,

        /// Full 6,001-bar prediction windows per optimizer step. SIGReg always uses 128
        /// independently sampled windows at 16 temporal views in the same backward pass.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_BATCH_SIZE)]
        batch_size: usize,

        /// `attached` lets emission CE shape beliefs; `detached` stops only that edge while
        /// leaving the online emission head trainable.
        #[arg(long, value_enum, default_value_t = trading_bot_0::torch::train::mse_jepa::MseJepaEmissionGradientMode::Attached)]
        emission_gradient: trading_bot_0::torch::train::mse_jepa::MseJepaEmissionGradientMode,

        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::lejepa::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_VALIDATION_WINDOWS)]
        validation_windows: usize,

        #[arg(long, default_value_t = 1000)]
        validate_every: usize,

        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_CHECKPOINT_EVERY)]
        checkpoint_every: usize,

        /// Conditional flow-matching weight on the latent transition.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_LAMBDA_FLOW)]
        lambda_flow: f64,

        /// LeWM future-latent SIGReg weight.
        #[arg(long, default_value_t = trading_bot_0::torch::lejepa::sigreg::DEFAULT_SIGREG_LAMBDA)]
        lambda_sigreg: f64,

        /// Heun steps behind the validation sample diagnostics.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_FLOW_STEPS)]
        flow_steps: usize,

        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        #[arg(long, default_value_t = false, conflicts_with = "split_bounds")]
        derive_split_bounds: bool,
    },
    /// Freeze a completed MSE-JEPA core and jointly fit fresh emission and token readouts.
    FitMseJepaReadouts {
        /// Fully completed authenticated core checkpoint (raw or tail-EMA), never a fitted one.
        #[arg(long)]
        weights: String,

        /// Fresh run receiving the fitted checkpoint, inherited core reports, and fit report.
        #[arg(long)]
        run: String,

        /// Canonical AdamW updates. Official fitting rejects every value except 4096.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_FIT_STEPS)]
        steps: usize,

        /// Canonical full-window batch. Official fitting rejects every value except 8.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_FIT_BATCH_SIZE)]
        batch_size: usize,

        /// Canonical deterministic aligned rows per update; must be exactly 4096.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_TOKEN_ROWS)]
        token_rows_per_step: usize,

        /// Canonical pinned validation panel; must be exactly eight windows.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_VALIDATION_WINDOWS)]
        validation_windows: usize,

        /// Dedicated canonical head-reset, train-panel, and row-subsampling seed. Official
        /// fitting rejects overrides so every published endpoint uses the common stream.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_FIT_SEED)]
        seed: u64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::lejepa::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        #[arg(long, default_value_t = false, conflicts_with = "split_bounds")]
        derive_split_bounds: bool,
    },

    /// Score ancestral bar-mode and latent-mode rollouts of a posthoc-fitted DBWM endpoint.
    EvaluateMseJepaRollout {
        /// Completed authenticated `mse_jepa*_fitted.ot` endpoint. Core/online heads rejected.
        #[arg(long)]
        weights: String,

        /// Completed LLM-style categorical `BarWorldModel` checkpoint scored on the same
        /// windows/horizons/fan with matched conventions: the design's evaluation gate.
        #[arg(long)]
        baseline_weights: Option<String>,

        /// Fresh run receiving rollout `.report.bin` diagnostics and candle fans.
        #[arg(long)]
        run: String,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::lejepa::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pinned validation windows scored per horizon.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_ROLLOUT_VALIDATION_WINDOWS)]
        validation_windows: usize,

        /// Compatibility iteration grouping only. Each window uses its own deterministic RNG
        /// stream, so changing this is bit-exact and intentionally does not GPU-batch windows.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_ROLLOUT_WINDOW_CHUNK)]
        window_chunk: usize,

        /// Ancestral trajectories per window; the fan the predictive NLL marginalizes over.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_ROLLOUT_SAMPLES)]
        samples: usize,

        /// Selected horizons highlighted in the rollout reports.
        #[arg(long, value_delimiter = ',', default_value = "1,4,16,39,78,100")]
        horizons: Vec<usize>,

        /// Heun steps per latent-mode transition draw.
        #[arg(long, default_value_t = trading_bot_0::torch::train::mse_jepa::DEFAULT_FLOW_STEPS)]
        flow_steps: usize,

        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        #[arg(long, default_value_t = false, conflicts_with = "split_bounds")]
        derive_split_bounds: bool,
    },
    /// Candle pictures of an EXISTING pretrain checkpoint against the realized bars.
    ///
    /// A run only writes candle snapshots after its first promotion, which cannot happen
    /// before the context ramp reaches the deployed length. This produces the same
    /// pictures from any checkpoint on disk, on the same pinned validation windows the
    /// run charts itself, so a mid-ramp model can be looked at rather than described.
    ///
    /// The corpus flags MUST match the run's, or the pinned windows are drawn from a
    /// different symbol set and the pictures depict different data.
    PretrainCandles {
        /// Checkpoint to picture, e.g. `weights/pretrain_last.ot`. The
        /// `.metadata.json` and `.supports.<res>.json` siblings are resolved from this
        /// path, so a copy taken out of a live run's weights directory must keep the
        /// same file stem.
        #[arg(long)]
        weights: String,

        /// Directory the `.report.bin` pictures are written into.
        #[arg(long)]
        output: String,

        /// Pinned validation windows to picture. Each is rolled out on its own, so this
        /// costs wall-clock rather than VRAM. The count is part of the pin, so it must
        /// EQUAL the run's `--snapshot-windows` (both default to 8) for the windows to be
        /// the run's own; a smaller count is a different draw, not a prefix.
        #[arg(long, default_value_t = 8)]
        windows: usize,

        /// Ancestral samples per window. The rollout KV cache is linear in this and is
        /// the whole VRAM cost of the command; lower it on a shared card.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain_reports::SNAPSHOT_SAMPLES)]
        samples: usize,

        /// Conditioning context. The last 100 bars of it are held out as the realized
        /// continuation, exactly as the in-run snapshot does. Must match the run's
        /// `--diagnostic-context` for the windows to be the run's own.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START)]
        context: i64,

        /// Optimizer step the checkpoint reached. Names the output files only.
        #[arg(long, default_value_t = 0)]
        step: usize,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the
        /// campaign pin `ingest::PINNED_SPLIT_BOUNDS`.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },
    /// The log-optimal (Kelly) trading bench of an EXISTING pretrain checkpoint.
    ///
    /// Answers what the predictive distribution is WORTH: it runs the identical
    /// growth-optimal policy on the model's conditional law, on the fitted unconditional
    /// marginal, on buy-and-hold and on a perfect-foresight oracle, over the same pinned
    /// held-out windows, and reports the model's edge over the unconditional null with a
    /// block-bootstrap interval and the transaction cost at which that edge vanishes.
    ///
    /// The corpus flags MUST match the run's, or the pinned windows are drawn from a
    /// different symbol set and the numbers describe different data.
    PretrainTrade {
        /// Checkpoint to bench, e.g. `weights/pretrain_best.ot`.
        #[arg(long)]
        weights: String,

        /// Directory the `pretrain_trade_*.report.bin` charts are written into.
        #[arg(long)]
        output: String,

        /// Held-out split to trade. `test` is scored once and is the number that counts.
        #[arg(long, value_enum, default_value_t = PlannerDataSplit::Validation)]
        split: PlannerDataSplit,

        /// Pinned windows to draw. The bench trades the first
        /// `trade_bench::TRADE_WINDOWS` of them. The count is part of the pin, so it must
        /// EQUAL the run's `--validation-windows` for the windows to be the run's own.
        #[arg(long, default_value_t = 4096)]
        windows: usize,

        /// Conditioning context. Must match the context the checkpoint was SELECTED at.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START)]
        context: i64,

        /// Evaluation batch, in windows.
        #[arg(long, default_value_t = 8)]
        batch_size: usize,

        /// Use the historical global second-order surrogate `f = E[R]/E[R^2]` instead of
        /// the default second-cumulant expected-log rule.
        ///
        /// This is the explicit pre-A1 compatibility path. The active rule is priced against
        /// its same-bars alternative across the whole cap grid in
        /// `pretrain_sizing_rule.report.bin`.
        #[arg(long, default_value_t = false)]
        quadratic_kelly: bool,

        /// Size on the OUT-OF-SAMPLE recalibrated conditional mean.
        ///
        /// Default off. Costs a second evaluation pass, over `--fit-windows` of this draw's
        /// block-disjoint surplus, because the Mincer-Zarnowitz slope has to be fitted on
        /// windows the bench never trades — an in-sample recalibration is worse than none. The
        /// applied slope and the position it produced are both reported in
        /// `pretrain_sizing_rule.report.bin`, so an arm whose slope came back at ~1.0 is
        /// distinguishable from one that was mis-wired.
        #[arg(long, default_value_t = false)]
        mean_shrink: bool,

        /// Windows of the block-disjoint remainder to fit `--mean-shrink` on. Truncated to
        /// what the remainder holds, so asking for more than exists is safe. Ignored without
        /// that flag.
        #[arg(long, default_value_t = 256)]
        fit_windows: usize,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the
        /// campaign pin `ingest::PINNED_SPLIT_BOUNDS`.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },
    /// Production every-bar receding-horizon Kelly/oracle evaluation.
    ///
    /// At every calendar panel row this recomputes an autoregressive world-model forecast,
    /// solves a cost-aware constrained multi-asset action from the actual current holdings,
    /// executes only that action, and repeats one bar later. Forecast horizon is independent
    /// of the fixed one-bar rebalance clock. Validation is the default; the locked test split
    /// requires both `--split test` and `--allow-test`.
    PretrainKelly {
        #[arg(long)]
        weights: String,

        /// Directory receiving only `.report.bin` outputs.
        #[arg(long)]
        output: String,

        #[arg(long, value_enum, default_value_t = PlannerDataSplit::Validation)]
        split: PlannerDataSplit,

        /// Explicitly unlock the test split for the one final evaluation.
        #[arg(long, default_value_t = false)]
        allow_test: bool,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        /// Bars a symbol needs to enter the evaluation corpus. The evaluator raises smaller
        /// values to the causal history required by panel construction and ADV calibration.
        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        #[arg(long, default_value_t = 48)]
        max_symbols: usize,

        #[arg(long, default_value_t = 7_800)]
        max_instants: usize,

        /// Production horizon; the report also compares 1/4/16/39/78/100 on the same clock.
        #[arg(
            long,
            default_value_t = trading_bot_0::torch::train::horizon::DEFAULT_FORECAST_HORIZON,
            value_parser = trading_bot_0::torch::train::horizon::parse_forecast_horizon
        )]
        forecast_horizon: usize,

        /// Evaluate exactly one selected-H causal mean-sign hysteresis candidate, in bps.
        #[arg(long)]
        mean_sign_hysteresis_bps: Option<f64>,

        #[arg(long, default_value_t = 1.0e7)]
        capital_usd: f64,

        #[arg(long, default_value_t = trading_bot_0::torch::train::portfolio::DEFAULT_GROSS_CAP)]
        gross_cap: f64,

        #[arg(long, default_value_t = -2.0)]
        net_min: f64,

        #[arg(long, default_value_t = 2.0)]
        net_max: f64,

        #[arg(long, default_value_t = 0.25)]
        per_name_cap: f64,

        #[arg(long, default_value_t = 0.01)]
        max_adv_participation: f64,

        #[arg(long, default_value_t = 1_860)]
        covariance_window: usize,

        #[arg(long, default_value_t = 0.25)]
        covariance_shrinkage: f64,

        #[arg(long, default_value_t = trading_bot_0::torch::train::horizon::DEFAULT_SAMPLES)]
        samples: usize,

        /// CPU threads used to fit PanelCost. Must be positive.
        #[arg(long, default_value_t = 4)]
        cost_threads: usize,

        #[arg(long, default_value_t = 0x5EED)]
        seed: i64,

        #[arg(long, default_value_t = false)]
        cpu: bool,

        #[arg(long, default_value_t = String::from("receding-kelly"))]
        label: String,
    },
    /// Does the traded conditional MEAN stay calibrated, and does correcting it recover the
    /// economics that were lost?
    ///
    /// Regresses the realized `r` on the model's predicted conditional mean (Mincer-Zarnowitz:
    /// perfect calibration is intercept 0, slope 1) at each of several checkpoints, and scores
    /// a policy sized on the RECALIBRATED mean beside the untouched one at every leverage cap.
    /// The slope is fitted on pinned held-out windows the bench does not trade AND whose
    /// `(symbol, calendar month)` blocks are absent from the traded prefix, because a slope
    /// fitted on the bars it is evaluated on manufactures its own improvement.
    ///
    /// The corpus flags MUST match the run's, or the pinned windows are drawn from a different
    /// symbol set and the numbers describe different data.
    PretrainCalibration {
        /// Checkpoint to measure, as `path@step`, repeatable. The step is the x-axis of the
        /// reported trend and is not recorded in the metadata sidecar, so it is stated here.
        #[arg(long = "checkpoint", required = true)]
        checkpoints: Vec<String>,

        /// Directory the `pretrain_mean_calibration` and `pretrain_shrunk_policy` charts are
        /// written into.
        #[arg(long)]
        output: String,

        /// Held-out split to measure on.
        #[arg(long, value_enum, default_value_t = PlannerDataSplit::Validation)]
        split: PlannerDataSplit,

        /// Pinned windows to DRAW. Must equal the run's `--validation-windows` for the traded
        /// prefix to be the run's own windows, and must leave a block-disjoint remainder for
        /// the fit slice.
        ///
        /// RAISING THIS MOVES THE TRADED PREFIX. `BarSampler::pinned_windows` allocates a
        /// per-symbol quota from the draw size and skips symbols whose quota rounds to zero, so
        /// a larger draw un-skips symbols that then insert themselves ahead of names the old
        /// prefix held: measured on the live corpus, 4096 -> 8192 changes 3,794 of Val's 4,729
        /// symbols' quotas. To widen the FIT slice, raise `--fit-windows` out of the remainder
        /// this draw already has; to widen the TRADED slice, say so with `--trade-windows`.
        #[arg(long, default_value_t = 4096)]
        windows: usize,

        /// Windows of the block-disjoint remainder to fit the calibration slope on. Truncated to
        /// what the remainder holds, so asking for more than exists is safe.
        #[arg(long, default_value_t = 256)]
        fit_windows: usize,

        /// Windows of the drawn prefix to TRADE.
        ///
        /// Every published number was measured at the default, so leaving it alone reproduces
        /// them exactly. Raise it only on a panel that is not being compared to anything — a
        /// one-shot `test` read, where the interval is set by the traded slice's
        /// `(symbol, calendar month)` block count and the split holds 43,466 near-disjoint
        /// windows at context 896 against the 256 a default draw trades.
        #[arg(long, default_value_t = trading_bot_0::torch::train::trade_bench::TRADE_WINDOWS)]
        trade_windows: usize,

        /// Draw the windows, block them, write the manifest and the held-out power census, then
        /// STOP — before any checkpoint is opened and before any economic number exists.
        ///
        /// The rehearsal for a split that is scored ONCE. It establishes that the command
        /// addresses the intended data, that the fit and traded slices are block-disjoint, and
        /// that the population has the power to resolve the effect being looked for, without
        /// spending the draw.
        #[arg(long, default_value_t = false)]
        dry_run: bool,

        /// Restrict the TRADED windows to these symbols, so an edge is measured on exactly the
        /// names a cost was priced on. Repeatable or comma-separated. Empty trades the whole
        /// prefix. The fit slice is never restricted.
        #[arg(long, value_delimiter = ',')]
        restrict_symbols: Vec<String>,

        /// Conditioning context. Must match the context the compared bench reads were taken
        /// at, which for a run's own diagnostic series is the fixed ramp-start context.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START)]
        context: i64,

        /// Evaluation batch, in windows.
        #[arg(long, default_value_t = 8)]
        batch_size: usize,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the
        /// campaign pin `ingest::PINNED_SPLIT_BOUNDS`.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },
    /// Fit and persist a content-addressable bar-support artifact without starting training.
    ///
    /// This is the campaign geometry prerequisite: support fitting is CPU-only and must finish
    /// before any seed arm is queued, so every arm names one immutable support hash rather than
    /// racing to create a cache inside its training run. An existing matching artifact is
    /// validated and reported; a mismatched one is refused, never overwritten.
    FitBarSupports {
        /// Destination support artifact. Geometry-changing arms should use a distinct path.
        #[arg(long)]
        output_supports: String,

        #[arg(long, default_value_t = 4_000_000)]
        samples: usize,

        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,

        /// Fit the authenticated standardized v8 geometry instead of raw v6 supports.
        #[arg(long, default_value_t = false)]
        vol_standardize_targets: bool,
    },
    /// Measure the FITTED per-bin conditional means of an EXISTING bar support and write the
    /// v5 artifact carrying them, on UNCHANGED bin geometry.
    ///
    /// The live `bar_supports.<res>.json` is `format_version: 4` and carries no `bin_means`, so
    /// `BarSupports::bin_means()` returns `None` and every first-moment decode in the tree falls
    /// back to `centers`, which prices the two open-ended catch-all bins at the support BOUNDS.
    /// On the 300s `r` support those bounds are -883.32 and +880.38 bps: 1.4474% of the mass
    /// controlling 41.00% of the absolute first moment and 92.38% of the decoded mean's
    /// estimation variance. This measures what those bins actually realized.
    ///
    /// GEOMETRY IS NEVER REFITTED. The bin edges, atoms, histogram and smoothed marginal are
    /// carried across unchanged and the result is checked member-by-member against the source,
    /// because the edges define the `nll_bar` scale and every persisted report is expressed on
    /// it. `--samples` and `--seed` MUST be the run's own `--support-samples` and `--seed`: the
    /// pass re-draws that exact sample and REFUSES unless the redraw reproduces the persisted
    /// bin masses, which identifies both the sample and the binning rule against the artifact.
    ///
    /// The result is written to a NEW path. Every checkpoint's `.supports.<res>.json` sidecar is
    /// covered by its own `supports_sha256` and by `lineage_sha256`, so an in-place upgrade would
    /// make existing checkpoints unloadable against their own training geometry.
    ///
    /// Nothing is switched: `MeanDecode::Edge` remains the default and the fitted decode is
    /// available by name only. This pass measures and reports; it changes no predicted mean.
    BarSupportsMoments {
        /// Support to measure moments for. Read, never written.
        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().join("bar_supports.300.json").to_string_lossy().into_owned())]
        supports: String,

        /// Where the upgraded v6 artifact lands, including fitted per-bin
        /// `E[expm1(r)]` and `E[expm1(r)^2]`. MUST differ from `--supports`.
        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().join("bar_supports.300.v6.json").to_string_lossy().into_owned())]
        output_supports: String,

        /// Directory the `support_decode_moments` and `support_decode_bins` charts are written
        /// into, i.e. a run's `gens/<n>`.
        #[arg(long)]
        output: String,

        /// Rows to draw from the train region. MUST equal the `sample_count` the support's
        /// provenance records, which is checked.
        #[arg(long, default_value_t = 4_000_000)]
        samples: usize,

        /// Draw seed. MUST be the `train_seed` of the run that fitted the support.
        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        /// Largest per-bin absolute mass deviation accepted when identifying the redrawn sample
        /// against the persisted histogram. An identical sample under an identical binning rule
        /// agrees exactly, so any nonzero value here is slack for decimal JSON alone.
        #[arg(long, default_value_t = trading_bot_0::torch::train::support_moments::DEFAULT_MASS_TOLERANCE)]
        mass_tolerance: f64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the campaign pin;
        /// the support's own provenance is checked against whatever this resolves to.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk, which is what bardist_v2 did.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,

        /// The support under measurement tiles VOLATILITY-STANDARDIZED targets. Must match the
        /// artifact named by --supports, whose own `dof_scaling` member records it.
        #[arg(long, default_value_t = false)]
        vol_standardize_targets: bool,
    },
    /// Can a CONTINUOUS per-DOF mixed likelihood replace the 128-way equal-mass discrete support?
    ///
    /// The offline GATE, run before any retrain is spent. Fits candidate families to the
    /// UNCONDITIONAL bar law on the SAME train-region draw the live supports were fitted from —
    /// same accessor, same budget, same seed — and either licenses the replacement or names the
    /// measured fact that kills each family. It touches no trainer, no head, no loss and no
    /// `BAR_CHAIN`, and it starts no training run.
    ///
    /// FOUR DELIVERABLES. (a) Whether the mixed likelihood reproduces the measured atom masses,
    /// per DOF — exact BY CONSTRUCTION as a family parameter, so what is measured is that the
    /// redraw reproduces the shares the artifact recorded, and the pass REFUSES if it does not.
    /// (b) A fitted Hill tail index on `r`, with its standard error, against the measured
    /// 1.66-1.84 figure, which is a SPREAD OF SIX PAIRWISE SLOPES and not an estimate — the two
    /// are never compared as though both were. (c) The marginal NLL of each family against the
    /// discrete marginal under `scoring: density`, which adds `E[ln width]` on the FINITE bins
    /// only. That makes the columns commensurable across the interior, holding 98.55% of mass,
    /// and NOT on the two clipped outer bins, which the discrete rule charges as atoms while a
    /// continuous family charges an unbounded tail density. Neither column is offset because no
    /// offset is well defined, NOT because the measures agree — a verdict inside the residual
    /// that mismatch can carry is not licensed. (d) The truncation bound `R_max` a declared max
    /// leverage licenses, from
    /// `1 + F(exp(r) - 1) > 0`, tabulated through both live constants.
    ///
    /// CPU ONLY and bounded: one drawn `Vec<BarDof>` buffer, streaming rayon folds with `O(K)`
    /// accumulators, and two fixed-size probes. Nothing is written but reports.
    BarFamily {
        /// Discrete support the families are scored against, and the source of the atom set, the
        /// chart grid and the per-DOF resolution floors. Read, never written.
        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().join("bar_supports.300.json").to_string_lossy().into_owned())]
        supports: String,

        /// Directory the ten `bar_family_*` charts are written into, i.e. a run's `gens/<n>`.
        #[arg(long)]
        output: String,

        /// Rows to draw from the train region. MUST equal the `sample_count` the support's
        /// provenance records, which is checked.
        #[arg(long, default_value_t = 4_000_000)]
        samples: usize,

        /// Draw seed. MUST be the `train_seed` of the run that fitted the support.
        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        /// Smallest component count in the sweep.
        #[arg(long, default_value_t = 4)]
        k_min: usize,

        /// Largest component count in the sweep.
        #[arg(long, default_value_t = 8)]
        k_max: usize,

        /// Largest absolute atom-share deviation accepted between the redraw and the artifact. The
        /// redraw is the SAME draw by construction, so this is decimal-serialization slack alone.
        #[arg(long, default_value_t = trading_bot_0::torch::train::bar_family::DEFAULT_ATOM_TOLERANCE)]
        atom_tolerance: f64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the campaign pin;
        /// the support's own provenance is checked against whatever this resolves to.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },
    /// Are the extreme `r` bars in the corpus MARKET MOVES or UNADJUSTED CORPORATE-ACTION SEAMS?
    ///
    /// A read-only audit of the STORED BARS. Three live numbers rest on the outermost `r` bars and
    /// on nothing else: the two catch-all bins of the `r` support are placed at the
    /// `BAR_SUPPORT_CLIP_QUANTILE` quantiles and hold 1.4474% of the mass between them; the
    /// measured tail index on `|r|` is a spread of six pairwise log-log slopes, which a handful of
    /// artificial jumps inflates; and the leverage/ruin licence is `1 + F(exp(r) - 1) > 0` read off
    /// `lo[r][0]` and `hi[r][127]`. If those quantiles landed on a stock split, a corporate action
    /// is setting the leverage cap.
    ///
    /// FOUR INDEPENDENT CRITERIA decide it, and the verdict rests on their CONJUNCTION. A split
    /// seam sits on a SIMPLE RATIONAL ratio, happens at a SESSION BOUNDARY, leaves the bar's own
    /// log range `s` and volume `w` UNREMARKABLE because a level shift does not trade, and is an
    /// ISOLATED one-bar discontinuity. The last one is what separates a split from the other
    /// extreme-`r` population: a bad print at a fifth of the price reverts on the next bar and
    /// therefore prints the OPPOSITE extreme beside it, which is the only way one symbol can put
    /// both `-ln 5` and `+ln 5` into the same draw.
    ///
    /// Writes nothing but reports. No corpus file, no ingest path, no support artifact and no live
    /// constant is touched; the cleaned support edges and the cleaned ruin licence it reports are
    /// COUNTERFACTUALS.
    ///
    /// CPU ONLY and bounded: a rayon fold over SERIES whose accumulator is fixed-size histograms
    /// plus two explicitly capped buffers, and one drawn `Vec<BarDof>` for the tail control, which
    /// is the same allocation `BarCorpus::fit_supports` already makes.
    BarSplitSeams {
        /// Support whose `bin_of` places every bar and whose outer `r` bounds set the live ruin
        /// licence. Read, never written.
        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().join("bar_supports.300.json").to_string_lossy().into_owned())]
        supports: String,

        /// A second support file whose DOF `r` bounds are compared against `--supports`, so the
        /// claim "which geometry this used does not matter" is a measurement. Empty to skip.
        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().join("bar_supports.300.v6.json").to_string_lossy().into_owned())]
        cross_check_supports: String,

        /// Directory the six `bar_seam_*` charts are written into, i.e. a run's `gens/<n>`.
        #[arg(long)]
        output: String,

        /// Rows to draw for the tail CONTROL. MUST equal the `sample_count` the support's
        /// provenance records, which is checked: the control only means something if it is the same
        /// draw the live tail figure was measured on.
        #[arg(long, default_value_t = 4_000_000)]
        samples: usize,

        /// Draw seed. MUST be the `train_seed` of the run that fitted the support.
        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the campaign pin;
        /// the support's own provenance is checked against whatever this resolves to.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },
    /// Evaluate fixed, training-free sequential residual recirculation on a frozen bar model.
    ///
    /// Stage A screens a deterministic validation prefix. Stage B uses only the disjoint
    /// validation remainder and cannot retune the Stage-A choice. The test split is not
    /// constructed unless the fixed choice clears the NLL, uncertainty, direction, rank and
    /// serialized-kernel control gates.
    PretrainRecirculate {
        #[arg(long)]
        weights: String,

        /// Checkpoint metadata sidecar. Stated explicitly so provenance cannot resolve from
        /// an unintended neighbouring artifact.
        #[arg(long)]
        metadata: String,

        /// Directory receiving `pretrain_recirculation_sweep.report.bin`.
        #[arg(long)]
        output: String,

        /// Total Stage-A prefix: 8 windows choose the paper-scaled layer pair and the
        /// disjoint remainder chooses alpha/beta for that pair.
        #[arg(long, default_value_t = 24)]
        screen_windows: usize,

        /// Total pinned validation draw. Confirmation is the disjoint remainder after Stage A.
        #[arg(long, default_value_t = 64)]
        confirmation_windows: usize,

        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START)]
        context: i64,

        #[arg(long, default_value_t = 8)]
        batch_size: usize,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },

    /// Does the run's THIRD pass over the corpus MEMORIZE, and does that memorization move the
    /// held-out mean slope?
    ///
    /// Two measurements, only one of which carries a verdict. The epoch spine is train-split
    /// against held-out NLL at each pass count; it is CONTAMINATED — train and val are
    /// calendar-disjoint so its LEVEL mixes regime, and `lr_multiplier` is affine in step past
    /// the plateau so its TRAJECTORY mixes passes with a learning rate that weakens implicit
    /// regularization on its own — and it is reported with that attached rather than cleaned.
    ///
    /// The discriminator is the ONE-REPETITION contrast. At one checkpoint, bars in an
    /// already-issued window of the deployed ramp stage have been trained on exactly one more
    /// time than bars in a not-yet-issued one, at the same weights, the same learning rate, the
    /// same momentum, the same context and the same mean conditioning depth. The split is
    /// randomized rather than merely matched, because `PassPlan::build_layout` ends with a
    /// global per-stage shuffle, so the issued prefix is a uniformly random subset.
    ///
    /// `--train-seed`, `--batch-ramp` and the corpus flags MUST be the run's own: the partition
    /// being reconstructed is the TRAINING sampler's, keyed by `(train_seed, epoch)`, so a
    /// different seed reconstructs a different partition and every exposure count would be wrong
    /// while looking right. The seed is checked against each checkpoint's metadata sidecar.
    PretrainMemProbe {
        /// Epoch-spine checkpoint as `path@step`, repeatable. The step is stated because the
        /// metadata sidecar records `reached_context` and the seeds but no `global_step`.
        #[arg(long = "checkpoint", required = true)]
        checkpoints: Vec<String>,

        /// Checkpoint whose weights carry the one-repetition contrast, as `path@step`. Its step
        /// decides the partition, so it is parsed rather than assumed.
        #[arg(long)]
        partition_checkpoint: String,

        /// Directory the four `memprobe_*` charts are written into, i.e. a run's `gens/<n>`.
        #[arg(long)]
        output: String,

        /// Pinned windows drawn per split for the gap. Both splits get the same count through
        /// the same constructor at the same seed, so the two draws differ only in split range.
        #[arg(long, default_value_t = 4096)]
        gap_windows: usize,

        /// Windows sampled from EACH arm of the one-repetition contrast. 1024 windows at the
        /// deployed context pools 2.1M bars an arm, inside the module's 3M-bar cap.
        #[arg(long, default_value_t = 1024)]
        arm_windows: usize,

        /// Conditioning context. MUST be the context the DEPLOYED ramp stage tiles at, which is
        /// checked against the rebuilt partition: the arms would otherwise be scored at a
        /// context the run never trained them at.
        #[arg(long, default_value_t = trading_bot_0::torch::world_model::BAR_MAX_CONTEXT)]
        context: i64,

        /// Evaluation batch, in windows.
        #[arg(long, default_value_t = 8)]
        batch_size: usize,

        /// The run's REALIZED per-stage batch, one comma-separated entry per ramp stage.
        /// `PassPlan` normalizes its token weights, so `24,24,24` and `1,1,1` give a
        /// byte-identical partition; the realized figure is the default because it is what the
        /// metadata records.
        #[arg(
            long,
            value_parser = trading_bot_0::torch::train::mem_probe::parse_batch_ramp,
            default_value = "24,24,24"
        )]
        batch_ramp: [usize; 3],

        /// The run's `train_seed`. NOT `EVAL_WINDOW_SEED`: the partition being reconstructed is
        /// the TRAINING sampler's.
        #[arg(long, default_value_t = 0x5EED)]
        train_seed: u64,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the campaign pin;
        /// it MUST be the run's own, or the arms are drawn from a different train region.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },
    /// Does the predictor have exploitable DIRECTIONAL skill, with NO trading policy anywhere
    /// in the measurement?
    ///
    /// Scores `sign(E[r | strictly past bars])` against `sign(r)` on pinned held-out windows —
    /// the same-bar range marginalized out, so no lookahead — and reports the statistics that
    /// survive the up/down class imbalance and the panel's cross-sectional heteroskedasticity:
    /// the full 2x2 against all three constant baselines, the information coefficient split
    /// pooled / within-name / standardized-within-symbol-month, the AUC, and the decisive curve
    /// of accuracy and edge against the model's own confidence. Every interval is a block
    /// bootstrap over `(symbol, calendar month)`.
    ///
    /// Reports a break-even cost per traded bar as SCREENING ARITHMETIC. It builds no policy
    /// and runs no backtest; `pretrain-trade` and `pretrain-calibration` own those.
    ///
    /// The corpus flags MUST match the run's, or the pinned windows are drawn from a different
    /// symbol set and the numbers describe different data.
    PretrainSkill {
        /// Checkpoint to audit, e.g. `weights/pretrain_best.ot`.
        #[arg(long)]
        weights: String,

        /// Directory the `pretrain_skill_profile.report.bin` chart is written into.
        #[arg(long)]
        output: String,

        /// Held-out split to score. `test` is scored once and is the number that counts.
        #[arg(long, value_enum, default_value_t = PlannerDataSplit::Validation)]
        split: PlannerDataSplit,

        /// Pinned windows to draw. The audit scores the first `trade_bench::TRADE_WINDOWS` of
        /// them, which is exactly the prefix `pretrain-trade` and `pretrain-calibration`
        /// measure. The count is part of the pin, so it must EQUAL the run's
        /// `--validation-windows` for the windows to be the run's own.
        #[arg(long, default_value_t = 4096)]
        windows: usize,

        /// Conditioning context. Must match the context the compared reads were taken at,
        /// which for a run's own diagnostic series is the fixed ramp-start context.
        #[arg(long, default_value_t = trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START)]
        context: i64,

        /// Evaluation batch, in windows.
        #[arg(long, default_value_t = 8)]
        batch_size: usize,

        #[arg(long, default_value_t = trading_bot_0::data::ingest::bars_dir().to_string_lossy().into_owned())]
        data_dir: String,

        #[arg(long, default_value_t = 300)]
        resolution_secs: u32,

        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Pin the two split instants as `<b0>,<b1>` epoch millis. Defaults to the campaign pin
        /// `ingest::PINNED_SPLIT_BOUNDS`.
        #[arg(long, value_parser = parse_split_bounds)]
        split_bounds: Option<(i64, i64)>,

        /// Re-derive the split instants from the current corpus. Diagnostic use only.
        #[arg(long, default_value_t = false)]
        derive_split_bounds: bool,

        /// Liquidity floor the run used; 0 uses every file on disk.
        #[arg(long, default_value_t = 0.0)]
        min_dollar_volume: f64,
    },
    /// Compare two pretraining runs PAIRED on their identical pinned evaluation windows.
    ///
    /// Comparing two absolute levels has a minimum detectable effect of ~0.41 nats, because
    /// the validation split holds only ~4 non-overlapping time slots and the market-common
    /// regime term does not average down. Differencing the same windows takes that to
    /// 0.04-0.09. Each argument is the `pretrain_best.windows.json` written beside a
    /// promoted checkpoint.
    PretrainCompare {
        /// Baseline run's per-window vector.
        #[arg(long)]
        baseline: String,
        /// Candidate run's per-window vector.
        #[arg(long)]
        candidate: String,
        /// Compare two runs whose BIN GEOMETRIES differ, reporting the model growth leg
        /// alone.
        ///
        /// Refused by default, because an NLL measured under two discretizations is two
        /// different quantities and nothing else on the artifact records the binning. Give
        /// this only for an arm whose treatment IS the discretization: every figure decoded
        /// through the bins — the nats rows, the per-DOF rows and the selection edge, whose
        /// null leg is support-derived — is then withheld rather than corrected.
        #[arg(long)]
        allow_geometry_change: bool,
    },
    TrainPlanner {
        #[arg(long, default_value = "weights/pretrain_best.ot")]
        world_model_weights: String,

        #[arg(long)]
        world_model_metadata: Option<String>,

        #[arg(long)]
        planner_weights: Option<String>,

        #[arg(long)]
        output: Option<String>,

        #[arg(long)]
        run: Option<String>,

        #[arg(long, default_value_t = 1_000)]
        updates: usize,

        #[arg(long, default_value_t = 100)]
        horizon: usize,

        #[arg(long, default_value_t = 100)]
        rollout_length: usize,

        #[arg(long, default_value_t = 128)]
        environments: usize,

        #[arg(long, default_value_t = 1280)]
        minibatch_size: usize,

        #[arg(long)]
        context_bars: Option<usize>,

        #[arg(long, value_delimiter = ',')]
        tickers: Option<Vec<String>>,

        #[arg(long, default_value_t = 7)]
        seed: u64,
    },
    InferPlanner {
        #[arg(long, default_value = "weights/pretrain_best.ot")]
        world_model_weights: String,

        #[arg(long)]
        world_model_metadata: Option<String>,

        #[arg(long, default_value = "weights/planner.ot")]
        planner_weights: String,

        #[arg(long, default_value_t = 10)]
        episodes: usize,

        #[arg(long)]
        horizon: Option<usize>,

        #[arg(long, default_value_t = 100)]
        rollout_length: usize,

        #[arg(long)]
        context_bars: Option<usize>,

        #[arg(long, value_delimiter = ',')]
        tickers: Option<Vec<String>>,

        #[arg(long, value_enum, default_value_t = PlannerDataSplit::Test)]
        split: PlannerDataSplit,

        #[arg(long)]
        run: Option<String>,
    },
    Infer {
        #[arg(short, long, default_value = "weights/ppo_ep1000.ot")]
        weights: String,

        #[arg(short, long, default_value_t = 10)]
        episodes: usize,

        #[arg(short, long, default_value_t = false)]
        deterministic: bool,

        #[arg(short, long, default_value_t = 1.0)]
        temperature: f64,

        #[arg(long, value_delimiter = ',')]
        tickers: Option<Vec<String>>,

        #[arg(short, long, default_value_t = true)]
        random_start: bool,

        #[arg(long, value_enum, default_value_t = ModelVariant::UniformStream)]
        model_size: ModelVariant,

        #[arg(long)]
        run: Option<String>,
    },
    Paper {
        #[arg(short, long, default_value = "weights/ppo_ep1000.ot")]
        weights: String,

        /// Dedicated IBKR paper account to trade. Existing positions are rejected.
        #[arg(long)]
        account: String,

        /// Defaults to the deepest corpus histories, resolved when the command runs.
        #[arg(short, long, value_delimiter = ',')]
        symbols: Vec<String>,

        #[arg(short, long, default_value_t = 5)]
        interval: u64,

        #[arg(short, long, default_value_t = 500)]
        max_steps: usize,

        #[arg(long, value_enum, default_value_t = ModelVariant::UniformStream)]
        model_size: ModelVariant,
    },
    /// Download the Polygon corpus: measure the universe, then pull aggregates into
    /// `long_data/bars`.
    Ingest {
        /// Liquidity floor for corpus membership, in median dollars traded per session.
        ///
        /// A floor rather than a rank cutoff: "the top 3000 names" is an arbitrary number, whereas
        /// a dollar-volume floor states the quality threshold below which five-minute bars stop
        /// carrying intra-bar structure.
        #[arg(long, default_value_t = trading_bot_0::data::ingest::MIN_DOLLAR_VOLUME)]
        min_dollar_volume: f64,

        #[arg(long, default_value = "5min")]
        resolution: String,

        /// Years of history to request. Raising it is itself the instruction to deepen the corpus;
        /// there is no separate flag and none is needed.
        ///
        /// Why that is safe to say now and was not before. The currency test
        /// (`ingest::covered`, formerly `current_file`) checks the RIGHT edge of an existing file
        /// and deliberately not its left, because a file's left edge is set by the plan's rolling
        /// window, the symbol's listing date and the splice repair applied to reused tickers — so a
        /// left-edge test calls every legitimately-late series incomplete and rewrites it on every
        /// pass, forever, restoring the very splices the repair cut out. The consequence was that
        /// raising this number downloaded NOTHING: every five-year file still passed the right-edge
        /// test.
        ///
        /// `long_data/bars/.ingest_manifest.jsonl` closes that without reintroducing the trap. It
        /// records, per symbol, the absolute window-start INSTANT a completed download requested,
        /// and the skip rule compares requested intent against recorded intent. Recorded intent has
        /// no fixed point — it is written only once the download that satisfied it finished — so
        /// asking for a deeper window refetches exactly once and then skips. The instant is the key
        /// rather than this number because the vendor window ROLLS: `--years 10` resolves to a
        /// different start every day, so a recorded `10` would compare equal to itself forever and
        /// silently skip work while reading as if it had checked something.
        ///
        /// Resumability falls out of the same rule: stop the process and rerun the identical
        /// command, and it continues rather than restarting. Files are installed by rename, so a
        /// hard kill leaves the old complete file or the new one and never a partial one.
        #[arg(long, default_value_t = 5)]
        years: u32,

        #[arg(long, default_value_t = trading_bot_0::data::polygon::DEFAULT_CONCURRENCY)]
        concurrency: usize,

        /// Re-measure liquidity from the vendor instead of reusing the cached ranking.
        #[arg(long)]
        refresh_universe: bool,

        /// RFC 3339 instant the ranking sessions must precede, so universe membership carries no
        /// held-out information. Defaults to the corpus's own `train | val` boundary.
        #[arg(long, value_parser = trading_bot_0::data::ingest::parse_train_end)]
        train_end: Option<chrono::DateTime<chrono::Utc>>,

        /// Bars a symbol needs to count toward that boundary. Must match `pretrain --min-bars`.
        #[arg(long, default_value_t = trading_bot_0::torch::dataset::DEFAULT_MIN_BARS)]
        min_bars: usize,

        /// Measure and report the universe, then stop before downloading anything.
        #[arg(long)]
        universe_only: bool,

        #[arg(long)]
        force: bool,

        #[arg(long, default_value_t = false)]
        daily: bool,
    },
    /// Fill the pre-2021 regime gap: pull free deep daily history into `long_data/bars`.
    ///
    /// The Polygon plan is capped at a rolling five-year window, so the intraday corpus contains
    /// no 2000 and no 2008. This pulls decades of daily bars from a free source instead.
    DeepDaily {
        /// Liquidity floor the cached ranking is filtered by, matching `ingest`.
        #[arg(long, default_value_t = trading_bot_0::data::ingest::MIN_DOLLAR_VOLUME)]
        min_dollar_volume: f64,

        /// Take only the first N symbols of that ranking; 0 takes all of them.
        #[arg(long, default_value_t = 0)]
        limit: usize,

        #[arg(long, default_value_t = trading_bot_0::data::deep_daily::DEFAULT_CONCURRENCY)]
        concurrency: usize,

        /// Rewrite symbols whose daily file already reaches past the Polygon floor.
        #[arg(long)]
        force: bool,

        /// Fetch and audit, but write nothing.
        #[arg(long)]
        dry_run: bool,
    },
}

fn eval_work_product(factors: impl IntoIterator<Item = usize>) -> u64 {
    factors
        .into_iter()
        .fold(1u64, |work, factor| work.saturating_mul(factor as u64))
}

fn enforce_cli_eval_budget(cli: &Cli) -> anyhow::Result<()> {
    let allow = cli.allow_long_eval;
    match cli.command.as_ref() {
        Some(Commands::PretrainCandles {
            windows, samples, ..
        }) => torch::train::eval_budget::enforce(
            "pretrain-candles",
            "ancestral decode row-steps",
            eval_work_product([
                *windows,
                *samples,
                *torch::train::pretrain_reports::ROLLOUT_HORIZONS
                    .last()
                    .expect("rollout horizon grid is non-empty"),
            ]),
            250_000,
            allow,
        ),
        // The recalibration arm runs a SECOND pass, over the block-disjoint fit slice, so the
        // guard has to price both or it understates a `--mean-shrink` bench by up to 2x.
        Some(Commands::PretrainTrade {
            windows,
            context,
            mean_shrink,
            fit_windows,
            ..
        }) => torch::train::eval_budget::enforce(
            "pretrain held-out window evaluation",
            "scored bar-tokens",
            eval_work_product([
                (*windows).min(torch::train::trade_bench::TRADE_WINDOWS)
                    + if *mean_shrink {
                        (*fit_windows).min(windows.saturating_sub(
                            (*windows).min(torch::train::trade_bench::TRADE_WINDOWS),
                        ))
                    } else {
                        0
                    },
                (*context).max(0) as usize,
            ]),
            500_000,
            allow,
        ),
        Some(Commands::PretrainSkill {
            windows, context, ..
        }) => torch::train::eval_budget::enforce(
            "pretrain held-out window evaluation",
            "scored bar-tokens",
            eval_work_product([
                (*windows).min(torch::train::trade_bench::TRADE_WINDOWS),
                (*context).max(0) as usize,
            ]),
            500_000,
            allow,
        ),
        Some(Commands::PretrainKelly {
            max_symbols,
            max_instants,
            forecast_horizon,
            samples,
            ..
        }) => torch::train::eval_budget::enforce(
            "pretrain-kelly",
            "forecast row-steps",
            eval_work_product([*max_symbols, *max_instants, *forecast_horizon, *samples]),
            50_000_000,
            allow,
        ),
        Some(Commands::PretrainCalibration {
            checkpoints,
            fit_windows,
            trade_windows,
            context,
            dry_run,
            ..
        }) if !dry_run => torch::train::eval_budget::enforce(
            "pretrain-calibration",
            "scored bar-tokens",
            eval_work_product([
                checkpoints.len(),
                fit_windows.saturating_add(*trade_windows),
                (*context).max(0) as usize,
            ]),
            2_000_000,
            allow,
        ),
        Some(Commands::PretrainMemProbe {
            checkpoints,
            gap_windows,
            arm_windows,
            context,
            ..
        }) => {
            let windows = checkpoints
                .len()
                .saturating_mul(gap_windows.saturating_mul(2))
                .saturating_add(arm_windows.saturating_mul(2));
            torch::train::eval_budget::enforce(
                "pretrain-mem-probe",
                "scored bar-tokens",
                eval_work_product([windows, (*context).max(0) as usize]),
                4_000_000,
                allow,
            )
        }
        Some(Commands::InferPlanner {
            episodes,
            horizon,
            rollout_length,
            ..
        }) => torch::train::eval_budget::enforce(
            "infer-planner",
            "sequential imagined decode steps",
            eval_work_product([
                *episodes,
                *rollout_length,
                horizon.unwrap_or(torch::planner::runner::DEFAULT_PLANNER_HORIZON),
            ]),
            20_000,
            allow,
        ),
        Some(Commands::BarSplitSeams { .. }) => {
            torch::train::eval_budget::enforce("bar-split-seams", "full-corpus scans", 1, 0, allow)
        }
        _ => Ok(()),
    }
}

fn main() {
    // Must precede the runtime: `set_var` is only sound while the process is single-threaded.
    trading_bot_0::data::load_dotenv();
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed building the tokio runtime")
        .block_on(run());
}

async fn run() {
    println!("{}", "Start".green());

    let cli = Cli::parse();

    // Once, before dispatch: every subcommand that opens a corpus consults the same market
    // buckets, so the freeze is a property of the invocation rather than of one arm.
    torch::dataset::set_freeze_market_supports(cli.freeze_market_supports);
    enforce_cli_eval_budget(&cli).expect("evaluation work budget rejected command");

    match &cli.command {
        Some(Commands::TimexerCandles(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::single_ticker_timexer::candles::run(args))
                .await
                .expect("TimeXer candles task panicked")
                .expect("TimeXer candle generation failed");
        }
        Some(Commands::BenchmarkTimexer(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::single_ticker_timexer::benchmark::run(args))
                .await
                .expect("TimeXer benchmark panicked")
                .expect("TimeXer benchmark failed");
        }
        Some(Commands::IngestDailyYahoo(args)) => {
            let args = args.clone();
            trading_bot_0::data::yahoo_ingest::run_async(args)
                .await
                .expect("Yahoo daily ingestion failed");
        }
        Some(Commands::BenchmarkPanelGpu(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::panel_alpha::runner::run_benchmark(args))
                .await
                .expect("Panel GPU benchmark panicked")
                .expect("Panel GPU benchmark failed");
        }
        Some(Commands::PanelBaselines(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::panel_alpha::baselines::run(args))
                .await
                .expect("Panel baselines panicked")
                .expect("Panel baselines failed");
        }
        Some(Commands::TrainPanelAlpha(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::panel_alpha::runner::run_train(args))
                .await
                .expect("Panel alpha training panicked")
                .expect("Panel alpha training failed");
        }
        Some(Commands::EvaluatePanelEnsemble(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::panel_alpha::runner::run_ensemble_eval(args))
                .await
                .expect("Panel ensemble evaluation panicked")
                .expect("Panel ensemble evaluation failed");
        }
        Some(Commands::Intraday5mBaselines(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::baselines::run(args))
                .await
                .expect("Intraday 5m baselines panicked")
                .expect("Intraday 5m baselines failed");
        }
        Some(Commands::TrainIntraday5m(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::runner::run_train(args))
                .await
                .expect("Intraday 5m training panicked")
                .expect("Intraday 5m training failed");
        }
        Some(Commands::EvaluateIntraday5mEnsemble(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::runner::run_ensemble_eval(args))
                .await
                .expect("Intraday 5m ensemble evaluation panicked")
                .expect("Intraday 5m ensemble evaluation failed");
        }
        Some(Commands::TrainDenseAxial(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::dense_axial::run_train_dense_axial(args))
                .await
                .expect("DenseAxial training panicked")
                .expect("DenseAxial training failed");
        }
        Some(Commands::EvaluateDenseAxial(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::dense_axial::run_eval_dense_axial(args))
                .await
                .expect("DenseAxial evaluation panicked")
                .expect("DenseAxial evaluation failed");
        }
        Some(Commands::BenchmarkDenseAxial(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::dense_axial::run_benchmark_dense_axial(args))
                .await
                .expect("DenseAxial benchmark panicked")
                .expect("DenseAxial benchmark failed");
        }
        Some(Commands::SwingWf(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::swing_hybrid::run_swing_wf(args))
                .await
                .expect("SwingWf panicked")
                .expect("SwingWf failed");
        }
        Some(Commands::SwingE2e(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::swing_e2e::run_swing_e2e(args))
                .await
                .expect("SwingE2e panicked")
                .expect("SwingE2e failed");
        }
        Some(Commands::PitBaselines(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::eval_truth::run_pit_baselines(args))
                .await
                .expect("PitBaselines panicked")
                .expect("PitBaselines failed");
        }
        Some(Commands::PureE2e(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::pure_e2e::run_pure_e2e(args))
                .await
                .expect("PureE2e panicked")
                .expect("PureE2e failed");
        }
        Some(Commands::BarForecast(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::ntp_mtp::bar_forecast::run_bar_forecast(args))
                .await
                .expect("BarForecast panicked")
                .expect("BarForecast failed");
        }
        Some(Commands::OsCpi(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::ntp_mtp::os_cpi::run_os_cpi(args))
                .await
                .expect("OsCpi panicked")
                .expect("OsCpi failed");
        }
        Some(Commands::NtpMtp(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::intraday_5m::ntp_mtp::run_ntp_mtp(args))
                .await
                .expect("NtpMtp panicked")
                .expect("NtpMtp failed");
        }
        Some(Commands::BenchmarkTimexerSegment(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::benchmark::run(args))
                .await
                .expect("TimeXer segment benchmark panicked")
                .expect("TimeXer segment benchmark failed");
        }
        Some(Commands::AuditTimexerSegmentLoader(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::timexer_segment::benchmark::loader_audit(args)
            })
            .await
            .expect("TimeXer segment loader audit panicked")
            .expect("TimeXer segment loader audit failed");
        }
        Some(Commands::TrainTimexerSegment(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::runner::train(args))
                .await
                .expect("TimeXer segment task panicked")
                .expect("TimeXer segment training failed");
        }
        Some(Commands::EvaluateTimexerSegment(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::runner::evaluate(args))
                .await
                .expect("TimeXer segment evaluation panicked")
                .expect("TimeXer segment evaluation failed");
        }
        Some(Commands::ProbeTimexerSegment(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::runner::probe(args))
                .await
                .expect("TimeXer segment latent probe panicked")
                .expect("TimeXer segment latent probe failed");
        }
        Some(Commands::EvaluateJepa(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::timexer_segment::jepa_runner::evaluate(args)
            })
            .await
            .expect("LeJEPA evaluation task panicked")
            .expect("LeJEPA evaluation failed");
        }
        Some(Commands::DiagnoseTemporalSigreg(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::timexer_segment::jepa_diagnostics::diagnose(args)
            })
            .await
            .expect("Temporal SIGReg diagnostic panicked")
            .expect("Temporal SIGReg diagnostic failed");
        }
        Some(Commands::DiagnoseTemporalMoments(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::timexer_segment::temporal_moment_eval::diagnose(args)
            })
            .await
            .expect("Temporal moment witness panicked")
            .expect("Temporal moment witness failed");
        }
        Some(Commands::CompareTimexerAccuracy(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::accuracy::compare(args))
                .await
                .expect("TimeXer accuracy comparison panicked")
                .expect("TimeXer accuracy comparison failed");
        }
        Some(Commands::BenchmarkJepaMemory(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::jepa_memory::run(args))
                .await
                .expect("LeJEPA memory task panicked")
                .expect("LeJEPA memory benchmark failed");
        }
        Some(Commands::PrepareJepa(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::jepa_runner::prepare(args))
                .await
                .expect("LeJEPA corpus preparation panicked")
                .expect("LeJEPA corpus preparation failed");
        }
        Some(Commands::CeilingTimexerSegment(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::runner::ceiling(args))
                .await
                .expect("TimeXer segment information ceiling panicked")
                .expect("TimeXer segment information ceiling failed");
        }
        Some(Commands::BasisStatsTimexerSegment(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::timexer_segment::runner::basis_stats(args))
                .await
                .expect("TimeXer segment target basis statistics panicked")
                .expect("TimeXer segment target basis statistics failed");
        }
        Some(Commands::EvaluateTimexerPortfolio(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::timexer_segment::runner::evaluate_portfolio(args)
            })
            .await
            .expect("TimeXer portfolio evaluation panicked")
            .expect("TimeXer portfolio evaluation failed");
        }
        Some(Commands::EvaluateTimexerBook(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::timexer_segment::book_data::evaluate_book(args)
            })
            .await
            .expect("TimeXer book evaluation panicked")
            .expect("TimeXer book evaluation failed");
        }
        Some(Commands::TrainTimexer(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || torch::single_ticker_timexer::runner::train(args))
                .await
                .expect("TimeXer task panicked")
                .expect("TimeXer training failed");
        }
        Some(Commands::EvaluateTimexer(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::single_ticker_timexer::runner::evaluate(args)
            })
            .await
            .expect("TimeXer task panicked")
            .expect("TimeXer evaluation failed");
        }
        Some(Commands::FreezeTimexer(args)) => {
            torch::single_ticker_timexer::checkpoint::freeze(&args.checkpoint, &args.output)
                .expect("TimeXer checkpoint freeze failed");
        }
        Some(Commands::CompareTimexer(args)) => {
            torch::single_ticker_timexer::runner::compare(args.clone())
                .expect("TimeXer comparison failed");
        }
        Some(Commands::ForecastTimexer(args)) => {
            let args = args.clone();
            tokio::task::spawn_blocking(move || {
                torch::single_ticker_timexer::runner::forecast(args)
            })
            .await
            .expect("TimeXer task panicked")
            .expect("TimeXer forecast failed");
        }
        Some(Commands::Genetic {
            family,
            run,
            generations,
            population,
            survivor_ratio,
            train_tickers,
            validation_tickers,
            test_tickers,
            heavy_report_every,
            seed,
            skip_additional_downloads,
            mutation_entropy,
        }) => {
            genetic::run(genetic::GeneticArgs {
                family: *family,
                run: run.clone(),
                generations: *generations,
                population: *population,
                survivor_ratio: *survivor_ratio,
                train_tickers: *train_tickers,
                validation_tickers: *validation_tickers,
                test_tickers: *test_tickers,
                heavy_report_every: *heavy_report_every,
                seed: *seed,
                skip_additional_downloads: *skip_additional_downloads,
                mutation_entropy: *mutation_entropy,
            })
            .expect("genetic training failed");
        }
        Some(Commands::Train {
            weights,
            model_size,
            run,
            seed,
        }) => {
            torch::train::train(weights.as_deref(), (*model_size).into(), run.clone(), *seed)
                .await
                .expect("PPO training failed");
        }
        Some(Commands::Pretrain {
            weights,
            resume_checkpoint,
            run,
            epochs,
            steps,
            batch_size,
            seed,
            data_dir,
            resolution_secs,
            min_bars,
            auxiliary_resolutions,
            support_samples,
            dyn_horizon,
            direct_t2_weight,
            direct_t3_weight,
            lambda_dyn,
            lambda_kl,
            validation_windows,
            diagnostic_context,
            snapshot_windows,
            snapshot_samples,
            validate_every,
            quadratic_kelly,
            mean_shrink,
            checkpoint_every,
            log_every,
            split_bounds,
            derive_split_bounds,
            supports,
            freeze_supports,
            min_dollar_volume,
            vol_standardize_targets,
            exact_batch,
            defer_test,
            lr_plateau_fraction,
            sdlr,
            optimizer_ablation,
            ablation_lr,
            smd_meta_lr,
        }) => {
            let args = PretrainArgs {
                weights: weights.clone(),
                resume_checkpoint: resume_checkpoint.clone(),
                run: run.clone(),
                epochs: *epochs,
                steps: *steps,
                batch_size: *batch_size,
                seed: *seed,
                data_dir: data_dir.clone(),
                resolution_secs: *resolution_secs,
                min_bars: *min_bars,
                auxiliary_resolutions: auxiliary_resolutions.clone(),
                support_samples: *support_samples,
                dyn_horizon: *dyn_horizon,
                direct_t2_weight: *direct_t2_weight,
                direct_t3_weight: *direct_t3_weight,
                lambda_dyn: *lambda_dyn,
                lambda_kl: *lambda_kl,
                validation_windows: *validation_windows,
                diagnostic_context: *diagnostic_context,
                snapshot_windows: *snapshot_windows,
                snapshot_samples: *snapshot_samples,
                validate_every: *validate_every,
                checkpoint_every: *checkpoint_every,
                log_every: *log_every,
                quadratic_kelly: *quadratic_kelly,
                mean_shrink: *mean_shrink,
                split_bounds: *split_bounds,
                derive_split_bounds: *derive_split_bounds,
                supports: supports.clone(),
                freeze_supports: *freeze_supports,
                min_dollar_volume: *min_dollar_volume,
                vol_standardize_targets: *vol_standardize_targets,
                exact_batch: *exact_batch,
                defer_test: *defer_test,
                lr_plateau_fraction: *lr_plateau_fraction,
                sdlr: *sdlr,
                optimizer_ablation: *optimizer_ablation,
                ablation_lr: *ablation_lr,
                smd_meta_lr: *smd_meta_lr,
            };
            tokio::task::spawn_blocking(move || torch::train::pretrain(args))
                .await
                .expect("pretraining task panicked")
                .expect("pretraining failed");
        }
        Some(Commands::PretrainMseJepa {
            run,
            epochs,
            steps,
            batch_size,
            emission_gradient,
            seed,
            data_dir,
            resolution_secs,
            min_bars,
            validation_windows,
            validate_every,
            checkpoint_every,
            lambda_flow,
            lambda_sigreg,
            flow_steps,
            split_bounds,
            derive_split_bounds,
        }) => {
            let args = torch::train::MseJepaArgs {
                run: run.clone(),
                epochs: *epochs,
                steps: *steps,
                batch_size: *batch_size,
                emission_gradient_mode: *emission_gradient,
                seed: *seed,
                data_dir: data_dir.clone(),
                resolution_secs: *resolution_secs,
                min_bars: *min_bars,
                validation_windows: *validation_windows,
                validate_every: *validate_every,
                checkpoint_every: *checkpoint_every,
                lambda_flow: *lambda_flow,
                lambda_sigreg: *lambda_sigreg,
                flow_steps: *flow_steps,
                split_bounds: *split_bounds,
                derive_split_bounds: *derive_split_bounds,
            };
            tokio::task::spawn_blocking(move || torch::train::pretrain_mse_jepa(args))
                .await
                .expect("MSE-JEPA pretraining task panicked")
                .expect("MSE-JEPA pretraining failed");
        }
        Some(Commands::FitMseJepaReadouts {
            weights,
            run,
            steps,
            batch_size,
            token_rows_per_step,
            validation_windows,
            seed,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
        }) => {
            let args = torch::train::FitMseJepaReadoutsArgs {
                weights: weights.clone(),
                run: run.clone(),
                steps: *steps,
                batch_size: *batch_size,
                token_rows_per_step: *token_rows_per_step,
                validation_windows: *validation_windows,
                seed: *seed,
                data_dir: data_dir.clone(),
                resolution_secs: *resolution_secs,
                min_bars: *min_bars,
                split_bounds: *split_bounds,
                derive_split_bounds: *derive_split_bounds,
            };
            tokio::task::spawn_blocking(move || torch::train::fit_mse_jepa_readouts(args))
                .await
                .expect("MSE-JEPA readout-fitting task panicked")
                .expect("MSE-JEPA readout fitting failed");
        }
        Some(Commands::EvaluateMseJepaRollout {
            weights,
            baseline_weights,
            run,
            data_dir,
            resolution_secs,
            min_bars,
            validation_windows,
            window_chunk,
            samples,
            horizons,
            flow_steps,
            seed,
            split_bounds,
            derive_split_bounds,
        }) => {
            let args = torch::train::EvaluateMseJepaRolloutArgs {
                weights: weights.clone(),
                baseline_weights: baseline_weights.clone(),
                run: run.clone(),
                data_dir: data_dir.clone(),
                resolution_secs: *resolution_secs,
                min_bars: *min_bars,
                validation_windows: *validation_windows,
                window_chunk: *window_chunk,
                samples: *samples,
                horizons: horizons.clone(),
                flow_steps: *flow_steps,
                seed: *seed,
                split_bounds: *split_bounds,
                derive_split_bounds: *derive_split_bounds,
            };
            tokio::task::spawn_blocking(move || torch::train::evaluate_mse_jepa_rollout(args))
                .await
                .expect("MSE-JEPA rollout evaluation task panicked")
                .expect("MSE-JEPA rollout evaluation failed");
        }
        Some(Commands::PretrainCandles {
            weights,
            output,
            windows,
            samples,
            context,
            step,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
        }) => {
            let args = torch::train::CandleArgs {
                weights: weights.clone(),
                output: output.clone(),
                windows: *windows,
                samples: *samples,
                context: *context,
                step: *step,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
            };
            tokio::task::spawn_blocking(move || torch::train::pretrain_candles(args))
                .await
                .expect("candle rollout task panicked")
                .expect("candle rollout failed");
        }
        Some(Commands::PretrainTrade {
            weights,
            output,
            split,
            windows,
            context,
            batch_size,
            quadratic_kelly,
            mean_shrink,
            fit_windows,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
        }) => {
            let args = torch::train::TradeArgs {
                weights: weights.clone(),
                output: output.clone(),
                split: split.split(),
                windows: *windows,
                context: *context,
                batch_size: *batch_size,
                quadratic_kelly: *quadratic_kelly,
                mean_shrink: *mean_shrink,
                fit_windows: *fit_windows,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
            };
            tokio::task::spawn_blocking(move || torch::train::pretrain_trade(args))
                .await
                .expect("trade bench task panicked")
                .expect("trade bench failed");
        }
        Some(Commands::PretrainSkill {
            weights,
            output,
            split,
            windows,
            context,
            batch_size,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
        }) => {
            let args = torch::train::skill::SkillArgs {
                weights: weights.clone(),
                output: output.clone(),
                split: split.split(),
                windows: *windows,
                context: *context,
                batch_size: *batch_size,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
            };
            tokio::task::spawn_blocking(move || torch::train::skill::pretrain_skill(args))
                .await
                .expect("skill audit task panicked")
                .expect("skill audit failed");
        }
        Some(Commands::PretrainKelly {
            weights,
            output,
            split,
            allow_test,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            max_symbols,
            max_instants,
            forecast_horizon,
            mean_sign_hysteresis_bps,
            capital_usd,
            gross_cap,
            net_min,
            net_max,
            per_name_cap,
            max_adv_participation,
            covariance_window,
            covariance_shrinkage,
            samples,
            cost_threads,
            seed,
            cpu,
            label,
        }) => {
            let config = torch::train::horizon::RecedingConfig {
                capital_usd: *capital_usd,
                constraints: torch::train::portfolio::KellyConstraints {
                    gross_cap: *gross_cap,
                    net_min: *net_min,
                    net_max: *net_max,
                    per_name_cap: *per_name_cap,
                    max_adv_participation: *max_adv_participation,
                },
                covariance_window: *covariance_window,
                covariance_shrinkage: *covariance_shrinkage,
            };
            let args = torch::train::horizon::RecedingArgs {
                bars_dir: std::path::PathBuf::from(data_dir),
                checkpoint: std::path::PathBuf::from(weights),
                gens_dir: std::path::PathBuf::from(output),
                res_secs: *resolution_secs,
                min_bars: *min_bars,
                device: if *cpu {
                    tch::Device::Cpu
                } else {
                    tch::Device::cuda_if_available()
                },
                split_bounds: split_bounds
                    .unwrap_or(trading_bot_0::data::ingest::PINNED_SPLIT_BOUNDS),
                split: split.split(),
                allow_test: *allow_test,
                max_symbols: *max_symbols,
                max_instants: *max_instants,
                capital_usd: *capital_usd,
                forecast_horizon: *forecast_horizon,
                mean_sign_hysteresis_bps: *mean_sign_hysteresis_bps,
                samples: *samples,
                seed: *seed,
                cost_threads: *cost_threads,
                config,
                label: label.clone(),
            };
            let bench = tokio::task::spawn_blocking(move || {
                torch::train::horizon::run_receding_evaluation(&args)
            })
            .await
            .expect("receding Kelly evaluation task panicked")
            .expect("receding Kelly evaluation failed");
            print!("{}", bench.table());
        }
        Some(Commands::PretrainCalibration {
            checkpoints,
            output,
            split,
            windows,
            fit_windows,
            trade_windows,
            dry_run,
            context,
            batch_size,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
            restrict_symbols,
        }) => {
            let args = torch::train::CalibrationArgs {
                checkpoints: checkpoints.clone(),
                output: output.clone(),
                split: split.split(),
                windows: *windows,
                fit_windows: *fit_windows,
                trade_windows: *trade_windows,
                dry_run: *dry_run,
                context: *context,
                batch_size: *batch_size,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    // Dry runs never score a target. Non-dry calibration replaces this with the
                    // first authenticated checkpoint's deployment geometry before corpus load.
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
                restrict_symbols: restrict_symbols.clone(),
            };
            tokio::task::spawn_blocking(move || torch::train::pretrain_calibration(args))
                .await
                .expect("calibration task panicked")
                .expect("mean calibration failed");
        }
        Some(Commands::FitBarSupports {
            output_supports,
            samples,
            seed,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
            vol_standardize_targets,
        }) => {
            let args = torch::train::pretrain::FitSupportsArgs {
                output_supports: output_supports.clone(),
                samples: *samples,
                seed: *seed,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: if *vol_standardize_targets {
                        torch::bar_dist::DofScaling::VolStandardized
                    } else {
                        torch::bar_dist::DofScaling::Raw
                    },
                },
            };
            tokio::task::spawn_blocking(move || torch::train::pretrain::fit_bar_supports(args))
                .await
                .expect("support fit task panicked")
                .expect("support fit failed");
        }
        Some(Commands::BarSupportsMoments {
            supports,
            output_supports,
            output,
            samples,
            seed,
            mass_tolerance,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
            vol_standardize_targets,
        }) => {
            let args = torch::train::support_moments::SupportMomentsArgs {
                supports: supports.clone(),
                output_supports: output_supports.clone(),
                output: output.clone(),
                samples: *samples,
                seed: *seed,
                mass_tolerance: *mass_tolerance,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: if *vol_standardize_targets {
                        torch::bar_dist::DofScaling::VolStandardized
                    } else {
                        torch::bar_dist::DofScaling::Raw
                    },
                },
            };
            tokio::task::spawn_blocking(move || {
                torch::train::support_moments::fit_support_moments(args)
            })
            .await
            .expect("support moments task panicked")
            .expect("support moments pass failed");
        }
        Some(Commands::BarFamily {
            supports,
            output,
            samples,
            seed,
            k_min,
            k_max,
            atom_tolerance,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
        }) => {
            let args = torch::train::bar_family::BarFamilyArgs {
                supports: supports.clone(),
                output: output.clone(),
                samples: *samples,
                seed: *seed,
                k_min: *k_min,
                k_max: *k_max,
                atom_tolerance: *atom_tolerance,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
            };
            tokio::task::spawn_blocking(move || torch::train::bar_family::fit_bar_families(args))
                .await
                .expect("bar family task panicked")
                .expect("bar family fit failed");
        }
        Some(Commands::BarSplitSeams {
            supports,
            cross_check_supports,
            output,
            samples,
            seed,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
        }) => {
            let args = torch::train::split_seams::SplitSeamArgs {
                supports: supports.clone(),
                cross_check_supports: cross_check_supports.clone(),
                output: output.clone(),
                samples: *samples,
                seed: *seed,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
            };
            tokio::task::spawn_blocking(move || torch::train::split_seams::audit_split_seams(args))
                .await
                .expect("split seam audit task panicked")
                .expect("split seam audit failed");
        }
        Some(Commands::PretrainRecirculate {
            weights,
            metadata,
            output,
            screen_windows,
            confirmation_windows,
            context,
            batch_size,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
        }) => {
            let args = torch::train::recirculate::RecirculateArgs {
                weights: weights.clone(),
                metadata: metadata.clone(),
                output: output.clone(),
                screen_windows: *screen_windows,
                confirmation_windows: *confirmation_windows,
                context: *context,
                batch_size: *batch_size,
                allow_long_eval: cli.allow_long_eval,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
            };
            tokio::task::spawn_blocking(move || {
                torch::train::recirculate::pretrain_recirculate(args)
            })
            .await
            .expect("recirculation sweep task panicked")
            .expect("recirculation sweep failed");
        }
        Some(Commands::PretrainMemProbe {
            checkpoints,
            partition_checkpoint,
            output,
            gap_windows,
            arm_windows,
            context,
            batch_size,
            batch_ramp,
            train_seed,
            data_dir,
            resolution_secs,
            min_bars,
            split_bounds,
            derive_split_bounds,
            min_dollar_volume,
        }) => {
            let args = torch::train::mem_probe::MemProbeArgs {
                checkpoints: checkpoints.clone(),
                partition_checkpoint: partition_checkpoint.clone(),
                output: output.clone(),
                gap_windows: *gap_windows,
                arm_windows: *arm_windows,
                context: *context,
                batch_size: *batch_size,
                batch_ramp: *batch_ramp,
                train_seed: *train_seed,
                corpus: torch::train::CorpusFlags {
                    data_dir: data_dir.clone(),
                    resolution_secs: *resolution_secs,
                    min_bars: *min_bars,
                    split_bounds: *split_bounds,
                    derive_split_bounds: *derive_split_bounds,
                    min_dollar_volume: *min_dollar_volume,
                    dof_scaling: torch::bar_dist::DofScaling::Raw,
                },
            };
            tokio::task::spawn_blocking(move || torch::train::mem_probe::mem_probe(args))
                .await
                .expect("memorization probe task panicked")
                .expect("memorization probe failed");
        }
        Some(Commands::PretrainCompare {
            baseline,
            candidate,
            allow_geometry_change,
        }) => {
            let geometry = if *allow_geometry_change {
                torch::train::pretrain_stats::GeometryPolicy::ModelGrowthOnly
            } else {
                torch::train::pretrain_stats::GeometryPolicy::Require
            };
            let comparison = torch::train::pretrain_stats::compare_runs_with(
                std::path::Path::new(baseline),
                std::path::Path::new(candidate),
                geometry,
            )
            .expect("paired comparison failed");
            print!("{comparison}");
        }
        Some(Commands::TrainPlanner {
            world_model_weights,
            world_model_metadata,
            planner_weights,
            output,
            run,
            updates,
            horizon,
            rollout_length,
            environments,
            minibatch_size,
            context_bars,
            tickers,
            seed,
        }) => {
            let args = torch::planner::TrainPlannerArgs {
                world_model_weights: world_model_weights.clone(),
                world_model_metadata: world_model_metadata.clone(),
                planner_weights: planner_weights.clone(),
                output: output.clone().unwrap_or_default(),
                run: run.clone(),
                updates: *updates,
                horizon: *horizon,
                rollout_length: *rollout_length,
                environments: *environments,
                minibatch_size: *minibatch_size,
                context_bars: *context_bars,
                tickers: tickers.clone(),
                seed: *seed,
            };
            tokio::task::spawn_blocking(move || torch::planner::train_planner(args))
                .await
                .expect("planner training task panicked")
                .expect("planner training failed");
        }
        Some(Commands::InferPlanner {
            world_model_weights,
            world_model_metadata,
            planner_weights,
            episodes,
            horizon,
            rollout_length,
            context_bars,
            tickers,
            split,
            run,
        }) => {
            let destination = RunDir::create_fresh(RUNS_PATH, run.as_deref())
                .expect("failed to create planner inference run dir");
            let args = torch::planner::InferPlannerArgs {
                world_model_weights: world_model_weights.clone(),
                world_model_metadata: world_model_metadata.clone(),
                planner_weights: planner_weights.clone(),
                episodes: *episodes,
                horizon: *horizon,
                rollout_length: *rollout_length,
                context_bars: *context_bars,
                tickers: tickers.clone(),
                split: *split,
                report_root: Some(destination.root),
            };
            tokio::task::spawn_blocking(move || torch::planner::infer_planner(args))
                .await
                .expect("planner inference task panicked")
                .expect("planner inference failed");
        }
        Some(Commands::Infer {
            weights,
            episodes,
            deterministic,
            temperature,
            tickers,
            random_start,
            model_size,
            run,
        }) => {
            let run_dir = RunDir::create_fresh(RUNS_PATH, run.as_deref())
                .expect("failed to create inference run dir");
            let output_dir = run_dir.root.join("inference");
            torch::infer::run_inference(
                weights,
                *episodes,
                *deterministic,
                *temperature,
                tickers.clone(),
                *random_start,
                *model_size,
                output_dir,
            )
            .expect("inference failed");
        }
        Some(Commands::Paper {
            weights,
            account,
            symbols,
            interval,
            max_steps,
            model_size,
        }) => {
            let symbols = if symbols.is_empty() {
                default_paper_symbols()
            } else {
                symbols.clone()
            };
            torch::infer::run_ibkr_paper_trading(
                weights,
                account.clone(),
                symbols,
                *interval,
                *max_steps,
                *model_size,
            )
            .expect("paper trading failed");
        }
        Some(Commands::Ingest {
            min_dollar_volume,
            resolution,
            years,
            concurrency,
            refresh_universe,
            train_end,
            min_bars,
            universe_only,
            force,
            daily,
        }) => {
            trading_bot_0::data::ingest::run(trading_bot_0::data::ingest::IngestArgs {
                min_dollar_volume: *min_dollar_volume,
                resolution: resolution.clone(),
                years: *years,
                concurrency: *concurrency,
                refresh_universe: *refresh_universe,
                train_end: *train_end,
                min_bars: *min_bars,
                universe_only: *universe_only,
                force: *force,
                daily: *daily,
            })
            .await
            .expect("ingest failed");
        }
        Some(Commands::DeepDaily {
            min_dollar_volume,
            limit,
            concurrency,
            force,
            dry_run,
        }) => {
            trading_bot_0::data::deep_daily::run(trading_bot_0::data::deep_daily::DeepDailyArgs {
                min_dollar_volume: *min_dollar_volume,
                limit: *limit,
                concurrency: *concurrency,
                force: *force,
                dry_run: *dry_run,
            })
            .await
            .expect("deep daily ingest failed");
        }
        None => {
            tokio::task::spawn_blocking(|| {
                torch::timexer_segment::runner::train(Default::default())
            })
            .await
            .expect("TimeXer task panicked")
            .expect("TimeXer training failed");
        }
    }

    println!("{}", "End".green())
}

#[cfg(test)]
mod tests {
    use super::{
        default_paper_symbols, enforce_cli_eval_budget, Cli, Commands, PlannerDataSplit,
        PretrainOptimizerAblation, StreamingModelVariant,
    };
    use clap::Parser;
    use trading_bot_0::torch::model::ModelVariant;
    fn with_large_cli_stack(test: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .name("cli-contract".to_owned())
            .stack_size(8 * 1024 * 1024)
            .spawn(test)
            .expect("spawn CLI contract")
            .join()
            .expect("CLI contract panicked");
    }

    #[test]
    fn timexer_defaults_preserve_explicit_legacy_commands() {
        with_large_cli_stack(|| {
            let cli =
                Cli::try_parse_from(["trading_bot", "train-timexer", "--ticker", "AAPL"]).unwrap();
            let Some(Commands::TrainTimexer(args)) = cli.command else {
                panic!("expected TimeXer")
            };
            assert_eq!(
                args.model,
                trading_bot_0::torch::single_ticker_timexer::model::ModelKind::SingleTickerTimeXer
            );
            assert_eq!(args.ticker.as_deref(), Some("AAPL"));
            assert_eq!(args.seed, 20260904);
            assert!(Cli::try_parse_from(["trading_bot"])
                .unwrap()
                .command
                .is_none());
            for command in ["train", "pretrain", "pretrain-mse-jepa"] {
                assert!(Cli::try_parse_from(["trading_bot", command]).is_ok());
            }
        });
    }

    #[test]
    fn timexer_gate_cli_requires_patchtst_and_three_seeds() {
        with_large_cli_stack(|| {
            assert!(Cli::try_parse_from([
                "trading_bot",
                "compare-timexer",
                "--candidate",
                "a",
                "b",
                "c",
                "--baseline",
                "d",
                "e",
                "f",
                "--output",
                "reports"
            ])
            .is_err());
            assert!(Cli::try_parse_from([
                "trading_bot",
                "compare-timexer",
                "--candidate",
                "a",
                "b",
                "c",
                "--baseline",
                "d",
                "e",
                "f",
                "--patch-tst",
                "g",
                "h",
                "i",
                "--output",
                "reports"
            ])
            .is_ok());
        });
    }

    #[test]
    fn train_defaults_are_executable_contracts() {
        let train = Cli::try_parse_from(["trading_bot", "train"]).expect("train should parse");
        assert!(matches!(
            train.command,
            Some(Commands::Train {
                model_size: StreamingModelVariant::UniformStream,
                ..
            })
        ));
    }

    /// Pretrain's defaults are load-bearing: the seed makes runs reproducible, the
    /// batch size sizes every ramp stage, and the step count must stay corpus-derived.
    #[test]
    fn pretrain_defaults_are_executable_contracts() {
        with_large_cli_stack(|| {
            let pretrain =
                Cli::try_parse_from(["trading_bot", "pretrain"]).expect("pretrain should parse");
            let Some(Commands::Pretrain {
                epochs,
                steps,
                batch_size,
                seed,
                resolution_secs,
                dyn_horizon,
                direct_t2_weight,
                direct_t3_weight,
                lambda_dyn,
                lambda_kl,
                validation_windows,
                diagnostic_context,
                checkpoint_every,
                data_dir,
                lr_plateau_fraction,
                sdlr,
                optimizer_ablation,
                ablation_lr,
                smd_meta_lr,
                defer_test,
                quadratic_kelly,
                mean_shrink,
                ..
            }) = pretrain.command
            else {
                panic!("pretrain subcommand should parse as Pretrain");
            };
            // One, not three. `bardist_v2` ran at 3 because THIS default was 3 at that run's
            // commit (a0ff3b29 changed it from 1 to 3), so three passes were deliberate rather
            // than a bug — and deliberate is not correct. The corpus carries ~1.0M effective
            // observations against 366M nominal bars and 31.8M parameters; passes above one
            // re-present the same 1,031 sessions and add no market-factor realizations. The
            // default is the recipe, so it is asserted here.
            assert_eq!(epochs, 1);
            assert_eq!(steps, None);
            assert_eq!(batch_size, 24);
            assert_eq!(seed, 0x5EED);
            // The default must stay 0.40: every persisted comparison in `training/runs` was
            // produced under it, so a run that does not pass the flag has to reproduce that
            // schedule exactly.
            assert_eq!(
                lr_plateau_fraction,
                trading_bot_0::torch::train::pretrain::LR_PLATEAU_FRACTION
            );
            assert_eq!(lr_plateau_fraction, 0.40);
            assert!(
                !sdlr,
                "row learned learning rates must remain explicit opt-in"
            );
            assert_eq!(optimizer_ablation, None);
            assert_eq!(ablation_lr, 1e-3);
            assert_eq!(smd_meta_lr, 0.05);
            assert!(
                !defer_test,
                "Test scoring must remain the compatible default"
            );
            assert_eq!(resolution_secs, 300);
            // NextLat learns one transition at a time; long-horizon recursive diagnostics
            // remain controlled independently by their fixed rollout horizon grid.
            assert_eq!(dyn_horizon, 1);
            assert_eq!(direct_t2_weight, 0.0);
            assert_eq!(direct_t3_weight, 0.0);
            // 1.0 is the NextLat reference's `lambda_mse` (arXiv 2511.05963,
            // `defaults.yaml`), and under `next_lat_loss`'s `Reduction::Mean` over
            // `[B, T, BAR_MODEL_DIM]` it is width-independent, so it stays 1.0 if
            // `BAR_MODEL_DIM` ever moves.
            //
            // This assertion previously read `1.0 / BAR_MODEL_DIM`. That was the
            // compensation for a summed feature axis, and the sum was REVERTED at
            // `pretrain.rs:7859-7862` precisely because it made the knob width-dependent
            // and took 62% of the objective while `nll` rose 16.34 -> 17.19 over 4000
            // steps. The compensation is therefore obsolete: keeping it would have pinned
            // the default at 1/512 of the reference under a mean reduction.
            assert_eq!(lambda_dyn, 1.0);
            assert_eq!(lambda_kl, 1.0);
            assert_eq!(
                checkpoint_every,
                trading_bot_0::torch::train::pretrain::DEFAULT_CHECKPOINT_EVERY
            );
            assert_eq!(checkpoint_every, 2048);
            assert_eq!(validation_windows, 4096);
            assert_eq!(
                diagnostic_context,
                trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START
            );
            assert!(data_dir.ends_with("bars"), "{data_dir}");
            // A1's frozen-checkpoint evidence promoted the second-cumulant expected-log rule;
            // the old quadratic rule remains an explicit reproducibility opt-out.
            assert!(!quadratic_kelly, "--quadratic-kelly must default OFF");
            assert!(!mean_shrink, "--mean-shrink must default OFF");
            assert_eq!(
                trading_bot_0::torch::bar_dist::BarScoring::default(),
                trading_bot_0::torch::bar_dist::BarScoring::Hard
            );
            assert!(
                Cli::try_parse_from(["trading_bot", "pretrain", "--scoring", "density"]).is_err(),
                "pretraining has one Hard categorical contract; Density is a diagnostic API, not \
             a training/selection CLI objective"
            );
        });
    }

    #[test]
    fn mse_jepa_cli_defaults_are_family_isolated() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from(["trading_bot", "pretrain-mse-jepa"])
                .expect("the evidence-backed attached core should be the default");
            let Some(Commands::PretrainMseJepa {
                epochs,
                steps,
                batch_size,
                emission_gradient,
                seed,
                resolution_secs,
                min_bars,
                validation_windows,
                validate_every,
                checkpoint_every,
                lambda_flow,
                lambda_sigreg,
                flow_steps,
                split_bounds,
                derive_split_bounds,
                ..
            }) = cli.command
            else {
                panic!("expected pretrain-mse-jepa command");
            };
            assert_eq!(
                emission_gradient,
                trading_bot_0::torch::train::mse_jepa::MseJepaEmissionGradientMode::Attached
            );
            assert!(matches!(
                Cli::try_parse_from([
                    "trading_bot",
                    "pretrain-mse-jepa",
                    "--emission-gradient",
                    "detached",
                ])
                .unwrap()
                .command,
                Some(Commands::PretrainMseJepa {
                    emission_gradient:
                        trading_bot_0::torch::train::mse_jepa::MseJepaEmissionGradientMode::Detached,
                    ..
                })
            ));
            assert_eq!(lambda_flow, 1.0);
            assert_eq!(flow_steps, 8);
            assert!(
                Cli::try_parse_from([
                    "trading_bot",
                    "pretrain-mse-jepa",
                    "--emission-gradient",
                    "attached",
                    "--weights",
                    "mse_jepa.ot",
                ])
                .is_err(),
                "core pretraining has no warm-start path"
            );
            assert_eq!(epochs, 1);
            assert_eq!(steps, None);
            assert_eq!(
                batch_size,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_BATCH_SIZE
            );
            assert_eq!(seed, 0x5EED);
            assert_eq!(resolution_secs, 300);
            assert_eq!(
                min_bars,
                trading_bot_0::torch::lejepa::dataset::DEFAULT_MIN_BARS
            );
            assert_eq!(
                validation_windows,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_VALIDATION_WINDOWS
            );
            assert_eq!(validate_every, 1_000);
            assert_eq!(
                checkpoint_every,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_CHECKPOINT_EVERY
            );
            assert_eq!(lambda_sigreg, 0.09);
            assert_eq!(split_bounds, None);
            assert!(!derive_split_bounds);
        });
    }

    #[test]
    fn mse_jepa_readout_fit_cli_defaults_pin_the_leak_free_schedule() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "fit-mse-jepa-readouts",
                "--weights",
                "mse_jepa.ot",
                "--run",
                "fitted",
            ])
            .expect("fit-mse-jepa-readouts should parse");
            let Some(Commands::FitMseJepaReadouts {
                steps,
                batch_size,
                token_rows_per_step,
                validation_windows,
                seed,
                resolution_secs,
                split_bounds,
                derive_split_bounds,
                ..
            }) = cli.command
            else {
                panic!("expected fit-mse-jepa-readouts command");
            };
            assert_eq!(
                steps,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_FIT_STEPS
            );
            assert_eq!(
                batch_size,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_FIT_BATCH_SIZE
            );
            assert_eq!(
                token_rows_per_step,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_TOKEN_ROWS
            );
            assert_eq!(
                validation_windows,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_VALIDATION_WINDOWS
            );
            assert_eq!(
                seed,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_READOUT_FIT_SEED
            );
            assert_eq!(resolution_secs, 300);
            assert_eq!(split_bounds, None);
            assert!(!derive_split_bounds);
        });
    }

    #[test]
    fn mse_jepa_rollout_cli_defaults_pin_the_evaluation_contract() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "evaluate-mse-jepa-rollout",
                "--weights",
                "mse_jepa_fitted.ot",
                "--run",
                "rollout",
            ])
            .expect("evaluate-mse-jepa-rollout should parse");
            let Some(Commands::EvaluateMseJepaRollout {
                weights,
                baseline_weights,
                run,
                resolution_secs,
                min_bars,
                validation_windows,
                window_chunk,
                samples,
                horizons,
                flow_steps,
                seed,
                split_bounds,
                derive_split_bounds,
                ..
            }) = cli.command
            else {
                panic!("expected evaluate-mse-jepa-rollout command");
            };
            assert_eq!(
                flow_steps,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_FLOW_STEPS
            );
            assert_eq!(weights, "mse_jepa_fitted.ot");
            assert_eq!(baseline_weights, None);
            assert_eq!(run, "rollout");
            assert_eq!(resolution_secs, 300);
            assert_eq!(
                min_bars,
                trading_bot_0::torch::lejepa::dataset::DEFAULT_MIN_BARS
            );
            assert_eq!(
                validation_windows,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_ROLLOUT_VALIDATION_WINDOWS
            );
            assert_eq!(
                window_chunk,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_ROLLOUT_WINDOW_CHUNK
            );
            assert_eq!(
                samples,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_ROLLOUT_SAMPLES
            );
            assert_eq!(
                horizons,
                trading_bot_0::torch::train::mse_jepa::DEFAULT_ROLLOUT_HORIZONS
            );
            assert_eq!(seed, 0x5EED);
            assert_eq!(split_bounds, None);
            assert!(!derive_split_bounds);
        });
    }

    #[test]
    fn mse_jepa_rollout_cli_rejects_the_retired_probe_commands_and_controls() {
        with_large_cli_stack(|| {
            for retired in ["probe-mse-jepa", "evaluate-mse-jepa-probe"] {
                assert!(
                    Cli::try_parse_from([
                        "trading_bot",
                        retired,
                        "--weights",
                        "mse_jepa.ot",
                        "--run",
                        "probe",
                    ])
                    .is_err(),
                    "{retired} must stay deleted with the separately-fitted probe"
                );
            }
            for removed in ["--probe-weights", "--learning-rate", "--window-batch-size"] {
                assert!(
                    Cli::try_parse_from([
                        "trading_bot",
                        "evaluate-mse-jepa-rollout",
                        "--weights",
                        "mse_jepa.ot",
                        "--run",
                        "rollout",
                        removed,
                        "1",
                    ])
                    .is_err(),
                    "{removed} belonged to the retired probe contract"
                );
            }
        });
    }

    #[test]
    fn pretrain_checkpoint_cadence_can_be_overridden() {
        with_large_cli_stack(|| {
            let cli =
                Cli::try_parse_from(["trading_bot", "pretrain", "--checkpoint-every", "4096"])
                    .expect("explicit recovery cadence should parse");
            assert!(matches!(
                cli.command,
                Some(Commands::Pretrain {
                    checkpoint_every: 4096,
                    ..
                })
            ));
        });
    }

    #[test]
    fn pretrain_sdlr_is_explicitly_reachable() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from(["trading_bot", "pretrain", "--sdlr"])
                .expect("the SDLR opt-in should parse");
            assert!(matches!(
                cli.command,
                Some(Commands::Pretrain { sdlr: true, .. })
            ));
        });
    }

    #[test]
    fn pretrain_can_explicitly_defer_the_protected_test_split() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from(["trading_bot", "pretrain", "--defer-test"])
                .expect("the Test deferral policy should parse");
            assert!(matches!(
                cli.command,
                Some(Commands::Pretrain {
                    defer_test: true,
                    ..
                })
            ));
        });
    }

    #[test]
    fn pretrain_fixed_sgd_ablation_is_explicit() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "pretrain",
                "--optimizer-ablation",
                "fixed-sgd",
                "--ablation-lr",
                "0.002",
                "--exact-batch",
            ])
            .expect("fixed SGD ablation should parse");
            let Some(Commands::Pretrain {
                optimizer_ablation,
                ablation_lr,
                ..
            }) = cli.command
            else {
                panic!("expected fixed-SGD pretrain command");
            };
            assert_eq!(
                optimizer_ablation,
                Some(PretrainOptimizerAblation::FixedSgd)
            );
            assert_eq!(ablation_lr, 0.002);
        });
    }

    #[test]
    fn pretrain_smd_idbd_ablation_is_explicit() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "pretrain",
                "--optimizer-ablation",
                "smd-idbd",
                "--smd-meta-lr",
                "0.1",
                "--exact-batch",
            ])
            .expect("SMD-IDBD ablation should parse");
            let Some(Commands::Pretrain {
                optimizer_ablation,
                smd_meta_lr,
                ..
            }) = cli.command
            else {
                panic!("expected SMD-IDBD pretrain command");
            };
            assert_eq!(optimizer_ablation, Some(PretrainOptimizerAblation::SmdIdbd));
            assert_eq!(smd_meta_lr, 0.1);
        });
    }

    #[test]
    fn pretrain_optimizer_ablation_requires_exact_batch() {
        with_large_cli_stack(|| {
            assert!(Cli::try_parse_from([
                "trading_bot",
                "pretrain",
                "--optimizer-ablation",
                "fixed-sgd",
            ])
            .is_err());
        });
    }

    #[test]
    fn pretrain_optimizer_ablation_conflicts_are_rejected() {
        with_large_cli_stack(|| {
            for conflicting in [
                vec![
                    "trading_bot",
                    "pretrain",
                    "--optimizer-ablation",
                    "fixed-sgd",
                    "--sdlr",
                ],
                vec![
                    "trading_bot",
                    "pretrain",
                    "--optimizer-ablation",
                    "smd-idbd",
                    "--auxiliary-resolutions",
                    "86400",
                ],
            ] {
                assert!(
                    Cli::try_parse_from(conflicting).is_err(),
                    "optimizer ablations must reject SDLR and auxiliary-resolution combinations"
                );
            }
        });
    }

    #[test]
    fn pretrain_resume_is_distinct_and_primary_resolution_only() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "pretrain",
                "--resume-checkpoint",
                "weights/pretrain_last.ot",
            ])
            .expect("primary-resolution recovery should parse");
            let Some(Commands::Pretrain {
                resume_checkpoint,
                weights,
                ..
            }) = cli.command
            else {
                panic!("expected pretrain command");
            };
            assert_eq!(
                resume_checkpoint.as_deref(),
                Some("weights/pretrain_last.ot")
            );
            assert!(weights.is_none());

            for conflicting in [
                vec![
                    "trading_bot",
                    "pretrain",
                    "--resume-checkpoint",
                    "weights/pretrain_last.ot",
                    "--weights",
                    "weights/pretrain_best.ot",
                ],
                vec![
                    "trading_bot",
                    "pretrain",
                    "--resume-checkpoint",
                    "weights/pretrain_last.ot",
                    "--auxiliary-resolutions",
                    "86400",
                ],
            ] {
                assert!(Cli::try_parse_from(conflicting).is_err());
            }
        });
    }
    #[test]
    fn pretrain_recirculate_defaults_pin_the_two_stage_contract() {
        let cli = Cli::try_parse_from([
            "trading_bot",
            "pretrain-recirculate",
            "--weights",
            "weights/pretrain_best.ot",
            "--metadata",
            "weights/pretrain_best.ot.metadata.json",
            "--output",
            "gens/0",
        ])
        .expect("pretrain-recirculate should parse");
        assert!(!cli.allow_long_eval);
        let Some(Commands::PretrainRecirculate {
            screen_windows,
            confirmation_windows,
            context,
            batch_size,
            resolution_secs,
            ..
        }) = cli.command
        else {
            panic!("expected PretrainRecirculate");
        };
        assert_eq!(screen_windows, 24);
        assert_eq!(confirmation_windows, 64);
        assert_eq!(
            context,
            trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START
        );
        assert_eq!(batch_size, 8);
        assert_eq!(resolution_secs, 300);
    }

    #[test]
    fn expensive_evaluations_require_one_invocation_scoped_opt_in() {
        let args = [
            "trading_bot",
            "pretrain-kelly",
            "--weights",
            "weights/pretrain_best.ot",
            "--output",
            "gens/0",
        ];
        let cli = Cli::try_parse_from(args).expect("Kelly command parses");
        let error =
            enforce_cli_eval_budget(&cli).expect_err("production-sized Kelly must fail closed");
        assert!(error.to_string().contains("--allow-long-eval"));

        let cli = Cli::try_parse_from(
            args.into_iter()
                .chain(["--allow-long-eval"])
                .collect::<Vec<_>>(),
        )
        .expect("explicit long-evaluation opt-in parses");
        assert!(cli.allow_long_eval);
        enforce_cli_eval_budget(&cli).expect("explicit opt-in authorizes the long evaluation");
    }

    /// `pretrain-calibration`'s defaults are what every published economic number in
    /// `training/runs` was measured under, so they are asserted rather than trusted.
    ///
    /// `--trade-windows` in particular: the traded prefix used to be
    /// `trade_bench::TRADE_WINDOWS` read in place, and it became a flag so a one-shot `test`
    /// read can spend the windows it has. The whole justification for that change is that
    /// omitting the flag reproduces the constant EXACTLY, which is this assertion and not a
    /// comment. `--dry-run` defaults off for the same reason: a flag that skipped the scoring
    /// by default would silently turn every existing invocation into a no-op.
    #[test]
    fn pretrain_calibration_defaults_reproduce_the_published_prefix() {
        let cli = Cli::try_parse_from([
            "trading_bot",
            "pretrain-calibration",
            "--checkpoint",
            "weights/pretrain_best.ot@1",
            "--output",
            "gens/0",
        ])
        .expect("pretrain-calibration should parse");
        let Some(Commands::PretrainCalibration {
            split,
            windows,
            fit_windows,
            trade_windows,
            dry_run,
            context,
            ..
        }) = cli.command
        else {
            panic!("unexpected subcommand");
        };
        assert_eq!(
            trade_windows,
            trading_bot_0::torch::train::trade_bench::TRADE_WINDOWS
        );
        assert_eq!(trade_windows, 256);
        assert!(!dry_run, "the default invocation must still score");
        assert_eq!(windows, 4096);
        assert_eq!(fit_windows, 256);
        assert_eq!(split, PlannerDataSplit::Validation);
        assert_eq!(
            context,
            trading_bot_0::torch::train::pretrain::BAR_CONTEXT_RAMP_START
        );
    }

    /// The `test` split must be ADDRESSABLE from the command line and must reach
    /// `dataset::Split::Test`, because the campaign's one uncontaminated measurement is taken
    /// through exactly this path. A value-enum that parsed but mapped to the wrong split would
    /// score `Val` twice and look like it worked.
    #[test]
    fn the_test_split_is_reachable_from_the_calibration_command_line() {
        let cli = Cli::try_parse_from([
            "trading_bot",
            "pretrain-calibration",
            "--checkpoint",
            "weights/pretrain_best.ot@1",
            "--output",
            "gens/0",
            "--split",
            "test",
            "--trade-windows",
            "4096",
            "--windows",
            "16384",
            "--dry-run",
        ])
        .expect("--split test must parse");
        let Some(Commands::PretrainCalibration {
            split,
            trade_windows,
            windows,
            dry_run,
            ..
        }) = cli.command
        else {
            panic!("unexpected subcommand");
        };
        assert_eq!(split, PlannerDataSplit::Test);
        assert_eq!(
            split.split(),
            trading_bot_0::torch::dataset::Split::Test,
            "the value-enum must reach the dataset split the sampler ranges on"
        );
        assert_eq!(trade_windows, 4096);
        assert_eq!(windows, 16384);
        assert!(dry_run);
    }

    #[test]
    fn streaming_only_commands_reject_unimplemented_model_families() {
        for model in ["base", "ablation-small"] {
            let Err(error) = Cli::try_parse_from(["trading_bot", "train", "--model-size", model])
            else {
                panic!("unsupported streaming model must fail during parsing");
            };
            let message = error.to_string();
            assert!(message.contains("invalid value"));
            assert!(message.contains("uniform-stream"));
        }
    }

    /// The planner loads whatever pretraining promoted; the two defaults must agree.
    #[test]
    fn planner_defaults_point_at_the_promoted_pretrain_checkpoint() {
        for command in ["train-planner", "infer-planner"] {
            let cli = Cli::try_parse_from(["trading_bot", command])
                .expect("planner subcommand should parse");
            let weights = match cli.command {
                Some(Commands::TrainPlanner {
                    world_model_weights,
                    ..
                })
                | Some(Commands::InferPlanner {
                    world_model_weights,
                    ..
                }) => world_model_weights,
                _ => panic!("unexpected subcommand"),
            };
            assert_eq!(weights, "weights/pretrain_best.ot");
        }
    }

    #[test]
    fn offline_inference_exposes_every_implemented_model_family() {
        for (name, expected) in [
            ("base", ModelVariant::Base),
            ("uniform-stream", ModelVariant::UniformStream),
            ("ablation-small", ModelVariant::AblationSmall),
        ] {
            let cli = Cli::try_parse_from(["trading_bot", "infer", "--model-size", name])
                .expect("implemented inference model should parse");
            let Some(Commands::Infer { model_size, .. }) = cli.command else {
                panic!("infer subcommand should parse as Infer");
            };
            assert_eq!(model_size, expected);
        }
    }

    #[test]
    fn paper_symbols_are_not_resolved_while_parsing_the_cli() {
        let cli = Cli::try_parse_from(["trading_bot", "paper", "--account", "DU123"])
            .expect("paper CLI should parse");
        let Some(Commands::Paper {
            symbols, interval, ..
        }) = cli.command
        else {
            panic!("paper subcommand should parse as Paper");
        };
        assert!(
            symbols.is_empty(),
            "the corpus must not be scanned to build the command tree"
        );
        assert_eq!(interval, 5);
    }

    #[test]
    fn paper_defaults_match_model_ticker_count() {
        assert_eq!(
            default_paper_symbols().len(),
            trading_bot_0::torch::constants::TICKERS_COUNT as usize
        );
    }

    #[test]
    fn paper_rejects_unsupported_temperature_sampling() {
        assert!(Cli::try_parse_from([
            "trading_bot",
            "paper",
            "--account",
            "DU123",
            "--temperature",
            "0.8",
        ])
        .is_err());
    }
    #[test]
    fn receding_kelly_defaults_to_validation_and_test_requires_unlock() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "pretrain-kelly",
                "--weights",
                "checkpoint.ot",
                "--output",
                "gens/0",
            ])
            .expect("production Kelly CLI should parse");
            let Some(Commands::PretrainKelly {
                split,
                allow_test,
                min_bars,
                mean_sign_hysteresis_bps,
                forecast_horizon,
                ..
            }) = cli.command
            else {
                panic!("pretrain-kelly should parse as PretrainKelly");
            };
            assert_eq!(split, PlannerDataSplit::Validation);
            assert!(!allow_test);
            assert_eq!(mean_sign_hysteresis_bps, None);
            assert_eq!(min_bars, trading_bot_0::torch::dataset::DEFAULT_MIN_BARS);
            assert_eq!(
                forecast_horizon,
                trading_bot_0::torch::train::horizon::DEFAULT_FORECAST_HORIZON
            );
            assert!(
                trading_bot_0::torch::train::horizon::validate_receding_split(
                    PlannerDataSplit::Test.split(),
                    false,
                )
                .is_err(),
                "naming test alone must not unlock the locked split"
            );
            assert!(
                trading_bot_0::torch::train::horizon::validate_receding_split(
                    PlannerDataSplit::Test.split(),
                    true,
                )
                .is_ok(),
                "the explicit unlock must make the final test score addressable"
            );
        });
    }
    #[test]
    fn receding_kelly_accepts_one_explicit_hysteresis_margin() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "pretrain-kelly",
                "--weights",
                "checkpoint.ot",
                "--output",
                "gens/0",
                "--split",
                "test",
                "--allow-test",
                "--forecast-horizon",
                "1",
                "--mean-sign-hysteresis-bps",
                "8",
            ])
            .expect("the preselected hysteresis margin should parse");
            let Some(Commands::PretrainKelly {
                mean_sign_hysteresis_bps,
                split,
                allow_test,
                forecast_horizon,
                ..
            }) = cli.command
            else {
                panic!("pretrain-kelly should parse as PretrainKelly");
            };
            assert_eq!(mean_sign_hysteresis_bps, Some(8.0));
            assert_eq!(split, PlannerDataSplit::Test);
            assert!(allow_test);
            assert_eq!(forecast_horizon, 1);
        });
    }

    #[test]
    fn receding_kelly_accepts_an_explicit_corpus_minimum() {
        with_large_cli_stack(|| {
            let cli = Cli::try_parse_from([
                "trading_bot",
                "pretrain-kelly",
                "--weights",
                "checkpoint.ot",
                "--output",
                "gens/0",
                "--min-bars",
                "4096",
            ])
            .expect("an explicit Kelly corpus minimum should parse");
            let Some(Commands::PretrainKelly { min_bars, .. }) = cli.command else {
                panic!("pretrain-kelly should parse as PretrainKelly");
            };
            assert_eq!(min_bars, 4096);
        });
    }
    #[test]
    fn receding_kelly_cli_accepts_only_exact_evaluated_forecast_horizons() {
        with_large_cli_stack(|| {
            for (value, expected) in [("1", 1usize), ("100", 100usize)] {
                let cli = Cli::try_parse_from([
                    "trading_bot",
                    "pretrain-kelly",
                    "--weights",
                    "checkpoint.ot",
                    "--output",
                    "gens/0",
                    "--forecast-horizon",
                    value,
                ])
                .expect("an exact production-grid horizon should parse");
                let Some(Commands::PretrainKelly {
                    forecast_horizon, ..
                }) = cli.command
                else {
                    panic!("pretrain-kelly should parse as PretrainKelly");
                };
                assert_eq!(forecast_horizon, expected);
            }

            assert!(
                Cli::try_parse_from([
                    "trading_bot",
                    "pretrain-kelly",
                    "--weights",
                    "checkpoint.ot",
                    "--output",
                    "gens/0",
                    "--forecast-horizon",
                    "2",
                ])
                .is_err(),
                "a horizon without an exact evaluated prefix must fail at CLI parsing"
            );
        });
    }
}
