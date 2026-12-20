# Trading bot 0

A Rust workspace for training and inspecting trading agents and price forecasting models on historical market data. It includes a PPO trading agent, forecasting and world-model experiments, a terminal UI, and tools for inspecting reports.

## Setup

The ML toolchain is pinned in `.python-version` and `.pytorch-version` (base version; CUDA uses the `cu132` build, ROCm its matching `rocm` build). `setup-fa4.sh` builds the CUDA venv with [uv](https://docs.astral.sh/uv/), which supplies the pinned interpreter even when the system Python is newer. Install it and check the environment before building:

```bash
./setup-fa4.sh
./torch-env.sh check
./torch-env.sh cargo check -p trading_bot_0
```

The launcher checks the PyTorch and CUDA versions before running Cargo. ML binaries embed the wheel's library directory; use `./torch-env.sh ldd target/release/trading_bot_0` to check library resolution after a release build.

## Training and inspection

Start the TUI to run training or inference and inspect logs and episode data:

```bash
cd tui && cargo run --release
```

Commands can also be run directly from the repository root:

```bash
# PPO trading agent
./trading_bots/run-release-cuda.sh train

# Causal patch OHLC forecasting across eligible tickers
./trading_bots/run-release-cuda.sh train-timexer-segment

# Restrict forecasting to selected tickers
./trading_bots/run-release-cuda.sh train-timexer-segment --ticker NVDA

# Categorical world-model pretraining
./trading_bots/run-release-cuda.sh pretrain
```

The forecasting model uses 6,000 historical bars to predict up to 192 future OHLC bars. See the [model and evaluation protocol](docs/timexer_segment.md) for the input features, objective, and scoring; the earlier probabilistic model has a [separate protocol](docs/single_ticker_timexer.md). Run `./torch-env.sh cargo run -p benchmarks --release` for hardware benchmarks.

The MSE-JEPA path has separate core training, readout fitting, and rollout evaluation steps:

```bash
./trading_bots/run-release-cuda.sh pretrain-mse-jepa --run mse_jepa_attached
./trading_bots/run-release-cuda.sh fit-mse-jepa-readouts \
  --weights training/runs/mse_jepa_attached/weights/mse_jepa.ot \
  --run mse_jepa_attached_raw_fitted
./trading_bots/run-release-cuda.sh evaluate-mse-jepa-rollout \
  --weights training/runs/mse_jepa_attached_raw_fitted/weights/mse_jepa_fitted.ot \
  --run mse_jepa_attached_rollout
```

Readout fitting requires a completed core checkpoint. Rollout requires a fitted checkpoint and checks its dataset, support, and fit provenance. Raw and tail-EMA cores must be fitted separately. Use `--help` on each command for its options.

## Workspace

- `trading_bots/` contains the trading agents and ML training commands. Its `src/torch/` directory holds the PyTorch models; `src/agent/` and `src/strategies/` contain the earlier programmatic strategies.
- `tui/` provides controls and views for training and inference.
- `shared/` contains code shared across workspace members.
- `report_cli/` inspects training and inference reports.
- `benchmarks/` measures performance; `fused_kernels/` contains custom kernels.
- `training_log_server/` serves training logs.

Training reports and metadata are stored under `training/`, inference reports under `infer/`, and model weights under `weights/` or a run's own directory.

## PPO agent

The PPO agent trades one or more tickers using historical price data and continuous position sizing. Its model uses temporal attention and convolutional price features, with separate actor and critic paths. The project uses the IBKR API to obtain historical data; live and paper trading are intended future uses.

The TUI can show portfolio performance against a ticker index, as well as individual ticker activity:

![Portfolio assets and benchmark in the TUI](assets/6_ticker_ep51_assets_benchmarked_tui.png)

![MSFT buy and sell locations in the TUI](assets/msft_ep51_buy_sell_tui.png)

![MSFT assets and benchmark in the TUI](assets/msft_ep51_assets_benchmarked_tui.png)

## Programmatic strategies

The original agents use genetic algorithms to tune strategy parameters. They remain in the workspace alongside the RL models.

Thanks to [rust-ibapi](https://github.com/wboayue/rust-ibapi) and its contributors.
