#!/usr/bin/env python3
"""Reproducible single-file interactive HTML Portfolio & Trade Viewer generator
for audited `ntp_mtp` walk-forward runs (`eval_truth.rs`).

Usage:
  1. Export frozen-checkpoint holdings & trades JSON (~30s on GPU, zero retraining):
       ./torch-env.sh ./target/release/trading_bot_0 ntp-mtp \
         --run ntp_mtp_v10_final --years 2022,2023,2024,2025,2026 --unlock-2026 \
         --seeds 101 --eval-only --dump-portfolio-json scratch/v10_s101_trace.json
  2. Build self-contained interactive HTML viewer:
       python3 scripts/build_portfolio_viewer.py \
         --trace scratch/v10_s101_trace.json \
         --dev-csv-dir scratch/audited_dev_csvs \
         --h26-csv-dir scratch/audited_2026_csvs \
         --v10-prefix scratch/ntp_mtp_v10 \
         --chart-png docs/audited_pit_comparison.png \
         --out docs/ntp_mtp_v10_viewer.html
"""
import argparse
import base64
import csv
import json
import math
import os


def load_csv_series(path):
    if not path or not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            out.append({
                "ts": int(r["ts_ms"]),
                "spy": float(r["spy_tr"]),
                "rf": float(r["rf"]),
                "r1": float(r["r_net_1x"]),
                "r2": float(r["r_net_2x"]),
                "g": float(r["long_g"]) + float(r["short_g"]),
                "to": float(r["turnover"]),
            })
    return out


def stitch_eq(dev_p, h26_p):
    rows = load_csv_series(dev_p) + load_csv_series(h26_p)
    eq = []
    cur = 100.0
    for r in rows:
        cur *= max(1.0 + r["r1"], 0.01)
        eq.append(round(cur, 3))
    return eq, rows


def build_html(trace, curves, chart_b64, repro_cmd):
    # Precompute compact stock-level summary for fast instant UI rendering
    n_sym = len(trace["symbols"])
    days = trace["days"]
    n_days = len(days)

    stock_stats = [
        {"j": j, "pnl": 0.0, "pnl_dev": 0.0, "pnl_26": 0.0, "tc": 0.0,
         "d_l": 0, "d_s": 0, "max_l": 0, "max_s": 0, "nt": 0, "tv": 0.0}
        for j in range(n_sym)
    ]
    for d in days:
        is26 = d["ymd"].startswith("2026")
        for r in d["pos"]:
            j, w_bp, dw_bp, _mu, _vol, _ret, pnl_01, tc_01 = r
            st = stock_stats[j]
            pnl_usd = pnl_01 * 1.0  # 1 unit of 0.1 bp on $1M = $10? Wait: 1e-5 * 1e6 = $10!
            tc_usd = tc_01 * 10.0
            pnl_usd = pnl_01 * 10.0
            st["pnl"] += pnl_usd
            if is26:
                st["pnl_26"] += pnl_usd
            else:
                st["pnl_dev"] += pnl_usd
            st["tc"] += tc_usd
            if w_bp > 0:
                st["d_l"] += 1
                if w_bp > st["max_l"]:
                    st["max_l"] = w_bp
            elif w_bp < 0:
                st["d_s"] += 1
                if -w_bp > st["max_s"]:
                    st["max_s"] = -w_bp
            if abs(dw_bp) >= 5:
                st["nt"] += 1
                st["tv"] += abs(dw_bp) * 100.0  # 1 bp of $1M = $100

    active_stocks = [s for s in stock_stats if s["d_l"] + s["d_s"] > 0 or s["nt"] > 0]
    for s in active_stocks:
        s["pnl"] = round(s["pnl"], 1)
        s["pnl_dev"] = round(s["pnl_dev"], 1)
        s["pnl_26"] = round(s["pnl_26"], 1)
        s["tc"] = round(s["tc"], 1)
        s["tv"] = round(s["tv"], 0)

    payload = {
        "run": trace["run"],
        "seed": trace["seed"],
        "book": trace["book"],
        "symbols": trace["symbols"],
        "delisted": trace["delisted"],
        "days": days,
        "curves": curves,
        "stock_stats": active_stocks,
        "repro_cmd": repro_cmd,
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    img_tag = (
        f'<img id="compImg" src="data:image/png;base64,{chart_b64}" '
        f'alt="Audited PIT Comparison Chart" '
        f'style="width:100%;border-radius:10px;border:1px solid #1f2937;cursor:zoom-in;" '
        f'onclick="openLightbox()" />'
        if chart_b64 else '<div class="muted">No comparison chart PNG embedded.</div>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Audited Portfolio &amp; Trade Viewer — {trace['run']} (Seed {trace['seed']})</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --card2: #0f172a; --border: #1f2937;
    --txt: #f1f5f9; --muted: #94a3b8; --subtle: #64748b;
    --cyan: #38bdf8; --green: #22c55e; --red: #f43f5e; --amber: #f59e0b; --violet: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--txt);
    font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 13px; line-height: 1.45;
  }}
  .wrap {{ max-width: 1620px; margin: 0 auto; padding: 18px 22px 48px; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 12px; margin-bottom: 14px; }}
  h1 {{ margin: 0; font-size: 21px; font-weight: 700; letter-spacing: -0.01em; }}
  .sub {{ color: var(--muted); font-size: 12.5px; margin-top: 3px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .b-dev {{ background: rgba(56,189,248,0.16); color: var(--cyan); border: 1px solid rgba(56,189,248,0.35); }}
  .b-hold {{ background: rgba(245,158,11,0.16); color: var(--amber); border: 1px solid rgba(245,158,11,0.4); }}
  .b-long {{ background: rgba(34,197,94,0.16); color: var(--green); }}
  .b-short {{ background: rgba(244,63,94,0.16); color: var(--red); }}
  .b-del {{ background: rgba(245,158,11,0.2); color: var(--amber); font-size: 10px; margin-left: 4px; }}

  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 13px; }}
  .kpi .kl {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .kv {{ font-size: 18px; font-weight: 700; margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .kpi .ks {{ color: var(--subtle); font-size: 11px; margin-top: 1px; }}

  .tabs {{ display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 16px; flex-wrap: wrap; }}
  .tab {{
    background: transparent; color: var(--muted); border: 1px solid transparent; border-bottom: none;
    padding: 9px 16px; border-radius: 8px 8px 0 0; cursor: pointer; font-weight: 600; font-size: 13px;
  }}
  .tab:hover {{ color: var(--txt); background: rgba(255,255,255,0.03); }}
  .tab.active {{ background: var(--card); color: var(--cyan); border-color: var(--border); }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 15px 17px; margin-bottom: 14px; }}
  .card h2 {{ margin: 0 0 4px; font-size: 15px; font-weight: 700; }}
  .card .csub {{ color: var(--muted); font-size: 12px; margin-bottom: 12px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 1100px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}

  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }}
  button, select, input[type=text], input[type=date] {{
    background: var(--card2); color: var(--txt); border: 1px solid #334155;
    border-radius: 7px; padding: 6px 10px; font-size: 12px; font-family: inherit;
  }}
  button {{ cursor: pointer; font-weight: 600; }}
  button:hover {{ border-color: var(--cyan); color: var(--cyan); }}
  button.primary {{ background: rgba(56,189,248,0.16); border-color: var(--cyan); color: var(--cyan); }}
  button.chip {{ padding: 4px 9px; font-size: 11.5px; border-radius: 999px; }}
  input[type=range] {{ accent-color: var(--cyan); flex: 1; min-width: 240px; cursor: pointer; }}

  canvas {{ width: 100%; display: block; border-radius: 8px; background: var(--card2); border: 1px solid var(--border); }}
  .pos {{ color: var(--green); }}
  .neg {{ color: var(--red); }}
  .muted {{ color: var(--muted); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}

  .tbl-wrap {{ max-height: 460px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th {{ position: sticky; top: 0; background: #0f172a; color: var(--muted); text-align: left; padding: 8px 9px; border-bottom: 1px solid #334155; cursor: pointer; user-select: none; white-space: nowrap; }}
  th:hover {{ color: var(--cyan); }}
  td {{ padding: 6px 9px; border-bottom: 1px solid #1e293b; white-space: nowrap; }}
  tr:hover td {{ background: rgba(56,189,248,0.06); }}
  tr.clickable {{ cursor: pointer; }}
  .num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}

  .bar-row {{ display: grid; grid-template-columns: 74px 1fr 64px 72px; align-items: center; gap: 8px; margin-bottom: 5px; cursor: pointer; padding: 2px 4px; border-radius: 5px; }}
  .bar-row:hover {{ background: rgba(56,189,248,0.08); }}
  .bar-track {{ height: 11px; background: #1e293b; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; }}

  .split-bar {{ display: flex; height: 18px; border-radius: 6px; overflow: hidden; background: #1e293b; margin: 8px 0; }}
  .lightbox {{
    display: none; position: fixed; inset: 0; background: rgba(2,6,23,0.92);
    z-index: 9999; align-items: center; justify-content: center; padding: 24px; cursor: zoom-out;
  }}
  .lightbox img {{ max-width: 97vw; max-height: 95vh; border-radius: 10px; border: 1px solid #334155; }}
  pre.repro {{ background: #020617; border: 1px solid #1e293b; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 11.5px; color: #cbd5e1; }}
  .legend-inline {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; margin-top: 8px; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .leg-dot {{ width: 11px; height: 3px; border-radius: 2px; display: inline-block; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Audited Interactive Portfolio &amp; Trade Viewer — <span style="color:var(--cyan)">{trace['run']}</span> (Seed {trace['seed']})</h1>
      <div class="sub">1,231 OOS days (2022–2025 Dev + 2026 Secondary Post-Diagnostic Check*) · Strictly PIT Top-500 / 1,469 tickers (336 delisted) · Exact simple returns, overnight drift, IBKR costs &amp; cash-sweep · $1,000,000 Reference Book</div>
    </div>
    <div id="headerBadges"></div>
  </header>

  <div class="kpis" id="topKpis"></div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('overview', this)">1. Overview &amp; Comparison</button>
    <button class="tab" onclick="showTab('explorer', this)">2. Daily Portfolio &amp; Trade Explorer</button>
    <button class="tab" onclick="showTab('stock', this)">3. Stock &amp; Trade History</button>
    <button class="tab" onclick="showTab('analytics', this)">4. Attribution, Exposure &amp; Delistings</button>
    <button class="tab" onclick="showTab('mechanics', this)">5. How Decisions Work (Entry / Hold / Exit)</button>
  </div>

  <!-- TAB 1: OVERVIEW -->
  <div id="tab-overview" class="panel active">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div>
          <h2>Interactive Equity &amp; Drawdown Explorer (Click Any Date to Inspect Portfolio)</h2>
          <div class="csub">Hover for exact date &amp; values · Click anywhere on the chart to jump directly to that trading day's exact holdings &amp; trades</div>
        </div>
        <div class="controls" style="margin:0">
          <button id="btnModeMN" class="primary" onclick="setEqMode('mn')">Market-Neutral (Beta ≈ 0)</button>
          <button id="btnModePA" onclick="setEqMode('pa')">Portable-Alpha (1.0 SPY + Overlay)</button>
        </div>
      </div>
      <canvas id="eqCanvas" height="360"></canvas>
      <div id="eqReadout" class="sub mono" style="margin-top:8px;min-height:20px;">Hover over chart to inspect daily values...</div>
      <div id="eqLegend" class="legend-inline"></div>
    </div>

    <div class="card">
      <h2>Audited 4-Panel Benchmark Comparison (Click Image to Zoom)</h2>
      <div class="csub">5-seed single-model mean ± std across 2022–2025 Dev (1,003d) and 2026 Secondary Post-Diagnostic Check* (228d) · Zero ensembling</div>
      {img_tag}
    </div>
  </div>

  <!-- TAB 2: DAILY EXPLORER -->
  <div id="tab-explorer" class="panel">
    <div class="card">
      <h2>Time-Travel Portfolio &amp; Trade Debugger</h2>
      <div class="csub">Scrub any of the 1,231 trading days to inspect exact Long/Short weights, overnight drift trades (Δw), signals, 5m volatility, and next-day realized PnL</div>
      <div class="controls">
        <button onclick="stepDay(-20)">« -20d</button>
        <button onclick="stepDay(-1)">‹ Prev</button>
        <button id="btnPlay" class="primary" onclick="togglePlay()">▶ Play</button>
        <button onclick="stepDay(1)">Next ›</button>
        <button onclick="stepDay(20)">+20d »</button>
        <input type="range" id="daySlider" min="0" max="{n_days - 1}" value="0" oninput="selectDay(+this.value)" />
        <input type="text" id="dayJump" placeholder="YYYY-MM-DD" style="width:110px" onchange="jumpYmd(this.value)" />
        <span id="dayRegimeBadge"></span>
      </div>
      <div class="controls" id="eventJumps"></div>
      <div class="kpis" id="dayKpis" style="margin-top:10px;margin-bottom:8px;"></div>
      <div class="split-bar" id="allocSplit"></div>
      <div id="allocSplitLbl" class="sub mono" style="margin-bottom:0"></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>Top Long Positions (Click Ticker for 5Y History)</h2>
        <div class="csub">Weight % of $1M NAV · Dollar Notional · Next-day Stock Return</div>
        <div id="topLongBars"></div>
      </div>
      <div class="card">
        <h2>Top Short Positions (Click Ticker for 5Y History)</h2>
        <div class="csub">Weight % of $1M NAV · Dollar Notional · Next-day Stock Return</div>
        <div id="topShortBars"></div>
      </div>
    </div>

    <div class="card">
      <h2>Biggest Trades Executed Today (Sorted by |Δw| after Overnight Drift)</h2>
      <div class="csub">Shows exact rebalancing trades Δw = w_new - w_pre · Spread + 3/2 Almgren–Chriss impact + ticket fee</div>
      <div class="tbl-wrap" style="max-height:280px;">
        <table>
          <thead><tr>
            <th>Ticker</th><th>Action</th><th class="num">Trade Δw</th><th class="num">Trade $</th>
            <th class="num">Pre → New %</th><th class="num">New $</th><th class="num">60/120d Sig</th>
            <th class="num">5m Vol</th><th class="num">Exec Cost $</th><th class="num">Next-Day PnL</th>
          </tr></thead>
          <tbody id="todayTradesBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <div>
          <h2>Full Active Book &amp; Traded Names on <span id="bookDateLbl" style="color:var(--cyan)"></span></h2>
          <div class="csub" style="margin:0">Click column headers to sort · Click any row to open that stock's 5-year trade timeline</div>
        </div>
        <div class="controls" style="margin:0">
          <select id="bookFilter" onchange="renderBookTable()">
            <option value="all">All Active + Traded</option>
            <option value="long">Longs Only</option>
            <option value="short">Shorts Only</option>
            <option value="traded">Traded Today (|Δw| ≥ 5bp)</option>
            <option value="delisted">Delisted Names</option>
          </select>
          <input type="text" id="bookSearch" placeholder="Filter ticker..." style="width:130px" oninput="renderBookTable()" />
        </div>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr>
            <th onclick="sortBook('sym')">Ticker</th>
            <th class="num" onclick="sortBook('w')">Weight %</th>
            <th class="num" onclick="sortBook('w')">Notional $</th>
            <th class="num" onclick="sortBook('dw')">Trade Δw %</th>
            <th class="num" onclick="sortBook('sig')">60/120d Sig</th>
            <th class="num" onclick="sortBook('vol')">Pred 5m Vol</th>
            <th class="num" onclick="sortBook('ret')">Next 1d Ret</th>
            <th class="num" onclick="sortBook('pnl')">Next-Day PnL $</th>
            <th class="num" onclick="sortBook('tc')">Trade Cost $</th>
          </tr></thead>
          <tbody id="bookBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 3: STOCK INSPECTOR -->
  <div id="tab-stock" class="panel">
    <div class="card">
      <h2>Single-Stock 5-Year Position, Trade &amp; PnL Inspector</h2>
      <div class="csub">Inspect exactly when the model went Long vs Short any ticker, every rebalance trade, and cumulative PnL contribution</div>
      <div class="controls">
        <input type="text" id="stockInput" list="tickerList" placeholder="Type ticker (e.g. NVDA, AAPL, SIVB)..." style="width:220px" onchange="selectStockBySym(this.value)" />
        <datalist id="tickerList"></datalist>
        <button class="primary" onclick="selectStockBySym(document.getElementById('stockInput').value)">Inspect</button>
        <span id="stockQuickChips" style="display:flex;flex-wrap:wrap;gap:5px;"></span>
      </div>
      <div class="kpis" id="stockKpis"></div>
      <canvas id="stockCanvas" height="330"></canvas>
      <div id="stockReadout" class="sub mono" style="margin-top:6px;min-height:18px;">Click any day on the stock chart to jump to the Daily Explorer for that date.</div>
    </div>

    <div class="card">
      <h2>Major Trades on <span id="stockTradesTitle" style="color:var(--cyan)"></span> (|Δw| ≥ 10 bps)</h2>
      <div class="csub">Click any trade row to jump straight to that exact date in the Daily Portfolio Explorer</div>
      <div class="tbl-wrap" style="max-height:360px;">
        <table>
          <thead><tr>
            <th>Date</th><th>Action</th><th class="num">Pre → New %</th><th class="num">Trade Δw</th>
            <th class="num">Trade $</th><th class="num">60/120d Sig</th><th class="num">Pred 5m Vol</th>
            <th class="num">Exec Cost $</th><th class="num">Next 1d Ret</th>
          </tr></thead>
          <tbody id="stockTradesBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 4: ATTRIBUTION & ANALYTICS -->
  <div id="tab-analytics" class="panel">
    <div class="card">
      <h2>Exposure, Gross Leverage, Rolling Realized Beta &amp; Turnover Timeline</h2>
      <div class="csub">Top: Long Gross (+), Short Gross (-), Net Cash · Bottom: Daily Turnover (%) &amp; Rolling 60d Realized Beta vs SPY</div>
      <canvas id="expCanvas" height="340"></canvas>
      <div class="legend-inline">
        <span class="leg-item"><span class="leg-dot" style="background:var(--green)"></span>Long Gross</span>
        <span class="leg-item"><span class="leg-dot" style="background:var(--red)"></span>Short Gross</span>
        <span class="leg-item"><span class="leg-dot" style="background:var(--cyan)"></span>Rolling 60d Beta</span>
        <span class="leg-item"><span class="leg-dot" style="background:var(--amber)"></span>Daily Turnover</span>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>Top 25 Lifetime Winners ($ on $1M Book)</h2>
        <div class="csub">Click any ticker to inspect its full 5-year trade history</div>
        <div class="tbl-wrap" style="max-height:390px;">
          <table>
            <thead><tr><th>Ticker</th><th class="num">5Y PnL $</th><th class="num">Dev 22–25</th><th class="num">2026 Hold</th><th class="num">Days L/S</th><th class="num">Trades</th><th class="num">Cost $</th></tr></thead>
            <tbody id="winnersBody"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Bottom 25 Lifetime Losers ($ on $1M Book)</h2>
        <div class="csub">Click any ticker to inspect its full 5-year trade history</div>
        <div class="tbl-wrap" style="max-height:390px;">
          <table>
            <thead><tr><th>Ticker</th><th class="num">5Y PnL $</th><th class="num">Dev 22–25</th><th class="num">2026 Hold</th><th class="num">Days L/S</th><th class="num">Trades</th><th class="num">Cost $</th></tr></thead>
            <tbody id="losersBody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Survivorship &amp; Delisted Stocks Audit (Every Delisted Ticker Held)</h2>
      <div class="csub">Verifies survivorship-free PIT execution including explicit Shumway (-30%) distressed liquidation haircuts where triggered</div>
      <div class="tbl-wrap" style="max-height:300px;">
        <table>
          <thead><tr><th>Ticker</th><th class="num">5Y PnL $</th><th class="num">Dev 22–25</th><th class="num">2026 Hold</th><th class="num">Days L/S</th><th class="num">Peak L / S %</th><th class="num">Trades</th><th class="num">Cost $</th></tr></thead>
          <tbody id="delistedBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Reproducibility Commands</h2>
      <div class="csub">Re-run from frozen checkpoints (zero retraining) and rebuild this exact self-contained HTML viewer</div>
      <pre class="repro" id="reproBox"></pre>
    </div>
  </div>

  <!-- TAB 5: HOW DECISIONS WORK (ENTRIES, HOLDS & EXITS) -->
  <div id="tab-mechanics" class="panel">
    <div class="card">
      <h2>How Predictions Become Entries, Holds, Trims, and Exits (Zero Crutches)</h2>
      <div class="csub">There are no arbitrary z-score cutoffs, no EMA portfolio smoothing, no stop-loss rules, and no hand-tuned rebalancing schedules. Every trade at 15:25 ET is the exact KKT solution of one convex cost-aware optimization problem.</div>
      <div class="grid2">
        <div class="card" style="background:var(--card2);margin-bottom:0">
          <h2 style="color:var(--cyan)">1. Distributional Forecast (15:25 ET)</h2>
          <p class="muted" style="margin:6px 0"><b>Level-1 Bar5mNet</b> reads the last 78 five-minute bars (up to 15:25 ET) and emits 8 strictly causal, cross-sectionally standardized unsigned microstructure risk &amp; today-only intraday surprise tokens (<code>t = 6..77</code>, 09:35–15:25 ET).</p>
          <p class="muted" style="margin:6px 0"><b>Level-2 MacroDailyNet</b> reads 256 trading days (trained with warmed-up <code>l_pers</code> overlap physics so every horizon locks its true positive sign before smoothing) and predicts full <b>64-bin return distributions</b> over <b>5d, 20d, 60d, and 120d</b> plus forward volatility σ̂<sub>j</sub>.</p>
        </div>
        <div class="card" style="background:var(--card2);margin-bottom:0">
          <h2 style="color:var(--cyan)">2. Causal Persistence, Liquidity Attenuation &amp; 15m Beta</h2>
          <p class="muted" style="margin:6px 0">Strictly on historical training days (&lt; eval_year − 92d), we measure each horizon's calibration slope κ<sub>h</sub> and daily autocorrelation ρ<sub>1,h</sub>, giving exact Gârleanu–Pedersen effective horizon <b>H<sub>eff,h</sub> = (1 − ρ<sub>1,h</sub><sup>H</sup>)/(1 − ρ<sub>1,h</sub>)</b> normalized strictly over active calibrated horizons (κ<sub>h</sub> &gt; 0).</p>
          <p class="muted" style="margin:6px 0">Per-stock GP-2013 liquidity attenuation <b>w<sub>jh</sub> = 1/(1 + (1 − ρ<sub>1,h</sub>)τ<sub>j</sub>)</b> concentrates fast alpha in liquid names and slow alpha in wider-spread names, while the QP enforces exact Dollar + <b>30d 15-minute realized beta (β<sub>15m</sub>)</b> neutrality.</p>
        </div>
        <div class="card" style="background:var(--card2);margin-bottom:0">
          <h2 style="color:var(--green)">3. Exact No-Trade Deadzone (Hold vs Trade)</h2>
          <p class="muted" style="margin:6px 0">Yesterday's holdings drift overnight to <b>w<sub>pre,j</sub></b>. Moving by Δw<sub>j</sub> pays real IBKR half-spread + 0.75 bps commission (<b>c<sub>1,j</sub>|Δw<sub>j</sub>|</b>) plus 3/2 Almgren–Chriss market impact (<b>c<sub>3/2,j</sub>|Δw<sub>j</sub>|<sup>3/2</sup></b>).</p>
          <p class="muted" style="margin:6px 0">Around the frictionless aim weight <b>w<sup>aim</sup> = (μ<sub>j</sub> − ν<sub>0</sub> − ν<sub>β</sub>β<sub>j</sub>) / q<sub>j</sub></b>, the exact KKT optimality condition forms a hard deadzone of half-width <b>Δ<sub>j</sub> = c<sub>1,j</sub> / q<sub>j</sub></b>. Whenever <b>w<sub>pre,j</sub> ∈ [w<sup>aim</sup> − Δ<sub>j</sub>, w<sup>aim</sup> + Δ<sub>j</sub>]</b>, the optimal trade is <b>identically Δw<sub>j</sub> = 0</b>!</p>
        </div>
        <div class="card" style="background:var(--card2);margin-bottom:0">
          <h2 style="color:var(--amber)">4. Automatic Entry, Trim, Short &amp; Exit</h2>
          <p class="muted" style="margin:6px 0">• <b>Enter Long:</b> only when risk-adjusted discounted alpha clears entry spread (w<sup>aim</sup> &gt; Δ<sub>j</sub>).<br/>
          • <b>Enter Short:</b> only when negative alpha clears <i>both</i> spread AND discounted borrow (−μ<sub>j</sub> &gt; c<sub>1,j</sub> + b<sub>j</sub>).<br/>
          • <b>Trim / Exit:</b> if alpha decays, vol spikes (shrinking w<sup>aim</sup>), or drift pushes w<sub>pre</sub> outside the band, the proximal solver smoothly trades back to the band edge (damped by 3/2 impact) — or exits to 0 if the stock leaves the PIT top-500.</p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Interactive KKT Entry / Hold / Exit Simulator (Try Moving the Sliders!)</h2>
      <div class="csub">See exactly how the optimizer decides between ENTER LONG, HOLD (Δw = 0), TRIM, EXIT, and ENTER SHORT for a single stock on a $1M book</div>
      <div class="grid2">
        <div>
          <div class="controls"><label style="width:185px" class="muted">Signal μ (z-score): <b id="simMuLbl" class="mono" style="color:var(--txt)"></b></label><input type="range" id="simMu" min="-2.5" max="2.5" step="0.05" value="1.10" oninput="updateSim()" /></div>
          <div class="controls"><label style="width:185px" class="muted">Current Drifted w<sub>pre</sub>: <b id="simWpLbl" class="mono" style="color:var(--txt)"></b></label><input type="range" id="simWp" min="-2.5" max="2.5" step="0.05" value="0.80" oninput="updateSim()" /></div>
          <div class="controls"><label style="width:185px" class="muted">Pred 5m Vol (ann %): <b id="simVolLbl" class="mono" style="color:var(--txt)"></b></label><input type="range" id="simVol" min="15" max="80" step="1" value="32" oninput="updateSim()" /></div>
          <div class="controls"><label style="width:185px" class="muted">Spread+Comm c<sub>1</sub> (bps): <b id="simC1Lbl" class="mono" style="color:var(--txt)"></b></label><input type="range" id="simC1" min="1.5" max="15" step="0.5" value="3.5" oninput="updateSim()" /></div>
          <div class="controls"><label style="width:185px" class="muted">Short Borrow (bps/yr): <b id="simBorLbl" class="mono" style="color:var(--txt)"></b></label><input type="range" id="simBor" min="50" max="350" step="50" value="150" oninput="updateSim()" /></div>
        </div>
        <div>
          <div class="kpis" id="simKpis" style="grid-template-columns:1fr 1fr;margin-bottom:8px;"></div>
          <canvas id="simCanvas" height="150"></canvas>
        </div>
      </div>
    </div>
  </div>
</div>

<div class="lightbox" id="lightbox" onclick="closeLightbox()">
  <img id="lightboxImg" src="" alt="Zoomed Comparison Chart" />
</div>

<script>
const D = {data_json};
const DAYS = D.days;
const N_DAYS = DAYS.length;
const HOLD_IDX = DAYS.findIndex(d => d.ymd.startsWith('2026'));
const SYM_TO_J = new Map(D.symbols.map((s, i) => [s, i]));
const STATS_BY_J = new Map(D.stock_stats.map(s => [s.j, s]));

let eqMode = 'mn';
let curDay = Math.max(0, N_DAYS - 1);
let bookSort = {{ col: 'w', dir: -1 }};
let playTimer = null;
let curStockJ = D.stock_stats.slice().sort((a,b) => b.pnl - a.pnl)[0]?.j ?? 0;

// Precompute cumulative equity, drawdown, rolling 60d realized beta
const EQ_SELF = [];
const DD_SELF = [];
const ROLL_BETA = [];
{{
  let eq = 100.0, pk = 100.0;
  for (let i = 0; i < N_DAYS; i++) {{
    eq *= Math.max(1 + DAYS[i].r1, 0.01);
    if (eq > pk) pk = eq;
    EQ_SELF.push(eq);
    DD_SELF.push((eq / pk - 1) * 100);
    const lo = Math.max(0, i - 59);
    const cnt = i - lo + 1;
    if (cnt >= 15) {{
      let mx = 0, my = 0;
      for (let k = lo; k <= i; k++) {{ mx += DAYS[k].spy; my += DAYS[k].r1; }}
      mx /= cnt; my /= cnt;
      let cov = 0, vx = 0;
      for (let k = lo; k <= i; k++) {{
        const dx = DAYS[k].spy - mx;
        cov += dx * (DAYS[k].r1 - my);
        vx += dx * dx;
      }}
      ROLL_BETA.push(vx > 1e-10 ? cov / vx : 0);
    }} else {{
      ROLL_BETA.push(0);
    }}
  }}
}}

function sharpeRange(lo, hi, col='r1') {{
  let s = 0, s2 = 0, n = 0;
  for (let i = lo; i < hi; i++) {{
    const e = DAYS[i][col] - DAYS[i].rf;
    s += e; s2 += e * e; n++;
  }}
  if (n < 2) return 0;
  const m = s / n;
  const v = Math.max(s2 / n - m * m, 1e-18);
  return m / Math.sqrt(v) * Math.sqrt(252);
}}

function cagrRange(lo, hi, col='r1') {{
  let eq = 1.0;
  for (let i = lo; i < hi; i++) eq *= Math.max(1 + DAYS[i][col], 0.01);
  return (Math.pow(eq, 252 / Math.max(1, hi - lo)) - 1) * 100;
}}

function maxDdRange(lo, hi) {{
  let eq = 1.0, pk = 1.0, mdd = 0.0;
  for (let i = lo; i < hi; i++) {{
    eq *= Math.max(1 + DAYS[i].r1, 0.01);
    if (eq > pk) pk = eq;
    const dd = (eq / pk - 1) * 100;
    if (dd < mdd) mdd = dd;
  }}
  return mdd;
}}

function fmtPct(v, d=2) {{ return (v >= 0 ? '+' : '') + v.toFixed(d) + '%'; }}
function fmtUsd(v) {{
  const s = v < 0 ? '-$' : '+$';
  return s + Math.abs(Math.round(v)).toLocaleString('en-US');
}}
function fmtUsdPlain(v) {{
  return (v < 0 ? '-$' : '$') + Math.abs(Math.round(v)).toLocaleString('en-US');
}}
function clsSign(v) {{ return v > 0 ? 'pos' : (v < 0 ? 'neg' : 'muted'); }}

function tradeAction(w_new, dw) {{
  const w_pre = w_new - dw;
  if (Math.abs(dw) < 5) return ['HOLD', 'muted'];
  if (w_pre <= 0 && w_new > 0) return ['NEW LONG', 'pos'];
  if (w_pre >= 0 && w_new < 0) return ['NEW SHORT', 'neg'];
  if (w_new === 0 && w_pre > 0) return ['EXIT LONG', 'neg'];
  if (w_new === 0 && w_pre < 0) return ['EXIT SHORT', 'pos'];
  if (w_new > 0) return dw > 0 ? ['ADD LONG', 'pos'] : ['TRIM LONG', 'muted'];
  return dw < 0 ? ['ADD SHORT', 'neg'] : ['COVER', 'pos'];
}}

// Initialize Header & Top KPIs
(function initTop() {{
  const devEnd = HOLD_IDX >= 0 ? HOLD_IDX : N_DAYS;
  const devSh1 = sharpeRange(0, devEnd, 'r1');
  const devSh2 = sharpeRange(0, devEnd, 'r2');
  const devCagr = cagrRange(0, devEnd, 'r1');
  const devDd = maxDdRange(0, devEnd);
  const h26Sh1 = HOLD_IDX >= 0 ? sharpeRange(HOLD_IDX, N_DAYS, 'r1') : 0;
  const h26Cagr = HOLD_IDX >= 0 ? cagrRange(HOLD_IDX, N_DAYS, 'r1') : 0;
  const avgTo = DAYS.reduce((a, d) => a + d.to, 0) / N_DAYS;
  const totTrades = D.stock_stats.reduce((a, s) => a + s.nt, 0);
  const delHeld = D.stock_stats.filter(s => D.delisted[s.j]).length;

  const lbl26 = D.run.includes('v13') ? '2026 CHECK*' : '2026 HOLDOUT';
  document.getElementById('headerBadges').innerHTML =
    `<span class="badge b-dev">DEV 2022–2025: ${{devEnd}}d</span> ` +
    `<span class="badge b-hold">${{lbl26}}: ${{N_DAYS - devEnd}}d</span>`;

  const kpis = [
    ['Dev 22–25 ExSh (1×)', (devSh1 >= 0 ? '+' : '') + devSh1.toFixed(3), `2× Cost: ${{(devSh2>=0?'+':'')+devSh2.toFixed(3)}}`, clsSign(devSh1)],
    ['Dev 22–25 CAGR', fmtPct(devCagr), `MaxDD: ${{devDd.toFixed(2)}}%`, clsSign(devCagr)],
    [lbl26 + ' ExSh', (h26Sh1 >= 0 ? '+' : '') + h26Sh1.toFixed(3), `2026 CAGR: ${{fmtPct(h26Cagr)}}`, clsSign(h26Sh1)],
    ['5Y Final Wealth ($100)', '$' + EQ_SELF[N_DAYS-1].toFixed(2), `vs SPY: $${{(D.curves.spy[N_DAYS-1]||0).toFixed(2)}}`, 'pos'],
    ['Avg Daily Turnover', (avgTo * 100).toFixed(2) + '%', `${{totTrades.toLocaleString()}} total trades`, ''],
    ['Unique Tickers Traded', D.stock_stats.length.toString(), `${{delHeld}} delisted names audited`, ''],
  ];
  document.getElementById('topKpis').innerHTML = kpis.map(([l,v,s,c]) =>
    `<div class="kpi"><div class="kl">${{l}}</div><div class="kv ${{c}}">${{v}}</div><div class="ks">${{s}}</div></div>`
  ).join('');

  // Quick event jumps
  let bestI = 0, worstI = 0, maxToI = 0;
  for (let i = 0; i < N_DAYS; i++) {{
    if (DAYS[i].r1 > DAYS[bestI].r1) bestI = i;
    if (DAYS[i].r1 < DAYS[worstI].r1) worstI = i;
    if (DAYS[i].to > DAYS[maxToI].to) maxToI = i;
  }}
  const findDate = pfx => Math.max(0, DAYS.findIndex(d => d.ymd >= pfx));
  const jumps = [
    ['2022 Bear', findDate('2022-06-15')],
    ['2023 SVB Squeeze', findDate('2023-03-13')],
    ['2024 AI Rally', findDate('2024-06-15')],
    ['2025 Tariff Crash', findDate('2025-04-04')],
    ['2026 Holdout Start', HOLD_IDX >= 0 ? HOLD_IDX : 0],
    ['Best Day (' + fmtPct(DAYS[bestI].r1*100, 1) + ')', bestI],
    ['Worst Day (' + fmtPct(DAYS[worstI].r1*100, 1) + ')', worstI],
    ['Peak Turnover', maxToI],
  ];
  document.getElementById('eventJumps').innerHTML =
    '<span class="muted" style="font-size:11.5px;">Jump to:</span> ' +
    jumps.map(([lbl, idx]) => `<button class="chip" onclick="selectDay(${{idx}})">${{lbl}}</button>`).join('');

  // Populate ticker datalist & quick chips
  const sortedByPnl = D.stock_stats.slice().sort((a,b) => b.pnl - a.pnl);
  document.getElementById('tickerList').innerHTML = D.stock_stats
    .slice().sort((a,b) => D.symbols[a.j].localeCompare(D.symbols[b.j]))
    .map(s => `<option value="${{D.symbols[s.j]}}">${{D.symbols[s.j]}} (${{fmtUsd(s.pnl)}})</option>`).join('');

  const quickSyms = [
    ...sortedByPnl.slice(0, 4).map(s => D.symbols[s.j]),
    ...sortedByPnl.slice(-3).map(s => D.symbols[s.j]),
    ...['NVDA','AAPL','META','LLY','SIVB','FRC'].filter(sym => SYM_TO_J.has(sym) && STATS_BY_J.has(SYM_TO_J.get(sym)))
  ];
  const uniqQuick = [...new Set(quickSyms)].slice(0, 10);
  document.getElementById('stockQuickChips').innerHTML = uniqQuick.map(sym =>
    `<button class="chip" onclick="selectStockBySym('${{sym}}')">${{sym}}</button>`
  ).join('');

  document.getElementById('reproBox').textContent = D.repro_cmd;
}})();

function showTab(name, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
  if (name === 'overview') drawEqCanvas(-1);
  if (name === 'explorer') selectDay(curDay);
  if (name === 'stock') renderStock(curStockJ);
  if (name === 'analytics') {{ drawExpCanvas(); renderAnalyticsTables(); }}
  if (name === 'mechanics') updateSim();
}}

function updateSim() {{
  const muZ = +document.getElementById('simMu').value;
  const wpPct = +document.getElementById('simWp').value;
  const volAnn = +document.getElementById('simVol').value;
  const c1Bps = +document.getElementById('simC1').value;
  const borAnn = +document.getElementById('simBor').value;

  document.getElementById('simMuLbl').textContent = (muZ>=0?'+':'') + muZ.toFixed(2) + 'σ';
  document.getElementById('simWpLbl').textContent = (wpPct>=0?'+':'') + wpPct.toFixed(2) + '%';
  document.getElementById('simVolLbl').textContent = volAnn + '%';
  document.getElementById('simC1Lbl').textContent = c1Bps.toFixed(1) + ' bp';
  document.getElementById('simBorLbl').textContent = borAnn + ' bp/yr';

  const sg = (volAnn / 100) / Math.sqrt(252);
  const hEff = 50.0, gamma = 20.0, maxW = 0.025;
  const mu = 0.0022 * hEff * sg * muZ;
  const q = Math.max(1e-5, gamma * hEff * sg * sg);
  const c1 = c1Bps * 1e-4;
  const bor = hEff * (borAnn * 1e-4) / 252.0;
  const wp = wpPct / 100;
  const l1 = c1 / q;
  const prox = (u, th) => Math.abs(u) <= th ? 0 : Math.sign(u) * (Math.abs(u) - th);
  const aimL = mu / q, aimS = (mu + bor) / q;
  const wPos = Math.max(-maxW, Math.min(maxW, wp + prox(aimL - wp, l1)));
  const wNeg = Math.max(-maxW, Math.min(maxW, wp + prox(aimS - wp, l1)));
  const wNew = wPos > 0 ? wPos : (wNeg < 0 ? wNeg : 0);
  const dw = wNew - wp;
  const [act, acls] = tradeAction(Math.round(wNew*10000), Math.round(dw*10000));

  document.getElementById('simKpis').innerHTML = [
    ['Optimizer Decision', act, `Δw = ${{(dw>=0?'+':'')+(dw*100).toFixed(2)}}% (${{fmtUsdPlain(dw*1e6)}})`, acls],
    ['Target Weight w_new', (wNew>=0?'+':'')+(wNew*100).toFixed(2)+'%', `No-Trade Band ±${{(l1*100).toFixed(2)}}%`, clsSign(wNew)],
    ['Frictionless Long Aim', (aimL*100).toFixed(2)+'%', `Short Aim (after borrow): ${{(aimS*100).toFixed(2)}}%`, ''],
    ['Est. Trade Cost ($1M)', '$' + Math.round(Math.abs(dw)*c1*1e6).toLocaleString(), Math.abs(dw)<1e-4 ? 'Saved 100% cost inside deadzone!' : 'Alpha gain exceeds trade cost', 'muted'],
  ].map(([l,v,s,c]) => `<div class="kpi"><div class="kl">${{l}}</div><div class="kv ${{c}}" style="font-size:15px">${{v}}</div><div class="ks">${{s}}</div></div>`).join('');

  const c = document.getElementById('simCanvas');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 560, H = 150;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  const padL = 36, padR = 36, yMid = 78;
  const gw = W - padL - padR;
  const mx = w => padL + ((Math.max(-0.025, Math.min(0.025, w)) + 0.025) / 0.05) * gw;

  // Axis
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(padL, yMid); ctx.lineTo(padL + gw, yMid); ctx.stroke();
  ctx.fillStyle = '#94a3b8'; ctx.font = '10.5px ui-monospace, monospace'; ctx.textAlign = 'center';
  for (const v of [-2.5, -1.5, -0.5, 0, 0.5, 1.5, 2.5]) {{
    const x = mx(v / 100);
    ctx.beginPath(); ctx.moveTo(x, yMid - 5); ctx.lineTo(x, yMid + 5); ctx.stroke();
    ctx.fillText((v>0?'+':'')+v+'%', x, yMid + 20);
  }}
  // Deadzone band around active aim
  const refAim = aimL > 0 ? aimL : (aimS < 0 ? aimS : 0);
  const bx0 = mx(refAim - l1), bx1 = mx(refAim + l1);
  ctx.fillStyle = 'rgba(56,189,248,0.22)';
  ctx.fillRect(bx0, yMid - 28, Math.max(2, bx1 - bx0), 56);
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.2;
  ctx.strokeRect(bx0, yMid - 28, Math.max(2, bx1 - bx0), 56);
  ctx.fillStyle = '#38bdf8'; ctx.fillText('No-Trade Deadzone [aim ± Δ]', (bx0+bx1)/2, yMid - 36);

  // w_pre marker (amber) and w_new marker (green/red)
  const xPre = mx(wp), xNew = mx(wNew);
  if (Math.abs(xNew - xPre) > 2) {{
    ctx.strokeStyle = '#f1f5f9'; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(xPre, yMid); ctx.lineTo(xNew, yMid); ctx.stroke();
  }}
  ctx.fillStyle = '#f59e0b';
  ctx.beginPath(); ctx.arc(xPre, yMid, 6.5, 0, Math.PI*2); ctx.fill();
  ctx.fillText('w_pre', xPre, yMid + 38);
  ctx.fillStyle = wNew > 0 ? '#22c55e' : (wNew < 0 ? '#f43f5e' : '#94a3b8');
  ctx.beginPath(); ctx.arc(xNew, yMid, 7.5, 0, Math.PI*2); ctx.fill();
  ctx.fillText('w_new', xNew, yMid - 14);
}}

function openLightbox() {{
  const img = document.getElementById('compImg');
  if (!img) return;
  document.getElementById('lightboxImg').src = img.src;
  document.getElementById('lightbox').style.display = 'flex';
}}
function closeLightbox() {{ document.getElementById('lightbox').style.display = 'none'; }}

// ==================== TAB 1: INTERACTIVE EQUITY CANVAS ====================
function getActiveCurves() {{
  const shortRun = D.run.includes('v13') ? 'v13b' : 'v10';
  if (eqMode === 'mn') {{
    return [
      [shortRun + ' Full5mRisk (s' + D.seed + ')', EQ_SELF, '#38bdf8', 2.6, []],
      [shortRun + ' DailyOnly (s' + D.seed + ')', D.curves.daily_only, '#a78bfa', 1.9, [5,3]],
      ['Mom 12-1 MN', D.curves.mom_mn, '#22c55e', 2.0, []],
      ['Val+Qual+Mom (SEC)', D.curves.vqm_mn, '#f59e0b', 2.0, []],
      ['T-Bill Cash (r_f)', D.curves.tbill, '#64748b', 1.4, [4,4]],
      ['CS-Ridge MN', D.curves.ridge_mn, '#f43f5e', 1.6, [5,3]],
    ];
  }}
  return [
    ['1.0 SPY + ' + shortRun + ' Full5m (s' + D.seed + ')', D.curves.pa_full5m, '#38bdf8', 2.6, []],
    ['1.0 SPY + ' + shortRun + ' DailyOnly (s' + D.seed + ')', D.curves.pa_daily, '#a78bfa', 1.9, [5,3]],
    ['1.0 SPY + Mom 12-1', D.curves.mom_pa, '#22c55e', 2.0, []],
    ['1.0 SPY + Val+Qual+Mom', D.curves.vqm_pa, '#f59e0b', 2.0, []],
    ['SPY Total Return', D.curves.spy, '#e2e8f0', 1.8, [6,3]],
    ['1.0 SPY + CS-Ridge', D.curves.ridge_pa, '#f43f5e', 1.5, [4,3]],
  ];
}}

function setEqMode(m) {{
  eqMode = m;
  document.getElementById('btnModeMN').className = m === 'mn' ? 'primary' : '';
  document.getElementById('btnModePA').className = m === 'pa' ? 'primary' : '';
  drawEqCanvas(-1);
}}

function drawEqCanvas(hoverIdx) {{
  const c = document.getElementById('eqCanvas');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 1200, H = 360;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const series = getActiveCurves().filter(s => s[1] && s[1].length === N_DAYS);
  const padL = 56, padR = 54, padT = 22, padB = 28;
  const gw = W - padL - padR, gh = H - padT - padB;

  let vmin = Infinity, vmax = -Infinity;
  for (const [, arr] of series) for (const v of arr) {{ if (v < vmin) vmin = v; if (v > vmax) vmax = v; }}
  vmin = Math.floor((vmin - 4) / 5) * 5;
  vmax = Math.ceil((vmax + 6) / 5) * 5;
  const mx = i => padL + (i / (N_DAYS - 1)) * gw;
  const my = v => padT + gh - ((v - vmin) / (vmax - vmin)) * gh;

  // Shade 2026 holdout
  if (HOLD_IDX >= 0) {{
    const hx = mx(HOLD_IDX);
    ctx.fillStyle = 'rgba(245,158,11,0.075)';
    ctx.fillRect(hx, padT, padL + gw - hx, gh);
    ctx.strokeStyle = 'rgba(245,158,11,0.65)';
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + gh); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#f59e0b'; ctx.font = 'bold 10.5px sans-serif';
    ctx.fillText(D.run.includes('v13') ? '2026 CHECK*' : '2026 HOLDOUT', hx + 6, padT + 14);
  }}

  // Grid
  const step = vmax - vmin > 90 ? 25 : 10;
  ctx.font = '11px ui-monospace, monospace';
  for (let v = Math.ceil(vmin / step) * step; v <= vmax; v += step) {{
    const y = my(v);
    ctx.strokeStyle = v === 100 ? '#334155' : '#1e293b';
    ctx.lineWidth = v === 100 ? 1.2 : 0.8;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + gw, y); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
    ctx.fillText('$' + v, padL - 7, y + 4);
  }}
  ctx.textAlign = 'left';
  let lastYr = '';
  for (let i = 0; i < N_DAYS; i++) {{
    const yr = DAYS[i].ymd.slice(0, 4);
    if (yr !== lastYr) {{
      lastYr = yr;
      const x = mx(i);
      ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 0.8;
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + gh); ctx.stroke();
      ctx.fillStyle = yr === '2026' ? '#f59e0b' : '#94a3b8';
      ctx.fillText(yr, x + 4, padT + gh + 16);
    }}
  }}

  // Lines
  for (const [name, arr, col, sw, dash] of series) {{
    ctx.strokeStyle = col; ctx.lineWidth = sw; ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < N_DAYS; i++) {{
      const x = mx(i), y = my(arr[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }}
    ctx.stroke();
  }}
  ctx.setLineDash([]);

  // End labels
  const ends = series.map(([n, a, c]) => [a[N_DAYS-1], c]).sort((a,b) => b[0] - a[0]);
  let ly = -999;
  ctx.font = 'bold 10.5px ui-monospace, monospace';
  for (const [val, col] of ends) {{
    let y = my(val);
    if (y - ly < 13) y = ly + 13;
    ly = y;
    ctx.fillStyle = col;
    ctx.fillText('$' + val.toFixed(0), padL + gw + 6, y + 4);
  }}

  // Hover crosshair
  if (hoverIdx >= 0 && hoverIdx < N_DAYS) {{
    const hx = mx(hoverIdx);
    ctx.strokeStyle = 'rgba(241,245,249,0.45)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, padT + gh); ctx.stroke();
    for (const [, arr, col] of series) {{
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(hx, my(arr[hoverIdx]), 3.5, 0, Math.PI * 2); ctx.fill();
    }}
    const d = DAYS[hoverIdx];
    const parts = series.map(([n, arr, col]) =>
      `<span style="color:${{col}}">${{n.split(' ')[0]}}: $${{arr[hoverIdx].toFixed(1)}}</span>`
    ).join(' · ');
    document.getElementById('eqReadout').innerHTML =
      `<b>${{d.ymd}}</b> (1d Net: <span class="${{clsSign(d.r1)}}">${{fmtPct(d.r1*100)}}</span>, Gross=${{((d.lg+d.sg)*100).toFixed(0)}}%, TO=${{(d.to*100).toFixed(1)}}%) — ${{parts}}`;
  }}

  document.getElementById('eqLegend').innerHTML = series.map(([n, a, c]) =>
    `<span class="leg-item"><span class="leg-dot" style="background:${{c}}"></span>${{n}} <b class="mono" style="color:${{c}}">$${{a[N_DAYS-1].toFixed(1)}}</b></span>`
  ).join('');
}}

(function bindEqCanvas() {{
  const c = document.getElementById('eqCanvas');
  const idxFromEv = ev => {{
    const r = c.getBoundingClientRect();
    const frac = (ev.clientX - r.left - 56) / Math.max(1, r.width - 110);
    return Math.max(0, Math.min(N_DAYS - 1, Math.round(frac * (N_DAYS - 1))));
  }};
  c.addEventListener('mousemove', ev => drawEqCanvas(idxFromEv(ev)));
  c.addEventListener('mouseleave', () => drawEqCanvas(-1));
  c.addEventListener('click', ev => {{
    curDay = idxFromEv(ev);
    showTab('explorer', document.querySelectorAll('.tab')[1]);
  }});
}})();

// ==================== TAB 2: DAILY PORTFOLIO & TRADE EXPLORER ====================
function selectDay(idx) {{
  curDay = Math.max(0, Math.min(N_DAYS - 1, idx));
  document.getElementById('daySlider').value = curDay;
  const d = DAYS[curDay];
  document.getElementById('dayJump').value = d.ymd;
  document.getElementById('bookDateLbl').textContent = d.ymd;
  const is26 = d.ymd.startsWith('2026');
  document.getElementById('dayRegimeBadge').innerHTML = is26
    ? '<span class="badge b-hold">2026 LOCKED HOLDOUT</span>'
    : '<span class="badge b-dev">DEV WALK-FORWARD</span>';

  let nL = 0, nS = 0, nTr = 0, totTc = 0;
  for (const r of d.pos) {{
    if (r[1] > 0) nL++; else if (r[1] < 0) nS++;
    if (Math.abs(r[2]) >= 5) {{ nTr++; totTc += r[7] * 10; }}
  }}
  const kpis = [
    ['Date / Equity', d.ymd, `Wealth: $${{EQ_SELF[curDay].toFixed(2)}} (DD ${{DD_SELF[curDay].toFixed(1)}}%)`, ''],
    ['Next-Day Net Ret', fmtPct(d.r1 * 100), `Gross: ${{fmtPct(d.rg*100)}} | SPY: ${{fmtPct(d.spy*100)}}`, clsSign(d.r1)],
    ['Long / Short Gross', `${{(d.lg*100).toFixed(1)}}% / ${{(d.sg*100).toFixed(1)}}%`, `${{nL}} Longs · ${{nS}} Shorts · Net ${{fmtPct((d.lg-d.sg)*100,1)}}`, ''],
    ['Idle Cash / Beta', `${{(d.cash*100).toFixed(1)}}%`, `Ex-Ante β=${{d.beta.toFixed(2)}} · Roll60d β=${{ROLL_BETA[curDay].toFixed(2)}}`, ''],
    ['Daily Turnover', `${{(d.to*100).toFixed(2)}}%`, `${{nTr}} trades · Est Cost ${{'$' + Math.round(totTc).toLocaleString()}}`, ''],
    ['CalSlope [5,20,60,120]', d.cal.map(v => v.toFixed(2)).join(', '), `Strictly causal train slopes`, ''],
  ];
  document.getElementById('dayKpis').innerHTML = kpis.map(([l,v,s,c]) =>
    `<div class="kpi"><div class="kl">${{l}}</div><div class="kv ${{c}}" style="font-size:15px">${{v}}</div><div class="ks">${{s}}</div></div>`
  ).join('');

  // Allocation split bar (Long, Short, Cash relative to max 200% scale)
  const scale = Math.max(2.0, d.lg + d.sg + Math.max(0, d.cash));
  const pL = (d.lg / scale * 100).toFixed(1);
  const pS = (d.sg / scale * 100).toFixed(1);
  const pC = (Math.max(0, d.cash) / scale * 100).toFixed(1);
  document.getElementById('allocSplit').innerHTML =
    `<div style="width:${{pL}}%;background:var(--green)" title="Long Gross"></div>` +
    `<div style="width:${{pS}}%;background:var(--red)" title="Short Gross"></div>` +
    `<div style="width:${{pC}}%;background:#475569" title="Idle Cash Earning T-Bill"></div>`;
  document.getElementById('allocSplitLbl').textContent =
    `Long: $${{Math.round(d.lg*1e6).toLocaleString()}} (${{(d.lg*100).toFixed(1)}}%)  |  Short: $${{Math.round(d.sg*1e6).toLocaleString()}} (${{(d.sg*100).toFixed(1)}}%)  |  Idle Cash: $${{Math.round(d.cash*1e6).toLocaleString()}} (${{(d.cash*100).toFixed(1)}}%)`;

  // Top Long / Short visual bars
  const longs = d.pos.filter(r => r[1] > 0).sort((a,b) => b[1] - a[1]).slice(0, 15);
  const shorts = d.pos.filter(r => r[1] < 0).sort((a,b) => a[1] - b[1]).slice(0, 15);
  const maxW = Math.max(100, longs[0]?.[1] || 0, Math.abs(shorts[0]?.[1] || 0));
  const mkBars = (arr, isLong) => arr.length ? arr.map(r => {{
    const sym = D.symbols[r[0]];
    const wPct = (Math.abs(r[1]) / 100).toFixed(2);
    const barW = (Math.abs(r[1]) / maxW * 100).toFixed(1);
    const ret = r[5] / 100;
    const del = D.delisted[r[0]] ? '<span class="badge b-del">DEL</span>' : '';
    return `<div class="bar-row" onclick="jumpToStock(${{r[0]}})">
      <div class="mono"><b>${{sym}}</b>${{del}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{barW}}%;background:${{isLong?'var(--green)':'var(--red)'}}"></div></div>
      <div class="num">${{isLong?'+':'-'}}${{wPct}}%</div>
      <div class="num ${{clsSign(ret)}}">${{fmtPct(ret, 1)}}</div>
    </div>`;
  }}).join('') : '<div class="muted">No positions on this side today.</div>';
  document.getElementById('topLongBars').innerHTML = mkBars(longs, true);
  document.getElementById('topShortBars').innerHTML = mkBars(shorts, false);

  // Today's biggest trades
  const trades = d.pos.filter(r => Math.abs(r[2]) >= 5).sort((a,b) => Math.abs(b[2]) - Math.abs(a[2])).slice(0, 40);
  document.getElementById('todayTradesBody').innerHTML = trades.length ? trades.map(r => {{
    const [j, w, dw, mu, vol, ret, pnl, tc] = r;
    const [act, acls] = tradeAction(w, dw);
    const pre = (w - dw) / 100, nw = w / 100;
    const del = D.delisted[j] ? '<span class="badge b-del">DEL</span>' : '';
    return `<tr class="clickable" onclick="jumpToStock(${{j}})">
      <td class="mono"><b>${{D.symbols[j]}}</b>${{del}}</td>
      <td><span class="badge ${{acls==='pos'?'b-long':acls==='neg'?'b-short':''}}">${{act}}</span></td>
      <td class="num ${{clsSign(dw)}}">${{(dw>=0?'+':'')+(dw/100).toFixed(2)}}%</td>
      <td class="num">${{fmtUsdPlain(dw * 100)}}</td>
      <td class="num muted">${{pre.toFixed(2)}}% → <b style="color:var(--txt)">${{nw.toFixed(2)}}%</b></td>
      <td class="num">${{fmtUsdPlain(w * 100)}}</td>
      <td class="num ${{clsSign(mu)}}">${{(mu/1000).toFixed(3)}}</td>
      <td class="num">${{(vol/10).toFixed(1)}}%</td>
      <td class="num muted">$${{(tc*10).toFixed(0)}}</td>
      <td class="num ${{clsSign(pnl)}}">${{fmtUsd(pnl*10)}}</td>
    </tr>`;
  }}).join('') : '<tr><td colspan="10" class="muted" style="text-align:center;padding:16px">No rebalancing trades ≥ 5 bps today (all holdings stayed inside the exact QP no-trade band).</td></tr>';

  renderBookTable();
}}

function sortBook(col) {{
  if (bookSort.col === col) bookSort.dir *= -1;
  else {{ bookSort.col = col; bookSort.dir = col === 'sym' ? 1 : -1; }}
  renderBookTable();
}}

function renderBookTable() {{
  const d = DAYS[curDay];
  const flt = document.getElementById('bookFilter').value;
  const q = document.getElementById('bookSearch').value.trim().toUpperCase();
  let rows = d.pos.filter(r => {{
    if (flt === 'long' && r[1] <= 0) return false;
    if (flt === 'short' && r[1] >= 0) return false;
    if (flt === 'traded' && Math.abs(r[2]) < 5) return false;
    if (flt === 'delisted' && !D.delisted[r[0]]) return false;
    if (q && !D.symbols[r[0]].includes(q)) return false;
    return true;
  }});
  const keyFn = {{
    sym: r => D.symbols[r[0]],
    w: r => r[1], dw: r => Math.abs(r[2]), sig: r => r[3],
    vol: r => r[4], ret: r => r[5], pnl: r => r[6], tc: r => r[7],
  }}[bookSort.col] || (r => r[1]);
  rows.sort((a,b) => {{
    const va = keyFn(a), vb = keyFn(b);
    return (typeof va === 'string' ? va.localeCompare(vb) : va - vb) * bookSort.dir;
  }});
  document.getElementById('bookBody').innerHTML = rows.map(r => {{
    const [j, w, dw, mu, vol, ret, pnl, tc] = r;
    const del = D.delisted[j] ? '<span class="badge b-del">DEL</span>' : '';
    return `<tr class="clickable" onclick="jumpToStock(${{j}})">
      <td class="mono"><b>${{D.symbols[j]}}</b>${{del}}</td>
      <td class="num ${{clsSign(w)}}">${{(w>=0?'+':'')+(w/100).toFixed(2)}}%</td>
      <td class="num">${{fmtUsdPlain(w * 100)}}</td>
      <td class="num ${{clsSign(dw)}}">${{(dw>=0?'+':'')+(dw/100).toFixed(2)}}%</td>
      <td class="num ${{clsSign(mu)}}">${{(mu/1000).toFixed(3)}}</td>
      <td class="num">${{(vol/10).toFixed(1)}}%</td>
      <td class="num ${{clsSign(ret)}}">${{fmtPct(ret/100, 2)}}</td>
      <td class="num ${{clsSign(pnl)}}">${{fmtUsd(pnl*10)}}</td>
      <td class="num muted">$${{(tc*10).toFixed(0)}}</td>
    </tr>`;
  }}).join('');
}}

function stepDay(delta) {{ selectDay(curDay + delta); }}
function jumpYmd(ymd) {{
  const i = DAYS.findIndex(d => d.ymd >= ymd.trim());
  if (i >= 0) selectDay(i);
}}
function togglePlay() {{
  const btn = document.getElementById('btnPlay');
  if (playTimer) {{ clearInterval(playTimer); playTimer = null; btn.textContent = '▶ Play'; }}
  else {{
    btn.textContent = '⏸ Pause';
    playTimer = setInterval(() => {{
      if (curDay >= N_DAYS - 1) {{ togglePlay(); return; }}
      selectDay(curDay + 1);
    }}, 120);
  }}
}}

// ==================== TAB 3: SINGLE-STOCK INSPECTOR ====================
function jumpToStock(j) {{
  curStockJ = j;
  showTab('stock', document.querySelectorAll('.tab')[2]);
}}
function selectStockBySym(sym) {{
  const j = SYM_TO_J.get((sym || '').trim().toUpperCase());
  if (j !== undefined) renderStock(j);
}}

function renderStock(j) {{
  curStockJ = j;
  const sym = D.symbols[j];
  document.getElementById('stockInput').value = sym;
  document.getElementById('stockTradesTitle').textContent = sym + (D.delisted[j] ? ' (DELISTED)' : '');

  const wArr = new Float32Array(N_DAYS);
  const cumPnl = new Float32Array(N_DAYS);
  const trades = [];
  let runPnl = 0;
  for (let i = 0; i < N_DAYS; i++) {{
    const row = DAYS[i].pos.find(r => r[0] === j);
    if (row) {{
      wArr[i] = row[1] / 100;
      runPnl += row[6] * 10;
      if (Math.abs(row[2]) >= 10) trades.push({{ i, ymd: DAYS[i].ymd, row }});
    }}
    cumPnl[i] = runPnl;
  }}

  const st = STATS_BY_J.get(j) || {{ pnl:0, pnl_dev:0, pnl_26:0, tc:0, d_l:0, d_s:0, max_l:0, max_s:0, nt:0, tv:0 }};
  const kpis = [
    ['Ticker', sym + (D.delisted[j] ? ' (DEL)' : ''), `PIT Universe ID #${{j}}`, ''],
    ['5Y Net PnL ($1M Book)', fmtUsd(st.pnl), `Dev: ${{fmtUsd(st.pnl_dev)}} | 2026: ${{fmtUsd(st.pnl_26)}}`, clsSign(st.pnl)],
    ['Days Held (Long / Short)', `${{st.d_l}} L / ${{st.d_s}} S`, `Peak: +${{(st.max_l/100).toFixed(2)}}% / -${{(st.max_s/100).toFixed(2)}}%`, ''],
    ['Trades & Volume', `${{st.nt}} trades`, `Total Notional: $${{Math.round(st.tv).toLocaleString()}}`, ''],
    ['Total Exec Cost', '$' + Math.round(st.tc).toLocaleString(), `Spread + Impact + Ticket`, 'muted'],
  ];
  document.getElementById('stockKpis').innerHTML = kpis.map(([l,v,s,c]) =>
    `<div class="kpi"><div class="kl">${{l}}</div><div class="kv ${{c}}" style="font-size:16px">${{v}}</div><div class="ks">${{s}}</div></div>`
  ).join('');

  // Draw stock dual canvas (top = weight %, bottom = cumulative PnL $)
  const c = document.getElementById('stockCanvas');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 1200, H = 330;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const padL = 62, padR = 24, t1 = 18, h1 = 135, t2 = 178, h2 = 122;
  const gw = W - padL - padR;
  const mx = i => padL + (i / (N_DAYS - 1)) * gw;

  if (HOLD_IDX >= 0) {{
    const hx = mx(HOLD_IDX);
    ctx.fillStyle = 'rgba(245,158,11,0.07)';
    ctx.fillRect(hx, t1, padL + gw - hx, h1);
    ctx.fillRect(hx, t2, padL + gw - hx, h2);
    ctx.strokeStyle = 'rgba(245,158,11,0.6)'; ctx.setLineDash([4,4]);
    ctx.beginPath(); ctx.moveTo(hx, t1); ctx.lineTo(hx, t2 + h2); ctx.stroke();
    ctx.setLineDash([]);
  }}

  // Top panel: Weight %
  let wMax = 0.5;
  for (let i = 0; i < N_DAYS; i++) wMax = Math.max(wMax, Math.abs(wArr[i]) + 0.15);
  const my1 = v => t1 + h1 / 2 - (v / wMax) * (h1 / 2);
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, my1(0)); ctx.lineTo(padL + gw, my1(0)); ctx.stroke();
  ctx.fillStyle = '#94a3b8'; ctx.font = '10.5px ui-monospace, monospace'; ctx.textAlign = 'right';
  ctx.fillText('+' + wMax.toFixed(1) + '%', padL - 6, t1 + 10);
  ctx.fillText('0%', padL - 6, my1(0) + 4);
  ctx.fillText('-' + wMax.toFixed(1) + '%', padL - 6, t1 + h1);
  ctx.textAlign = 'left'; ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Position Weight (% of NAV): Green = Long, Red = Short, Dots = Trades ≥ 10bp', padL + 6, t1 + 12);

  for (let i = 0; i < N_DAYS; i++) {{
    if (wArr[i] === 0) continue;
    const x = mx(i), y0 = my1(0), y1 = my1(wArr[i]);
    ctx.fillStyle = wArr[i] > 0 ? 'rgba(34,197,94,0.65)' : 'rgba(244,63,94,0.65)';
    ctx.fillRect(x, Math.min(y0, y1), Math.max(1.2, gw / N_DAYS), Math.abs(y1 - y0));
  }}
  for (const tr of trades) {{
    const dw = tr.row[2];
    ctx.fillStyle = dw > 0 ? '#4ade80' : '#fb7185';
    ctx.beginPath(); ctx.arc(mx(tr.i), my1(tr.row[1] / 100), 3.2, 0, Math.PI * 2); ctx.fill();
  }}

  // Bottom panel: Cumulative PnL ($)
  let pMin = 0, pMax = 100;
  for (let i = 0; i < N_DAYS; i++) {{ if (cumPnl[i] < pMin) pMin = cumPnl[i]; if (cumPnl[i] > pMax) pMax = cumPnl[i]; }}
  const padP = Math.max(500, (pMax - pMin) * 0.12);
  pMin -= padP; pMax += padP;
  const my2 = v => t2 + h2 - ((v - pMin) / (pMax - pMin)) * h2;
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, my2(0)); ctx.lineTo(padL + gw, my2(0)); ctx.stroke();
  ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
  ctx.fillText(fmtUsdPlain(pMax), padL - 6, t2 + 10);
  ctx.fillText('$0', padL - 6, my2(0) + 4);
  ctx.fillText(fmtUsdPlain(pMin), padL - 6, t2 + h2);
  ctx.textAlign = 'left'; ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Cumulative Realized PnL Contribution ($ on $1M Book)', padL + 6, t2 + 12);

  ctx.strokeStyle = runPnl >= 0 ? '#38bdf8' : '#f43f5e'; ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i < N_DAYS; i++) {{
    const x = mx(i), y = my2(cumPnl[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();

  let lastYr = '';
  for (let i = 0; i < N_DAYS; i++) {{
    const yr = DAYS[i].ymd.slice(0, 4);
    if (yr !== lastYr) {{
      lastYr = yr;
      ctx.fillStyle = yr === '2026' ? '#f59e0b' : '#94a3b8';
      ctx.fillText(yr, mx(i) + 3, t2 + h2 + 15);
    }}
  }}

  c.onclick = ev => {{
    const r = c.getBoundingClientRect();
    const frac = (ev.clientX - r.left - padL) / Math.max(1, r.width - padL - padR);
    curDay = Math.max(0, Math.min(N_DAYS - 1, Math.round(frac * (N_DAYS - 1))));
    showTab('explorer', document.querySelectorAll('.tab')[1]);
  }};

  // Trades table
  document.getElementById('stockTradesBody').innerHTML = trades.length ? trades.slice().reverse().map(tr => {{
    const [jj, w, dw, mu, vol, ret, pnl, tc] = tr.row;
    const [act, acls] = tradeAction(w, dw);
    return `<tr class="clickable" onclick="curDay=${{tr.i}};showTab('explorer',document.querySelectorAll('.tab')[1])">
      <td class="mono">${{tr.ymd}}</td>
      <td><span class="badge ${{acls==='pos'?'b-long':acls==='neg'?'b-short':''}}">${{act}}</span></td>
      <td class="num muted">${{((w-dw)/100).toFixed(2)}}% → <b style="color:var(--txt)">${{(w/100).toFixed(2)}}%</b></td>
      <td class="num ${{clsSign(dw)}}">${{(dw>=0?'+':'')+(dw/100).toFixed(2)}}%</td>
      <td class="num">${{fmtUsdPlain(dw * 100)}}</td>
      <td class="num ${{clsSign(mu)}}">${{(mu/1000).toFixed(3)}}</td>
      <td class="num">${{(vol/10).toFixed(1)}}%</td>
      <td class="num muted">$${{(tc*10).toFixed(0)}}</td>
      <td class="num ${{clsSign(ret)}}">${{fmtPct(ret/100, 2)}}</td>
    </tr>`;
  }}).join('') : '<tr><td colspan="9" class="muted" style="text-align:center;padding:14px">No trades ≥ 10 bps recorded on this ticker.</td></tr>';
}}

// ==================== TAB 4: EXPOSURE & ATTRIBUTION ====================
function drawExpCanvas() {{
  const c = document.getElementById('expCanvas');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 1200, H = 340;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const padL = 56, padR = 24, t1 = 18, h1 = 140, t2 = 184, h2 = 126;
  const gw = W - padL - padR;
  const mx = i => padL + (i / (N_DAYS - 1)) * gw;

  if (HOLD_IDX >= 0) {{
    const hx = mx(HOLD_IDX);
    ctx.fillStyle = 'rgba(245,158,11,0.07)';
    ctx.fillRect(hx, t1, padL + gw - hx, h1);
    ctx.fillRect(hx, t2, padL + gw - hx, h2);
    ctx.strokeStyle = 'rgba(245,158,11,0.6)'; ctx.setLineDash([4,4]);
    ctx.beginPath(); ctx.moveTo(hx, t1); ctx.lineTo(hx, t2 + h2); ctx.stroke();
    ctx.setLineDash([]);
  }}

  // Top: Long Gross (+100%) and Short Gross (-100%)
  const my1 = v => t1 + h1 / 2 - (v / 1.1) * (h1 / 2);
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, my1(0)); ctx.lineTo(padL + gw, my1(0)); ctx.stroke();
  ctx.fillStyle = '#94a3b8'; ctx.font = '10.5px ui-monospace, monospace'; ctx.textAlign = 'right';
  ctx.fillText('+100%', padL - 6, my1(1.0) + 4);
  ctx.fillText('0%', padL - 6, my1(0) + 4);
  ctx.fillText('-100%', padL - 6, my1(-1.0) + 4);
  ctx.textAlign = 'left'; ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Daily Long Exposure (+) & Short Exposure (-)', padL + 6, t1 + 12);

  for (let i = 0; i < N_DAYS; i++) {{
    const x = mx(i), y0 = my1(0);
    ctx.fillStyle = 'rgba(34,197,94,0.55)';
    ctx.fillRect(x, my1(DAYS[i].lg), Math.max(1.2, gw/N_DAYS), y0 - my1(DAYS[i].lg));
    ctx.fillStyle = 'rgba(244,63,94,0.55)';
    ctx.fillRect(x, y0, Math.max(1.2, gw/N_DAYS), my1(-DAYS[i].sg) - y0);
  }}

  // Bottom: Rolling 60d Realized Beta (-0.4 to +0.5) & Daily Turnover
  const bMin = -0.35, bMax = 0.45;
  const my2 = v => t2 + h2 - ((Math.max(bMin, Math.min(bMax, v)) - bMin) / (bMax - bMin)) * h2;
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(padL, my2(0)); ctx.lineTo(padL + gw, my2(0)); ctx.stroke();
  ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
  ctx.fillText('+0.4', padL - 6, my2(0.4) + 4);
  ctx.fillText('0.0', padL - 6, my2(0) + 4);
  ctx.fillText('-0.3', padL - 6, my2(-0.3) + 4);
  ctx.textAlign = 'left'; ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Rolling 60d Realized Beta vs SPY (cyan) & Daily Turnover Spikes (amber)', padL + 6, t2 + 12);

  // Turnover bars (scaled 0..40% -> bottom 55% of panel)
  for (let i = 0; i < N_DAYS; i++) {{
    const h = Math.min(1.0, DAYS[i].to / 0.45) * h2 * 0.65;
    ctx.fillStyle = 'rgba(245,158,11,0.45)';
    ctx.fillRect(mx(i), t2 + h2 - h, Math.max(1.2, gw/N_DAYS), h);
  }}
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i < N_DAYS; i++) {{
    const x = mx(i), y = my2(ROLL_BETA[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();

  let lastYr = '';
  for (let i = 0; i < N_DAYS; i++) {{
    const yr = DAYS[i].ymd.slice(0, 4);
    if (yr !== lastYr) {{
      lastYr = yr;
      ctx.fillStyle = yr === '2026' ? '#f59e0b' : '#94a3b8';
      ctx.fillText(yr, mx(i) + 3, t2 + h2 + 15);
    }}
  }}
}}

let analyticsBuilt = false;
function renderAnalyticsTables() {{
  if (analyticsBuilt) return;
  analyticsBuilt = true;
  const byPnl = D.stock_stats.slice().sort((a,b) => b.pnl - a.pnl);
  const mkRow = s => `<tr class="clickable" onclick="jumpToStock(${{s.j}})">
    <td class="mono"><b>${{D.symbols[s.j]}}</b>${{D.delisted[s.j]?'<span class="badge b-del">DEL</span>':''}}</td>
    <td class="num ${{clsSign(s.pnl)}}">${{fmtUsd(s.pnl)}}</td>
    <td class="num ${{clsSign(s.pnl_dev)}}">${{fmtUsd(s.pnl_dev)}}</td>
    <td class="num ${{clsSign(s.pnl_26)}}">${{fmtUsd(s.pnl_26)}}</td>
    <td class="num muted">${{s.d_l}} / ${{s.d_s}}</td>
    <td class="num">${{s.nt}}</td>
    <td class="num muted">$${{Math.round(s.tc).toLocaleString()}}</td>
  </tr>`;
  document.getElementById('winnersBody').innerHTML = byPnl.slice(0, 25).map(mkRow).join('');
  document.getElementById('losersBody').innerHTML = byPnl.slice(-25).reverse().map(mkRow).join('');

  const dels = D.stock_stats.filter(s => D.delisted[s.j]).sort((a,b) => a.pnl - b.pnl);
  document.getElementById('delistedBody').innerHTML = dels.map(s => `<tr class="clickable" onclick="jumpToStock(${{s.j}})">
    <td class="mono"><b>${{D.symbols[s.j]}}</b><span class="badge b-del">DEL</span></td>
    <td class="num ${{clsSign(s.pnl)}}">${{fmtUsd(s.pnl)}}</td>
    <td class="num ${{clsSign(s.pnl_dev)}}">${{fmtUsd(s.pnl_dev)}}</td>
    <td class="num ${{clsSign(s.pnl_26)}}">${{fmtUsd(s.pnl_26)}}</td>
    <td class="num muted">${{s.d_l}} / ${{s.d_s}}</td>
    <td class="num">+${{(s.max_l/100).toFixed(2)}}% / -${{(s.max_s/100).toFixed(2)}}%</td>
    <td class="num">${{s.nt}}</td>
    <td class="num muted">$${{Math.round(s.tc).toLocaleString()}}</td>
  </tr>`).join('');
}}

window.addEventListener('resize', () => {{
  if (document.getElementById('tab-overview').classList.contains('active')) drawEqCanvas(-1);
  if (document.getElementById('tab-stock').classList.contains('active')) renderStock(curStockJ);
  if (document.getElementById('tab-analytics').classList.contains('active')) drawExpCanvas();
}});

// Initial render
drawEqCanvas(-1);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--dev-csv-dir", required=True)
    ap.add_argument("--h26-csv-dir", required=True)
    ap.add_argument("--v10-prefix", required=True)
    ap.add_argument("--chart-png", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.trace) as f:
        trace = json.load(f)
    sd = trace["seed"]

    curves = {}
    for k, fname in [
        ("spy", "spy_tr.csv"),
        ("mom_mn", "mom_12_1_mn.csv"),
        ("mom_pa", "mom_12_1_pa.csv"),
        ("vqm_mn", "vqm_sec_mn.csv"),
        ("vqm_pa", "vqm_sec_pa.csv"),
        ("ridge_mn", "ridge_1d_mn.csv"),
        ("ridge_pa", "ridge_1d_pa.csv"),
    ]:
        eq, rows = stitch_eq(os.path.join(args.dev_csv_dir, fname), os.path.join(args.h26_csv_dir, fname))
        curves[k] = eq
        if k == "spy":
            tb = []
            c = 100.0
            for r in rows:
                c *= 1.0 + r["rf"]
                tb.append(round(c, 3))
            curves["tbill"] = tb

    for tag in ["daily_only", "pa_daily", "pa_full5m"]:
        eq, _ = stitch_eq(
            f"{args.v10_prefix}_dev.{tag}_s{sd}.csv",
            f"{args.v10_prefix}_2026.{tag}_s{sd}.csv",
        )
        curves[tag] = eq

    chart_b64 = ""
    if args.chart_png and os.path.exists(args.chart_png):
        with open(args.chart_png, "rb") as f:
            chart_b64 = base64.b64encode(f.read()).decode("ascii")

    extra_flags = " --pers-warmup 80 --intraday-surp-only --use-beta15m-qp --active-h-norm --liq-atten" if "v13" in trace["run"] else ""
    repro_cmd = (
        f"# 1. Replay frozen {trace['run']} checkpoints (zero retraining, ~90s on GPU) & dump exact daily holdings/trades JSON\n"
        f"./torch-env.sh ./target/release/trading_bot_0 ntp-mtp \\\n"
        f"  --run {trace['run']}{extra_flags} \\\n"
        f"  --years 2022,2023,2024,2025,2026 --unlock-2026 \\\n"
        f"  --seeds {sd} --eval-only --dump-portfolio-json {args.trace}\n\n"
        "# 2. Rebuild self-contained interactive HTML viewer (zero external dependencies)\n"
        f"python3 scripts/build_portfolio_viewer.py \\\n"
        f"  --trace {args.trace} --dev-csv-dir {args.dev_csv_dir} \\\n"
        f"  --h26-csv-dir {args.h26_csv_dir} --v10-prefix {args.v10_prefix} \\\n"
        f"  --chart-png {args.chart_png} --out {args.out}"
    )

    html = build_html(trace, curves, chart_b64, repro_cmd)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(html)
    print(f"Built self-contained interactive viewer ({len(html)/1e6:.2f} MB) -> {args.out}")


if __name__ == "__main__":
    main()
