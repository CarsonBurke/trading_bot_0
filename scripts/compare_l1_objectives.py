#!/usr/bin/env python3
"""Paired comparison of `ntp-mtp` arms that differ only in their L1 objective.

Accuracy: per-horizon out-of-sample cross-sectional IC of the L2 `Full5mRisk` mean forecast
(`ic_daily_Full5mRisk_seed_<s>.csv` in every `training/ntp_mtp_runs/<run>_<year>/`), pooled over
eval days, with Newey-West SEs (lag = horizon, since daily ICs of h-day targets overlap).
Net: `eval_truth` daily `Full5m 5mRisk` returns (`<output>.full5m_5mrisk_s<seed>.csv`), excess Sharpe
at 1x/2x/3x costs, and a paired NW t-stat (lag 10) on the daily net-return difference vs the reference.

Usage: compare_l1_objectives.py --ref sj_ntp_s606 --runs sj_span_s606,sj_both_s606 --seeds 606
       [--years 2022,2023,2024,2025] [--runs-dir training/ntp_mtp_runs] [--csv-dir scratch/span_jepa]
"""
import argparse
import csv
import math
from pathlib import Path

HORIZONS = [("5d", 5), ("20d", 20), ("60d", 60), ("120d", 120)]


def nw_mean_se(x, lag):
    n = len(x)
    m = sum(x) / n
    d = [v - m for v in x]
    var = sum(v * v for v in d) / n
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        var += 2.0 * w * sum(d[i] * d[i - k] for i in range(k, n)) / n
    return m, math.sqrt(max(var, 0.0) / n)


def read_ic(runs_dir, run, years, seed):
    rows = {}
    for yr in years:
        p = Path(runs_dir) / f"{run}_{yr}" / f"ic_daily_Full5mRisk_seed_{seed}.csv"
        with open(p) as f:
            for r in csv.DictReader(f):
                rows[int(r["day"])] = r
    return rows


def read_truth(csv_dir, run, seed):
    p = Path(csv_dir) / f"{run}.full5m_5mrisk_s{seed}.csv"
    with open(p) as f:
        return {int(r["ts_ms"]): r for r in csv.DictReader(f)}


def exsh(rows, col):
    ex = [float(r[col]) - float(r["rf"]) for r in rows]
    m = sum(ex) / len(ex)
    sd = math.sqrt(sum((v - m) ** 2 for v in ex) / (len(ex) - 1))
    return m / sd * math.sqrt(252.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--years", default="2022,2023,2024,2025")
    ap.add_argument("--runs-dir", default="training/ntp_mtp_runs")
    ap.add_argument("--csv-dir", default="scratch/span_jepa")
    a = ap.parse_args()
    years = a.years.split(",")
    seeds = a.seeds.split(",")
    arms = [a.ref] + a.runs.split(",")

    print(f"## Accuracy: pooled L2 Full5mRisk CS-IC (Pearson / rank), seeds {a.seeds}, NW lag = h")
    hdr = "| arm | " + " | ".join(f"IC {h} | rIC {h}" for h, _ in HORIZONS) + " | mean IC |"
    print(hdr)
    print("|" + "---|" * (2 + 2 * len(HORIZONS)))
    ic = {arm: {s: read_ic(a.runs_dir, arm, years, s) for s in seeds} for arm in arms}
    for arm in arms:
        cells, means = [], []
        for h, lag in HORIZONS:
            for key in ("ic", "ric"):
                series = []
                for s in seeds:
                    vals = [float(r[f"{key}_{h}"]) for r in ic[arm][s].values() if r[f"{key}_{h}"] != ""]
                    series.append(vals)
                # Seed-mean per day (seeds share days); IC days are identical across seeds.
                n = min(len(v) for v in series)
                avg = [sum(v[i] for v in series) / len(series) for i in range(n)]
                m, se = nw_mean_se(avg, lag)
                cells.append(f"{m:+.4f} ± {se:.4f}")
                if key == "ic":
                    means.append(m)
        print(f"| {arm} | " + " | ".join(cells) + f" | {sum(means) / len(means):+.4f} |")

    print("\n## Paired IC difference vs reference (arm − ref), seed-averaged per day")
    print("| arm | " + " | ".join(f"dIC {h} (t)" for h, _ in HORIZONS) + " |")
    print("|" + "---|" * (1 + len(HORIZONS)))
    for arm in arms[1:]:
        cells = []
        for h, lag in HORIZONS:
            diffs = []
            days = sorted(set.intersection(*[set(ic[x][s].keys()) for x in (arm, a.ref) for s in seeds]))
            for d in days:
                v = []
                for s in seeds:
                    x, y = ic[arm][s][d][f"ic_{h}"], ic[a.ref][s][d][f"ic_{h}"]
                    if x != "" and y != "":
                        v.append(float(x) - float(y))
                if len(v) == len(seeds):
                    diffs.append(sum(v) / len(v))
            m, se = nw_mean_se(diffs, lag)
            cells.append(f"{m:+.4f} ({m / se if se > 0 else 0.0:+.2f})")
        print(f"| {arm} | " + " | ".join(cells) + " |")

    print("\n## Net: eval_truth Full5m 5mRisk (per seed, recomputed from daily CSV)")
    print("| arm | seed | ExSh 1x | 2x | 3x | TO/d | paired net diff 1x %/yr (NW t) | 3x %/yr (NW t) |")
    print("|---|---|---|---|---|---|---|---|")
    tr = {arm: {s: read_truth(a.csv_dir, arm, s) for s in seeds} for arm in arms}
    for arm in arms:
        for s in seeds:
            rows = [tr[arm][s][k] for k in sorted(tr[arm][s])]
            to = sum(float(r["turnover"]) for r in rows) / len(rows)
            paired = ""
            if arm != a.ref:
                ks = sorted(set(tr[arm][s]) & set(tr[a.ref][s]))
                out = []
                for col in ("r_net_1x", "r_net_3x"):
                    d = [float(tr[arm][s][k][col]) - float(tr[a.ref][s][k][col]) for k in ks]
                    m, se = nw_mean_se(d, 10)
                    out.append(f"{m * 252 * 100:+.2f} ({m / se if se > 0 else 0.0:+.2f})")
                paired = " | ".join(out)
            else:
                paired = "ref | ref"
            print(
                f"| {arm} | {s} | {exsh(rows, 'r_net_1x'):+.3f} | {exsh(rows, 'r_net_2x'):+.3f} | "
                f"{exsh(rows, 'r_net_3x'):+.3f} | {to:.3f} | {paired} |"
            )
    if len(seeds) > 1:
        print("\n## Seed-mean paired daily net difference vs reference")
        for arm in arms[1:]:
            ks = sorted(set.intersection(*[set(tr[x][s]) for x in (arm, a.ref) for s in seeds]))
            for col in ("r_net_1x", "r_net_2x", "r_net_3x"):
                d = [
                    sum(float(tr[arm][s][k][col]) - float(tr[a.ref][s][k][col]) for s in seeds) / len(seeds)
                    for k in ks
                ]
                m, se = nw_mean_se(d, 10)
                print(f"  {arm} {col}: {m * 252 * 100:+.2f}%/yr (NW t={m / se if se > 0 else 0.0:+.2f})")


if __name__ == "__main__":
    main()
