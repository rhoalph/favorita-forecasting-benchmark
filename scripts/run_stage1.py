"""
Stage 1 baseline runner.

Runs zero_forecast, moving_average_56d, and seasonal_naive_8w through
the backtest driver at both default origins. Appends one row per baseline
(mean score across origins) to results.csv. Enforces SPEC hard rule 5:
any score < 0.55 is treated as an alarm — execution stops with a loud flag.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from eval.backtest import backtest, DEFAULT_ORIGINS
from models.baselines import zero_forecast, moving_average_56d, seasonal_naive_8w

RESULTS_CSV = ROOT / "results.csv"
ALARM_THRESHOLD = 0.55

BASELINES = [
    ("zero_forecast",        zero_forecast,       "Stage 1 zero forecast (sanity floor)"),
    ("moving_average_56d",   moving_average_56d,  "Stage 1 moving average 56d"),
    ("seasonal_naive_8w",    seasonal_naive_8w,   "Stage 1 seasonal naive same-weekday 8w"),
]


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def run_all():
    origins = DEFAULT_ORIGINS
    today = date.today().isoformat()
    ghash = git_hash()

    summary_rows = []  # (name, origin, score, elapsed)

    for name, fn, description in BASELINES:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        t0 = time.time()
        results = backtest(fn, origins=origins, dev=True)
        elapsed = time.time() - t0

        for _, row in results.iterrows():
            score = row["nwrmsle"]
            n = row["n_rows"]
            print(f"  origin={row['origin'].date()}  NWRMSLE={score:.5f}  n={n:,}  "
                  f"elapsed={elapsed:.1f}s")
            summary_rows.append((name, row["origin"], score, elapsed))

            # SPEC hard rule 5 — alarm
            if score < ALARM_THRESHOLD:
                print()
                print("!" * 60)
                print(f"  ALARM — SPEC hard rule 5 triggered")
                print(f"  score={score:.5f} < {ALARM_THRESHOLD} for {name}")
                print(f"  origin={row['origin'].date()}")
                print(f"  This is anomalously good. Stopping. Do not proceed.")
                print("!" * 60)
                sys.exit(1)

    # ── per-origin comparison table ───────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  STAGE 1 RESULTS")
    print(f"{'='*60}")
    print(f"  {'Baseline':<24}  {'2017-07-05':>12}  {'2017-07-26':>12}  {'Mean':>8}  {'Time':>6}")
    print(f"  {'-'*24}  {'-'*12}  {'-'*12}  {'-'*8}  {'-'*6}")

    baseline_means = {}
    for name, _, description in BASELINES:
        rows_for = [(o, s, e) for n2, o, s, e in summary_rows if n2 == name]
        scores = [s for _, s, _ in rows_for]
        elapsed = rows_for[0][2] if rows_for else 0  # total elapsed (both origins)
        mean_score = sum(scores) / len(scores) if scores else float("nan")
        baseline_means[name] = mean_score

        score_strs = [f"{s:.5f}" for _, s, _ in sorted(rows_for, key=lambda x: x[0])]
        while len(score_strs) < 2:
            score_strs.append("  n/a  ")
        print(f"  {name:<24}  {score_strs[0]:>12}  {score_strs[1]:>12}  "
              f"{mean_score:>8.5f}  {elapsed:>5.1f}s")

    # ── append to results.csv ─────────────────────────────────────────────────
    print(f"\nAppending {len(BASELINES)} rows to results.csv ...")
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        for name, _, description in BASELINES:
            mean = baseline_means[name]
            writer.writerow([today, ghash, description, f"{mean:.6f}"])
    print("Done.")

    return summary_rows, baseline_means


if __name__ == "__main__":
    run_all()
