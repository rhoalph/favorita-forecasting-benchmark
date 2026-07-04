"""
Stage 3 runner — runs whatever family is currently in models/lgbm_stage3.py.

Trains on dev slice, scores both default origins, checks leakage alarm,
appends mean score to results.csv.  Imports STAGE_DESCRIPTION from the model
so each family commit self-documents its results.csv entry.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from eval.backtest import backtest, DEFAULT_ORIGINS
from models.lgbm_stage3 import (
    lgbm_stage3,
    feature_importances_avg,
    LGB_PARAMS,
    TRAIN_DAYS,
    FEATURE_NAMES,
    STAGE_DESCRIPTION,
)

RESULTS_CSV   = ROOT / "results.csv"
LEAKAGE_ALARM = 0.49


def _prev_best() -> float:
    """Read the last numeric score from results.csv as the comparison baseline."""
    try:
        rows = RESULTS_CSV.read_text().splitlines()
        if len(rows) > 1:
            return float(rows[-1].split(",")[-1].strip('"'))
    except Exception:
        pass
    return 0.591045  # fallback: Stage 2 score


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def make_capturing_fn(store: dict, capture_origin: pd.Timestamp):
    """Wrap lgbm_stage3 to collect trained models for the given origin."""
    import lightgbm as lgb

    def model_fn(cutoff, horizon_dates, dev=True):
        if pd.Timestamp(cutoff) == capture_origin:
            saved: list = []
            _orig_fit = lgb.LGBMRegressor.fit

            def _patched(self, X, y, **kw):
                _orig_fit(self, X, y, **kw)
                saved.append(self)
                return self

            lgb.LGBMRegressor.fit = _patched
            try:
                preds = lgbm_stage3(cutoff, horizon_dates, dev=dev)
            finally:
                lgb.LGBMRegressor.fit = _orig_fit

            store["models"] = saved
            return preds

        return lgbm_stage3(cutoff, horizon_dates, dev=dev)

    return model_fn


def run():
    today  = date.today().isoformat()
    ghash  = git_hash()

    print("=" * 68)
    print(f"  STAGE 3 — {STAGE_DESCRIPTION}")
    print("=" * 68)
    print(f"  n_estimators={LGB_PARAMS['n_estimators']}  "
          f"num_leaves={LGB_PARAMS['num_leaves']}  "
          f"lr={LGB_PARAMS['learning_rate']}")
    print(f"  Features ({len(FEATURE_NAMES)}): {', '.join(FEATURE_NAMES)}")
    print(f"  Training window: last {TRAIN_DAYS} days")
    print()

    origin_results: list[dict] = []
    model_store: dict = {}
    t_wall_start = time.time()

    for i, origin in enumerate(DEFAULT_ORIGINS):
        print(f"─── origin {origin.date()} ─────────────────────────────────────────")
        t0 = time.time()

        fn = make_capturing_fn(model_store, origin) if i == 0 else lgbm_stage3

        result_df = backtest(fn, origins=[origin], dev=True)
        elapsed   = time.time() - t0

        for _, row in result_df.iterrows():
            score = float(row["nwrmsle"])
            n     = int(row["n_rows"])
            print(f"  NWRMSLE = {score:.5f}   n_rows = {n:,}   elapsed = {elapsed:.1f}s")

            if score < LEAKAGE_ALARM:
                print()
                print("!" * 68)
                print("  ALARM — SPEC hard rule 5 TRIGGERED")
                print(f"  score = {score:.5f} < {LEAKAGE_ALARM}  (leakage threshold)")
                print("  Stopping. Investigate before proceeding.")
                print("!" * 68)
                sys.exit(1)

            origin_results.append({
                "origin": origin, "score": score,
                "elapsed": elapsed, "n_rows": n,
            })

    t_wall_total = time.time() - t_wall_start

    # ── summary ───────────────────────────────────────────────────────────────
    scores     = [r["score"] for r in origin_results]
    mean_score = float(np.mean(scores))
    prev_best  = _prev_best()   # last entry in results.csv at run start
    delta      = mean_score - prev_best

    print()
    print("=" * 68)
    print("  RESULTS")
    print("=" * 68)
    print(f"  {'Origin':<14}  {'NWRMSLE':>10}  {'Δ vs prev':>12}")
    print(f"  {'-'*14}  {'-'*10}  {'-'*12}")
    for r in origin_results:
        print(f"  {str(r['origin'].date()):<14}  {r['score']:>10.5f}  {r['score'] - prev_best:>+.5f}")
    print(f"  {'Mean':<14}  {mean_score:>10.5f}  {delta:>+.5f}")
    print()
    print(f"  Total wall-clock: {t_wall_total:.1f}s")
    print()

    # ── large-jump guard (SPEC) ───────────────────────────────────────────────
    if delta < -0.03:
        print("!" * 68)
        print(f"  LARGE JUMP ALERT: improved by {-delta:.5f} in one step (> 0.03).")
        print("  Review for possible leakage before building further.")
        print("!" * 68)
        print()

    # ── feature importances ───────────────────────────────────────────────────
    saved_models = model_store.get("models", [])
    if saved_models:
        fi    = feature_importances_avg(saved_models)
        total = fi.sum()
        print(f"  Feature importances (avg gain, {len(saved_models)} models from origin-1):")
        print(f"  {'Feature':<16}  {'Avg gain':>10}  {'%':>6}")
        print(f"  {'-'*16}  {'-'*10}  {'-'*6}")
        for feat, gain in fi.items():
            pct = 100.0 * gain / total if total > 0 else 0.0
            print(f"  {feat:<16}  {gain:>10.1f}  {pct:>5.1f}%")
        print()

    # ── append to results.csv ─────────────────────────────────────────────────
    with open(RESULTS_CSV, "a", newline="") as f:
        csv.writer(f).writerow([today, ghash, STAGE_DESCRIPTION, f"{mean_score:.6f}"])
    print(f"  Appended to results.csv: {mean_score:.6f}")
    print("  Done.")


if __name__ == "__main__":
    run()
