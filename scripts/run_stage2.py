"""
Stage 2 runner: global LightGBM, 16 per-lead-time models.

Trains on dev slice, scores at both default backtest origins, appends mean
score to results.csv.  Stops with an alarm if score < 0.49 (SPEC hard rule 5).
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
from models.lgbm_stage2 import lgbm_stage2, feature_importances_avg, LGB_PARAMS, TRAIN_DAYS

RESULTS_CSV = ROOT / "results.csv"
LEAKAGE_ALARM = 0.49


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def make_capturing_model_fn(store: dict, origin: pd.Timestamp):
    """
    Wrap lgbm_stage2 so that when called for `origin`, it saves
    the trained LightGBM models into `store['models']`.
    """
    import lightgbm as lgb

    def model_fn(cutoff, horizon_dates, dev=True):
        if pd.Timestamp(cutoff) == origin:
            # Intercept .fit calls to collect models
            saved: list = []
            _orig_fit = lgb.LGBMRegressor.fit

            def _patched(self, X, y, **kw):
                _orig_fit(self, X, y, **kw)
                saved.append(self)
                return self

            lgb.LGBMRegressor.fit = _patched
            try:
                preds = lgbm_stage2(cutoff, horizon_dates, dev=dev)
            finally:
                lgb.LGBMRegressor.fit = _orig_fit

            store["models"] = saved
            return preds
        return lgbm_stage2(cutoff, horizon_dates, dev=dev)

    return model_fn


def run():
    today   = date.today().isoformat()
    ghash   = git_hash()
    origins = DEFAULT_ORIGINS

    print("=" * 64)
    print("  STAGE 2 — LightGBM (16 per-lead-time models)")
    print("=" * 64)
    print(f"  n_estimators={LGB_PARAMS['n_estimators']}  "
          f"num_leaves={LGB_PARAMS['num_leaves']}  "
          f"lr={LGB_PARAMS['learning_rate']}")
    print(f"  Training window: last {TRAIN_DAYS} days")
    print()

    origin_results: list[dict] = []
    model_store: dict = {}

    t_wall_start = time.time()

    for i, origin in enumerate(origins):
        print(f"─── origin {origin.date()} ──────────────────────────────────────")
        t0 = time.time()

        # Capture models from the first origin only (to report importances)
        if i == 0:
            fn = make_capturing_model_fn(model_store, origin)
        else:
            fn = lgbm_stage2

        result_df = backtest(fn, origins=[origin], dev=True)
        elapsed = time.time() - t0

        for _, row in result_df.iterrows():
            score = float(row["nwrmsle"])
            n     = int(row["n_rows"])
            print(f"  NWRMSLE = {score:.5f}   n_rows = {n:,}   elapsed = {elapsed:.1f}s")

            # SPEC hard rule 5 — leakage alarm
            if score < LEAKAGE_ALARM:
                print()
                print("!" * 64)
                print("  ALARM — SPEC hard rule 5 TRIGGERED")
                print(f"  score = {score:.5f} < {LEAKAGE_ALARM}  (leakage threshold)")
                print("  Stopping immediately.  Do NOT proceed.  Investigate leak.")
                print("!" * 64)
                sys.exit(1)

            origin_results.append({
                "origin": origin,
                "score": score,
                "elapsed": elapsed,
                "n_rows": n,
            })

    t_wall_total = time.time() - t_wall_start

    # ── summary table ─────────────────────────────────────────────────────────
    scores = [r["score"] for r in origin_results]
    mean_score = float(np.mean(scores))
    stage1_seasonal_naive = 0.709170   # from results.csv

    print()
    print("=" * 64)
    print("  STAGE 2 RESULTS")
    print("=" * 64)
    print(f"  {'Origin':<14}  {'NWRMSLE':>10}  {'Δ vs seasonal-naive':>20}")
    print(f"  {'-'*14}  {'-'*10}  {'-'*20}")
    for r in origin_results:
        delta = r["score"] - stage1_seasonal_naive
        print(f"  {str(r['origin'].date()):<14}  {r['score']:>10.5f}  "
              f"{delta:>+.5f}")
    print(f"  {'Mean':<14}  {mean_score:>10.5f}")
    print()
    print(f"  Total wall-clock: {t_wall_total:.1f}s")
    print()

    # ── feature importances (from first origin's models) ──────────────────────
    saved_models = model_store.get("models", [])
    if saved_models:
        fi = feature_importances_avg(saved_models)
        total = fi.sum()
        print("  Feature importances (avg gain across 16 models):")
        print(f"  {'Feature':<14}  {'Avg gain':>10}  {'%':>6}")
        print(f"  {'-'*14}  {'-'*10}  {'-'*6}")
        for feat, gain in fi.items():
            pct = 100.0 * gain / total if total > 0 else 0.0
            print(f"  {feat:<14}  {gain:>10.1f}  {pct:>5.1f}%")
        print()
    else:
        print("  (Feature importances not captured)")
        print()

    # ── append to results.csv ─────────────────────────────────────────────────
    description = "Stage 2 LightGBM 16-model (lags 1/7/14/28, dow, onpromo)"
    with open(RESULTS_CSV, "a", newline="") as f:
        csv.writer(f).writerow([today, ghash, description, f"{mean_score:.6f}"])
    print(f"  Appended to results.csv: {mean_score:.6f}")
    print("  Done.")


if __name__ == "__main__":
    run()
