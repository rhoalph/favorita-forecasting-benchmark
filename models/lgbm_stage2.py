"""
Stage 2: 16 per-lead-time LightGBM models.

Features (6 total):
  lag1, lag7, lag14, lag28  — sales at origin minus k days, strictly before cutoff
  dow                       — day-of-week of the prediction date
  onpromotion               — competition-supplied flag at the prediction date
    EXCEPTION: test.csv provides onpromotion for the 16-day forecast window
    (same allow_future=True exception documented in dataguard/__init__.py).
    test.csv onpromotion is all-null in the downloaded dataset → always 0 at inference.
    Training uses the actual onpromotion values from train.csv (before cutoff).

Target:  log1p(unit_sales), negatives clipped to 0 before transform.
Weights: 1.25 for perishable items, 1.0 otherwise.

Per-lead-time lag convention
────────────────────────────
For model predicting horizon day h (h = 1..16, prediction date = origin + h − 1):
  lag-k feature = sales at (origin − k)  [always strictly before origin = cutoff]
In the training matrix for a target at date t:
  origin_train = t − (h − 1)
  lag-k        = sales[t − (h + k − 1)]
This ensures training and inference use the same feature definition with no leakage.

Dense training approach
───────────────────────
Training rows are ALL (pair, target_date) combinations (including zero-sales days).
This avoids the sparse-training bias where the model never sees y=0, which would
cause systematic over-prediction for zero-history and intermittent-demand items.

A compact pivot matrix covers only the last HISTORY_WINDOW days so the full-grid
training is fast despite the large number of scoring pairs.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

from dataguard import load, load_items

PROMO_NA_CODE: float = 2.0   # pre-2014 untracked — mirrors Stage 3 convention

LAGS: list[int] = [1, 7, 14, 28]
HORIZON: int = 16
TRAIN_DAYS: int = 56   # target-date window (weeks of training examples per model)

# Pivot covers TRAIN_DAYS target dates + enough history for lag28 + model h=16
# = TRAIN_DAYS + (max_lag + HORIZON - 1) = 56 + 43 = 99.  Round to 100.
_HISTORY_PAD: int = max(LAGS) + HORIZON - 1   # 43

LGB_PARAMS: dict = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "n_jobs": -1,
}

FEATURE_NAMES: list[str] = [f"lag{k}" for k in LAGS] + ["dow", "onpromotion"]


def lgbm_stage2(
    cutoff: pd.Timestamp,
    horizon_dates: pd.DatetimeIndex,
    dev: bool = True,
) -> pd.DataFrame:
    """
    Train 16 per-lead-time LightGBM models and return predictions.

    Compatible with eval.backtest.backtest(model_fn, ...) signature:
      returns DataFrame[store_nbr, item_nbr, date, unit_sales_pred].
    """
    cutoff = pd.Timestamp(cutoff)

    # ── 1. load data ──────────────────────────────────────────────────────────
    train_df = load("train", cutoff=cutoff, dev=dev)
    items_df  = load_items(dev=dev)
    # test table: allow_future=True is the documented onpromotion exception.
    # test.csv onpromotion is all-null in the competition download → 0 at inference.
    test_df   = load("test", dev=dev, allow_future=True)

    perishable_items: set = set(
        items_df.loc[items_df["perishable"] == 1, "item_nbr"]
    )

    scoring_pairs = (
        test_df[["store_nbr", "item_nbr"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    n_pairs = len(scoring_pairs)
    pair_mi = pd.MultiIndex.from_frame(scoring_pairs)

    # ── 2. build compact pivot matrices ──────────────────────────────────────
    # Cover TRAIN_DAYS target-date positions plus lag/horizon padding.
    history_days = TRAIN_DAYS + _HISTORY_PAD  # e.g. 56 + 43 = 99
    pivot_start  = cutoff - pd.Timedelta(days=history_days)
    pivot_dates  = pd.date_range(pivot_start, cutoff - pd.Timedelta(days=1), freq="D")
    n_dates      = len(pivot_dates)   # ≈ 99 dates

    train_df = train_df.copy()
    train_df["unit_sales"] = train_df["unit_sales"].clip(lower=0.0)
    train_df["onpromo_f"] = (
        train_df["onpromotion"]
        .map({True: 1.0, False: 0.0})
        .fillna(PROMO_NA_CODE)   # pre-2014 untracked rows → 2.0, not 0.0
        .astype("float32")
    )

    # Filter train to the pivot window and merge to scoring pairs only
    train_win = train_df[train_df["date"] >= pivot_start].merge(
        scoring_pairs, on=["store_nbr", "item_nbr"]
    )

    def _pivot(col: str) -> np.ndarray:
        """Return (n_pairs, n_dates) float32 array; missing cells → 0."""
        agg = "sum" if col == "unit_sales" else "max"
        wide = (
            train_win.pivot_table(
                index=["store_nbr", "item_nbr"],
                columns="date",
                values=col,
                aggfunc=agg,
            )
            .reindex(index=pair_mi, columns=pivot_dates, fill_value=0.0)
            .fillna(0.0)
            .astype("float32")
        )
        return wide.values   # (n_pairs, n_dates)

    sales_mat = _pivot("unit_sales")   # (n_pairs, n_dates)  ← zeros included
    promo_mat = _pivot("onpromo_f")

    # Per-pair sample weights
    pair_weights = np.array(
        [
            1.25 if item in perishable_items else 1.0
            for _, item in scoring_pairs.itertuples(index=False)
        ],
        dtype="float32",
    )

    # ── 3. train 16 per-lead-time models ──────────────────────────────────────
    # For model h predicting horizon day h (date = origin + h − 1):
    #   lag-k feature = sales[origin − k] = sales[t − (h + k − 1)]
    #   where t = target date index in pivot.
    # Valid target-date range: t ≥ h+27 (for lag28 to exist in pivot)
    #                          t ≤ n_dates − 1 (last available date)
    # We also restrict to the last TRAIN_DAYS target dates (rolling window).
    models: list[lgb.LGBMRegressor | None] = []

    for h in range(1, HORIZON + 1):
        t_start = max(h + 27, n_dates - TRAIN_DAYS)
        t_end   = n_dates
        t_idx   = np.arange(t_start, t_end)
        n_valid = len(t_idx)

        if n_valid < 2:
            models.append(None)
            continue

        # ── targets ──────────────────────────────────────────────────────
        # Shape (n_pairs, n_valid), flattened row-major
        y = np.log1p(sales_mat[:, t_idx]).flatten()   # (n_pairs * n_valid,)

        # ── lag features (origin-relative) ───────────────────────────────
        lag1  = sales_mat[:, t_idx - h       ].flatten()
        lag7  = sales_mat[:, t_idx - (h +  6)].flatten()
        lag14 = sales_mat[:, t_idx - (h + 13)].flatten()
        lag28 = sales_mat[:, t_idx - (h + 27)].flatten()

        # ── DoW of target date (same for every pair on the same date) ─────
        target_dows = pivot_dates[t_idx].dayofweek.values.astype("float32")
        dow = np.tile(target_dows, n_pairs)   # (n_pairs * n_valid,)

        # ── onpromotion at target date ────────────────────────────────────
        onpromo = promo_mat[:, t_idx].flatten()

        # ── sample weights (per-pair, broadcast over dates) ───────────────
        w = np.repeat(pair_weights, n_valid)

        X = np.column_stack([lag1, lag7, lag14, lag28, dow, onpromo])

        clf = lgb.LGBMRegressor(**LGB_PARAMS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X, y, sample_weight=w, feature_name=FEATURE_NAMES)
        models.append(clf)

    # ── 4. inference ──────────────────────────────────────────────────────────
    # Lag features at origin = cutoff:
    #   lag-k = sales[cutoff − k] = sales_mat[:, n_dates − k]
    lag_base = np.column_stack([
        sales_mat[:, n_dates - 1 ],   # lag1  (cutoff − 1)
        sales_mat[:, n_dates - 7 ],   # lag7
        sales_mat[:, n_dates - 14],   # lag14
        sales_mat[:, n_dates - 28],   # lag28
    ])  # (n_pairs, 4)

    # Onpromotion for horizon dates from test.csv (documented exception).
    test_promo_lookup: dict = (
        test_df.set_index(["store_nbr", "item_nbr", "date"])["onpromotion"]
        .map({True: 1.0, False: 0.0})
        .fillna(PROMO_NA_CODE)   # untracked in test → 2.0, consistent with Stage 3
        .to_dict()
    )

    pairs_list = list(scoring_pairs.itertuples(index=False, name=None))

    pred_chunks: list[pd.DataFrame] = []
    for h, clf in enumerate(models, start=1):
        d = horizon_dates[h - 1]
        dow_val = float(d.dayofweek)

        onpromo_inf = np.array(
            [float(test_promo_lookup.get((s, i, d), 0.0)) for s, i in pairs_list],
            dtype="float32",
        )
        X_inf = np.column_stack([
            lag_base,
            np.full(n_pairs, dow_val, dtype="float32"),
            onpromo_inf,
        ])

        if clf is None:
            preds = np.zeros(n_pairs, dtype="float32")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                preds = np.maximum(
                    np.expm1(clf.predict(X_inf)), 0.0
                ).astype("float32")

        chunk = pd.DataFrame({
            "store_nbr":       [s for s, _ in pairs_list],
            "item_nbr":        [i for _, i in pairs_list],
            "date":            d,
            "unit_sales_pred": preds,
        })
        pred_chunks.append(chunk)

    return pd.concat(pred_chunks, ignore_index=True)


def feature_importances_avg(models: list) -> pd.Series:
    """Average gain importance across all trained models."""
    valid = [m for m in models if m is not None]
    if not valid:
        return pd.Series(dtype=float)
    fi_stack = np.vstack(
        [m.booster_.feature_importance(importance_type="gain") for m in valid]
    )
    return pd.Series(fi_stack.mean(axis=0), index=FEATURE_NAMES).sort_values(
        ascending=False
    )
