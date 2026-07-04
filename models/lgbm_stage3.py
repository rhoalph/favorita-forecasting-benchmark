"""
Stage 3 — Family 1: Extended lags + onpromotion encoding fix.

Extended lag set: [1, 7, 14, 21, 28, 35, 42, 49, 56]
  Adds lag21 (3 weeks) and same-weekday lags 35–56 (5–8 weeks back).

Onpromotion encoding fix (SPEC Stage 3 requirement):
  - train NA (pre-2014, promo tracking not yet started) → PROMO_NA_CODE (2.0),
    distinct from False (0.0); LightGBM can learn the untracked regime separately.
  - Backtest inference uses dataguard EXCEPTION 3: train future promo for
    horizon dates, closing the train/test promo asymmetry documented in v1.1.

History window: 127 days (up from 99) to accommodate lag56 + HORIZON.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

from dataguard import load, load_items

# ── Family 1: Extended lags ───────────────────────────────────────────────────
FAMILY: str = "F1-lags"
STAGE_DESCRIPTION: str = (
    "Stage 3-F1 lags(1,7,14,21,28,35,42,49,56) promo-NA-untracked dataguard-v1.1"
)

LAGS: list[int] = [1, 7, 14, 21, 28, 35, 42, 49, 56]
HORIZON: int = 16
TRAIN_DAYS: int = 56

# History pad: max_lag + HORIZON − 1 = 56 + 15 = 71  →  n_dates = 127
_HISTORY_PAD: int = max(LAGS) + HORIZON - 1   # 71

# onpromotion three-state encoding
PROMO_NA_CODE: float = 2.0   # "untracked" — pre-2014, distinct from False(0) / True(1)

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


def _promo_float(col: pd.Series) -> np.ndarray:
    """Encode boolean/NA onpromotion: True→1.0, False→0.0, NA→PROMO_NA_CODE."""
    not_na = col.notna().values
    vals   = col.fillna(False).astype(bool).values
    result = np.full(len(col), PROMO_NA_CODE, dtype="float32")
    result[not_na & vals]  = 1.0
    result[not_na & ~vals] = 0.0
    return result


def lgbm_stage3(
    cutoff: pd.Timestamp,
    horizon_dates: pd.DatetimeIndex,
    dev: bool = True,
) -> pd.DataFrame:
    """
    Train 16 per-lead-time LightGBM models and return predictions.

    Compatible with eval.backtest.backtest() signature:
      returns DataFrame[store_nbr, item_nbr, date, unit_sales_pred].
    """
    cutoff = pd.Timestamp(cutoff)

    # ── 1. load data ──────────────────────────────────────────────────────────
    train_df = load("train", cutoff=cutoff, dev=dev)
    items_df  = load_items(dev=dev)
    # EXCEPTION 1 (dataguard v1.0): test.csv onpromotion — covers submission window.
    test_df   = load("test", dev=dev, allow_future=True)
    # EXCEPTION 3 (dataguard v1.1): train future promo for backtest horizons.
    # Empty when cutoff >= train end date (submission path).
    train_future_df = load("train", cutoff=cutoff, dev=dev, allow_future=True)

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

    # ── 2. build pivot matrices ───────────────────────────────────────────────
    history_days = TRAIN_DAYS + _HISTORY_PAD   # 127
    pivot_start  = cutoff - pd.Timedelta(days=history_days)
    pivot_dates  = pd.date_range(pivot_start, cutoff - pd.Timedelta(days=1), freq="D")
    n_dates      = len(pivot_dates)   # 127

    train_df = train_df.copy()
    train_df["unit_sales"] = train_df["unit_sales"].clip(lower=0.0)
    train_df["onpromo_f"]  = _promo_float(train_df["onpromotion"])

    train_win = train_df[train_df["date"] >= pivot_start].merge(
        scoring_pairs, on=["store_nbr", "item_nbr"]
    )

    def _pivot(col: str, default: float = 0.0) -> np.ndarray:
        """(n_pairs, n_dates) float32; missing cells → default."""
        agg = "sum" if col == "unit_sales" else "max"
        wide = (
            train_win.pivot_table(
                index=["store_nbr", "item_nbr"],
                columns="date",
                values=col,
                aggfunc=agg,
            )
            .reindex(index=pair_mi, columns=pivot_dates, fill_value=default)
            .fillna(default)
            .astype("float32")
        )
        return wide.values

    sales_mat = _pivot("unit_sales", default=0.0)
    # default=0.0: pairs absent from train_win on a date are treated as no-promo,
    # NOT as PROMO_NA_CODE.  PROMO_NA_CODE is reserved for actual rows in train.csv
    # where onpromotion IS NULL (pre-2014 untracked regime).  Using PROMO_NA_CODE
    # as the absent-pair default would leak future transaction status: the model
    # would learn "PROMO_NA_CODE → y=0" from training, then at inference the
    # absence of a pair in train_future_df would be an illicit zero-sales signal.
    promo_mat = _pivot("onpromo_f",  default=0.0)

    pair_weights = np.array(
        [1.25 if item in perishable_items else 1.0
         for _, item in scoring_pairs.itertuples(index=False)],
        dtype="float32",
    )

    # ── 3. train 16 per-lead-time models ──────────────────────────────────────
    # For model h (prediction day = origin + h − 1):
    #   lag-k feature = sales[origin − k] = sales_mat[:, t_idx − (h + k − 1)]
    # Constraint: t_idx − (h + max_lag − 1) ≥ 0  →  t_start = max(h + 71, n_dates − 56)
    models: list[lgb.LGBMRegressor | None] = []
    max_lag_offset = max(LAGS) - 1   # 55

    for h in range(1, HORIZON + 1):
        t_start = max(h + max_lag_offset, n_dates - TRAIN_DAYS)
        t_idx   = np.arange(t_start, n_dates)
        n_valid = len(t_idx)

        if n_valid < 2:
            models.append(None)
            continue

        y = np.log1p(sales_mat[:, t_idx]).flatten()

        lag_feats = [sales_mat[:, t_idx - (h + k - 1)].flatten() for k in LAGS]

        target_dows = pivot_dates[t_idx].dayofweek.values.astype("float32")
        dow     = np.tile(target_dows, n_pairs)
        onpromo = promo_mat[:, t_idx].flatten()
        w       = np.repeat(pair_weights, n_valid)

        X = np.column_stack(lag_feats + [dow, onpromo])

        clf = lgb.LGBMRegressor(**LGB_PARAMS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X, y, sample_weight=w, feature_name=FEATURE_NAMES)
        models.append(clf)

    # ── 4. inference ──────────────────────────────────────────────────────────
    # Lag-k at cutoff: column (n_dates − k) in the pivot.
    lag_base = np.column_stack([sales_mat[:, n_dates - k] for k in LAGS])

    # Promo lookup: EXCEPTION 3 (backtest) → EXCEPTION 1 (submission) → PROMO_NA_CODE
    def _build_promo_lkp(df: pd.DataFrame) -> dict:
        if df.empty:
            return {}
        tmp = df.copy()
        tmp["promo_f"] = _promo_float(tmp["onpromotion"])
        return tmp.set_index(["store_nbr", "item_nbr", "date"])["promo_f"].to_dict()

    train_promo_lkp = _build_promo_lkp(train_future_df)
    test_promo_lkp  = _build_promo_lkp(test_df)

    def _promo_at(store, item, date) -> float:
        key = (store, item, date)
        # Priority: EXCEPTION 3 (backtest) → EXCEPTION 1 (submission) → 0.0.
        # Absent pairs default to 0.0 (not PROMO_NA_CODE) so that the absence
        # of a row in train_future_df cannot be used as a zero-sales signal.
        v = train_promo_lkp.get(key)
        if v is not None:
            return float(v)
        return float(test_promo_lkp.get(key, 0.0))

    pairs_list = list(scoring_pairs.itertuples(index=False, name=None))

    pred_chunks: list[pd.DataFrame] = []
    for h, clf in enumerate(models, start=1):
        d = horizon_dates[h - 1]
        dow_val = float(d.dayofweek)

        onpromo_inf = np.array(
            [_promo_at(s, i, d) for s, i in pairs_list],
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

        pred_chunks.append(pd.DataFrame({
            "store_nbr":       [s for s, _ in pairs_list],
            "item_nbr":        [i for _, i in pairs_list],
            "date":            d,
            "unit_sales_pred": preds,
        }))

    return pd.concat(pred_chunks, ignore_index=True)


def feature_importances_avg(models: list) -> pd.Series:
    """Average gain importance across all non-None trained models."""
    valid = [m for m in models if m is not None]
    if not valid:
        return pd.Series(dtype=float)
    fi_stack = np.vstack(
        [m.booster_.feature_importance(importance_type="gain") for m in valid]
    )
    return pd.Series(fi_stack.mean(axis=0), index=FEATURE_NAMES).sort_values(
        ascending=False
    )
