"""
Stage 1 baselines — hand-rolled model_fn functions compatible with eval.backtest.

Each function signature:
    fn(cutoff: pd.Timestamp, horizon_dates: pd.DatetimeIndex, dev: bool)
        -> pd.DataFrame(store_nbr, item_nbr, date, unit_sales_pred)

All functions source the scoring grid from test.csv store-item pairs (the same
grid the backtest driver uses) and load history strictly before `cutoff` via
dataguard.  Missing pairs (items with no training history) predict 0.
"""

from __future__ import annotations

import pandas as pd
from dataguard import load

# Window length shared by MA and seasonal naive: 8 weeks = 56 days
WINDOW_DAYS: int = 56


def _scoring_pairs(dev: bool) -> pd.DataFrame:
    """
    Unique (store_nbr, item_nbr) pairs from test.csv — the grid Kaggle scores.
    Uses allow_future=True (documented onpromotion exception); only store/item
    columns are used here, not onpromotion itself.
    """
    test_df = load("test", dev=dev, allow_future=True)
    return test_df[["store_nbr", "item_nbr"]].drop_duplicates().reset_index(drop=True)


def _recent_train(cutoff: pd.Timestamp, dev: bool) -> pd.DataFrame:
    """Last WINDOW_DAYS of train rows before cutoff, unit_sales clipped to 0."""
    start = cutoff - pd.Timedelta(days=WINDOW_DAYS)
    train = load("train", cutoff=cutoff, dev=dev)
    recent = train[train["date"] >= start].copy()
    recent["unit_sales"] = recent["unit_sales"].clip(lower=0.0)
    return recent


# ── 1. Zero forecast ──────────────────────────────────────────────────────────

def zero_forecast(
    cutoff: pd.Timestamp,
    horizon_dates: pd.DatetimeIndex,
    dev: bool = True,
) -> pd.DataFrame:
    """Predict 0 for every store-item-date. Sanity floor."""
    pairs = _scoring_pairs(dev)
    chunks = []
    for d in horizon_dates:
        chunk = pairs.copy()
        chunk["date"] = d
        chunk["unit_sales_pred"] = 0.0
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


# ── 2. Moving average (56-day trailing mean) ──────────────────────────────────

def moving_average_56d(
    cutoff: pd.Timestamp,
    horizon_dates: pd.DatetimeIndex,
    dev: bool = True,
) -> pd.DataFrame:
    """
    Per store-item: mean of unit_sales over the trailing 56 days before cutoff.
    The same mean is applied to every horizon date (no day-of-week adjustment).
    Pairs with no training history in the window predict 0.
    """
    pairs = _scoring_pairs(dev)
    recent = _recent_train(pd.Timestamp(cutoff), dev)

    stats = (
        recent.groupby(["store_nbr", "item_nbr"])["unit_sales"]
        .mean()
        .reset_index()
        .rename(columns={"unit_sales": "unit_sales_pred"})
    )

    # Left-join to get predictions for all scoring pairs; unknown pairs -> 0
    pairs_pred = pairs.merge(stats, on=["store_nbr", "item_nbr"], how="left")
    pairs_pred["unit_sales_pred"] = pairs_pred["unit_sales_pred"].fillna(0.0)

    chunks = []
    for d in horizon_dates:
        chunk = pairs_pred.copy()
        chunk["date"] = d
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


# ── 3. Seasonal naive (same weekday, 8-week trailing mean) ───────────────────

def seasonal_naive_8w(
    cutoff: pd.Timestamp,
    horizon_dates: pd.DatetimeIndex,
    dev: bool = True,
) -> pd.DataFrame:
    """
    Per store-item-weekday: mean of unit_sales over the same weekday in the
    trailing 8 weeks (56 days).  Each horizon date uses its own weekday mean.
    Falls back to 0 for pairs/weekdays with no history in the window.
    """
    pairs = _scoring_pairs(dev)
    recent = _recent_train(pd.Timestamp(cutoff), dev)
    recent["dow"] = recent["date"].dt.dayofweek

    stats = (
        recent.groupby(["store_nbr", "item_nbr", "dow"])["unit_sales"]
        .mean()
        .reset_index()
        .rename(columns={"unit_sales": "unit_sales_pred"})
    )

    chunks = []
    for d in horizon_dates:
        dow = d.dayofweek
        day_stats = stats[stats["dow"] == dow][["store_nbr", "item_nbr", "unit_sales_pred"]]
        chunk = pairs.merge(day_stats, on=["store_nbr", "item_nbr"], how="left")
        chunk["unit_sales_pred"] = chunk["unit_sales_pred"].fillna(0.0)
        chunk["date"] = d
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)
