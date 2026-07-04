"""
eval.backtest — 16-day forecast origin replay driver.  FROZEN.

Usage
-----
  results = backtest(model_fn, origins=[...], dev=True)

model_fn signature
------------------
  def model_fn(
      cutoff: pd.Timestamp,             # forecast origin (data strictly before this)
      horizon_dates: pd.DatetimeIndex,  # 16 dates to predict
      dev: bool,
  ) -> pd.DataFrame:
      # Must return a DataFrame with columns:
      #   store_nbr, item_nbr, date, unit_sales_pred
      ...

Ground-truth construction
-------------------------
Kaggle scores every (store, item, date) triple in test.csv, including
combinations where no train row exists (absent row = zero sales).  The
driver reproduces this: it builds the full store×item grid from the
competition's test.csv, cross-joins with horizon_dates, then left-joins
actual train sales and fills missing values with 0.  Scoring on sparse
actuals alone would diverge from Kaggle.

Default origins (from SPEC §Validation origins):
  2017-07-05 and 2017-07-26  (16-day windows before the competition test period)
"""

from __future__ import annotations

import logging
from typing import Callable

import pandas as pd

from dataguard import load, load_items
from eval.metrics import nwrmsle, PERISHABLE_WEIGHT, DEFAULT_WEIGHT

logger = logging.getLogger(__name__)

HORIZON_DAYS: int = 16

DEFAULT_ORIGINS: list[pd.Timestamp] = [
    pd.Timestamp("2017-07-05"),
    pd.Timestamp("2017-07-26"),
]


def backtest(
    model_fn: Callable,
    origins: list[pd.Timestamp] | None = None,
    dev: bool = True,
) -> pd.DataFrame:
    """
    Replay 16-day forecast origins and compute NWRMSLE at each.

    Parameters
    ----------
    model_fn : callable
        Function with signature model_fn(cutoff, horizon_dates, dev) ->
        DataFrame(store_nbr, item_nbr, date, unit_sales_pred).
    origins : list of Timestamps, optional
        Forecast origins to evaluate.  Defaults to DEFAULT_ORIGINS.
    dev : bool
        Passed through to dataguard and model_fn.

    Returns
    -------
    DataFrame with columns: origin, nwrmsle, n_rows
    """
    if origins is None:
        origins = DEFAULT_ORIGINS

    items = load_items(dev=dev)
    perishable_set = set(items.loc[items["perishable"] == 1, "item_nbr"].tolist())

    # Build the scoring grid: unique (store, item) pairs from the competition
    # test file.  This is the same grid Kaggle scores, so our backtest aligns.
    # allow_future=True is the documented onpromotion exception; here we only
    # use the store/item columns (no sales data exists in test.csv).
    test_df = load("test", dev=dev, allow_future=True)
    store_item_pairs = test_df[["store_nbr", "item_nbr"]].drop_duplicates()

    records = []
    for origin in origins:
        horizon_dates = pd.date_range(origin, periods=HORIZON_DAYS, freq="D")
        logger.info("Backtesting origin=%s  horizon=[%s, %s]",
                    origin.date(), horizon_dates[0].date(), horizon_dates[-1].date())

        # Full store × item × day grid — every cell Kaggle would score.
        grid_chunks = []
        for d in horizon_dates:
            chunk = store_item_pairs.copy()
            chunk["date"] = d
            grid_chunks.append(chunk)
        grid = pd.concat(grid_chunks, ignore_index=True)

        # Actual sales for the horizon window.
        # NOTE: cutoff used here is only for scoring ground truth; model_fn
        # receives `origin` and must not use data on or after it.
        gt_cutoff = origin + pd.Timedelta(days=HORIZON_DAYS)
        gt_all = load("train", cutoff=gt_cutoff, dev=dev)
        gt_window = (
            gt_all[gt_all["date"] >= origin][["store_nbr", "item_nbr", "date", "unit_sales"]]
            .copy()
        )
        gt_window["unit_sales"] = gt_window["unit_sales"].clip(lower=0.0)

        # Left-join actuals onto the full grid; absent rows → zero sales.
        ground_truth = grid.merge(
            gt_window, on=["store_nbr", "item_nbr", "date"], how="left"
        )
        ground_truth["unit_sales"] = ground_truth["unit_sales"].fillna(0.0)

        # Predictions from model
        preds = model_fn(cutoff=origin, horizon_dates=horizon_dates, dev=dev)
        _validate_predictions(preds, origin)

        # Join predictions onto ground truth grid; missing predictions → 0.
        scored = ground_truth.merge(
            preds[["store_nbr", "item_nbr", "date", "unit_sales_pred"]],
            on=["store_nbr", "item_nbr", "date"],
            how="left",
        )
        scored["unit_sales_pred"] = scored["unit_sales_pred"].fillna(0.0)

        # Assign weights
        scored["weight"] = scored["item_nbr"].map(
            lambda x: PERISHABLE_WEIGHT if x in perishable_set else DEFAULT_WEIGHT
        )

        score = nwrmsle(
            y_true=scored["unit_sales"].to_numpy(),
            y_pred=scored["unit_sales_pred"].to_numpy(),
            weights=scored["weight"].to_numpy(),
        )

        records.append({
            "origin": origin,
            "nwrmsle": round(score, 6),
            "n_rows": len(scored),
        })
        logger.info("  origin=%s  NWRMSLE=%.6f  n=%d", origin.date(), score, len(scored))

    return pd.DataFrame(records)


def _validate_predictions(preds: pd.DataFrame, origin: pd.Timestamp) -> None:
    required = {"store_nbr", "item_nbr", "date", "unit_sales_pred"}
    missing = required - set(preds.columns)
    if missing:
        raise ValueError(f"model_fn output missing columns: {missing}")
    if preds["date"].min() < origin:
        raise ValueError(
            "model_fn returned predictions before the forecast origin — possible leakage."
        )
