"""
eval.backtest — 16-day forecast origin replay driver.  FROZEN.

Usage
-----
  results = backtest(model_fn, origins=[...], dev=True)

model_fn signature
------------------
  def model_fn(
      cutoff: pd.Timestamp,          # forecast origin  (data strictly before this)
      horizon_dates: pd.DatetimeIndex,  # 16 dates to predict
      dev: bool,
  ) -> pd.DataFrame:
      # Must return a DataFrame with columns:
      #   store_nbr, item_nbr, date, unit_sales_pred
      ...

The driver loads ground-truth sales and item metadata via dataguard,
joins predictions, and computes NWRMSLE per origin.

Default origins (from SPEC §Validation origins):
  2017-07-26 and 2017-07-05  (the two 16-day windows before the test period)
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

    records = []
    for origin in origins:
        horizon_dates = pd.date_range(origin, periods=HORIZON_DAYS, freq="D")
        logger.info("Backtesting origin=%s  horizon=[%s, %s]",
                    origin.date(), horizon_dates[0].date(), horizon_dates[-1].date())

        # Ground truth: load actual sales for the horizon window.
        # We load up to (but not including) origin + HORIZON_DAYS, then filter.
        # NOTE: we use a future cutoff here only to read ground truth for scoring;
        #       the model_fn receives `origin` as its cutoff and must use dataguard
        #       with that cutoff to prevent leakage.
        gt_cutoff = origin + pd.Timedelta(days=HORIZON_DAYS)
        gt = load("train", cutoff=gt_cutoff, dev=dev)
        gt = gt[gt["date"] >= origin].copy()

        if gt.empty:
            logger.warning("No ground truth rows for origin=%s; skipping.", origin.date())
            continue

        # Predictions from model
        preds = model_fn(cutoff=origin, horizon_dates=horizon_dates, dev=dev)
        _validate_predictions(preds, origin)

        # Join ground truth with predictions
        merged = gt.merge(
            preds[["store_nbr", "item_nbr", "date", "unit_sales_pred"]],
            on=["store_nbr", "item_nbr", "date"],
            how="left",
        )
        merged["unit_sales_pred"] = merged["unit_sales_pred"].fillna(0.0)

        # Clip negatives in ground truth (competition convention)
        merged["unit_sales"] = merged["unit_sales"].clip(lower=0.0)

        # Assign weights
        merged["weight"] = merged["item_nbr"].apply(
            lambda x: PERISHABLE_WEIGHT if x in perishable_set else DEFAULT_WEIGHT
        )

        score = nwrmsle(
            y_true=merged["unit_sales"].to_numpy(),
            y_pred=merged["unit_sales_pred"].to_numpy(),
            weights=merged["weight"].to_numpy(),
        )

        records.append({
            "origin": origin,
            "nwrmsle": round(score, 6),
            "n_rows": len(merged),
        })
        logger.info("  origin=%s  NWRMSLE=%.6f  n=%d", origin.date(), score, len(merged))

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
