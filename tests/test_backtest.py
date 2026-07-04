"""
Unit tests for eval.backtest — uses synthetic data, patches dataguard.

Key test: prove that absent train rows (zero sales) are included in the
scoring grid and correctly zero-filled, matching Kaggle's scoring behaviour.

Hand-computed example
---------------------
Scoring grid (from test.csv): 1 store, 2 items, 3 horizon days.
  item 100 (perishable,     w=1.25)
  item 200 (non-perishable, w=1.0)

Actual train rows present in the horizon window:
  item 100, day 0:  unit_sales=5   (present)
  item 100, day 1:  (MISSING — zero sales, no train row)
  item 100, day 2:  unit_sales=3   (present)
  item 200, day 0:  unit_sales=10  (present)
  item 200, day 1:  unit_sales=2   (present)
  item 200, day 2:  (MISSING — zero sales, no train row)

Predictor: always returns 0.

After zero-fill the full 6-row grid is:
  item 100, day 0:  true=5,  pred=0, w=1.25
  item 100, day 1:  true=0,  pred=0, w=1.25   ← zero-filled
  item 100, day 2:  true=3,  pred=0, w=1.25
  item 200, day 0:  true=10, pred=0, w=1.0
  item 200, day 1:  true=2,  pred=0, w=1.0
  item 200, day 2:  true=0,  pred=0, w=1.0    ← zero-filled

NWRMSLE (all preds=0, so log1p(pred)=0 for every row):

  sum_weights = 3*1.25 + 3*1.0 = 6.75

  wsse = 1.25*(log1p(5))^2 + 1.25*0 + 1.25*(log1p(3))^2
       + 1.0*(log1p(10))^2 + 1.0*(log1p(2))^2 + 1.0*0

  log1p(5)  = ln(6)  ≈ 1.791759
  log1p(3)  = ln(4)  ≈ 1.386294
  log1p(10) = ln(11) ≈ 2.397895
  log1p(2)  = ln(3)  ≈ 1.098612

  wsse = 1.25*3.210403 + 1.25*1.921811 + 1.0*5.749892 + 1.0*1.206988
       = 4.013004 + 2.402264 + 5.749892 + 1.206988
       = 13.372148

  nwrmsle = sqrt(13.372148 / 6.75) = sqrt(1.981059) ≈ 1.407499
"""

from __future__ import annotations

import math
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch

import dataguard.reader as reader
from eval.backtest import backtest
from eval.metrics import nwrmsle, PERISHABLE_WEIGHT, DEFAULT_WEIGHT


# ── synthetic data fixtures ───────────────────────────────────────────────────

ORIGIN = pd.Timestamp("2017-07-05")
HORIZON_DAYS = 3  # short for the unit test
DAY = [ORIGIN, ORIGIN + pd.Timedelta(days=1), ORIGIN + pd.Timedelta(days=2)]

STORE = 1
ITEM_P = 100   # perishable
ITEM_NP = 200  # non-perishable


def _make_items_df() -> pd.DataFrame:
    return pd.DataFrame({
        "item_nbr": pd.array([ITEM_P, ITEM_NP], dtype="int32"),
        "family": ["BREAD", "CLEANING"],
        "class": pd.array([1, 2], dtype="int16"),
        "perishable": pd.array([1, 0], dtype="int8"),
    })


def _make_test_df() -> pd.DataFrame:
    """Scoring grid: store 1, items 100 & 200, for 3 days post-origin."""
    rows = []
    for d in DAY:
        for item in [ITEM_P, ITEM_NP]:
            rows.append({"store_nbr": STORE, "item_nbr": item, "date": d,
                         "onpromotion": False})
    return pd.DataFrame(rows)


def _make_train_df_with_gaps() -> pd.DataFrame:
    """
    Train data for the window [ORIGIN, ORIGIN+2] — two rows intentionally
    absent (item 100 day 1, item 200 day 2 → zero-sales days).
    Also includes pre-origin rows (the driver should only use the window).
    """
    df = pd.DataFrame({
        "store_nbr": pd.array([STORE]*7, dtype="int8"),
        "item_nbr": pd.array([ITEM_P, ITEM_P, ITEM_P,        # item 100 all 3 days
                               ITEM_NP, ITEM_NP,               # item 200 days 0,1 only
                               ITEM_P, ITEM_NP], dtype="int32"),  # pre-origin rows
        "date": [DAY[0], DAY[1], DAY[2],
                 DAY[0], DAY[1],
                 ORIGIN - pd.Timedelta(days=1),  # pre-origin, should be excluded from gt
                 ORIGIN - pd.Timedelta(days=1)],
        "unit_sales": pd.array([5.0, 0.0,   # item 100: day 0 present, day 1 is 0 (present but zero)
                                 3.0,         # item 100: day 2 present
                                 10.0, 2.0,   # item 200: days 0,1 present
                                 99.0, 99.0], dtype="float32"),  # pre-origin (ignored)
        "onpromotion": pd.array([False]*7, dtype="boolean"),
    })
    return df


# ── the critical zero-fill test ───────────────────────────────────────────────

class TestBacktestZeroFill:
    """
    Verifies that the scoring grid is built from test.csv combinations,
    and that absent train rows (genuine zero-sales days) are zero-filled
    rather than silently dropped.
    """

    def _run_zero_model(self, origins=None, horizon_days=HORIZON_DAYS):
        """
        Patch dataguard to return our synthetic data, then run backtest
        with a zero predictor.  Returns the result DataFrame.

        Patches eval.backtest.HORIZON_DAYS so the short 3-day synthetic
        horizon is used instead of the production 16-day value.
        """
        items_df = _make_items_df()
        test_df = _make_test_df()
        train_full = _make_train_df_with_gaps()

        def fake_load(table, cutoff=None, *, dev=True, allow_future=False):
            if table == "items":
                return items_df
            if table == "test":
                return test_df
            if table == "train":
                if cutoff is not None:
                    return train_full[train_full["date"] < pd.Timestamp(cutoff)].copy()
                return train_full
            raise ValueError(f"unexpected table: {table}")

        def fake_load_items(dev=True):
            return items_df

        def zero_model(cutoff, horizon_dates, dev):
            rows = []
            for d in horizon_dates:
                for item in [ITEM_P, ITEM_NP]:
                    rows.append({"store_nbr": STORE, "item_nbr": item,
                                 "date": d, "unit_sales_pred": 0.0})
            return pd.DataFrame(rows)

        # patch() with a dotted string resolves through sys.modules, so
        # 'eval.backtest.HORIZON_DAYS' correctly targets the submodule constant
        # even though eval.__init__ re-exports nwrmsle (not backtest).
        with (patch("eval.backtest.HORIZON_DAYS", horizon_days),
              patch("eval.backtest.load", side_effect=fake_load),
              patch("eval.backtest.load_items", side_effect=fake_load_items)):
            results = backtest(
                zero_model,
                origins=origins or [ORIGIN],
                dev=True,
            )
        return results

    def test_result_has_one_row_per_origin(self):
        results = self._run_zero_model(horizon_days=HORIZON_DAYS)
        assert len(results) == 1
        assert results.iloc[0]["origin"] == ORIGIN

    def test_n_rows_equals_full_grid(self):
        """
        n_rows must equal store_count × item_count × horizon_days = 1×2×3 = 6,
        not 5 (which would happen if the zero-sales rows were silently dropped).
        """
        results = self._run_zero_model(horizon_days=HORIZON_DAYS)
        assert results.iloc[0]["n_rows"] == 6, (
            "Expected 6 rows (full grid including zero-sales days); "
            f"got {results.iloc[0]['n_rows']}.  Zero-fill bug."
        )

    def test_nwrmsle_matches_hand_computation(self):
        """
        With a zero predictor and the hand-computed expected NWRMSLE,
        the driver must return the value computed from ALL 6 rows
        (including the two zero-filled ones).

        Expected: sqrt(13.372148 / 6.75) ≈ 1.407499  (see module docstring)
        """
        # Note: item 100 day 1 has unit_sales=0 in train (not a missing row),
        # so after zero-fill the grid has:
        #   item 100: [5, 0, 3]   item 200: [10, 2, 0(filled)]
        # Only item 200 day 2 is a genuinely absent row (zero-filled).
        # item 100 day 1 is present in train with value 0 — same end result.
        #
        # wsse = 1.25*(ln6)^2 + 1.25*0 + 1.25*(ln4)^2
        #      + 1.0*(ln11)^2 + 1.0*(ln3)^2 + 1.0*0
        wsse = (
            1.25 * math.log1p(5) ** 2
            + 1.25 * math.log1p(0) ** 2   # true=0,pred=0 -> error=0
            + 1.25 * math.log1p(3) ** 2
            + 1.0  * math.log1p(10) ** 2
            + 1.0  * math.log1p(2) ** 2
            + 1.0  * math.log1p(0) ** 2   # zero-filled row -> true=0,pred=0 -> error=0
        )
        sum_w = 3 * 1.25 + 3 * 1.0
        expected = math.sqrt(wsse / sum_w)

        results = self._run_zero_model(horizon_days=HORIZON_DAYS)
        actual = results.iloc[0]["nwrmsle"]

        assert actual == pytest.approx(expected, rel=1e-4), (
            f"NWRMSLE mismatch: got {actual:.6f}, expected {expected:.6f}"
        )

    def test_hand_computation_is_self_consistent(self):
        """
        Cross-check the expected value directly via nwrmsle() to confirm
        our hand math is right before trusting it as the backtest reference.
        """
        y_true   = [5.0, 0.0, 3.0, 10.0, 2.0, 0.0]
        y_pred   = [0.0, 0.0, 0.0,  0.0, 0.0, 0.0]
        weights  = [1.25, 1.25, 1.25, 1.0, 1.0, 1.0]
        direct = nwrmsle(y_true, y_pred, weights)

        wsse = (
            1.25 * math.log1p(5) ** 2
            + 1.25 * 0
            + 1.25 * math.log1p(3) ** 2
            + 1.0  * math.log1p(10) ** 2
            + 1.0  * math.log1p(2) ** 2
            + 1.0  * 0
        )
        expected = math.sqrt(wsse / 6.75)
        assert direct == pytest.approx(expected, rel=1e-9)


# ── validation: predictions before origin rejected ────────────────────────────

class TestPredictionValidation:
    def test_future_only_predictions_accepted(self):
        """model_fn returning only dates >= origin must not raise."""
        from eval.backtest import _validate_predictions
        preds = pd.DataFrame({
            "store_nbr": [1], "item_nbr": [100],
            "date": [ORIGIN], "unit_sales_pred": [0.0],
        })
        _validate_predictions(preds, ORIGIN)  # should not raise

    def test_predictions_before_origin_rejected(self):
        from eval.backtest import _validate_predictions
        preds = pd.DataFrame({
            "store_nbr": [1], "item_nbr": [100],
            "date": [ORIGIN - pd.Timedelta(days=1)], "unit_sales_pred": [0.0],
        })
        with pytest.raises(ValueError, match="leakage"):
            _validate_predictions(preds, ORIGIN)

    def test_missing_columns_rejected(self):
        from eval.backtest import _validate_predictions
        preds = pd.DataFrame({"store_nbr": [1], "item_nbr": [100]})
        with pytest.raises(ValueError, match="missing columns"):
            _validate_predictions(preds, ORIGIN)
