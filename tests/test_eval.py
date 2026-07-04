"""
Unit tests for eval.metrics.nwrmsle.

Each test case is hand-computed to verify the implementation matches
the competition definition exactly:
  NWRMSLE = sqrt( sum_i(w_i * (log1p(pred_i) - log1p(true_i))^2) / sum_i(w_i) )
  w_i = 1.25 if perishable else 1.0
  negatives clipped to 0 before log1p
"""

import math
import pytest
import numpy as np
from eval.metrics import nwrmsle, PERISHABLE_WEIGHT, DEFAULT_WEIGHT


# ── helper ───────────────────────────────────────────────────────────────────

def _hand_nwrmsle(trues, preds, weights):
    """Reference implementation for test validation."""
    total_w = sum(weights)
    wsse = sum(
        w * (math.log1p(max(p, 0)) - math.log1p(max(t, 0))) ** 2
        for t, p, w in zip(trues, preds, weights)
    )
    return math.sqrt(wsse / total_w)


# ── basic correctness ─────────────────────────────────────────────────────────

class TestNwrmsleBasic:
    def test_perfect_prediction_is_zero(self):
        y = [5.0, 10.0, 0.0]
        w = [1.0, 1.25, 1.0]
        assert nwrmsle(y, y, w) == pytest.approx(0.0, abs=1e-12)

    def test_single_nonperishable(self):
        # true=3, pred=5, w=1.0
        # error = log1p(5) - log1p(3) = 1.791759 - 1.386294 = 0.405465
        # nwrmsle = sqrt(1.0 * 0.405465^2 / 1.0) = 0.405465
        true_val = 3.0
        pred_val = 5.0
        w = 1.0
        expected = math.sqrt((math.log1p(5) - math.log1p(3)) ** 2)
        result = nwrmsle([true_val], [pred_val], [w])
        assert result == pytest.approx(expected, rel=1e-9)

    def test_single_perishable_weight_1_25(self):
        # true=0, pred=1, w=1.25
        # error = log1p(1) - log1p(0) = ln(2) - 0 = 0.693147
        # nwrmsle = sqrt(1.25 * 0.693147^2 / 1.25) = 0.693147
        expected = math.log1p(1.0)  # = ln(2)
        result = nwrmsle([0.0], [1.0], [PERISHABLE_WEIGHT])
        assert result == pytest.approx(expected, rel=1e-9)

    def test_two_items_different_weights(self):
        # item 1: true=10, pred=10  -> error=0,  w=1.0
        # item 2: true=0,  pred=2   -> error=log1p(2), w=1.25
        # sum_w = 2.25
        # wsse  = 0 + 1.25 * log1p(2)^2
        # nwrmsle = sqrt(1.25 * log1p(2)^2 / 2.25)
        e2 = math.log1p(2.0)
        expected = math.sqrt(1.25 * e2 ** 2 / 2.25)
        result = nwrmsle([10.0, 0.0], [10.0, 2.0], [1.0, 1.25])
        assert result == pytest.approx(expected, rel=1e-9)

    def test_matches_hand_computation_mixed(self):
        trues   = [0.0, 5.0, 100.0, 3.0]
        preds   = [1.0, 5.0,  80.0, 6.0]
        weights = [1.0, 1.25, 1.0,  1.25]
        expected = _hand_nwrmsle(trues, preds, weights)
        result = nwrmsle(trues, preds, weights)
        assert result == pytest.approx(expected, rel=1e-9)

    def test_weight_1_25_vs_1_0_produces_same_nwrmsle_for_uniform_errors(self):
        # If all errors are identical, uniform scaling of weights cancels out.
        trues   = [1.0, 2.0]
        preds   = [2.0, 4.0]
        w_all_perishable = [1.25, 1.25]
        w_all_default    = [1.0,  1.0]
        assert nwrmsle(trues, preds, w_all_perishable) == pytest.approx(
            nwrmsle(trues, preds, w_all_default), rel=1e-9
        )

    def test_perishable_weight_matters_for_unequal_errors(self):
        # item 0: large error, w=1.0    (non-perishable)
        # item 1: small error, w=1.25   (perishable)
        # vs the reverse assignment — scores must differ
        trues = [0.0, 10.0]
        preds = [100.0, 10.0]
        score_a = nwrmsle(trues, preds, [1.0, 1.25])   # big error on non-perishable
        score_b = nwrmsle(trues, preds, [1.25, 1.0])   # big error on perishable
        assert score_b > score_a  # perishable weight amplifies the large error

    def test_negative_predictions_clipped_to_zero(self):
        # pred=-5 should behave identically to pred=0
        result_neg = nwrmsle([3.0], [-5.0], [1.0])
        result_zero = nwrmsle([3.0], [0.0], [1.0])
        assert result_neg == pytest.approx(result_zero, rel=1e-9)

    def test_negative_true_clipped_to_zero(self):
        result_neg = nwrmsle([-2.0], [1.0], [1.0])
        result_zero = nwrmsle([0.0], [1.0], [1.0])
        assert result_neg == pytest.approx(result_zero, rel=1e-9)


# ── edge / error cases ────────────────────────────────────────────────────────

class TestNwrmsleEdgeCases:
    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="Shape mismatch"):
            nwrmsle([1.0, 2.0], [1.0], [1.0, 1.0])

    def test_empty_arrays_raises(self):
        with pytest.raises(ValueError, match="Empty"):
            nwrmsle([], [], [])

    def test_large_zero_prediction_all_zeros(self):
        # all zeros: true=0, pred=0 -> score=0
        n = 1000
        result = nwrmsle([0.0] * n, [0.0] * n, [1.0] * n)
        assert result == pytest.approx(0.0, abs=1e-12)

    def test_numpy_arrays_accepted(self):
        y = np.array([1.0, 2.0, 3.0])
        w = np.array([1.0, 1.25, 1.0])
        result = nwrmsle(y, y * 2, w)
        assert isinstance(result, float)
        assert result > 0


# ── explicit hand-computed spot check ────────────────────────────────────────

class TestNwrmsleHandComputed:
    """
    Comprehensive hand-computed example to nail every step.

    Given:
      row 0: true=9, pred=4, w=1.0
        log1p(4) - log1p(9) = 1.6094379 - 2.3025851 = -0.6931472
        squared  = 0.4804530
        weighted = 1.0 * 0.4804530 = 0.4804530

      row 1: true=1, pred=3, w=1.25
        log1p(3) - log1p(1) = 1.3862944 - 0.6931472 = 0.6931472
        squared  = 0.4804530
        weighted = 1.25 * 0.4804530 = 0.6005663

      sum_weights = 2.25
      weighted_sum = 0.4804530 + 0.6005663 = 1.0810193
      mean = 1.0810193 / 2.25 = 0.4804530
      nwrmsle = sqrt(0.4804530) = 0.6931472
    """

    def test_hand_example(self):
        result = nwrmsle(
            y_true=[9.0, 1.0],
            y_pred=[4.0, 3.0],
            weights=[DEFAULT_WEIGHT, PERISHABLE_WEIGHT],
        )
        expected = math.sqrt(
            (1.0 * (math.log1p(4) - math.log1p(9)) ** 2
             + 1.25 * (math.log1p(3) - math.log1p(1)) ** 2)
            / 2.25
        )
        assert result == pytest.approx(expected, rel=1e-9)
        # The math works out to ln(2) exactly in this symmetric example:
        assert result == pytest.approx(math.log(2), rel=1e-6)
