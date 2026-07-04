"""
eval.metrics — competition-exact NWRMSLE implementation.  FROZEN.

Competition definition (Corporación Favorita Grocery Sales Forecasting):
  NWRMSLE = sqrt( sum_i( w_i * (log(max(ŷ_i,0)+1) - log(y_i+1))^2 )
                  / sum_i(w_i) )

  w_i = 1.25  if item is perishable
  w_i = 1.0   otherwise

  y_true values are clipped to 0 before log1p (negatives treated as 0).

Pluggable interface:  metric(y_true, y_pred, weights) -> float
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

PERISHABLE_WEIGHT: float = 1.25
DEFAULT_WEIGHT: float = 1.0


def nwrmsle(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    weights: ArrayLike,
) -> float:
    """
    Normalized Weighted Root Mean Squared Logarithmic Error.

    Parameters
    ----------
    y_true : array-like, shape (n,)
        Actual unit sales.  Negatives clipped to 0.
    y_pred : array-like, shape (n,)
        Predicted unit sales.  Negatives clipped to 0.
    weights : array-like, shape (n,)
        Sample weights.  Use 1.25 for perishable items, 1.0 otherwise.

    Returns
    -------
    float
        NWRMSLE score.  Lower is better.  Zero means perfect prediction.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    if y_true.shape != y_pred.shape or y_true.shape != weights.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true.shape}, "
            f"y_pred={y_pred.shape}, weights={weights.shape}"
        )
    if len(y_true) == 0:
        raise ValueError("Empty arrays passed to nwrmsle.")

    y_true = np.maximum(y_true, 0.0)
    y_pred = np.maximum(y_pred, 0.0)

    squared_log_errors = (np.log1p(y_pred) - np.log1p(y_true)) ** 2
    return float(np.sqrt(np.sum(weights * squared_log_errors) / np.sum(weights)))
