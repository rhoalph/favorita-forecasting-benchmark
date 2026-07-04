"""
eval — scorekeeper and backtest driver.  FROZEN after human review.

Public surface
--------------
  nwrmsle(y_true, y_pred, weights) -> float   competition metric
  backtest(model_fn, origins, dev)  -> DataFrame  replay driver
"""

from eval.metrics import nwrmsle  # noqa: F401
from eval.backtest import backtest  # noqa: F401
