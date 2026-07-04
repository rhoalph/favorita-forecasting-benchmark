"""
eval — scorekeeper and backtest driver.  FROZEN after human review.

Public surface
--------------
  from eval.metrics  import nwrmsle   competition metric
  from eval.backtest import backtest   replay driver

Note: backtest is NOT re-exported here.  Re-exporting it would shadow the
eval.backtest submodule, breaking `import eval.backtest` in callers.
Import it directly: from eval.backtest import backtest.
"""

from eval.metrics import nwrmsle  # noqa: F401
