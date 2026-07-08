"""
Stage 5 backtest runner — importable by W1/W2/W3 scripts.

Sets FAVORITA_DATA_ROOT and FAVORITA_IMPORTANCE_PATH before any dataguard
imports, loads the patched lgbm_stage3 module, and exposes run_config().
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import os
import sys
import tempfile
import pathlib

# ── env vars MUST be set before dataguard import ──────────────────────────────
DEV_DATA   = "/tmp/favorita_bench2/data_2stores"
SCRATCHPAD = "/tmp/claude-1000/-home-tucan/b55a925f-a23f-4117-b7a0-ef7bddd830d9/scratchpad"
REPO       = "/home/tucan"

os.environ["FAVORITA_DATA_ROOT"]       = DEV_DATA
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""   # skip importance CSV in backtest runs

for p in [SCRATCHPAD, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── now safe to import dataguard-dependent modules ────────────────────────────
import pandas as pd
import gen_notebook as gn
from eval.backtest import backtest

# ── Stage 5 evaluation origins ────────────────────────────────────────────────
STAGE5_ORIGINS = [
    pd.Timestamp("2017-06-14"),
    pd.Timestamp("2017-07-05"),
    pd.Timestamp("2017-07-26"),
]

# ── base params from the patched notebook (current best) ─────────────────────
BASE_PARAMS = {
    "objective":        "regression",
    "metric":           "rmse",
    "n_estimators":     100,
    "learning_rate":    0.05,
    "num_leaves":       31,
    "min_child_samples": 20,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "verbose":          -1,
    "n_jobs":           -1,
    "seed":             42,
}


def load_patched_mod():
    """Build and exec the patched lgbm_stage3; return the live module object."""
    lgbm_text = gn.patch_lgbm(gn.lgbm_orig)
    tmp_dir = pathlib.Path(tempfile.mkdtemp())
    mod_path = tmp_dir / "lgbm_stage3.py"
    mod_path.write_text(lgbm_text)
    spec = importlib.util.spec_from_file_location("lgbm_stage3_patched", mod_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_config(
    config_name: str,
    param_overrides: dict,
    origins: list[pd.Timestamp] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run backtest for one LGB_PARAMS config.

    param_overrides is merged on top of BASE_PARAMS (only specified keys change).
    Returns DataFrame: origin | nwrmsle | n_rows | config
    """
    if origins is None:
        origins = STAGE5_ORIGINS

    params = copy.deepcopy(BASE_PARAMS)
    params.update(param_overrides)

    if verbose:
        overrides_str = ", ".join(f"{k}={v}" for k, v in param_overrides.items()) or "(none)"
        print(f"\n{'='*64}")
        print(f"  CONFIG: {config_name}")
        print(f"  overrides: {overrides_str}")
        print(f"  origins: {[str(o.date()) for o in origins]}")
        print(f"{'='*64}", flush=True)

    mod = load_patched_mod()
    mod.LGB_PARAMS.update(params)

    results = backtest(mod.lgbm_stage3, origins=origins, dev=True)
    results["config"] = config_name
    return results
