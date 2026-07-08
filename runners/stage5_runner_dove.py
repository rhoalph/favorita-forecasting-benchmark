"""
Stage 5 backtest runner — dove variant.

Identical logic to stage5_runner.py but uses dove-local paths:
  REPO       = ~/favorita  (rsync'd deployment, not the tucan git repo)
  DEV_DATA   = ~/favorita/w2data  (stores 1+2 dev slice, matches W1 data)
  gen_notebook.py lives in ~/favorita/.tools/
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import os
import sys
import tempfile
import pathlib

# ── dove-local paths ──────────────────────────────────────────────────────────
DOVE_HOME  = pathlib.Path.home()
REPO       = str(DOVE_HOME / "favorita")
TOOLS_DIR  = str(DOVE_HOME / "favorita" / ".tools")
DEV_DATA   = str(DOVE_HOME / "favorita" / "w2data")

os.environ["FAVORITA_DATA_ROOT"]       = DEV_DATA
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""   # skip importance CSV in backtest runs

for p in [TOOLS_DIR, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
import gen_notebook as gn
from eval.backtest import backtest

STAGE5_ORIGINS = [
    pd.Timestamp("2017-06-14"),
    pd.Timestamp("2017-07-05"),
    pd.Timestamp("2017-07-26"),
]

BASE_PARAMS = {
    "objective":         "regression",
    "metric":            "rmse",
    "n_estimators":      100,
    "learning_rate":     0.05,
    "num_leaves":        63,   # W2 base = deeper config
    "min_child_samples": 50,   # W2 base = deeper config
    "feature_fraction":  0.9,
    "bagging_fraction":  0.8,
    "bagging_freq":      5,
    "verbose":           -1,
    "n_jobs":            2,    # 2 per worker → 3 workers × 2 = 6 threads on 8-core dove
    "seed":              42,
}


def load_patched_mod():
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
