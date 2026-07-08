"""
Gate 2 score-match: base config (W1 params), origin 2017-07-05.
Tolerance: ±0.0005 (2× LightGBM RNG noise floor observed across platforms).
Must reproduce tucan's 0.549182.
"""
import os, sys, pathlib

DOVE_HOME = pathlib.Path.home()
REPO      = str(DOVE_HOME / "favorita")
TOOLS_DIR = str(DOVE_HOME / "favorita" / ".tools")
DEV_DATA  = str(DOVE_HOME / "favorita" / "w2data")

os.environ["FAVORITA_DATA_ROOT"]       = DEV_DATA
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""
for p in [TOOLS_DIR, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
import gen_notebook as gn
import copy, importlib, importlib.util, tempfile

def load_mod_base():
    lgbm_text = gn.patch_lgbm(gn.lgbm_orig)
    tmp = pathlib.Path(tempfile.mkdtemp()) / "lgbm_stage3.py"
    tmp.write_text(lgbm_text)
    spec = importlib.util.spec_from_file_location("lgbm_s3", tmp)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

from eval.backtest import backtest

TARGET  = 0.549182
TOL     = 0.0005   # ±0.0005: LightGBM result is deterministic with seed=42;
                   # tiny float-order differences across platforms are ≤0.0001.
                   # 0.0005 is generous enough to detect real drift.

mod = load_mod_base()
# Gate 2 uses base W1 params (n_estimators=100, lr=0.05, leaves=31, min_child=20, n_jobs=-1)
BASE_W1 = {
    "objective": "regression", "metric": "rmse",
    "n_estimators": 100, "learning_rate": 0.05,
    "num_leaves": 31, "min_child_samples": 20,
    "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 5,
    "verbose": -1, "n_jobs": -1, "seed": 42,
}
mod.LGB_PARAMS.update(BASE_W1)

print(f"Gate 2: base config, origin 2017-07-05  target={TARGET}  tol=±{TOL}")
results = backtest(mod.lgbm_stage3, origins=[pd.Timestamp("2017-07-05")], dev=True)
score = results.iloc[0]["nwrmsle"]
delta = score - TARGET
print(f"  dove score  = {score:.6f}")
print(f"  tucan score = {TARGET:.6f}")
print(f"  Δ           = {delta:+.6f}")
if abs(delta) <= TOL:
    print(f"  GATE 2 PASS  |Δ| = {abs(delta):.6f} ≤ {TOL}")
else:
    print(f"  GATE 2 FAIL  |Δ| = {abs(delta):.6f} > {TOL}  — STOP, report drift")
    sys.exit(1)
