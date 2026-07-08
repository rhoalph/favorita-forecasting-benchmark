#!/usr/bin/env python3
"""
Stage 7 finale — 72-feature, TRAIN_DAYS=56, n_estimators=200, 3-seed blend.

Modes (flags can be combined):
  python stage7_finale.py            generate notebook only
  python stage7_finale.py --smoke    generate + local smoke (dev=True, n_est=5)
  python stage7_finale.py --bench    generate + subprocess memory benchmark
"""
from __future__ import annotations

import argparse, importlib.util, json, os, pathlib, resource, socket
import subprocess, sys, tempfile, time

import pandas as pd

DOVE_HOME = pathlib.Path.home()
REPO      = str(DOVE_HOME / "favorita")
TOOLS_DIR = str(DOVE_HOME / "favorita" / ".tools")
DEV_DATA  = str(DOVE_HOME / "favorita" / "w2data")
TEMPLATE  = str(DOVE_HOME / "favorita" / "favorita_calibration_template.ipynb")
OUT_NB    = str(DOVE_HOME / "favorita" / "favorita_stage7_finale.ipynb")
OUT_LOG   = str(DOVE_HOME / "favorita" / "stage7.log")

os.environ["FAVORITA_DATA_ROOT"]       = DEV_DATA
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""

for p in [TOOLS_DIR, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gen_notebook as gn

# ── P1-P5 patches (remove is_regional_holiday + cluster_agg_rm30) ─────────────
OLD_P1 = (
    '_F5_FEAT_NAMES: list[str] = [\n'
    '    "dom", "month", "days_to_payday",\n'
    '    "is_nat_holiday", "days_to_nat_hol", "days_since_nat_hol",\n'
    '    # NOTEBOOK: "is_earthquake" pruned — zero by construction for all 2017 cutoffs\n'
    '    # (quake 2016-04-16 predates earliest training window for any 2017 cutoff)\n'
    '    "is_regional_holiday", "is_local_holiday",\n'
    ']'
)
NEW_P1 = (
    '_F5_FEAT_NAMES: list[str] = [\n'
    '    "dom", "month", "days_to_payday",\n'
    '    "is_nat_holiday", "days_to_nat_hol", "days_since_nat_hol",\n'
    '    # NOTEBOOK: "is_earthquake" pruned — zero by construction for all 2017 cutoffs\n'
    '    # (quake 2016-04-16 predates earliest training window for any 2017 cutoff)\n'
    '    # Stage6: "is_regional_holiday" pruned\n'
    '    "is_local_holiday",\n'
    ']'
)
OLD_P2 = (
    '        f5_feats = [\n'
    '            np.tile(pivot_dom[t_idx],    n_pairs),\n'
    '            np.tile(pivot_month[t_idx],  n_pairs),\n'
    '            np.tile(pivot_payday[t_idx], n_pairs),\n'
    '            np.tile(pivot_nat_hol[t_idx], n_pairs),\n'
    '            np.tile(pivot_days_to[t_idx], n_pairs),\n'
    '            np.tile(pivot_days_from[t_idx], n_pairs),\n'
    '            # NOTEBOOK: is_earthquake removed (zero by construction)\n'
    '            pair_reg_hol[:, t_idx].flatten(),\n'
    '            pair_loc_hol[:, t_idx].flatten(),\n'
    '        ]'
)
NEW_P2 = (
    '        f5_feats = [\n'
    '            np.tile(pivot_dom[t_idx],    n_pairs),\n'
    '            np.tile(pivot_month[t_idx],  n_pairs),\n'
    '            np.tile(pivot_payday[t_idx], n_pairs),\n'
    '            np.tile(pivot_nat_hol[t_idx], n_pairs),\n'
    '            np.tile(pivot_days_to[t_idx], n_pairs),\n'
    '            np.tile(pivot_days_from[t_idx], n_pairs),\n'
    '            # NOTEBOOK: is_earthquake removed (zero by construction)\n'
    '            # Stage6: is_regional_holiday pruned\n'
    '            pair_loc_hol[:, t_idx].flatten(),\n'
    '        ]'
)
OLD_P3 = (
    '        f5_inf_feats = [\n'
    '            np.full(n_pairs, float(d.day),   "float32"),\n'
    '            np.full(n_pairs, float(d.month), "float32"),\n'
    '            np.full(n_pairs, _payday_prox(d_idx)[0], "float32"),\n'
    '            np.full(n_pairs, 1.0 if d_date in nat_set else 0.0, "float32"),\n'
    '            np.full(n_pairs, _dt[0],  "float32"),\n'
    '            np.full(n_pairs, _df[0],  "float32"),\n'
    '            # NOTEBOOK: is_earthquake removed (zero by construction)\n'
    '            np.array([1.0 if (store_state[s], d_date) in reg_set else 0.0 for s, _ in pairs_list], "float32"),\n'
    '            np.array([1.0 if (store_city[s],  d_date) in loc_set else 0.0 for s, _ in pairs_list], "float32"),\n'
    '        ]'
)
NEW_P3 = (
    '        f5_inf_feats = [\n'
    '            np.full(n_pairs, float(d.day),   "float32"),\n'
    '            np.full(n_pairs, float(d.month), "float32"),\n'
    '            np.full(n_pairs, _payday_prox(d_idx)[0], "float32"),\n'
    '            np.full(n_pairs, 1.0 if d_date in nat_set else 0.0, "float32"),\n'
    '            np.full(n_pairs, _dt[0],  "float32"),\n'
    '            np.full(n_pairs, _df[0],  "float32"),\n'
    '            # NOTEBOOK: is_earthquake removed (zero by construction)\n'
    '            # Stage6: is_regional_holiday pruned\n'
    '            np.array([1.0 if (store_city[s],  d_date) in loc_set else 0.0 for s, _ in pairs_list], "float32"),\n'
    '        ]'
)
OLD_P4 = (
    '_F6_FEAT_NAMES: list[str] = [\n'
    '    "store_agg_rm30", "item_agg_rm30",\n'
    '    "family_agg_rm30", "class_agg_rm30", "cluster_agg_rm30",\n'
    ']'
)
NEW_P4 = (
    '_F6_FEAT_NAMES: list[str] = [\n'
    '    "store_agg_rm30", "item_agg_rm30",\n'
    '    "family_agg_rm30", "class_agg_rm30",\n'
    '    # Stage6: "cluster_agg_rm30" pruned\n'
    ']'
)
OLD_P5 = (
    '    f6_inf_feats = [\n'
    '        _hier_agg_vec(rm30_inf, grp_store),\n'
    '        _hier_agg_vec(rm30_inf, grp_item),\n'
    '        _hier_agg_vec(rm30_inf, grp_family),\n'
    '        _hier_agg_vec(rm30_inf, grp_class),\n'
    '        _hier_agg_vec(rm30_inf, grp_cluster),\n'
    '    ]'
)
NEW_P5 = (
    '    f6_inf_feats = [\n'
    '        _hier_agg_vec(rm30_inf, grp_store),\n'
    '        _hier_agg_vec(rm30_inf, grp_item),\n'
    '        _hier_agg_vec(rm30_inf, grp_family),\n'
    '        _hier_agg_vec(rm30_inf, grp_class),\n'
    '        # Stage6: cluster_agg_rm30 pruned\n'
    '    ]'
)
BASE_PRUNE_PATCHES = [
    ("P1", OLD_P1, NEW_P1), ("P2", OLD_P2, NEW_P2), ("P3", OLD_P3, NEW_P3),
    ("P4", OLD_P4, NEW_P4), ("P5", OLD_P5, NEW_P5),
]

# ── A1-A5 patches (remove 7 bottom-decile features) ──────────────────────────
OLD_A1 = (
    '  + [f"nopromo_mean{w}" for w in _COND_WINDOWS]\n'
    ')\n'
    '\n'
    '# Trend diffs'
)
NEW_A1 = (
    '  + [f"nopromo_mean{w}" for w in _COND_WINDOWS]\n'
    ')\n'
    '_ROLL_FEAT_NAMES = [f for f in _ROLL_FEAT_NAMES if f not in {"rmin60", "rmin140"}]  # Stage6-ablation\n'
    '\n'
    '# Trend diffs'
)
OLD_A2 = (
    '  + ["slope7", "slope14"]\n'
    ')\n'
    '\n'
    '_F4_FEAT_NAMES'
)
NEW_A2 = (
    '  + ["slope7", "slope14"]\n'
    ')\n'
    '_TREND_FEAT_NAMES = [f for f in _TREND_FEAT_NAMES if f not in {"d7_14"}]  # Stage6-ablation\n'
    '\n'
    '_F4_FEAT_NAMES'
)
OLD_A3 = (
    '_F5_FEAT_NAMES: list[str] = [\n'
    '    "dom", "month", "days_to_payday",\n'
    '    "is_nat_holiday", "days_to_nat_hol", "days_since_nat_hol",\n'
    '    # NOTEBOOK: "is_earthquake" pruned — zero by construction for all 2017 cutoffs\n'
    '    # (quake 2016-04-16 predates earliest training window for any 2017 cutoff)\n'
    '    # Stage6: "is_regional_holiday" pruned\n'
    '    "is_local_holiday",\n'
    ']'
)
NEW_A3 = (
    '_F5_FEAT_NAMES: list[str] = [\n'
    '    "dom", "days_to_payday", "days_since_nat_hol",\n'
    '    # Stage6-ablation: month, is_nat_holiday, days_to_nat_hol, is_local_holiday dropped\n'
    ']'
)
OLD_A4 = (
    '        f5_feats = [\n'
    '            np.tile(pivot_dom[t_idx],    n_pairs),\n'
    '            np.tile(pivot_month[t_idx],  n_pairs),\n'
    '            np.tile(pivot_payday[t_idx], n_pairs),\n'
    '            np.tile(pivot_nat_hol[t_idx], n_pairs),\n'
    '            np.tile(pivot_days_to[t_idx], n_pairs),\n'
    '            np.tile(pivot_days_from[t_idx], n_pairs),\n'
    '            # NOTEBOOK: is_earthquake removed (zero by construction)\n'
    '            # Stage6: is_regional_holiday pruned\n'
    '            pair_loc_hol[:, t_idx].flatten(),\n'
    '        ]'
)
NEW_A4 = (
    '        f5_feats = [\n'
    '            np.tile(pivot_dom[t_idx],    n_pairs),\n'
    '            np.tile(pivot_payday[t_idx], n_pairs),\n'
    '            np.tile(pivot_days_from[t_idx], n_pairs),\n'
    '            # Stage6-ablation: month, is_nat_holiday, days_to_nat_hol, is_local_holiday dropped\n'
    '        ]'
)
OLD_A5 = (
    '        f5_inf_feats = [\n'
    '            np.full(n_pairs, float(d.day),   "float32"),\n'
    '            np.full(n_pairs, float(d.month), "float32"),\n'
    '            np.full(n_pairs, _payday_prox(d_idx)[0], "float32"),\n'
    '            np.full(n_pairs, 1.0 if d_date in nat_set else 0.0, "float32"),\n'
    '            np.full(n_pairs, _dt[0],  "float32"),\n'
    '            np.full(n_pairs, _df[0],  "float32"),\n'
    '            # NOTEBOOK: is_earthquake removed (zero by construction)\n'
    '            # Stage6: is_regional_holiday pruned\n'
    '            np.array([1.0 if (store_city[s],  d_date) in loc_set else 0.0 for s, _ in pairs_list], "float32"),\n'
    '        ]'
)
NEW_A5 = (
    '        f5_inf_feats = [\n'
    '            np.full(n_pairs, float(d.day),   "float32"),\n'
    '            np.full(n_pairs, _payday_prox(d_idx)[0], "float32"),\n'
    '            np.full(n_pairs, _df[0],  "float32"),\n'
    '            # Stage6-ablation: month, is_nat_holiday, days_to_nat_hol, is_local_holiday dropped\n'
    '        ]'
)
ABLATION_PATCHES = [
    ("A1", OLD_A1, NEW_A1), ("A2", OLD_A2, NEW_A2), ("A3", OLD_A3, NEW_A3),
    ("A4", OLD_A4, NEW_A4), ("A5", OLD_A5, NEW_A5),
]

# Un-override TRAIN_DAYS and n_estimators (patch_lgbm bakes in dev overrides)
OLD_TD = "TRAIN_DAYS: int = 28   # NOTEBOOK OVERRIDE (repo: 56) — halves rows for RAM\n"
NEW_TD = "TRAIN_DAYS: int = 56   # Stage 7 finale — full training window\n"
OLD_NE = '"n_estimators": 100,   # NOTEBOOK OVERRIDE (repo: 200)\n'
NEW_NE = '"n_estimators": 200,   # Stage 7 finale — full depth\n'


def _build_stage7_text() -> str:
    text = gn.patch_lgbm(gn.lgbm_orig)

    # Un-override TRAIN_DAYS 28 → 56
    assert text.count(OLD_TD) == 1, "TRAIN_DAYS=28 anchor not found exactly once"
    text = text.replace(OLD_TD, NEW_TD, 1)
    assert OLD_TD not in text
    assert "TRAIN_DAYS: int = 56" in text

    # Un-override n_estimators 100 → 200
    assert text.count(OLD_NE) == 1, "n_estimators=100 anchor not found exactly once"
    text = text.replace(OLD_NE, NEW_NE, 1)
    assert OLD_NE not in text
    assert '"n_estimators": 200' in text

    # P1-P5: prune is_regional_holiday + cluster_agg_rm30
    for label, old, new in BASE_PRUNE_PATCHES:
        assert text.count(old) == 1, f"Patch {label}: not found exactly once"
        text = text.replace(old, new, 1)
    for _, old, _ in BASE_PRUNE_PATCHES:
        assert old not in text, "Base patch failed"

    # A1-A5: drop 7 bottom-decile features
    for label, old, new in ABLATION_PATCHES:
        count = text.count(old)
        assert count == 1, f"Ablation patch {label}: not found exactly once (found {count})"
        text = text.replace(old, new, 1)
    for label, old, _ in ABLATION_PATCHES:
        assert old not in text, f"Ablation patch {label} failed"

    return text


def _load_mod(text: str, mod_name: str) -> object:
    tmp = pathlib.Path(tempfile.mkdtemp()) / "lgbm_stage3.py"
    tmp.write_text(text)
    spec = importlib.util.spec_from_file_location(mod_name, tmp)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verify_72(text: str) -> int:
    mod = _load_mod(text, "lgbm_stage3_s7_verify")
    n = len(mod.FEATURE_NAMES)
    assert n == 72, f"Expected 72 features, got {n}"
    return n


# ── Notebook cell 8: 3-seed blend ────────────────────────────────────────────
_CELL8 = (
    'import os, time as _t\n'
    'import pandas as pd\n'
    'from models.lgbm_stage3 import lgbm_stage3, LGB_PARAMS\n'
    '\n'
    '# Finale config: w2c22-pruned 72-feature\n'
    'W2C22_72F = dict(\n'
    '    objective="regression", metric="rmse",\n'
    '    n_estimators=200, learning_rate=0.05,\n'
    '    num_leaves=63, min_child_samples=100,\n'
    '    bagging_fraction=1.0, bagging_freq=5,\n'
    '    feature_fraction=0.8, verbose=-1, n_jobs=-1,\n'
    ')\n'
    'if SMOKE_MODE:\n'
    '    W2C22_72F["n_estimators"] = 5\n'
    '    cutoff        = pd.Timestamp("2013-01-15")\n'
    '    horizon_dates = pd.date_range("2013-01-15", periods=16, freq="D")\n'
    '    print(f"SMOKE: n_estimators={W2C22_72F[\'n_estimators\']}  cutoff={cutoff.date()}")\n'
    'else:\n'
    '    cutoff        = pd.Timestamp("2017-08-16")\n'
    '    horizon_dates = pd.date_range("2017-08-16", periods=16, freq="D")\n'
    '    print(f"cutoff: {cutoff.date()}  "\n'
    '          f"horizon: {horizon_dates[0].date()} → {horizon_dates[-1].date()}")\n'
    '\n'
    't_train_start = time.time()\n'
    '\n'
    '# Member A — seed=42, saves feature importances\n'
    'LGB_PARAMS.update({**W2C22_72F, "seed": 42})\n'
    'os.environ["FAVORITA_IMPORTANCE_PATH"] = "/kaggle/working/feature_importances_full.csv"\n'
    't0 = _t.time()\n'
    'preds_A = lgbm_stage3(cutoff, horizon_dates, dev=SMOKE_MODE)\n'
    'print(f"[blend] member A (seed=42):   {_t.time()-t0:.0f}s  shape={preds_A.shape}")\n'
    'os.environ["FAVORITA_IMPORTANCE_PATH"] = ""\n'
    '\n'
    '# Member B — seed=7\n'
    'LGB_PARAMS.update({"seed": 7})\n'
    't0 = _t.time()\n'
    'preds_B = lgbm_stage3(cutoff, horizon_dates, dev=SMOKE_MODE)\n'
    'print(f"[blend] member B (seed=7):    {_t.time()-t0:.0f}s")\n'
    '\n'
    '# Member C — seed=1300\n'
    'LGB_PARAMS.update({"seed": 1300})\n'
    't0 = _t.time()\n'
    'preds_C = lgbm_stage3(cutoff, horizon_dates, dev=SMOKE_MODE)\n'
    'print(f"[blend] member C (seed=1300): {_t.time()-t0:.0f}s")\n'
    '\n'
    '# Blend — simple mean\n'
    'preds = preds_A.copy()\n'
    'preds["unit_sales_pred"] = (\n'
    '    preds_A["unit_sales_pred"] +\n'
    '    preds_B["unit_sales_pred"] +\n'
    '    preds_C["unit_sales_pred"]\n'
    ') / 3\n'
    'print(f"\\n[blend] {len(preds):,} rows  total={time.time()-t_train_start:.0f}s")\n'
    'print(f"Training + blend wall-clock: {time.time() - t_train_start:.1f}s")\n'
    'print(f"Predictions shape:   {preds.shape}")\n'
)


def build_notebook(stage7_text: str) -> str:
    with open(TEMPLATE) as f:
        nb = json.load(f)

    # Cell 6: new lgbm_stage3.py (72-feat, TRAIN_DAYS=56, n_est=200)
    nb["cells"][6]["source"] = "%%writefile /kaggle/working/models/lgbm_stage3.py\n" + stage7_text

    # Cell 8: 3-seed blend
    nb["cells"][8]["source"] = _CELL8

    with open(OUT_NB, "w") as f:
        json.dump(nb, f, indent=1)
    sz = pathlib.Path(OUT_NB).stat().st_size / 1024
    print(f"  Notebook written: {OUT_NB}  ({sz:.1f} KB)")
    return OUT_NB


def smoke_test(stage7_text: str):
    print(f"\n[Stage7 smoke] host={socket.gethostname()}", flush=True)
    print("[Stage7 smoke] Loading 72-feature module at n_estimators=5 dev=True...", flush=True)
    mod = _load_mod(stage7_text, "lgbm_stage3_s7_smoke")
    mod.LGB_PARAMS.update({
        "objective": "regression", "metric": "rmse",
        "n_estimators": 5, "learning_rate": 0.05,
        "num_leaves": 63, "min_child_samples": 100,
        "bagging_fraction": 1.0, "bagging_freq": 5,
        "feature_fraction": 0.8, "verbose": -1, "n_jobs": 2, "seed": 42,
    })
    os.environ["FAVORITA_IMPORTANCE_PATH"] = ""
    cutoff = pd.Timestamp("2017-06-14")
    hdates = pd.date_range("2017-06-14", periods=16, freq="D")
    t0 = time.time()
    preds = mod.lgbm_stage3(cutoff, hdates, dev=True)
    elapsed = time.time() - t0
    n_rows = len(preds)
    expected = 7802 * 16
    assert n_rows == expected, f"Expected {expected} rows, got {n_rows}"
    print(f"\n[Stage7 smoke] PASS  n_rows={n_rows}  elapsed={elapsed:.0f}s")
    print("[Stage7 smoke] Rule 7: exact 72-feat code path exercised on the box ✓")


# Subprocess benchmark — written to a temp .py and executed in isolation
_BENCH_PY = """\
import importlib.util, os, pathlib, resource, sys, tempfile, time
import pandas as pd

DEV_DATA, TEXT_FILE, REPO, TOOLS_DIR = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.environ["FAVORITA_DATA_ROOT"]       = DEV_DATA
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""
for p in [TOOLS_DIR, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

text = pathlib.Path(TEXT_FILE).read_text()
tmp = pathlib.Path(tempfile.mkdtemp()) / "lgbm_stage3.py"
tmp.write_text(text)
spec = importlib.util.spec_from_file_location("lgbm_bench_s7", tmp)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

mod.LGB_PARAMS.update({
    "objective": "regression", "metric": "rmse",
    "n_estimators": 100,  # same as TRAIN_DAYS=28 baseline for fair comparison
    "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100,
    "bagging_fraction": 1.0, "bagging_freq": 5,
    "feature_fraction": 0.8, "verbose": -1, "n_jobs": 2, "seed": 42,
})

cutoff = pd.Timestamp("2017-06-14")
hdates = pd.date_range("2017-06-14", periods=16, freq="D")
t0 = time.time()
preds = mod.lgbm_stage3(cutoff, hdates, dev=True)
elapsed = time.time() - t0
mx = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # kB on Linux
print(f"BENCH_RESULT elapsed={elapsed:.1f} peak_rss_kb={mx} rows={len(preds)}")
"""


def memory_bench(stage7_text: str):
    print(f"\n[Stage7 bench] Subprocess-isolated peak RSS at TRAIN_DAYS=56, dev=True...", flush=True)
    td = pathlib.Path(tempfile.mkdtemp())
    text_file = td / "lgbm_s7.py"
    text_file.write_text(stage7_text)
    bench_file = td / "bench.py"
    bench_file.write_text(_BENCH_PY)

    py = sys.executable
    t0 = time.time()
    r = subprocess.run(
        [py, str(bench_file), DEV_DATA, str(text_file), REPO, TOOLS_DIR],
        capture_output=True, text=True,
    )
    wall = time.time() - t0

    if r.returncode != 0:
        print(f"  BENCH FAILED (exit {r.returncode})")
        print("  stderr:", r.stderr[-800:])
        return

    peak_gb_dev56 = None
    for line in r.stdout.splitlines():
        if line.startswith("BENCH_RESULT"):
            parts = dict(p.split("=") for p in line.split()[1:])
            peak_kb = int(parts["peak_rss_kb"])
            peak_gb_dev56 = peak_kb / 1e6
            elapsed_s = float(parts["elapsed"])
            print(f"  Dev (2 stores) TRAIN_DAYS=56 n_est=100: "
                  f"peak RSS = {peak_gb_dev56:.2f} GB  elapsed={elapsed_s:.0f}s  "
                  f"(wall={wall:.0f}s)")
            break

    if peak_gb_dev56 is None:
        print("  Could not parse BENCH_RESULT from:", r.stdout[-300:])
        return

    # Extrapolate to full Kaggle scale
    # Known anchors from previous subprocess benchmark:
    #   dev (2 stores), TRAIN_DAYS=28, n_est=100: 1.42 GB (from stage6 psutil logs)
    #   full (54 stores), TRAIN_DAYS=28, n_est=100: 13.9 GB (prior benchmark)
    DEV28 = 1.42
    FULL28 = 13.9

    # Scale: assume fixed overhead ~0.5 GB; variable portion scales full/dev at same TRAIN_DAYS
    FIXED = 0.5
    var_dev28  = DEV28  - FIXED
    var_full28 = FULL28 - FIXED
    var_ratio  = var_full28 / var_dev28          # pairs scale factor: 13.4/0.92 ≈ 14.6

    var_dev56  = peak_gb_dev56 - FIXED
    var_full56 = var_dev56 * var_ratio
    full56_est = FIXED + var_full56

    td_ratio = peak_gb_dev56 / DEV28            # raw scale from TRAIN_DAYS=28→56 at dev

    print(f"\n  Extrapolation model (fixed={FIXED} GB overhead):")
    print(f"    dev28={DEV28:.2f}GB  →  dev56={peak_gb_dev56:.2f}GB  "
          f"(TRAIN_DAYS ratio {td_ratio:.2f}×)")
    print(f"    full/dev variable scale (known): {var_ratio:.1f}×")
    print(f"    full56 estimate: {FIXED} + {var_dev56:.2f} × {var_ratio:.1f} = {full56_est:.1f} GB")
    print(f"\n  Kaggle budget: 30 GB  (OS baseline ~2 GB)")
    print(f"  Single-member peak estimate: {full56_est:.1f} GB")
    margin = 30 - 2 - full56_est
    if margin > 0:
        print(f"  Margin: {margin:.1f} GB  → WITHIN BUDGET ✓")
    else:
        print(f"  Margin: {margin:.1f} GB  → EXCEEDS USABLE BUDGET — RISK ✗")
    print(f"\n  Note: n_estimators=200 (Stage 7) vs 100 (bench) — LGB tree storage "
          f"is <50 MB × 16 models, negligible vs X matrix. Peak is training-X dominated.")
    print(f"  3-member blend runs members sequentially — peak = single-member peak.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="run local smoke test")
    ap.add_argument("--bench", action="store_true", help="run memory benchmark")
    args = ap.parse_args()

    t_total = time.time()
    print(f"[Stage7] host={socket.gethostname()}  TRAIN_DAYS=56  n_estimators=200  72 features")

    print("\n[Stage7] Building 72-feature text (patch_lgbm + un-override + P1-P5 + A1-A5)...")
    text = _build_stage7_text()
    print("  patch_lgbm ✓  TRAIN_DAYS=56 ✓  n_estimators=200 ✓  P1-P5 ✓  A1-A5 ✓")
    n_feat = _verify_72(text)
    print(f"  FEATURE_NAMES count: {n_feat} ✓")

    print("\n[Stage7] Building Kaggle notebook...")
    build_notebook(text)

    if args.smoke:
        smoke_test(text)

    if args.bench:
        memory_bench(text)

    print(f"\n[Stage7] Done  total={time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
