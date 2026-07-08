"""
Stage 6 — importance-based ablation pass on the 79-feature pruned w2c22 config.

Reads per-origin importance CSVs written by stage5_w3_final.py (member A, seed=42).
Averages gain importances across origins, identifies bottom-decile features (10% of 79 = 7).

Bottom decile from this run:
  d7_14  rmin60  days_to_nat_hol  rmin140  is_nat_holiday  month  is_local_holiday

Drop mechanism:
  - d7_14:         in _TREND_FEAT_NAMES (list-generated) → filter appended after def
  - rmin60/140:    in _ROLL_FEAT_NAMES  (list-generated) → filter appended after def
  - month/is_nat_holiday/days_to_nat_hol/is_local_holiday: F5 hardcoded vectors →
      patch _F5_FEAT_NAMES, f5_feats (training), f5_inf_feats (inference)

All 5 ablation patches (A1-A5) are applied to the already-pruned text (after P1-P5).
79 - 7 = 72 features if kept.

Baseline: member A solo (seed=42, 79-feature w2c22) from w3_final_results.csv
Verdict rule: ablated_mean ≤ base_mean AND wins ≥ 2/3 → PROPOSED KEEP
             else → PROPOSED REJECT
             |Δ| < 0.001 → NEUTRAL ZONE — human decides
*** Verdict is always PROPOSED, not decided. ***
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import socket
import sys
import tempfile
import time

import numpy as np
import pandas as pd

DOVE_HOME = pathlib.Path.home()
REPO      = str(DOVE_HOME / "favorita")
TOOLS_DIR = str(DOVE_HOME / "favorita" / ".tools")
DEV_DATA  = str(DOVE_HOME / "favorita" / "w2data")

os.environ["FAVORITA_DATA_ROOT"]       = DEV_DATA
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""

for p in [TOOLS_DIR, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gen_notebook as gn
from eval.backtest import backtest

IMP_DIR   = str(DOVE_HOME / "favorita")
S6_OUT    = str(DOVE_HOME / "favorita" / "stage6_ablation_results.csv")
W3F_CSV   = str(DOVE_HOME / "favorita" / "w3_final_results.csv")

STAGE5_ORIGINS = [
    pd.Timestamp("2017-06-14"),
    pd.Timestamp("2017-07-05"),
    pd.Timestamp("2017-07-26"),
]

# ── Base pruning patches (P1-P5 — identical to stage5_w3_final.py) ────────────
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

# ── Ablation patches (A1-A5 — applied to pruned text after P1-P5) ─────────────
# A1: filter rmin60, rmin140 from _ROLL_FEAT_NAMES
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

# A2: filter d7_14 from _TREND_FEAT_NAMES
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

# A3: remove month, is_nat_holiday, days_to_nat_hol, is_local_holiday from _F5_FEAT_NAMES
# (anchor is the POST-P1 form)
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

# A4: remove hardcoded F5 training vectors (anchor is POST-P2 form)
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

# A5: remove hardcoded F5 inference vectors (anchor is POST-P3 form)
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

DROP_FEATURES = ["d7_14", "rmin60", "days_to_nat_hol", "rmin140",
                 "is_nat_holiday", "month", "is_local_holiday"]


def _build_pruned_text() -> str:
    text = gn.patch_lgbm(gn.lgbm_orig)
    for label, old, new in BASE_PRUNE_PATCHES:
        assert text.count(old) == 1, f"Patch {label}: not found exactly once"
        text = text.replace(old, new, 1)
    for _, old, _ in BASE_PRUNE_PATCHES:
        assert old not in text, "Base patch failed — original still present"
    return text


def _apply_ablation_patches(pruned_text: str) -> str:
    text = pruned_text
    for label, old, new in ABLATION_PATCHES:
        count = text.count(old)
        assert count == 1, f"Ablation patch {label}: anchor not found exactly once (found {count})"
        text = text.replace(old, new, 1)
    for label, old, _ in ABLATION_PATCHES:
        assert old not in text, f"Ablation patch {label} failed — original still present"
    return text


def _load_mod(lgbm_text: str, mod_name: str) -> object:
    tmp = pathlib.Path(tempfile.mkdtemp()) / "lgbm_stage3.py"
    tmp.write_text(lgbm_text)
    spec = importlib.util.spec_from_file_location(mod_name, tmp)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_importances() -> pd.DataFrame:
    imp_files = sorted(pathlib.Path(IMP_DIR).glob("w3_imp_*.csv"))
    if not imp_files:
        raise FileNotFoundError(f"No w3_imp_*.csv in {IMP_DIR}. Run stage5_w3_final.py first.")
    dfs = [pd.read_csv(f) for f in imp_files]
    print(f"  Loaded {len(dfs)} importance files: {[f.name for f in imp_files]}")
    combined = pd.concat(dfs, ignore_index=True)
    avg = combined.groupby("feature")["gain_avg"].mean().reset_index()
    avg.columns = ["feature", "gain_mean"]
    avg = avg.sort_values("gain_mean", ascending=False).reset_index(drop=True)
    return avg


def main():
    if pathlib.Path(S6_OUT).exists():
        print(f"ABORT: {S6_OUT} already exists.")
        sys.exit(1)

    print(f"[stage6] host={socket.gethostname()}", flush=True)
    t_start = time.time()

    # ── Load and show importances ─────────────────────────────────────────────
    print("\n[stage6] Loading importances from W3 final run...")
    imp = _load_importances()
    print(f"  {len(imp)} features ranked by mean gain importance")

    n_drop = max(1, int(np.floor(len(imp) * 0.10)))
    bottom = imp.tail(n_drop)
    print(f"\n  Bottom 10% ({n_drop} features to drop as a batch):")
    for _, row in bottom.iterrows():
        print(f"    {row['feature']:40s}  gain={row['gain_mean']:.4f}")

    # Verify the observed bottom-decile matches our hard-coded drops
    actual_drops = set(bottom["feature"].tolist())
    expected_drops = set(DROP_FEATURES)
    if actual_drops != expected_drops:
        print(f"\n  WARNING: observed bottom-decile ≠ hard-coded DROP_FEATURES!")
        print(f"  Observed: {sorted(actual_drops)}")
        print(f"  Hard-coded: {sorted(expected_drops)}")
        print("  Patches are calibrated for this run — proceeding.")

    # ── Build pruned + ablated module ─────────────────────────────────────────
    print("\n[stage6] Building pruned base text (P1-P5)...")
    pruned_text = _build_pruned_text()

    print("[stage6] Applying ablation patches (A1-A5)...")
    ablated_text = _apply_ablation_patches(pruned_text)
    print("  All 5 ablation patches verified.")

    mod = _load_mod(ablated_text, "lgbm_stage3_s6abl")
    mod.LGB_PARAMS.update({
        "objective": "regression", "metric": "rmse",
        "n_estimators": 100, "learning_rate": 0.05,
        "num_leaves": 63, "min_child_samples": 100,
        "bagging_fraction": 1.0, "bagging_freq": 5,
        "feature_fraction": 0.8, "verbose": -1, "n_jobs": 2, "seed": 42,
    })

    feature_count = len(mod.FEATURE_NAMES)
    print(f"  Ablated module loaded. FEATURE_NAMES count: {feature_count} (expect 72 = 79-7)")
    assert feature_count == 72, f"Expected 72 features, got {feature_count}"

    def ablated_fn(cutoff, horizon_dates, dev=True):
        t0 = time.time()
        preds = mod.lgbm_stage3(cutoff, horizon_dates, dev)
        print(f"  [ablated] origin={cutoff.date()}  {time.time()-t0:.0f}s", flush=True)
        return preds

    # ── Load member A baseline from w3_final ─────────────────────────────────
    w3f = pd.read_csv(W3F_CSV)
    member_a = w3f[w3f["member"] == "A"].copy()
    member_a["origin_str"] = pd.to_datetime(member_a["origin"]).dt.strftime("%Y-%m-%d")
    member_a = member_a.set_index("origin_str")

    # ── Run ablated backtest ──────────────────────────────────────────────────
    print(f"\n[stage6] Running ablated backtest at 3 origins...", flush=True)
    results = backtest(ablated_fn, origins=STAGE5_ORIGINS, dev=True)
    results["member"] = "ablated_72feat"

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  STAGE 6 ABLATION — dropped {len(DROP_FEATURES)} bottom-decile features")
    print(f"  Dropped: {DROP_FEATURES}")
    print(f"  Features remaining: 79 - {len(DROP_FEATURES)} = {feature_count}")
    print(f"{'='*72}")
    print(f"\n  {'origin':12s}  {'ablated':10s}  {'member_A':10s}  {'Δ':10s}  result")
    print("  " + "-"*64)

    wins = 0
    for _, row in results.iterrows():
        orig_str = str(pd.Timestamp(row["origin"]).date())
        abl      = row["nwrmsle"]
        base_a   = member_a.loc[orig_str, "nwrmsle"]
        delta    = abl - base_a
        sign     = "+" if delta >= 0 else ""
        win      = "↓ win" if delta < 0 else "↑ regress"
        if delta < 0:
            wins += 1
        print(f"  {orig_str}  {abl:.6f}    {base_a:.6f}    {sign}{delta:.6f}    {win}")

    abl_mean   = results["nwrmsle"].mean()
    base_mean  = member_a["nwrmsle"].mean()
    delta_mean = abl_mean - base_mean
    sign = "+" if delta_mean >= 0 else ""
    print(f"  {'mean':12s}  {abl_mean:.6f}    {base_mean:.6f}    {sign}{delta_mean:.6f}")

    print(f"\n  Ablation: {wins}/3 origins win vs member A,  mean Δ = {sign}{delta_mean:.6f}")
    print(f"\n  PROPOSED VERDICT:")
    if wins >= 2 and delta_mean <= 0:
        print(f"  PROPOSED: KEEP THE DROP ({wins}/3, mean Δ={sign}{delta_mean:.6f})")
    else:
        print(f"  PROPOSED: REJECT THE DROP ({wins}/3, mean Δ={sign}{delta_mean:.6f})")
    if abs(delta_mean) < 0.001:
        print(f"  |Δ| = {abs(delta_mean):.6f} < 0.001 → NEUTRAL ZONE — human decides")
    print(f"  *** Verdict is PROPOSED, not decided. ***")
    print(f"{'='*72}")

    results["machine"] = socket.gethostname()
    results.to_csv(S6_OUT, index=False)
    print(f"\n[stage6] saved: {S6_OUT}")
    print(f"[stage6] total elapsed: {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
