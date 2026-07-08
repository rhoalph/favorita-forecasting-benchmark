"""
Stage 5 W3 FINAL — confirmation run of the finale configuration.

All three members use the SAME pruned w2c22 feature set (79 features):
  - is_regional_holiday removed (Stage 6 prune ruling)
  - cluster_agg_rm30 removed (Stage 6 prune ruling)

Members differ only by seed:
  A: seed=42   B: seed=7   C: seed=1300

Blend: simple average of A+B+C predictions (via cache — 9 model runs total).

Side-effect: saves per-origin feature importances from member A (seed=42)
to w3_imp_<date>.csv files — used by stage5_stage6.py for ablation.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import socket
import sys
import tempfile
import time

import pandas as pd

# ── dove-local paths ─────────────────────────────────────────────────────────
DOVE_HOME = pathlib.Path.home()
REPO      = str(DOVE_HOME / "favorita")
TOOLS_DIR = str(DOVE_HOME / "favorita" / ".tools")
DEV_DATA  = str(DOVE_HOME / "favorita" / "w2data")

os.environ["FAVORITA_DATA_ROOT"]       = DEV_DATA
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""   # default: skip; overridden per-origin for member A

for p in [TOOLS_DIR, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gen_notebook as gn
from eval.backtest import backtest

W3F_OUT = str(DOVE_HOME / "favorita" / "w3_final_results.csv")
IMP_DIR = str(DOVE_HOME / "favorita")   # importance CSVs written here

STAGE5_ORIGINS = [
    pd.Timestamp("2017-06-14"),
    pd.Timestamp("2017-07-05"),
    pd.Timestamp("2017-07-26"),
]

W2C22_PRUNED = {
    "objective":         "regression",
    "metric":            "rmse",
    "n_estimators":      100,
    "learning_rate":     0.05,
    "num_leaves":        63,
    "min_child_samples": 100,
    "bagging_fraction":  1.0,
    "bagging_freq":      5,
    "feature_fraction":  0.8,
    "verbose":           -1,
    "n_jobs":            2,
}

# ── Member C patches (same as stage5_w3_worker.py) ───────────────────────────
OLD_C1 = (
    '_F5_FEAT_NAMES: list[str] = [\n'
    '    "dom", "month", "days_to_payday",\n'
    '    "is_nat_holiday", "days_to_nat_hol", "days_since_nat_hol",\n'
    '    # NOTEBOOK: "is_earthquake" pruned — zero by construction for all 2017 cutoffs\n'
    '    # (quake 2016-04-16 predates earliest training window for any 2017 cutoff)\n'
    '    "is_regional_holiday", "is_local_holiday",\n'
    ']'
)
NEW_C1 = (
    '_F5_FEAT_NAMES: list[str] = [\n'
    '    "dom", "month", "days_to_payday",\n'
    '    "is_nat_holiday", "days_to_nat_hol", "days_since_nat_hol",\n'
    '    # NOTEBOOK: "is_earthquake" pruned — zero by construction for all 2017 cutoffs\n'
    '    # (quake 2016-04-16 predates earliest training window for any 2017 cutoff)\n'
    '    # Stage6: "is_regional_holiday" pruned\n'
    '    "is_local_holiday",\n'
    ']'
)
OLD_C2 = (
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
NEW_C2 = (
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
OLD_C3 = (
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
NEW_C3 = (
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
OLD_C4 = (
    '_F6_FEAT_NAMES: list[str] = [\n'
    '    "store_agg_rm30", "item_agg_rm30",\n'
    '    "family_agg_rm30", "class_agg_rm30", "cluster_agg_rm30",\n'
    ']'
)
NEW_C4 = (
    '_F6_FEAT_NAMES: list[str] = [\n'
    '    "store_agg_rm30", "item_agg_rm30",\n'
    '    "family_agg_rm30", "class_agg_rm30",\n'
    '    # Stage6: "cluster_agg_rm30" pruned\n'
    ']'
)
OLD_C5 = (
    '    f6_inf_feats = [\n'
    '        _hier_agg_vec(rm30_inf, grp_store),\n'
    '        _hier_agg_vec(rm30_inf, grp_item),\n'
    '        _hier_agg_vec(rm30_inf, grp_family),\n'
    '        _hier_agg_vec(rm30_inf, grp_class),\n'
    '        _hier_agg_vec(rm30_inf, grp_cluster),\n'
    '    ]'
)
NEW_C5 = (
    '    f6_inf_feats = [\n'
    '        _hier_agg_vec(rm30_inf, grp_store),\n'
    '        _hier_agg_vec(rm30_inf, grp_item),\n'
    '        _hier_agg_vec(rm30_inf, grp_family),\n'
    '        _hier_agg_vec(rm30_inf, grp_class),\n'
    '        # Stage6: cluster_agg_rm30 pruned\n'
    '    ]'
)

PRUNE_PATCHES = [
    ("P1", OLD_C1, NEW_C1), ("P2", OLD_C2, NEW_C2), ("P3", OLD_C3, NEW_C3),
    ("P4", OLD_C4, NEW_C4), ("P5", OLD_C5, NEW_C5),
]


def _build_pruned_text() -> str:
    text = gn.patch_lgbm(gn.lgbm_orig)
    for label, old, new in PRUNE_PATCHES:
        count = text.count(old)
        assert count == 1, f"Patch {label}: anchor not found exactly once ({count})"
        text = text.replace(old, new, 1)
    for _, old, _ in PRUNE_PATCHES:
        assert old not in text, "Patch failed — original still present"
    return text


def _load_mod(lgbm_text: str) -> object:
    tmp = pathlib.Path(tempfile.mkdtemp()) / "lgbm_stage3.py"
    tmp.write_text(lgbm_text)
    spec = importlib.util.spec_from_file_location("lgbm_stage3_w3f", tmp)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if pathlib.Path(W3F_OUT).exists():
        print(f"ABORT: {W3F_OUT} already exists. Delete to re-run.")
        sys.exit(1)

    print(f"[w3final] host={socket.gethostname()}", flush=True)
    t_start = time.time()

    pruned_text = _build_pruned_text()
    print("[w3final] Pruned text verified (79 features)", flush=True)

    # Single module for all 3 members — seed differs only via LGB_PARAMS
    mod = _load_mod(pruned_text)

    cache: dict = {}

    def _make_fn(name: str, seed: int, save_imp: bool):
        mod.LGB_PARAMS.update({**W2C22_PRUNED, "seed": seed})

        def fn(cutoff, horizon_dates, dev=True):
            key = (name, str(cutoff))
            if key not in cache:
                if save_imp:
                    imp_path = str(pathlib.Path(IMP_DIR) / f"w3_imp_{cutoff.date()}.csv")
                    os.environ["FAVORITA_IMPORTANCE_PATH"] = imp_path
                else:
                    os.environ["FAVORITA_IMPORTANCE_PATH"] = ""
                t0 = time.time()
                preds = mod.lgbm_stage3(cutoff, horizon_dates, dev)
                os.environ["FAVORITA_IMPORTANCE_PATH"] = ""
                cache[key] = preds
                print(f"\n  [{name}] origin={cutoff.date()}  {time.time()-t0:.0f}s  cached", flush=True)
            else:
                print(f"  [{name}] origin={cutoff.date()}  cache hit", flush=True)
            return cache[key]
        return fn

    def _blend_fn(cutoff, horizon_dates, dev=True):
        parts = [cache[(m, str(cutoff))] for m in ("A", "B", "C")]
        blended = parts[0].copy()
        blended["unit_sales_pred"] = (
            parts[0]["unit_sales_pred"] +
            parts[1]["unit_sales_pred"] +
            parts[2]["unit_sales_pred"]
        ) / 3.0
        return blended

    all_rows = []
    members = [
        ("A", 42,   True,  "seed=42 [saves importances]"),
        ("B", 7,    False, "seed=7"),
        ("C", 1300, False, "seed=1300"),
    ]

    for name, seed, save_imp, desc in members:
        print(f"\n{'='*64}", flush=True)
        print(f"  MEMBER {name}  [{desc}]", flush=True)
        print(f"{'='*64}", flush=True)
        fn = _make_fn(name, seed, save_imp)
        results = backtest(fn, origins=STAGE5_ORIGINS, dev=True)
        results["member"] = name
        all_rows.append(results)
        for _, row in results.iterrows():
            print(f"    {name}  origin={row['origin'].date()}  NWRMSLE={row['nwrmsle']:.6f}")

    print(f"\n{'='*64}", flush=True)
    print("  BLEND  (A+B+C simple average — cache hits only)", flush=True)
    print(f"{'='*64}", flush=True)
    blend_results = backtest(_blend_fn, origins=STAGE5_ORIGINS, dev=True)
    blend_results["member"] = "blend"
    all_rows.append(blend_results)
    for _, row in blend_results.iterrows():
        print(f"    blend  origin={row['origin'].date()}  NWRMSLE={row['nwrmsle']:.6f}")

    combined = pd.concat(all_rows, ignore_index=True)
    pivot = combined.pivot(index="member", columns="origin", values="nwrmsle")
    pivot.columns = [str(c.date()) for c in pivot.columns]
    origins_str = [str(o.date()) for o in STAGE5_ORIGINS]
    pivot["mean"] = pivot[origins_str].mean(axis=1)

    print(f"\n{'='*72}")
    print("  W3 FINAL RESULTS")
    print(f"{'='*72}")
    header = f"{'member':8s}  " + "  ".join(f"{c:12s}" for c in origins_str) + f"  {'mean':10s}"
    print(header)
    print("-" * len(header))
    for m in ["A", "B", "C", "blend"]:
        row = pivot.loc[m]
        print(f"{m:8s}  " + "  ".join(f"{row[c]:.6f}    " for c in origins_str)
              + f"{row['mean']:.6f}")

    best_single = pivot.loc[["A", "B", "C"], "mean"].idxmin()
    blend_mean  = pivot.loc["blend", "mean"]
    best_mean   = pivot.loc[best_single, "mean"]
    delta       = blend_mean - best_mean
    blend_wins  = sum(pivot.loc["blend", c] < pivot.loc[best_single, c] for c in origins_str)

    print(f"\n  Blend Δ vs best single ({best_single}): "
          + (f"+{delta:.6f}" if delta >= 0 else f"{delta:.6f}")
          + f"  [{blend_wins}/3 origins]")
    if abs(delta) < 0.001:
        print(f"  |Δ| = {abs(delta):.6f} < 0.001 → NEUTRAL ZONE")

    # Check importance files were written
    imp_files = sorted(pathlib.Path(IMP_DIR).glob("w3_imp_*.csv"))
    print(f"\n  Importance files saved: {[f.name for f in imp_files]}")

    combined["machine"] = socket.gethostname()
    combined.to_csv(W3F_OUT, index=False)
    print(f"\n[w3final] saved: {W3F_OUT}")
    print(f"[w3final] total elapsed: {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
