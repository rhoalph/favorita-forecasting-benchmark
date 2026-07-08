"""
Stage 5 W3 — blend worker.
Anchor config: w2c22 (nl=63, mc=100, bagging=1.0, feature=0.8).

Members:
  A : w2c22, seed=42          — standard anchor
  B : w2c22, seed=7           — seed diversity
  C : w2c22, seed=42, pruned  — minus cluster_agg_rm30 and is_regional_holiday
                                 (doubles as Stage 6 prune probe for both features)

Blend: simple average of A+B+C unit_sales_pred.
Prediction cache: each model runs once per origin — blend uses cached predictions.
Selection rule: blend adopted only if beats best single member on ≥2/3 origins AND mean.
|Δ| < 0.001 → neutral zone, human decides.

PRE-FLIGHT CHECK: aborts if W3 output CSV already exists.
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
os.environ["FAVORITA_IMPORTANCE_PATH"] = ""

for p in [TOOLS_DIR, REPO]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gen_notebook as gn
from eval.backtest import backtest

W3_OUT = str(DOVE_HOME / "favorita" / "w3_results.csv")

STAGE5_ORIGINS = [
    pd.Timestamp("2017-06-14"),
    pd.Timestamp("2017-07-05"),
    pd.Timestamp("2017-07-26"),
]

W2C22_PARAMS = {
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
    "seed":              42,
}

# ── Member C extra patches (applied after standard gn.patch_lgbm patches) ───
# Anchors on EQ1/EQ2/EQ3 output — must match exactly what patch_lgbm produces.

# C1: remove "is_regional_holiday" from _F5_FEAT_NAMES (anchors on EQ1 output)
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
    '    # W3C: "is_regional_holiday" pruned — Stage 6 prune probe\n'
    '    "is_local_holiday",\n'
    ']'
)

# C2: remove pair_reg_hol from training f5_feats (anchors on EQ2 output)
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
    '            # W3C: is_regional_holiday removed — Stage 6 prune probe\n'
    '            pair_loc_hol[:, t_idx].flatten(),\n'
    '        ]'
)

# C3: remove reg_set line from inference f5_inf_feats (anchors on EQ3 output)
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
    '            # W3C: is_regional_holiday removed — Stage 6 prune probe\n'
    '            np.array([1.0 if (store_city[s],  d_date) in loc_set else 0.0 for s, _ in pairs_list], "float32"),\n'
    '        ]'
)

# C4: remove "cluster_agg_rm30" from _F6_FEAT_NAMES (anchors on original source)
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
    '    # W3C: "cluster_agg_rm30" pruned — Stage 6 prune probe\n'
    ']'
)

# C5: remove grp_cluster from inference f6_inf_feats (anchors on original source)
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
    '        # W3C: cluster_agg_rm30 pruned — Stage 6 prune probe\n'
    '    ]'
)

C_PATCHES = [
    ("C1", OLD_C1, NEW_C1),
    ("C2", OLD_C2, NEW_C2),
    ("C3", OLD_C3, NEW_C3),
    ("C4", OLD_C4, NEW_C4),
    ("C5", OLD_C5, NEW_C5),
]


def _load_mod(lgbm_text: str) -> object:
    tmp = pathlib.Path(tempfile.mkdtemp()) / "lgbm_stage3.py"
    tmp.write_text(lgbm_text)
    spec = importlib.util.spec_from_file_location("lgbm_stage3_w3", tmp)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _apply_c_patches(base_text: str) -> str:
    text = base_text
    for label, old, new in C_PATCHES:
        count = text.count(old)
        assert count == 1, f"W3 patch {label}: anchor not found exactly once (found {count})"
        text = text.replace(old, new, 1)
    # Sanity checks — verify original anchors are gone (i.e. each patch was applied).
    # Do NOT check for the feature name strings themselves: comments in NEW_Cx still
    # reference them by name (e.g. "# W3C: "is_regional_holiday" pruned"), so
    # presence of the name string in text is expected and not an error.
    for label, old, _ in C_PATCHES:
        assert old not in text, \
            f"W3 patch {label}: original anchor still present after replacement"
    return text


def main():
    # ── Pre-flight idempotency check ─────────────────────────────────────────
    if pathlib.Path(W3_OUT).exists():
        print(f"ABORT: W3 output already exists: {W3_OUT}")
        print("Delete it manually if re-running intentionally.")
        sys.exit(1)

    print(f"[w3] host={socket.gethostname()}", flush=True)
    print(f"[w3] origins: {[str(o.date()) for o in STAGE5_ORIGINS]}", flush=True)
    t_start = time.time()

    # ── Build modules ─────────────────────────────────────────────────────────
    print("[w3] patching notebook...", flush=True)
    base_text = gn.patch_lgbm(gn.lgbm_orig)
    c_text    = _apply_c_patches(base_text)
    print("[w3] Module C patches applied and verified (79 features: −is_regional_holiday, −cluster_agg_rm30)", flush=True)

    mod_ab = _load_mod(base_text)   # A and B share same code, different seeds
    mod_c  = _load_mod(c_text)

    # ── Prediction cache (populated by member runs, consumed by blend) ────────
    pred_cache: dict[tuple, pd.DataFrame] = {}

    def _make_fn(mod, name, params):
        """Return a backtest-compatible predict function backed by pred_cache."""
        mod.LGB_PARAMS.update(params)

        def fn(cutoff, horizon_dates, dev=True):
            key = (name, str(cutoff))
            if key not in pred_cache:
                t0 = time.time()
                preds = mod.lgbm_stage3(cutoff, horizon_dates, dev)
                pred_cache[key] = preds
                print(f"\n  [{name}] origin={cutoff.date()}  {time.time()-t0:.0f}s  cached", flush=True)
            else:
                print(f"  [{name}] origin={cutoff.date()}  cache hit", flush=True)
            return pred_cache[key]
        return fn

    def _blend_fn(cutoff, horizon_dates, dev=True):
        parts = [pred_cache[(m, str(cutoff))] for m in ("A", "B", "C")]
        blended = parts[0].copy()
        blended["unit_sales_pred"] = (
            parts[0]["unit_sales_pred"] +
            parts[1]["unit_sales_pred"] +
            parts[2]["unit_sales_pred"]
        ) / 3.0
        return blended

    # ── Member A (seed=42) ────────────────────────────────────────────────────
    params_A = {**W2C22_PARAMS, "seed": 42}
    params_B = {**W2C22_PARAMS, "seed": 7}
    params_C = {**W2C22_PARAMS, "seed": 42}

    all_rows = []
    members = [
        ("A", mod_ab, params_A, "seed=42"),
        ("B", mod_ab, params_B, "seed=7"),
        ("C", mod_c,  params_C, "seed=42 −is_regional_holiday −cluster_agg_rm30"),
    ]

    for name, mod, params, desc in members:
        print(f"\n{'='*64}", flush=True)
        print(f"  MEMBER {name}  [{desc}]", flush=True)
        print(f"{'='*64}", flush=True)
        fn = _make_fn(mod, name, params)
        results = backtest(fn, origins=STAGE5_ORIGINS, dev=True)
        results["member"] = name
        all_rows.append(results)
        for _, row in results.iterrows():
            print(f"    {name}  origin={row['origin'].date()}  NWRMSLE={row['nwrmsle']:.6f}")

    # ── Blend (cache hits — no extra model runs) ──────────────────────────────
    print(f"\n{'='*64}", flush=True)
    print("  BLEND  (A+B+C simple average — using cached predictions)", flush=True)
    print(f"{'='*64}", flush=True)
    blend_results = backtest(_blend_fn, origins=STAGE5_ORIGINS, dev=True)
    blend_results["member"] = "blend"
    all_rows.append(blend_results)
    for _, row in blend_results.iterrows():
        print(f"    blend  origin={row['origin'].date()}  NWRMSLE={row['nwrmsle']:.6f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    combined = pd.concat(all_rows, ignore_index=True)
    pivot = combined.pivot(index="member", columns="origin", values="nwrmsle")
    pivot.columns = [str(c.date()) for c in pivot.columns]
    origins_str = [str(o.date()) for o in STAGE5_ORIGINS]
    pivot["mean"] = pivot[origins_str].mean(axis=1)

    best_single_mean = pivot.loc[["A", "B", "C"], "mean"].min()
    best_single_name = pivot.loc[["A", "B", "C"], "mean"].idxmin()
    blend_mean = pivot.loc["blend", "mean"]
    delta_vs_best = blend_mean - best_single_mean

    print(f"\n{'='*72}")
    print("  W3 RESULTS SUMMARY")
    print(f"{'='*72}")
    header = f"{'member':8s}  " + "  ".join(f"{c:12s}" for c in origins_str) + f"  {'mean':10s}"
    print(header)
    print("-" * len(header))
    for m in ["A", "B", "C", "blend"]:
        row = pivot.loc[m]
        print(f"{m:8s}  " + "  ".join(f"{row[c]:.6f}    " for c in origins_str)
              + f"{row['mean']:.6f}")

    print(f"\n  Best single member: {best_single_name}  mean={best_single_mean:.6f}")
    print(f"  Blend mean:         {blend_mean:.6f}  Δ vs best single: "
          + (f"+{delta_vs_best:.6f}" if delta_vs_best >= 0 else f"{delta_vs_best:.6f}"))

    blend_origin_wins = sum(
        pivot.loc["blend", c] < pivot.loc[best_single_name, c] for c in origins_str
    )
    blend_mean_win = blend_mean < best_single_mean

    print(f"\n  BLEND vs best-single ({best_single_name}):")
    for c in origins_str:
        d = pivot.loc["blend", c] - pivot.loc[best_single_name, c]
        s = "+" if d >= 0 else ""
        win = "↓win" if d < 0 else "↑lose"
        print(f"    {c}: blend={pivot.loc['blend', c]:.6f}  {best_single_name}={pivot.loc[best_single_name, c]:.6f}  Δ={s}{d:.6f}  [{win}]")

    print(f"\n  Blend wins on {blend_origin_wins}/3 origins, mean={'↑' if blend_mean_win else '↓'}")

    print(f"\n  MEMBER C PRUNE EVIDENCE (Stage 6 probe):")
    for c in origins_str:
        d = pivot.loc["C", c] - pivot.loc["A", c]
        s = "+" if d >= 0 else ""
        print(f"    {c}: C={pivot.loc['C', c]:.6f}  A={pivot.loc['A', c]:.6f}  Δ={s}{d:.6f}")
    d_mean = pivot.loc["C", "mean"] - pivot.loc["A", "mean"]
    s = "+" if d_mean >= 0 else ""
    print(f"    mean: C={pivot.loc['C', 'mean']:.6f}  A={pivot.loc['A', 'mean']:.6f}  Δ={s}{d_mean:.6f}")
    print(f"    Interpretation: Δ>0 → both features contribute; Δ<0 → net dead weight")

    # ── Proposed verdict ──────────────────────────────────────────────────────
    print(f"\n  PROPOSED VERDICT (blend adoption):")
    if blend_origin_wins >= 2 and blend_mean_win:
        sign = "+" if delta_vs_best >= 0 else ""
        print(f"  PROPOSED: ADOPT blend  ({blend_origin_wins}/3 origins, mean Δ={sign}{delta_vs_best:.6f})")
        if abs(delta_vs_best) < 0.001:
            print(f"  |Δ| = {abs(delta_vs_best):.6f} < 0.001 → NEUTRAL ZONE — human decides")
    else:
        print(f"  PROPOSED: keep best single member ({best_single_name})  "
              f"— blend does not beat it on ≥2/3 origins AND mean")
    print("  *** Verdict is PROPOSED — please confirm or override. ***")
    print(f"{'='*72}")

    # ── Save ──────────────────────────────────────────────────────────────────
    combined["machine"] = socket.gethostname()
    combined.to_csv(W3_OUT, index=False)
    print(f"\n[w3] saved: {W3_OUT}")
    print(f"[w3] total elapsed: {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
