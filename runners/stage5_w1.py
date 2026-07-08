"""
Stage 5 — W1: Config comparison (3 configs × 3 origins).

Configs:
  base    — current notebook params (lr=0.05, leaves=31, n_est=100, min_child=20)
  deeper  — num_leaves=63, min_child_samples=50 (richer trees, controls overfit with min_child)
  slower  — lr=0.02, n_est=250 (same leaves, more boosting rounds at smaller step)

Winner criterion: must beat base on ≥2 of 3 origins AND on the mean.
Verdict is PROPOSED to user — not decided here.
"""
from __future__ import annotations

import time
import pandas as pd
from stage5_runner import run_config, STAGE5_ORIGINS

CONFIGS = [
    ("base",   {}),
    ("deeper", {"num_leaves": 63, "min_child_samples": 50}),
    ("slower", {"learning_rate": 0.02, "n_estimators": 250}),
]

def main():
    t0 = time.time()
    all_results = []

    for config_name, overrides in CONFIGS:
        res = run_config(config_name, overrides)
        all_results.append(res)
        # Per-origin progress print
        for _, row in res.iterrows():
            print(f"    {row['config']:8s}  origin={row['origin'].date()}  "
                  f"NWRMSLE={row['nwrmsle']:.6f}  n_rows={row['n_rows']:,}", flush=True)

    combined = pd.concat(all_results, ignore_index=True)

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*74}")
    print("  W1 CONFIG COMPARISON — per-origin NWRMSLE  (dev slice: 2 stores)")
    print(f"{'='*74}")

    pivot = combined.pivot(index="config", columns="origin", values="nwrmsle")
    pivot.columns = [str(c.date()) for c in pivot.columns]
    pivot["mean"] = pivot.mean(axis=1)
    pivot["beats_base"] = ""

    base_row = pivot.loc["base"]
    origin_cols = [c for c in pivot.columns if c not in ("mean", "beats_base")]

    for cfg in pivot.index:
        if cfg == "base":
            continue
        n_wins = sum(pivot.loc[cfg, c] < base_row[c] for c in origin_cols)
        mean_win = pivot.loc[cfg, "mean"] < base_row["mean"]
        pivot.at[cfg, "beats_base"] = f"{n_wins}/3 origins, mean={'✓' if mean_win else '✗'}"

    # Print pivot
    header = f"{'config':8s}  " + "  ".join(f"{c:12s}" for c in origin_cols) + f"  {'mean':10s}  beats_base"
    print(header)
    print("-" * len(header))
    for cfg in pivot.index:
        row_vals = "  ".join(f"{pivot.loc[cfg, c]:.6f}    " for c in origin_cols)
        print(f"{cfg:8s}  {row_vals}{pivot.loc[cfg, 'mean']:.6f}    {pivot.loc[cfg, 'beats_base']}")

    print(f"\nTotal elapsed: {time.time()-t0:.0f}s")
    print(f"{'='*74}")

    # ── Proposed verdict ──────────────────────────────────────────────────────
    print("\n  PROPOSED VERDICT (W1):")
    print("  Winner criterion: beat base on ≥2/3 origins AND on the mean.")
    print()
    candidates = []
    for cfg in pivot.index:
        if cfg == "base":
            continue
        n_wins = sum(pivot.loc[cfg, c] < base_row[c] for c in origin_cols)
        mean_win = pivot.loc[cfg, "mean"] < base_row["mean"]
        if n_wins >= 2 and mean_win:
            candidates.append((cfg, pivot.loc[cfg, "mean"]))
    if candidates:
        candidates.sort(key=lambda x: x[1])
        best = candidates[0][0]
        delta = pivot.loc[best, "mean"] - base_row["mean"]
        sign = "+" if delta >= 0 else ""
        print(f"  PROPOSED: {best!r} — beats base on {sum(pivot.loc[best, c] < base_row[c] for c in origin_cols)}/3 origins")
        print(f"  Mean Δ vs base: {sign}{delta:.6f}")
        print(f"  |Δ| = {abs(delta):.6f}  {'→ <0.001 neutral, human decides' if abs(delta) < 0.001 else ''}")
    else:
        print("  No config beats base on ≥2/3 origins AND mean.")
        print("  PROPOSED: keep base — no clear winner among alternatives.")
    print()
    print("  *** Verdict is PROPOSED — please confirm or override. ***")
    print(f"{'='*74}")

    # Save raw results
    out_path = "/home/tucan/stage5_w1_results.csv"
    combined.to_csv(out_path, index=False)
    print(f"\n  Raw results saved: {out_path}")


if __name__ == "__main__":
    main()
