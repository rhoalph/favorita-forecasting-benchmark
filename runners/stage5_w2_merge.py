"""
Stage 5 W2 — merge dove CSVs + tucan CSV → master table.

Usage: python3 stage5_w2_merge.py
  Rsyncs dove CSVs, merges, prints 25-config table with per-origin scores,
  cross-check (dove deeper vs tucan deeper_ref), and proposed winner.
"""
from __future__ import annotations
import subprocess, sys, pathlib, pandas as pd

DOVE_CSV_DIR = "/home/dove/favorita"
TUCAN_DIR    = "/home/tucan"
MERGE_OUT    = "/home/tucan/stage5_w2_results.csv"

DOVE_CSVS  = ["w2_dove_0.csv", "w2_dove_1.csv", "w2_dove_2.csv"]
TUCAN_CSV  = "w2_tucan.csv"

DEEPER_NAME = "deeper"      # dove's baseline at index 24

W1_DEEPER   = {             # W1 scores for context (not used in selection)
    "2017-06-14": 0.553669,
    "2017-07-05": 0.548453,
    "2017-07-26": 0.551577,
    "mean":        0.551233,
}

ORIGINS = ["2017-06-14", "2017-07-05", "2017-07-26"]


def rsync_dove_csvs():
    for csv in DOVE_CSVS:
        src = f"dove:{DOVE_CSV_DIR}/{csv}"
        dst = f"{TUCAN_DIR}/{csv}"
        r = subprocess.run(["rsync", "-av", src, dst], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"ERROR rsyncing {csv}: {r.stderr}")
            sys.exit(1)
        print(f"  rsynced {csv}")


def load_all() -> pd.DataFrame:
    dfs = []
    for csv in DOVE_CSVS:
        p = pathlib.Path(TUCAN_DIR) / csv
        if not p.exists():
            print(f"MISSING: {p}")
            sys.exit(1)
        dfs.append(pd.read_csv(p))

    tucan_p = pathlib.Path(TUCAN_DIR) / TUCAN_CSV
    if not tucan_p.exists():
        print(f"MISSING: {tucan_p}")
        sys.exit(1)
    # rename tucan "deeper" → "deeper_ref" for clarity in the table
    tucan_df = pd.read_csv(tucan_p)
    tucan_df["config"] = tucan_df["config"].replace({"deeper": "deeper_ref"})
    dfs.append(tucan_df)

    combined = pd.concat(dfs, ignore_index=True)
    combined["origin_str"] = combined["origin"].apply(
        lambda x: str(pd.Timestamp(x).date())
    )
    return combined


def build_pivot(df: pd.DataFrame) -> pd.DataFrame:
    pivot = df.pivot_table(
        index="config", columns="origin_str", values="nwrmsle", aggfunc="first"
    )
    pivot = pivot[ORIGINS]
    pivot["mean"] = pivot[ORIGINS].mean(axis=1)
    return pivot


def main():
    print("=== W2 MERGE ===")
    print("Rsyncing dove CSVs...")
    rsync_dove_csvs()

    print("\nLoading all CSVs...")
    df = load_all()
    print(f"  {len(df)} rows loaded ({df['config'].nunique()} unique configs)")

    df.to_csv(MERGE_OUT, index=False)
    print(f"  master CSV saved: {MERGE_OUT}")

    pivot = build_pivot(df)

    # ── Cross-check: dove "deeper" vs tucan "deeper_ref" ─────────────────────
    print(f"\n{'='*72}")
    print("  CROSS-CHECK: dove 'deeper' vs tucan 'deeper_ref'")
    print(f"{'='*72}")
    cross_ok = True
    if DEEPER_NAME not in pivot.index:
        print(f"  ERROR: '{DEEPER_NAME}' not found in merged data!")
        sys.exit(1)
    if "deeper_ref" not in pivot.index:
        print(f"  ERROR: 'deeper_ref' not found in merged data!")
        sys.exit(1)

    for col in ORIGINS:
        dove_score  = pivot.loc[DEEPER_NAME,   col]
        tucan_score = pivot.loc["deeper_ref",  col]
        delta       = abs(dove_score - tucan_score)
        flag = "FLAG" if delta > 0.001 else "ok"
        print(f"  {col}: dove={dove_score:.6f}  tucan={tucan_score:.6f}  |Δ|={delta:.6f}  [{flag}]")
        if flag == "FLAG":
            cross_ok = False

    if cross_ok:
        print("  Cross-check PASS — no origin diverges > 0.001")
    else:
        print("  *** Cross-check FLAG — environment drift suspected; report before verdict ***")

    # ── Full 25-config table ──────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print("  W2 FULL TABLE — per-origin NWRMSLE (dove baseline: 'deeper')")
    print(f"{'='*90}")
    header = f"{'config':40s}  {'2017-06-14':12s}  {'2017-07-05':12s}  {'2017-07-26':12s}  {'mean':10s}"
    print(header)
    print("-" * len(header))

    # Sort by mean score ascending (lower = better)
    pivot_sorted = pivot.sort_values("mean")

    deeper_row = pivot.loc[DEEPER_NAME]
    for cfg in pivot_sorted.index:
        row = pivot_sorted.loc[cfg]
        marker = " ← BASELINE" if cfg == DEEPER_NAME else (
                  " ← cross-check" if cfg == "deeper_ref" else ""
        )
        # delta vs deeper per origin
        beats = sum(row[c] < deeper_row[c] for c in ORIGINS)
        mean_win = row["mean"] < deeper_row["mean"]
        win_str = f" [{beats}/3 origins, mean={'↑' if mean_win else '↓'}]" if cfg not in (DEEPER_NAME, "deeper_ref") else ""
        print(
            f"{cfg:40s}  {row[ORIGINS[0]]:.6f}      {row[ORIGINS[1]]:.6f}      "
            f"{row[ORIGINS[2]]:.6f}      {row['mean']:.6f}{marker}{win_str}"
        )

    # ── W1 deeper reference row ───────────────────────────────────────────────
    print(f"\n  W1 deeper (prior reference, n_jobs=-1 tucan):")
    print(
        f"  {'(W1 deeper)':40s}  {W1_DEEPER['2017-06-14']:.6f}      "
        f"{W1_DEEPER['2017-07-05']:.6f}      {W1_DEEPER['2017-07-26']:.6f}      "
        f"{W1_DEEPER['mean']:.6f}  ← W1 baseline"
    )

    # ── Proposed winner ───────────────────────────────────────────────────────
    print(f"\n{'='*90}")
    print("  PROPOSED WINNER")
    print("  Rule: beat 'deeper' on ≥2/3 origins AND on the mean")
    print(f"{'='*90}")

    candidates = []
    for cfg in pivot.index:
        if cfg in (DEEPER_NAME, "deeper_ref"):
            continue
        beats = sum(pivot.loc[cfg, c] < deeper_row[c] for c in ORIGINS)
        mean_win = pivot.loc[cfg, "mean"] < deeper_row["mean"]
        if beats >= 2 and mean_win:
            delta_mean = pivot.loc[cfg, "mean"] - deeper_row["mean"]
            candidates.append((cfg, pivot.loc[cfg, "mean"], beats, delta_mean))

    if not cross_ok:
        print("\n  *** BLOCKED: cross-check flag must be resolved before verdict ***")
        return

    if candidates:
        candidates.sort(key=lambda x: x[1])   # sort by mean score ascending
        best_name, best_mean, best_wins, best_delta = candidates[0]
        sign = "+" if best_delta >= 0 else ""
        print(f"\n  PROPOSED: '{best_name}'")
        print(f"    beats deeper on {best_wins}/3 origins")
        print(f"    mean Δ vs deeper: {sign}{best_delta:.6f}")
        if abs(best_delta) < 0.001:
            print(f"    |Δ| = {abs(best_delta):.6f} < 0.001 → NEUTRAL ZONE — human decides")
        print(f"\n  All qualifying configs ({len(candidates)}):")
        for c, m, w, d in candidates:
            s = "+" if d >= 0 else ""
            print(f"    {c}  mean={m:.6f}  wins={w}/3  Δ={s}{d:.6f}"
                  + ("  [neutral]" if abs(d) < 0.001 else ""))
    else:
        print("\n  No config beats 'deeper' on ≥2/3 origins AND on the mean.")
        print("  PROPOSED: keep 'deeper' as the W3 base — no improvement found.")

    print(f"\n  *** Verdict is PROPOSED — please confirm or override. ***")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()
