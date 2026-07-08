"""
Stage 5 W2 worker — parametric HP search.

Usage:
  python3 stage5_w2_worker.py <start_idx> <end_idx> <out_csv>
  start_idx, end_idx: slice into W2_GRID (end exclusive)

Run one instance per worker assignment. Each worker runs its configs
serially and saves one row per (config, origin) to out_csv.

Machine variants:
  tucan: uses stage5_runner  (n_jobs=-1 in BASE_PARAMS)
  dove:  uses stage5_runner_dove (n_jobs=2 in BASE_PARAMS)

This script auto-detects machine by hostname.
"""
from __future__ import annotations

import sys
import time
import socket
import pandas as pd
from itertools import product

# --- W2 config grid: 24 configs + 1 "deeper_ref" baseline ---
# num_leaves × min_child_samples × bagging_fraction × feature_fraction
_GRID_PARAMS = list(product([31, 63], [20, 50, 100], [0.8, 1.0], [0.8, 1.0]))

W2_GRID: list[tuple[str, dict]] = []
for i, (nl, mc, ss, cs) in enumerate(_GRID_PARAMS):
    name = f"w2c{i:02d}_nl{nl}_mc{mc}_ss{int(ss*10):02d}_cs{int(cs*10):02d}"
    overrides = {
        "num_leaves":       nl,
        "min_child_samples": mc,
        "bagging_fraction": ss,
        "feature_fraction": cs,
    }
    W2_GRID.append((name, overrides))

# Index 24: "deeper" — dove's primary comparison baseline (exact W1 deeper params)
# Tucan runs the same params as "deeper_ref" independently for cross-check.
W2_GRID.append((
    "deeper",
    {
        "num_leaves":       63,
        "min_child_samples": 50,
        "bagging_fraction": 0.8,
        "feature_fraction": 0.9,   # original W1 base feature_fraction
    }
))
# Total: 25 configs (indices 0-24); dove runs all 25, tucan runs deeper_ref separately


def main():
    if len(sys.argv) != 4:
        print("Usage: stage5_w2_worker.py <start_idx> <end_idx> <out_csv>")
        sys.exit(1)

    start = int(sys.argv[1])
    end   = int(sys.argv[2])
    out   = sys.argv[3]

    configs = W2_GRID[start:end]
    print(f"[worker] host={socket.gethostname()}  configs={start}..{end-1}  "
          f"n={len(configs)}  out={out}", flush=True)

    # Auto-detect runner by hostname
    hostname = socket.gethostname()
    if "dove" in hostname.lower():
        from stage5_runner_dove import run_config, STAGE5_ORIGINS
    else:
        from stage5_runner import run_config, STAGE5_ORIGINS

    t_worker_start = time.time()
    all_rows = []

    for cfg_name, overrides in configs:
        t0 = time.time()
        print(f"\n[{cfg_name}] starting  t={time.time()-t_worker_start:.0f}s", flush=True)
        results = run_config(cfg_name, overrides, origins=STAGE5_ORIGINS)
        for _, row in results.iterrows():
            print(f"  origin={row['origin'].date()}  NWRMSLE={row['nwrmsle']:.6f}", flush=True)
        all_rows.append(results)
        elapsed = time.time() - t0
        print(f"[{cfg_name}] done  {elapsed:.0f}s", flush=True)

    combined = pd.concat(all_rows, ignore_index=True)
    combined["machine"] = socket.gethostname()
    combined.to_csv(out, index=False)
    print(f"\n[worker] finished  total={time.time()-t_worker_start:.0f}s  saved: {out}")


if __name__ == "__main__":
    main()
