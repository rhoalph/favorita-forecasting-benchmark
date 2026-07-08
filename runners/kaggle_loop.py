#!/usr/bin/env python3
"""
Kaggle notebook loop — four subcommands:
  push [--smoke]   build push dir, patch SMOKE_MODE if needed, kaggle kernels push
  status           poll kaggle kernels status with timestamped prints until done
  fetch            kaggle kernels output → RESULTS_DIR
  report           print log tail from output notebook + submission.csv check

NOTE: competitions submit is deliberately ABSENT and must never be added.
"""
import argparse, json, shutil, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

# ── constants ────────────────────────────────────────────────────────────────
KERNEL_SLUG   = "rhoalpha/notebook0a43abd374"
NB_SRC        = Path("/home/tucan/favorita-benchmark/notebooks/favorita_stage7_finale.ipynb")
PUSH_DIR      = Path("/tmp/kaggle_push")
RESULTS_DIR   = Path("/home/tucan/favorita-benchmark/kaggle_results")
CODE_FILE     = "favorita_calibration.ipynb"   # name used inside push dir

VERIFY_DIR    = Path("/tmp/kaggle_verify")

KERNEL_META = {
    "id":                  KERNEL_SLUG,
    "title":               "notebook0a43abd374",
    "code_file":           CODE_FILE,
    "language":            "python",
    "kernel_type":         "notebook",
    "is_private":          True,
    "enable_gpu":          False,
    "enable_tpu":          False,
    "enable_internet":     False,
    "keywords":            [],
    "dataset_sources":     [],
    "kernel_sources":      [],
    "competition_sources": ["favorita-grocery-sales-forecasting"],
    "model_sources":       [],
    "machine_shape":       None,
}

# ── helpers ──────────────────────────────────────────────────────────────────
def ts():
    return datetime.now(timezone.utc).strftime("%H:%M:%S")

def run(cmd, **kw):
    """Run a shell command, stream output, return CompletedProcess."""
    return subprocess.run(cmd, **kw)

def cell_text(cell) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src

def extract_cell_stdout(nb: dict) -> str:
    """Concatenate all cell stdout from an executed notebook."""
    lines = []
    for i, cell in enumerate(nb.get("cells", [])):
        for out in cell.get("outputs", []):
            otype = out.get("output_type", "")
            if otype == "stream" and out.get("name") == "stdout":
                text = out.get("text", "")
                if isinstance(text, list):
                    text = "".join(text)
                if text:
                    lines.append(text.rstrip())
            elif otype in ("display_data", "execute_result"):
                data = out.get("data", {}).get("text/plain", "")
                if isinstance(data, list):
                    data = "".join(data)
                if data:
                    lines.append(data.rstrip())
    return "\n".join(lines)

def parse_kaggle_log(log_path: Path) -> str:
    """Parse Kaggle's NDJSON execution log → plain stdout text."""
    text = log_path.read_text(encoding="utf-8")
    # Log starts with '[' then comma-separated JSON objects, possibly trailing ']'
    # Strip the outer array brackets and parse each entry
    lines_out = []
    for raw_line in text.splitlines():
        raw_line = raw_line.strip().lstrip(",").strip()
        if not raw_line or raw_line in ("[", "]"):
            continue
        try:
            entry = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if entry.get("stream_name") == "stdout":
            data = entry.get("data", "")
            if data:
                lines_out.append(data.rstrip("\n"))
    return "\n".join(lines_out)

# ── push ─────────────────────────────────────────────────────────────────────
def cmd_push(smoke: bool):
    if PUSH_DIR.exists():
        shutil.rmtree(PUSH_DIR)
    PUSH_DIR.mkdir(parents=True)

    # Load notebook and optionally patch SMOKE_MODE
    nb = json.loads(NB_SRC.read_text())
    patched = False
    for cell in nb["cells"]:
        src = cell_text(cell)
        if smoke and "SMOKE_MODE = False" in src:
            new_src = src.replace(
                "SMOKE_MODE = False   # Set True for a fast end-to-end smoke test (~2 min)",
                "SMOKE_MODE = True    # KAGGLE_LOOP: smoke run"
            )
            if new_src == src:
                # fallback: any variant of the line
                new_src = src.replace("SMOKE_MODE = False", "SMOKE_MODE = True")
            if isinstance(cell["source"], list):
                # rebuild list preserving line boundaries
                cell["source"] = [l + ("\n" if not l.endswith("\n") else "")
                                   for l in new_src.splitlines(keepends=True)]
                # fix last element
                cell["source"][-1] = cell["source"][-1].rstrip("\n")
            else:
                cell["source"] = new_src
            patched = True
            break

    if smoke and not patched:
        print("ERROR: could not find 'SMOKE_MODE = False' in cell sources")
        sys.exit(1)

    mode_label = "SMOKE" if smoke else "REAL"
    print(f"[{ts()}] push: mode={mode_label}  smoke_patched={patched and smoke}")

    # Write notebook
    nb_dst = PUSH_DIR / CODE_FILE
    nb_dst.write_text(json.dumps(nb, indent=1))
    print(f"[{ts()}] notebook written → {nb_dst}  ({nb_dst.stat().st_size/1024:.1f} KB)")

    # Write kernel-metadata.json
    meta_dst = PUSH_DIR / "kernel-metadata.json"
    meta_dst.write_text(json.dumps(KERNEL_META, indent=2))
    print(f"[{ts()}] kernel-metadata.json written")
    print(f"         id={KERNEL_META['id']}")
    print(f"         competition_sources={KERNEL_META['competition_sources']}")
    print(f"         enable_internet={KERNEL_META['enable_internet']}  enable_gpu={KERNEL_META['enable_gpu']}")

    # Push
    print(f"[{ts()}] running: kaggle kernels push -p {PUSH_DIR}")
    result = run(["kaggle", "kernels", "push", "-p", str(PUSH_DIR)],
                 capture_output=True, text=True)
    print(result.stdout.strip())
    if result.stderr.strip():
        print("[stderr]", result.stderr.strip())
    if result.returncode != 0:
        print(f"ERROR: kaggle kernels push exited {result.returncode}")
        sys.exit(1)
    print(f"[{ts()}] push complete — kernel: {KERNEL_SLUG}")
    verify_push(smoke)

# ── verify ────────────────────────────────────────────────────────────────────
def verify_push(smoke: bool):
    """Pull uploaded kernel source; verify SMOKE_MODE line matches push mode.

    Prints the line verbatim with PASS/FAIL.  Exits non-zero on mismatch or
    if the line cannot be found — either outcome aborts the caller.
    """
    if VERIFY_DIR.exists():
        shutil.rmtree(VERIFY_DIR)
    VERIFY_DIR.mkdir(parents=True)

    print(f"[{ts()}] post-push verify — pulling uploaded source...")
    last_err = ""
    for attempt in range(1, 7):
        result = run(
            ["kaggle", "kernels", "pull", KERNEL_SLUG, "-p", str(VERIFY_DIR)],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            break
        last_err = (result.stderr + result.stdout).strip()
        wait = 5 * attempt
        print(f"[{ts()}] pull attempt {attempt}/6 failed: {last_err}  (retry in {wait}s)")
        time.sleep(wait)
    else:
        print(f"[{ts()}] VERIFY FAILED — kernel pull failed after 6 attempts")
        print(f"         {last_err}")
        sys.exit(1)

    nbs = sorted(VERIFY_DIR.rglob("*.ipynb"))
    if not nbs:
        print(f"[{ts()}] VERIFY FAILED — no .ipynb in pulled source")
        print(f"         contents: {sorted(str(f) for f in VERIFY_DIR.rglob('*'))}")
        sys.exit(1)

    nb = json.loads(nbs[0].read_text())
    smoke_line = None
    for cell in nb.get("cells", []):
        for raw in cell_text(cell).splitlines():
            if raw.strip().startswith("SMOKE_MODE ="):
                smoke_line = raw.strip()
                break
        if smoke_line is not None:
            break

    if smoke_line is None:
        print(f"[{ts()}] VERIFY FAILED — SMOKE_MODE assignment not found in uploaded notebook")
        sys.exit(1)

    expected = "True" if smoke else "False"
    ok = smoke_line.startswith(f"SMOKE_MODE = {expected}")
    tag = "--smoke" if smoke else "real"
    verdict = "PASS" if ok else "FAIL"
    print(f"[{ts()}] UPLOAD VERIFY {verdict} [{tag}]: {smoke_line}")
    if not ok:
        print(f"[{ts()}]   expected SMOKE_MODE = {expected}; aborting.")
        sys.exit(1)
    shutil.rmtree(VERIFY_DIR)

# ── status ───────────────────────────────────────────────────────────────────
def cmd_status(poll_seconds: int = 30):
    print(f"[{ts()}] polling {KERNEL_SLUG} every {poll_seconds}s  (Ctrl-C to stop)")
    last = None
    while True:
        result = run(["kaggle", "kernels", "status", KERNEL_SLUG],
                     capture_output=True, text=True)
        line = (result.stdout.strip() or result.stderr.strip())
        if line != last:
            print(f"[{ts()}] {line}")
            last = line
        # Detect terminal states
        low = line.lower()
        if "complete" in low:
            print(f"[{ts()}] DONE — kernel finished successfully.")
            return 0
        if "error" in low or "cancel" in low:
            print(f"[{ts()}] DONE — kernel finished with error/cancellation.")
            return 1
        time.sleep(poll_seconds)

# ── fetch ────────────────────────────────────────────────────────────────────
def cmd_fetch():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{ts()}] fetching outputs of {KERNEL_SLUG} → {RESULTS_DIR}")
    result = run(
        ["kaggle", "kernels", "output", KERNEL_SLUG,
         "-p", str(RESULTS_DIR), "-o"],
        capture_output=True, text=True
    )
    out = (result.stdout + result.stderr).strip()
    print(out)
    if result.returncode != 0:
        print(f"ERROR: kaggle kernels output exited {result.returncode}")
        sys.exit(1)
    files = sorted(RESULTS_DIR.iterdir())
    print(f"[{ts()}] fetched {len(files)} file(s):")
    for f in files:
        print(f"  {f.name}  ({f.stat().st_size:,} bytes)")

# ── report ───────────────────────────────────────────────────────────────────
def cmd_report(tail_lines: int = 60):
    if not RESULTS_DIR.exists():
        print(f"ERROR: {RESULTS_DIR} does not exist — run 'fetch' first")
        sys.exit(1)

    # Prefer .log (Kaggle NDJSON); fall back to output .ipynb
    log_files = sorted(RESULTS_DIR.glob("*.log"))
    nb_files   = sorted(RESULTS_DIR.glob("*.ipynb"))

    if log_files:
        log_path = log_files[0]
        print(f"[{ts()}] reading Kaggle log: {log_path.name}")
        log = parse_kaggle_log(log_path)
    elif nb_files:
        nb_path = nb_files[0]
        print(f"[{ts()}] reading output notebook: {nb_path.name}")
        nb = json.loads(nb_path.read_text())
        log = extract_cell_stdout(nb)
    else:
        print(f"ERROR: no .log or .ipynb found in {RESULTS_DIR}")
        print("Files present:", [f.name for f in RESULTS_DIR.iterdir()])
        sys.exit(1)

    if not log:
        print("[warn] no stdout found — execution may have failed")
    else:
        lines = log.splitlines()
        print(f"\n{'─'*60}")
        print(f"  LOG TAIL (last {tail_lines} lines of stdout)")
        print(f"{'─'*60}")
        for line in lines[-tail_lines:]:
            print(line)

    # Check SMOKE banner
    smoke_ok = "SMOKE MODE COMPLETE" in log
    print(f"\n{'─'*60}")
    print(f"  SMOKE MODE COMPLETE banner : {'✓  FOUND' if smoke_ok else '✗  NOT FOUND'}")

    # Check submission.csv
    sub_path = RESULTS_DIR / "submission.csv"
    if sub_path.exists():
        with open(sub_path, "rb") as fh:
            row_count = sum(1 for _ in fh) - 1   # minus header
        expected = 3_370_464
        row_ok = row_count == expected
        print(f"  submission.csv             : ✓  EXISTS  {row_count:,} rows  "
              f"{'PASS' if row_ok else f'FAIL (expected {expected:,})'}")
    else:
        print(f"  submission.csv             : not present in {RESULTS_DIR}")

    print(f"{'─'*60}\n")

# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Kaggle notebook loop")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push", help="push notebook to Kaggle")
    p_push.add_argument("--smoke", action="store_true",
                        help="patch SMOKE_MODE=True before pushing")

    p_status = sub.add_parser("status", help="poll kernel status")
    p_status.add_argument("--interval", type=int, default=30,
                          help="poll interval in seconds (default 30)")

    sub.add_parser("fetch", help="download kernel outputs to RESULTS_DIR")

    p_report = sub.add_parser("report", help="show log tail + submission check")
    p_report.add_argument("--tail", type=int, default=60,
                          help="number of log lines to show (default 60)")

    args = ap.parse_args()

    if args.cmd == "push":
        cmd_push(smoke=args.smoke)
    elif args.cmd == "status":
        sys.exit(cmd_status(poll_seconds=args.interval))
    elif args.cmd == "fetch":
        cmd_fetch()
    elif args.cmd == "report":
        cmd_report(tail_lines=args.tail)

if __name__ == "__main__":
    main()
