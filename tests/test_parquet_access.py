"""
Lint: no direct pd.read_parquet calls outside dataguard/.

All parquet access must go through dataguard.load() so the cutoff
enforcement layer is never bypassed.
"""
from pathlib import Path

ROOT = Path(__file__).parent.parent
_SKIP_DIRS = {"dataguard", "tests", "venv312", ".pyenv", "__pycache__", ".cache", ".venv", "eval", "review_copy"}


def test_no_direct_parquet_reads():
    violations = []
    for pyfile in ROOT.rglob("*.py"):
        parts = set(pyfile.relative_to(ROOT).parts)
        if parts & _SKIP_DIRS or any(p.startswith(".") for p in pyfile.relative_to(ROOT).parts):
            continue
        try:
            text = pyfile.read_text()
        except Exception:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if "read_parquet" in line and not line.lstrip().startswith("#"):
                violations.append(f"  {pyfile.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not violations, (
        "Direct read_parquet calls found outside dataguard — route through dataguard.load:\n"
        + "\n".join(violations)
    )
