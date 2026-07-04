"""
dataguard.reader — cutoff-enforcing parquet access layer.

All public functions enforce: returned rows have date < cutoff.

DOCUMENTED LEAKAGE EXCEPTIONS (see __init__.py for full rationale).
Two tables may be loaded without date filtering via allow_future=True:

  1. "test"     — competition-provided onpromotion flags for the 16-day
                  prediction window.  Retailers know their own promo
                  schedules in advance; the competition legitimately
                  supplies this column in test.csv.

  2. "holidays" — a published government/company calendar.  Real
                  forecasters know next week's public holidays today.
                  Loading holidays past the cutoff is NOT leakage.

No other table accepts allow_future=True.  Oil prices and transaction
counts are genuinely unknowable in advance and remain strictly filtered.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

_DATA_ROOT = Path(os.environ.get("FAVORITA_DATA_ROOT", Path(__file__).parent.parent / "data"))

# Tables that carry a "date" column and must be cutoff-filtered.
_DATED_TABLES = {"train", "test", "oil", "transactions", "holidays"}

# Tables without a date column — returned as-is.
_STATIC_TABLES = {"stores", "items"}

# Tables for which allow_future=True is permitted.
_ALLOW_FUTURE_TABLES = {"test", "holidays"}


def _parquet_path(table: str, dev: bool) -> Path:
    if dev:
        path = _DATA_ROOT / "dev" / f"{table}.parquet"
        if not path.exists():
            # fall back to full table for static lookups and non-dev-sliced tables
            path = _DATA_ROOT / f"{table}.parquet"
    else:
        path = _DATA_ROOT / f"{table}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Parquet not found: {path}")
    return path


def load(
    table: str,
    cutoff: pd.Timestamp | str | None = None,
    *,
    dev: bool = True,
    allow_future: bool = False,
) -> pd.DataFrame:
    """
    Return a DataFrame for `table`.

    Parameters
    ----------
    table : str
        One of: train, test, oil, transactions, holidays, stores, items.
    cutoff : Timestamp or str
        Upper bound (exclusive).  Rows with date >= cutoff are dropped.
        Required for dated tables unless allow_future=True.
    dev : bool
        When True, reads from data/dev/ (2-store slice).  Set False only
        for the final Kaggle notebook run.
    allow_future : bool
        LEAKAGE EXCEPTION — legal ONLY for "test" and "holidays".
        Skips the date filter so callers can access:
          - test:     competition-supplied onpromotion for the forecast window
          - holidays: known-in-advance public/regional calendar
        Raises ValueError for any other table.
    """
    if allow_future and table not in _ALLOW_FUTURE_TABLES:
        raise ValueError(
            f"allow_future is only valid for tables {sorted(_ALLOW_FUTURE_TABLES)}. "
            f"Called with table='{table}'. "
            "Oil and transactions are genuinely unknowable in advance."
        )

    path = _parquet_path(table, dev=dev)
    df = pd.read_parquet(path)

    if table in _STATIC_TABLES:
        return df

    if allow_future:
        # LEAKAGE EXCEPTION: return without date restriction.
        # "test"     -> competition onpromotion schedule for forecast window.
        # "holidays" -> known-in-advance calendar.
        return df

    if cutoff is None:
        raise ValueError(f"cutoff is required for table='{table}'")

    cutoff = pd.Timestamp(cutoff)

    if "date" not in df.columns:
        raise KeyError(f"Table '{table}' has no 'date' column; cannot apply cutoff.")

    mask = df["date"] < cutoff
    return df.loc[mask].reset_index(drop=True)


def load_stores(dev: bool = True) -> pd.DataFrame:
    """Convenience wrapper — stores has no date column."""
    return load("stores", dev=dev)


def load_items(dev: bool = True) -> pd.DataFrame:
    """Convenience wrapper — items has no date column."""
    return load("items", dev=dev)
