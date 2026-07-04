"""
dataguard.reader — cutoff-enforcing parquet access layer.

All public functions enforce: returned rows have date < cutoff.

LEAKAGE EXCEPTION (see __init__.py for rationale):
  load("test", cutoff, allow_future_onpromotion=True) skips the date
  filter so callers can access competition-provided promo flags for the
  forecast window.  No other table accepts this flag.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

_DATA_ROOT = Path(os.environ.get("FAVORITA_DATA_ROOT", Path(__file__).parent.parent / "data"))

# Tables that carry a "date" column and must be cutoff-filtered.
_DATED_TABLES = {"train", "test", "oil", "transactions", "holidays"}

# Tables without a date column — returned as-is (stores, items).
_STATIC_TABLES = {"stores", "items"}


def _parquet_path(table: str, dev: bool) -> Path:
    if dev:
        path = _DATA_ROOT / "dev" / f"{table}.parquet"
        if not path.exists():
            # fall back to full table for static lookups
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
    allow_future_onpromotion: bool = False,
) -> pd.DataFrame:
    """
    Return a DataFrame for `table`.

    Parameters
    ----------
    table : str
        One of: train, test, oil, transactions, holidays, stores, items.
    cutoff : Timestamp or str
        Upper bound (exclusive).  Rows with date >= cutoff are dropped.
        Required for dated tables unless allow_future_onpromotion is True.
    dev : bool
        When True, reads from data/dev/ (2-store slice).  Set False only
        for the final Kaggle notebook run.
    allow_future_onpromotion : bool
        LEAKAGE EXCEPTION — legal ONLY for the "test" table.
        Returns test rows without date filtering so downstream code can
        join the competition-supplied promo schedule for the forecast window.
        Raises ValueError if used with any table other than "test".
    """
    if allow_future_onpromotion and table != "test":
        raise ValueError(
            "allow_future_onpromotion is only valid for table='test'. "
            f"Called with table='{table}'."
        )

    path = _parquet_path(table, dev=dev)
    df = pd.read_parquet(path)

    if table in _STATIC_TABLES:
        return df

    if allow_future_onpromotion:
        # LEAKAGE EXCEPTION: return competition-provided onpromotion for
        # the full test window without date restriction.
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
