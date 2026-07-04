"""
dataguard.reader — cutoff-enforcing parquet access layer.

All public functions enforce: returned rows have date < cutoff.

DOCUMENTED LEAKAGE EXCEPTIONS (see __init__.py for full rationale).
Three tables may be loaded for future dates via allow_future=True:

  1. "test"     — competition-provided onpromotion flags for the 16-day
                  prediction window.  Retailers know their own promo
                  schedules in advance; the competition legitimately
                  supplies this column in test.csv.

  2. "holidays" — a published government/company calendar.  Real
                  forecasters know next week's public holidays today.
                  Loading holidays past the cutoff is NOT leakage.

  3. "train"    — onpromotion for the forecast horizon only.
                  Same known-in-advance rationale as exceptions 1 and 2.
                  Returns ONLY rows with date >= cutoff AND ONLY the four
                  safe columns: store_nbr, item_nbr, date, onpromotion.
                  unit_sales and all other columns are never exposed for
                  future rows.  Requesting them via columns= raises ValueError.

                  KNOWN LIMITATION: train's future onpromotion rows cover
                  all (store, item) pairs that ever appeared in training —
                  including those with zero sales during the forecast window.
                  test.csv only lists scoring pairs (non-zero rows in the
                  competition's eyes).  Backtest promo coverage therefore
                  exceeds submission promo coverage slightly; this is
                  accepted variance and does not constitute leakage.

No other table accepts allow_future=True.  Oil prices and transaction
counts are genuinely unknowable in advance and remain strictly filtered.

EXCEPTION 4 — scoring manifest (no code change required, see __init__.py):
  test.csv's set of (store, item, date) triples is prediction-time knowledge.
  Using the manifest to define the training population, the scoring loop, or
  hierarchy peer sets is not leakage.  Membership carries no forward-looking
  signal; only the onpromotion column does (covered by Exception 1).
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

# Tables for which allow_future=True bypasses the date filter entirely
# (returns all rows regardless of date).
_ALLOW_FUTURE_TABLES = {"test", "holidays"}

# For "train" with allow_future=True: only these columns may be returned.
# unit_sales and every other field are withheld — they represent unknowable
# future ground truth.
_TRAIN_PROMO_COLS: frozenset[str] = frozenset(
    {"store_nbr", "item_nbr", "date", "onpromotion"}
)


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
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Return a DataFrame for `table`.

    Parameters
    ----------
    table : str
        One of: train, test, oil, transactions, holidays, stores, items.
    cutoff : Timestamp or str
        Upper bound (exclusive) for normal access: rows with date >= cutoff
        are dropped.  For allow_future=True on "train", used as LOWER bound
        (inclusive): only rows with date >= cutoff are returned.
        Required for all dated tables.
    dev : bool
        When True, reads from data/dev/ (2-store slice).  Set False only
        for the final Kaggle notebook run.
    allow_future : bool
        LEAKAGE EXCEPTION — see __init__.py for full rationale.
        Legal only for "test", "holidays", and "train" (restricted):

          "test" / "holidays" : date filter is skipped entirely.
          "train"             : date filter runs FORWARD (date >= cutoff);
                               only _TRAIN_PROMO_COLS are returned.

        Raises ValueError for any other table (oil, transactions).
    columns : list[str] or None
        Column whitelist.  Only active for allow_future=True on "train".
        Every requested column must be in _TRAIN_PROMO_COLS; any column
        outside that set (e.g. "unit_sales") raises ValueError.
        Pass None (the default) to receive all four promo columns.
    """
    # ── validate allow_future ─────────────────────────────────────────────────
    if allow_future and table not in _ALLOW_FUTURE_TABLES and table != "train":
        raise ValueError(
            f"allow_future is only valid for tables "
            f"{sorted(_ALLOW_FUTURE_TABLES | {'train'})}. "
            f"Called with table='{table}'. "
            "Oil and transactions are genuinely unknowable in advance."
        )

    # ── validate columns= ─────────────────────────────────────────────────────
    # columns= is only meaningful for the train future-promo path.
    if columns is not None:
        if not (allow_future and table == "train"):
            raise ValueError(
                "The columns= parameter is only valid for "
                "allow_future=True on table='train'."
            )
        invalid = sorted(set(columns) - _TRAIN_PROMO_COLS)
        if invalid:
            raise ValueError(
                f"allow_future on 'train' exposes only "
                f"{sorted(_TRAIN_PROMO_COLS)}. "
                f"Columns {invalid} are not available for future dates — "
                "they may contain target leakage (e.g. unit_sales)."
            )

    # ── read parquet ──────────────────────────────────────────────────────────
    path = _parquet_path(table, dev=dev)
    df = pd.read_parquet(path)

    # ── static tables ─────────────────────────────────────────────────────────
    if table in _STATIC_TABLES:
        return df

    # ── EXCEPTION 3: train future-promo ───────────────────────────────────────
    if allow_future and table == "train":
        if cutoff is None:
            raise ValueError("cutoff is required when using allow_future on 'train'")
        cutoff_ts = pd.Timestamp(cutoff)
        _cols = sorted(_TRAIN_PROMO_COLS)  # deterministic column order
        result = (
            df.loc[df["date"] >= cutoff_ts, _cols]
            .reset_index(drop=True)
        )
        return result if columns is None else result[sorted(columns)]

    # ── EXCEPTIONS 1 & 2: test / holidays ────────────────────────────────────
    if allow_future:
        # LEAKAGE EXCEPTION: return without date restriction.
        # "test"     -> competition onpromotion schedule for forecast window.
        # "holidays" -> known-in-advance calendar.
        return df

    # ── normal cutoff-filtered access ─────────────────────────────────────────
    if cutoff is None:
        raise ValueError(f"cutoff is required for table='{table}'")

    cutoff_ts = pd.Timestamp(cutoff)

    if "date" not in df.columns:
        raise KeyError(f"Table '{table}' has no 'date' column; cannot apply cutoff.")

    return df.loc[df["date"] < cutoff_ts].reset_index(drop=True)


def load_stores(dev: bool = True) -> pd.DataFrame:
    """Convenience wrapper — stores has no date column."""
    return load("stores", dev=dev)


def load_items(dev: bool = True) -> pd.DataFrame:
    """Convenience wrapper — items has no date column."""
    return load("items", dev=dev)
