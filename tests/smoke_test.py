"""
Smoke tests for Stage 0.

These tests run against real parquet files in data/ and data/dev/.
Run AFTER scripts/convert_to_parquet.py has completed.
"""

from __future__ import annotations

import pytest
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"
DEV = DATA / "dev"

REQUIRED_FULL = ["train", "test", "stores", "items", "holidays", "oil",
                 "transactions", "sample_submission"]
REQUIRED_DEV = ["train", "test"]
DEV_STORES = {22, 31}


# ── parquet exists ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("table", REQUIRED_FULL)
def test_full_parquet_exists(table):
    assert (DATA / f"{table}.parquet").exists(), f"Missing: {table}.parquet"


@pytest.mark.parametrize("table", REQUIRED_DEV)
def test_dev_parquet_exists(table):
    assert (DEV / f"{table}.parquet").exists(), f"Missing: dev/{table}.parquet"


# ── dev slice store correctness ───────────────────────────────────────────────

def test_dev_train_only_contains_dev_stores():
    df = pd.read_parquet(DEV / "train.parquet", columns=["store_nbr"])
    assert set(df["store_nbr"].unique()) == DEV_STORES


def test_dev_test_only_contains_dev_stores():
    df = pd.read_parquet(DEV / "test.parquet", columns=["store_nbr"])
    assert set(df["store_nbr"].unique()) == DEV_STORES


# ── no future leakage in dev train ───────────────────────────────────────────

def test_dev_train_dates_before_test_window():
    train = pd.read_parquet(DEV / "train.parquet", columns=["date"])
    test = pd.read_parquet(DEV / "test.parquet", columns=["date"])
    # Test window starts 2017-08-16; train must not overlap
    assert train["date"].max() < test["date"].min(), (
        f"Train max date {train['date'].max()} overlaps test start {test['date'].min()}"
    )


# ── dataguard cutoff enforcement on real data ─────────────────────────────────

def test_dataguard_cutoff_on_real_dev_train():
    from dataguard import load
    cutoff = pd.Timestamp("2017-07-05")
    df = load("train", cutoff=cutoff, dev=True)
    assert df["date"].max() < cutoff


def test_dataguard_allow_future_on_real_test():
    from dataguard import load
    # Without flag: date < 2017-08-16 returns empty (test starts 2017-08-16)
    df_filtered = load("test", cutoff=pd.Timestamp("2017-08-16"), dev=True)
    assert len(df_filtered) == 0
    # With flag: all test rows returned (onpromotion exception)
    df_full = load("test", dev=True, allow_future=True)
    assert len(df_full) > 0


def test_dataguard_allow_future_on_real_holidays():
    from dataguard import load
    # Holidays start 2012-03-02; use a cutoff before that so filtered result is empty
    cutoff = pd.Timestamp("2012-01-01")
    df_filtered = load("holidays", cutoff=cutoff, dev=True)
    assert len(df_filtered) == 0
    # With flag: full calendar returned regardless of cutoff
    df_full = load("holidays", dev=True, allow_future=True)
    assert len(df_full) > 0


def test_dataguard_allow_future_rejected_for_oil():
    from dataguard import load
    with pytest.raises(ValueError, match="only valid for tables"):
        load("oil", cutoff=pd.Timestamp("2017-07-05"), dev=True, allow_future=True)


# ── dtype sanity ──────────────────────────────────────────────────────────────

def test_dev_train_dtypes():
    df = pd.read_parquet(DEV / "train.parquet")
    assert df["store_nbr"].dtype == "int8", f"store_nbr dtype: {df['store_nbr'].dtype}"
    assert df["unit_sales"].dtype == "float32", f"unit_sales dtype: {df['unit_sales'].dtype}"
    assert df["date"].dtype == "datetime64[us]" or str(df["date"].dtype).startswith("datetime"), \
        f"date dtype: {df['date'].dtype}"


# ── eval smoke ────────────────────────────────────────────────────────────────

def test_nwrmsle_import_and_runs():
    from eval import nwrmsle
    score = nwrmsle([1.0, 2.0], [1.5, 2.5], [1.0, 1.25])
    assert 0.0 < score < 1.0


def test_backtest_with_zero_predictor():
    """Backtest driver runs end-to-end with a trivial always-zero model."""
    from eval.backtest import backtest

    def zero_model(cutoff, horizon_dates, dev):
        train = pd.read_parquet(DEV / "train.parquet",
                                columns=["store_nbr", "item_nbr"])
        combos = train[["store_nbr", "item_nbr"]].drop_duplicates()
        rows = []
        for d in horizon_dates:
            chunk = combos.copy()
            chunk["date"] = d
            chunk["unit_sales_pred"] = 0.0
            rows.append(chunk)
        return pd.concat(rows, ignore_index=True)

    origins = [pd.Timestamp("2017-07-05")]
    results = backtest(zero_model, origins=origins, dev=True)
    assert len(results) == 1
    score = results.iloc[0]["nwrmsle"]
    assert score > 0.0, "Zero predictor should have positive error"
    print(f"\n  Zero-model NWRMSLE at 2017-07-05: {score:.4f}")
