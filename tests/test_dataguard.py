"""
Unit tests for dataguard — uses synthetic in-memory data, no real files.

Tests are written against the reader functions directly, patching
_parquet_path to return temp parquet files.
"""

from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
import tempfile
from pathlib import Path
from unittest.mock import patch

import dataguard.reader as reader


# ── fixture helpers ───────────────────────────────────────────────────────────

def _make_train_parquet(tmp_path: Path) -> Path:
    df = pd.DataFrame({
        "id": [0, 1, 2, 3, 4],
        "date": pd.to_datetime(["2017-07-01", "2017-07-10", "2017-07-20",
                                "2017-07-25", "2017-08-01"]),
        "store_nbr": pd.array([1, 1, 1, 1, 1], dtype="int8"),
        "item_nbr": pd.array([100, 100, 100, 100, 100], dtype="int32"),
        "unit_sales": pd.array([5.0, 3.0, 7.0, 2.0, 9.0], dtype="float32"),
        "onpromotion": pd.array([False, True, False, True, False], dtype="boolean"),
    })
    p = tmp_path / "train.parquet"
    df.to_parquet(p, index=False)
    return p


def _make_test_parquet(tmp_path: Path) -> Path:
    df = pd.DataFrame({
        "id": [10, 11, 12],
        "date": pd.to_datetime(["2017-08-16", "2017-08-17", "2017-08-18"]),
        "store_nbr": pd.array([1, 1, 1], dtype="int8"),
        "item_nbr": pd.array([100, 100, 100], dtype="int32"),
        "onpromotion": pd.array([True, False, True], dtype="boolean"),
    })
    p = tmp_path / "test.parquet"
    df.to_parquet(p, index=False)
    return p


def _make_holidays_parquet(tmp_path: Path) -> Path:
    df = pd.DataFrame({
        "date": pd.to_datetime(["2017-07-01", "2017-08-10", "2017-09-01"]),
        "type": ["Holiday", "Holiday", "Holiday"],
        "locale": ["National", "National", "National"],
        "locale_name": ["Ecuador", "Ecuador", "Ecuador"],
        "description": ["New Year", "Independence", "Labour"],
        "transferred": [False, False, False],
    })
    p = tmp_path / "holidays.parquet"
    df.to_parquet(p, index=False)
    return p


def _make_stores_parquet(tmp_path: Path) -> Path:
    df = pd.DataFrame({"store_nbr": [1, 2], "city": ["A", "B"],
                       "state": ["S1", "S2"], "type": ["C", "B"], "cluster": [7, 10]})
    p = tmp_path / "stores.parquet"
    df.to_parquet(p, index=False)
    return p


# ── tests for load() with cutoff ──────────────────────────────────────────────

class TestLoad:
    def test_cutoff_excludes_rows_on_or_after(self, tmp_path):
        train_p = _make_train_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=train_p):
            df = reader.load("train", cutoff=pd.Timestamp("2017-07-20"), dev=False)
        assert len(df) == 2
        assert df["date"].max() < pd.Timestamp("2017-07-20")

    def test_cutoff_as_string(self, tmp_path):
        train_p = _make_train_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=train_p):
            df = reader.load("train", "2017-07-20", dev=False)
        assert len(df) == 2

    def test_cutoff_required_for_dated_table(self, tmp_path):
        train_p = _make_train_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=train_p):
            with pytest.raises(ValueError, match="cutoff is required"):
                reader.load("train", dev=False)

    def test_static_table_no_cutoff_needed(self, tmp_path):
        stores_p = _make_stores_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=stores_p):
            df = reader.load("stores", dev=False)
        assert len(df) == 2

    def test_all_rows_before_cutoff_returned(self, tmp_path):
        train_p = _make_train_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=train_p):
            df = reader.load("train", cutoff=pd.Timestamp("2099-01-01"), dev=False)
        assert len(df) == 5

    def test_cutoff_at_exact_date_excludes_that_date(self, tmp_path):
        train_p = _make_train_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=train_p):
            df = reader.load("train", cutoff=pd.Timestamp("2017-07-10"), dev=False)
        assert all(df["date"] < pd.Timestamp("2017-07-10"))
        assert len(df) == 1


# ── allow_future: test (onpromotion exception) ────────────────────────────────

class TestAllowFutureOnpromotion:
    def test_allow_future_on_test_returns_all_rows(self, tmp_path):
        test_p = _make_test_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=test_p):
            df = reader.load(
                "test",
                cutoff=pd.Timestamp("2017-08-16"),
                dev=False,
                allow_future=True,
            )
        assert len(df) == 3

    def test_without_flag_test_is_cutoff_filtered(self, tmp_path):
        test_p = _make_test_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=test_p):
            df = reader.load(
                "test",
                cutoff=pd.Timestamp("2017-08-17"),
                dev=False,
                allow_future=False,
            )
        assert len(df) == 1
        assert df.iloc[0]["date"] == pd.Timestamp("2017-08-16")


# ── allow_future: holidays (calendar exception) ───────────────────────────────

class TestAllowFutureHolidays:
    def test_allow_future_on_holidays_returns_all_rows(self, tmp_path):
        hol_p = _make_holidays_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=hol_p):
            # cutoff would filter out the Aug and Sep holidays; allow_future bypasses it
            df = reader.load(
                "holidays",
                cutoff=pd.Timestamp("2017-07-05"),
                dev=False,
                allow_future=True,
            )
        assert len(df) == 3  # all rows including future holidays

    def test_without_flag_holidays_are_cutoff_filtered(self, tmp_path):
        hol_p = _make_holidays_parquet(tmp_path)
        with patch.object(reader, "_parquet_path", return_value=hol_p):
            df = reader.load(
                "holidays",
                cutoff=pd.Timestamp("2017-08-01"),
                dev=False,
                allow_future=False,
            )
        # Only 2017-07-01 survives (< 2017-08-01)
        assert len(df) == 1
        assert df.iloc[0]["date"] == pd.Timestamp("2017-07-01")

    def test_allow_future_on_oil_raises(self, tmp_path):
        # Oil prices are unknowable in advance — must be rejected
        with patch.object(reader, "_parquet_path",
                          side_effect=FileNotFoundError("not found")):
            with pytest.raises(ValueError, match="only valid for tables"):
                reader.load(
                    "oil",
                    cutoff=pd.Timestamp("2017-07-05"),
                    dev=False,
                    allow_future=True,
                )

    def test_allow_future_on_transactions_raises(self, tmp_path):
        # Transaction counts are unknowable in advance
        with patch.object(reader, "_parquet_path",
                          side_effect=FileNotFoundError("not found")):
            with pytest.raises(ValueError, match="only valid for tables"):
                reader.load(
                    "transactions",
                    cutoff=pd.Timestamp("2017-07-05"),
                    dev=False,
                    allow_future=True,
                )

    def test_allow_future_on_train_raises(self, tmp_path):
        with patch.object(reader, "_parquet_path",
                          side_effect=FileNotFoundError("not found")):
            with pytest.raises(ValueError, match="only valid for tables"):
                reader.load(
                    "train",
                    cutoff=pd.Timestamp("2017-07-05"),
                    dev=False,
                    allow_future=True,
                )


# ── FileNotFoundError ─────────────────────────────────────────────────────────

class TestFileNotFound:
    def test_missing_parquet_raises(self, tmp_path):
        with patch.object(reader, "_parquet_path",
                          side_effect=FileNotFoundError("not found")):
            with pytest.raises(FileNotFoundError):
                reader.load("train", cutoff=pd.Timestamp("2020-01-01"), dev=False)
