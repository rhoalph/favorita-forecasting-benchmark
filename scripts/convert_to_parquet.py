"""
Convert raw 7z-compressed CSVs to parquet with downcasted dtypes.

train.csv (~5 GB) is read in chunks; never loaded fully into memory.
All other files are small enough to read at once.

DEV SLICE STORES: 22 (Puyo, Pastaza, type C, cluster 7)
                  31 (Babahoyo, Los Rios, type B, cluster 10)
Rationale: mid-sized stores in smaller cities, different type (C vs B)
and different cluster (7 vs 10), different states — good diversity for
catching feature-engineering bugs without large memory footprint.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW = Path(__file__).parent.parent / "raw"
DATA = Path(__file__).parent.parent / "data"
DEV = DATA / "dev"
DATA.mkdir(exist_ok=True)
DEV.mkdir(exist_ok=True)

CHUNKSIZE = 500_000
DEV_STORES = {22, 31}


# ── dtype maps ──────────────────────────────────────────────────────────────

TRAIN_DTYPES = {
    "id": "int32",
    "store_nbr": "int8",
    "item_nbr": "int32",
    "unit_sales": "float32",
}

TEST_DTYPES = {
    "id": "int32",
    "store_nbr": "int8",
    "item_nbr": "int32",
}

TRANSACTIONS_DTYPES = {
    "store_nbr": "int8",
    "transactions": "int32",
}

ITEMS_DTYPES = {
    "item_nbr": "int32",
    "class": "int16",
    "perishable": "int8",
}


# ── helpers ─────────────────────────────────────────────────────────────────

def _7z_stdout(filename: str) -> subprocess.Popen:
    """Open a pipe reading a .7z file from RAW directory."""
    return subprocess.Popen(
        ["7z", "e", str(RAW / filename), "-so"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def _mem_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024 / 1024


def _report(name: str, df: pd.DataFrame | None = None, rows: int = 0, mb: float = 0.0):
    if df is not None:
        rows = len(df)
        mb = _mem_mb(df)
    print(f"  {name:20s}  rows={rows:>12,}  memory={mb:>8.1f} MB")


# ── small tables ────────────────────────────────────────────────────────────

def convert_stores():
    proc = _7z_stdout("stores.csv.7z")
    df = pd.read_csv(proc.stdout)
    df["store_nbr"] = df["store_nbr"].astype("int8")
    df["cluster"] = df["cluster"].astype("int8")
    df["type"] = df["type"].astype("category")
    df["city"] = df["city"].astype("category")
    df["state"] = df["state"].astype("category")
    df.to_parquet(DATA / "stores.parquet", index=False)
    _report("stores", df)
    return df


def convert_items():
    proc = _7z_stdout("items.csv.7z")
    df = pd.read_csv(proc.stdout, dtype=ITEMS_DTYPES)
    df["family"] = df["family"].astype("category")
    df.to_parquet(DATA / "items.parquet", index=False)
    _report("items", df)
    return df


def convert_holidays():
    proc = _7z_stdout("holidays_events.csv.7z")
    df = pd.read_csv(proc.stdout, parse_dates=["date"])
    df["type"] = df["type"].astype("category")
    df["locale"] = df["locale"].astype("category")
    df["locale_name"] = df["locale_name"].astype("category")
    df["transferred"] = df["transferred"].map({"True": True, "False": False}).astype("boolean")
    df.to_parquet(DATA / "holidays.parquet", index=False)
    _report("holidays", df)
    return df


def convert_oil():
    proc = _7z_stdout("oil.csv.7z")
    df = pd.read_csv(proc.stdout, parse_dates=["date"])
    df["dcoilwtico"] = df["dcoilwtico"].astype("float32")
    df.to_parquet(DATA / "oil.parquet", index=False)
    _report("oil", df)
    return df


def convert_transactions():
    proc = _7z_stdout("transactions.csv.7z")
    df = pd.read_csv(proc.stdout, parse_dates=["date"], dtype=TRANSACTIONS_DTYPES)
    df.to_parquet(DATA / "transactions.parquet", index=False)
    _report("transactions", df)
    return df


# ── large table: train ───────────────────────────────────────────────────────

def convert_train():
    """
    Stream train.csv.7z in chunks.  Never loads the full file into memory.
    Writes full parquet and a dev-slice parquet simultaneously.
    """
    out_full = DATA / "train.parquet"
    out_dev = DEV / "train.parquet"

    proc = _7z_stdout("train.csv.7z")

    writer_full: pq.ParquetWriter | None = None
    writer_dev: pq.ParquetWriter | None = None
    schema_full = schema_dev = None

    total_rows = 0
    dev_rows = 0
    peak_chunk_mb = 0.0
    t0 = time.time()

    reader = pd.read_csv(
        proc.stdout,
        dtype=TRAIN_DTYPES,
        parse_dates=["date"],
        chunksize=CHUNKSIZE,
        # onpromotion column has NaN (missing) for older rows
        na_values=[""],
        keep_default_na=True,
    )

    for i, chunk in enumerate(reader):
        # downcast onpromotion: NaN stays NaN, True/False -> boolean
        chunk["onpromotion"] = chunk["onpromotion"].astype("boolean")

        chunk_mb = _mem_mb(chunk)
        if chunk_mb > peak_chunk_mb:
            peak_chunk_mb = chunk_mb

        table_full = pa.Table.from_pandas(chunk, preserve_index=False)

        if writer_full is None:
            schema_full = table_full.schema
            writer_full = pq.ParquetWriter(out_full, schema_full, compression="snappy")
        writer_full.write_table(table_full)

        # Dev slice
        dev_chunk = chunk[chunk["store_nbr"].isin(DEV_STORES)]
        if not dev_chunk.empty:
            table_dev = pa.Table.from_pandas(dev_chunk, preserve_index=False)
            if writer_dev is None:
                schema_dev = table_dev.schema
                writer_dev = pq.ParquetWriter(out_dev, schema_dev, compression="snappy")
            writer_dev.write_table(table_dev)
            dev_rows += len(dev_chunk)

        total_rows += len(chunk)
        elapsed = time.time() - t0
        rate = total_rows / elapsed / 1_000_000
        print(f"  train chunk {i+1:4d}  cumulative rows={total_rows:>12,}  "
              f"{rate:.2f}M rows/s  chunk={chunk_mb:.0f}MB", end="\r", flush=True)

    if writer_full:
        writer_full.close()
    if writer_dev:
        writer_dev.close()
    proc.wait()

    elapsed = time.time() - t0
    print()  # newline after \r progress
    print(f"  {'train (full)':20s}  rows={total_rows:>12,}  peak_chunk={peak_chunk_mb:.1f} MB  "
          f"elapsed={elapsed:.0f}s")
    print(f"  {'train (dev)':20s}  rows={dev_rows:>12,}  stores={sorted(DEV_STORES)}")
    return total_rows, dev_rows


# ── test table ───────────────────────────────────────────────────────────────

def convert_test():
    """test.csv is ~120MB — small enough to read at once."""
    proc = _7z_stdout("test.csv.7z")
    df = pd.read_csv(proc.stdout, dtype=TEST_DTYPES, parse_dates=["date"])
    # pandas infers a pure-True/False column as numpy bool dtype; .astype("boolean")
    # converts it to pandas nullable Boolean.  The old .map({"True":...}) used string
    # keys which silently missed numpy bool values → all-NA.  Fixed here.
    df["onpromotion"] = df["onpromotion"].astype("boolean")
    df.to_parquet(DATA / "test.parquet", index=False)

    # Dev slice of test
    dev_df = df[df["store_nbr"].isin(DEV_STORES)].copy()
    dev_df.to_parquet(DEV / "test.parquet", index=False)

    _report("test (full)", df)
    _report("test (dev)", dev_df)
    return df


# ── sample submission ────────────────────────────────────────────────────────

def convert_sample_submission():
    proc = _7z_stdout("sample_submission.csv.7z")
    df = pd.read_csv(proc.stdout, dtype={"id": "int32", "unit_sales": "float32"})
    df.to_parquet(DATA / "sample_submission.parquet", index=False)
    _report("sample_submission", df)
    return df


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"\nDEV_STORES = {DEV_STORES}")
    print("  Store 22: Puyo, Pastaza, type C, cluster 7")
    print("  Store 31: Babahoyo, Los Rios, type B, cluster 10")
    print("  Rationale: mid-sized, different type (C vs B), cluster (7 vs 10),\n"
          "             different states — good dev diversity\n")

    print("Converting small tables...")
    convert_stores()
    convert_items()
    convert_holidays()
    convert_oil()
    convert_transactions()
    convert_test()
    convert_sample_submission()

    print("\nConverting train (chunked, streaming from 7z)...")
    convert_train()

    print("\nDone.  All parquet files written to", DATA)


if __name__ == "__main__":
    main()
