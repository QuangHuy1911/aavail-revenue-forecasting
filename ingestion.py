"""Data ingestion and daily time-series aggregation for AAVAIL Revenue Forecasting.

Reads raw invoice JSON files, normalizes heterogeneous column schemas,
preserves raw invoice IDs alongside digit-only invoice numbers, flags
adjustment records, and aggregates daily time series for 'all' and top-N
countries with full calendar continuity.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

COLUMN_RENAME_MAP: dict[str, str] = {
    "StreamID": "stream_id",
    "TimesViewed": "times_viewed",
    "total_price": "price",
}

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "country",
        "customer_id",
        "day",
        "invoice",
        "month",
        "price",
        "stream_id",
        "times_viewed",
        "year",
    }
)

DEFAULT_TOP_N = 10


def slugify_country(country: str) -> str:
    """Convert country name to a safe lowercase identifier."""
    return re.sub(r"\s+", "_", country.strip().lower())


def _load_single_json(file_path: Path) -> pd.DataFrame:
    """Load one JSON invoice file and normalize its column names."""
    try:
        with file_path.open("r", encoding="utf-8") as fp:
            records = json.load(fp)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {file_path.name}: {exc}") from exc

    if not isinstance(records, list) or len(records) == 0:
        raise ValueError(
            f"Expected a non-empty JSON list of records in {file_path.name}."
        )

    df = pd.DataFrame(records)

    # Check for collisions before renaming (e.g., both 'price' and 'total_price')
    for old_col, new_col in COLUMN_RENAME_MAP.items():
        if old_col in df.columns and new_col in df.columns:
            raise ValueError(
                f"Conflicting columns '{old_col}' and '{new_col}' in {file_path.name}."
            )

    df = df.rename(columns=COLUMN_RENAME_MAP)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns {sorted(missing)} in {file_path.name}."
        )

    # Keep only canonical columns in consistent order
    df = df[sorted(REQUIRED_COLUMNS)].copy()
    df["source_file"] = file_path.name
    return df


def fetch_data(data_dir: str | Path) -> pd.DataFrame:
    """Load and normalize all JSON invoice files from a directory.

    Parameters
    ----------
    data_dir : str | Path
        Directory containing invoice JSON files (e.g. 'data/cs-train').

    Returns
    -------
    pd.DataFrame
        Normalized invoice-level DataFrame sorted by ``invoice_date``.
        All rows are preserved, including negative and zero prices.
    """
    dir_path = Path(data_dir)
    if not dir_path.exists():
        raise FileNotFoundError(f"Data directory does not exist: {dir_path}")
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {dir_path}")

    json_files = sorted(
        p for p in dir_path.iterdir() if p.is_file() and p.suffix == ".json"
    )
    if not json_files:
        raise ValueError(f"No JSON files found in directory: {dir_path}")

    frames = [_load_single_json(fp) for fp in json_files]
    df = pd.concat(frames, ignore_index=True)

    # Validate and normalize fields
    if df["country"].isna().any():
        raise ValueError("Null values found in 'country' column.")
    df["country"] = df["country"].astype(str).str.strip()
    if (df["country"] == "").any():
        raise ValueError("Empty strings found in 'country' column.")

    for col in ("year", "month", "day"):
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.isna().any():
            raise ValueError(f"Non-numeric values found in '{col}' column.")
        df[col] = numeric.astype(np.int32)

    try:
        df["invoice_date"] = pd.to_datetime(
            dict(year=df["year"], month=df["month"], day=df["day"]),
            errors="raise",
        )
    except Exception as exc:
        raise ValueError(f"Invalid calendar date in invoice records: {exc}") from exc

    if df["invoice"].isna().any():
        raise ValueError("Null values found in 'invoice' column.")
    df["invoice_raw"] = df["invoice"].astype(str).str.strip()
    df["invoice"] = df["invoice_raw"].str.replace(r"\D+", "", regex=True)

    price_num = pd.to_numeric(df["price"], errors="coerce")
    if price_num.isna().any() or not np.isfinite(price_num).all():
        raise ValueError("Invalid or non-finite values found in 'price' column.")
    df["price"] = price_num.astype(np.float64)

    views_num = pd.to_numeric(df["times_viewed"], errors="coerce")
    if views_num.isna().any():
        raise ValueError("Invalid values found in 'times_viewed' column.")
    df["times_viewed"] = views_num.astype(np.int64)

    df["stream_id"] = df["stream_id"].astype(str).str.strip()
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype(
        np.float64
    )

    # Flags for adjustments (prefix 'A' or negative price) and cancellations (prefix 'C')
    invoice_upper = df["invoice_raw"].str.upper()
    df["is_adjustment"] = invoice_upper.str.startswith("A") | (df["price"] < 0.0)
    df["is_cancellation"] = invoice_upper.str.startswith("C")

    df = df.sort_values(
        by=["invoice_date", "invoice_raw", "stream_id"], kind="mergesort"
    ).reset_index(drop=True)
    return df


def get_top_countries(df: pd.DataFrame, top_n: int = DEFAULT_TOP_N) -> list[str]:
    """Return top-N countries ranked by total revenue (sum of price)."""
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if "country" not in df.columns or "price" not in df.columns:
        raise ValueError("DataFrame must contain 'country' and 'price' columns.")

    country_rev = (
        df.groupby("country", sort=False)["price"]
        .sum()
        .sort_values(ascending=False)
    )
    return country_rev.head(top_n).index.tolist()


def convert_to_ts(
    df: pd.DataFrame,
    country: str | None = None,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Aggregate normalized invoice DataFrame into a continuous daily time series.

    Parameters
    ----------
    df : pd.DataFrame
        Normalized DataFrame returned by ``fetch_data``.
    country : str | None
        Country name to filter on, or None / 'all' for global aggregation.
    start_date, end_date : pd.Timestamp | None
        Optional calendar bounds; defaults to min and max ``invoice_date`` in ``df``.
    allow_empty : bool
        If False, raises ValueError when ``country`` does not appear in ``df``.
    """
    if df.empty:
        raise ValueError("Cannot convert an empty DataFrame to time series.")

    min_dt = (
        pd.Timestamp(start_date)
        if start_date is not None
        else pd.Timestamp(df["invoice_date"].min())
    )
    max_dt = (
        pd.Timestamp(end_date)
        if end_date is not None
        else pd.Timestamp(df["invoice_date"].max())
    )
    if min_dt > max_dt:
        raise ValueError(f"start_date ({min_dt}) is after end_date ({max_dt}).")

    if country is None or country.lower() == "all":
        sub = df
    else:
        sub = df[df["country"] == country]
        if sub.empty and not allow_empty:
            raise ValueError(f"Country '{country}' not found in data.")

    full_dates = pd.date_range(start=min_dt, end=max_dt, freq="D")

    if sub.empty:
        ts = pd.DataFrame(
            {
                "date": full_dates,
                "purchases": np.zeros(len(full_dates), dtype=np.int64),
                "unique_invoices": np.zeros(len(full_dates), dtype=np.int64),
                "unique_streams": np.zeros(len(full_dates), dtype=np.int64),
                "total_views": np.zeros(len(full_dates), dtype=np.int64),
                "revenue": np.zeros(len(full_dates), dtype=np.float64),
                "adjustment_rows": np.zeros(len(full_dates), dtype=np.int64),
                "adjustment_revenue": np.zeros(len(full_dates), dtype=np.float64),
            }
        )
    else:
        work = sub[["invoice_date", "invoice", "stream_id", "times_viewed", "price", "is_adjustment"]].copy()
        work["adj_price"] = np.where(work["is_adjustment"], work["price"], 0.0)

        daily = work.groupby("invoice_date", sort=True).agg(
            purchases=("price", "size"),
            unique_invoices=("invoice", "nunique"),
            unique_streams=("stream_id", "nunique"),
            total_views=("times_viewed", "sum"),
            revenue=("price", "sum"),
            adjustment_rows=("is_adjustment", "sum"),
            adjustment_revenue=("adj_price", "sum"),
        )
        daily = daily.reindex(full_dates, fill_value=0)
        ts = daily.reset_index().rename(columns={"index": "date"})

        for int_col in (
            "purchases",
            "unique_invoices",
            "unique_streams",
            "total_views",
            "adjustment_rows",
        ):
            ts[int_col] = ts[int_col].astype(np.int64)
        ts["revenue"] = ts["revenue"].astype(np.float64)
        ts["adjustment_revenue"] = ts["adjustment_revenue"].astype(np.float64)

    ts["year_month"] = ts["date"].dt.strftime("%Y-%m")

    # Conservation check
    expected_rev = float(sub["price"].sum()) if not sub.empty else 0.0
    actual_rev = float(ts["revenue"].sum())
    if not np.isclose(actual_rev, expected_rev, rtol=1e-9, atol=1e-6):
        raise AssertionError(
            f"Revenue conservation failed for {country or 'all'}: "
            f"raw={expected_rev:.6f}, ts={actual_rev:.6f}"
        )

    expected_rows = int(len(sub))
    actual_rows = int(ts["purchases"].sum())
    if actual_rows != expected_rows:
        raise AssertionError(
            f"Row conservation failed for {country or 'all'}: "
            f"raw={expected_rows}, ts={actual_rows}"
        )

    return ts


def fetch_ts(
    data_dir: str | Path,
    countries: Iterable[str] | None = None,
    top_n: int = DEFAULT_TOP_N,
    allow_empty: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load JSON files and build daily time series for 'all' and target countries."""
    df = fetch_data(data_dir)
    min_dt = pd.Timestamp(df["invoice_date"].min())
    max_dt = pd.Timestamp(df["invoice_date"].max())

    if countries is None:
        target_countries = get_top_countries(df, top_n=top_n)
    else:
        target_countries = list(countries)

    result: dict[str, pd.DataFrame] = {
        "all": convert_to_ts(
            df, country=None, start_date=min_dt, end_date=max_dt, allow_empty=allow_empty
        )
    }
    for country in target_countries:
        result[country] = convert_to_ts(
            df,
            country=country,
            start_date=min_dt,
            end_date=max_dt,
            allow_empty=allow_empty,
        )
    return result


def verify_aggregation(
    df: pd.DataFrame, ts_dict: dict[str, pd.DataFrame], label: str
) -> None:
    """Print row-count and total-revenue reconciliation before and after aggregation."""
    print(f"\n=== Reconciliation: {label} ===")
    print(
        f"{'Key':<18} {'Raw Rows':>10} {'TS Rows':>10} "
        f"{'Raw Revenue':>15} {'TS Revenue':>15} {'Diff':>10} {'Match':>6}"
    )
    print("-" * 92)
    for key, ts in ts_dict.items():
        sub = df if key == "all" else df[df["country"] == key]
        raw_rows = len(sub)
        ts_rows = int(ts["purchases"].sum())
        raw_rev = float(sub["price"].sum())
        ts_rev = float(ts["revenue"].sum())
        diff = abs(raw_rev - ts_rev)
        ok = (raw_rows == ts_rows) and np.isclose(raw_rev, ts_rev, rtol=1e-9, atol=1e-6)
        print(
            f"{key:<18} {raw_rows:>10,} {ts_rows:>10,} "
            f"{raw_rev:>15,.2f} {ts_rev:>15,.2f} {diff:>10.6f} {str(ok):>6}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ingestion and verify row/revenue conservation."
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("data/cs-train"),
        help="Path to cs-train directory.",
    )
    parser.add_argument(
        "--prod-dir",
        type=Path,
        default=Path("data/cs-production"),
        help="Path to cs-production directory.",
    )
    args = parser.parse_args()

    df_train = fetch_data(args.train_dir)
    top10 = get_top_countries(df_train, top_n=DEFAULT_TOP_N)
    print(f"Loaded cs-train: {len(df_train):,} rows, "
          f"{df_train['invoice_date'].min().date()} to {df_train['invoice_date'].max().date()}")
    print(f"Top {DEFAULT_TOP_N} countries (selected strictly from cs-train): {top10}")

    ts_train = fetch_ts(args.train_dir, countries=top10)
    verify_aggregation(df_train, ts_train, label="cs-train (all + top 10)")

    if args.prod_dir.is_dir():
        df_prod = fetch_data(args.prod_dir)
        print(f"\nLoaded cs-production: {len(df_prod):,} rows, "
              f"{df_prod['invoice_date'].min().date()} to {df_prod['invoice_date'].max().date()}")
        ts_prod = fetch_ts(args.prod_dir, countries=top10, allow_empty=True)
        verify_aggregation(df_prod, ts_prod, label="cs-production (all + cs-train top 10)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
