"""Shared fixtures for isolated unit tests (no dependency on data/cs-train)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path


def snapshot_directory(path: Path) -> dict[str, tuple[int, int]]:
    """Return {relative_path: (size, mtime_ns)} snapshot of a directory (empty if missing)."""
    if not path.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(path.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[str(p.relative_to(path))] = (st.st_size, st.st_mtime_ns)
    return snap


def create_sample_json_dataset(target_dir: Path, n_days: int = 130) -> Path:
    """Create a small deterministic JSON invoice dataset in target_dir.

    Includes schema variations (StreamID/TimesViewed/total_price), prefix 'C'
    invoices, a negative adjustment ('A'), and 2 countries ('United Kingdom',
    'Germany') over ``n_days`` calendar days.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    start = date(2020, 1, 1)
    records_part1 = []
    records_part2 = []

    for i in range(n_days):
        d = start + timedelta(days=i)
        # Skip every 7th day (Saturday-like zero day) to exercise calendar filling
        if i % 7 == 5:
            continue

        rec_uk = {
            "country": "United Kingdom",
            "customer_id": 10000.0 + (i % 15),
            "year": str(d.year),
            "month": f"{d.month:02d}",
            "day": f"{d.day:02d}",
            "invoice": f"C{500000 + i}" if i % 10 == 0 else str(500000 + i),
            "price": round(100.0 + (i % 12) * 5.0, 2),
            "stream_id": f"S{i % 5}",
            "times_viewed": 3 + (i % 4),
        }
        rec_de = {
            "country": "Germany",
            "customer_id": None if i % 4 == 0 else 20000.0 + (i % 5),
            "year": str(d.year),
            "month": f"{d.month:02d}",
            "day": f"{d.day:02d}",
            "invoice": str(600000 + i),
            "total_price": round(40.0 + (i % 7) * 3.0, 2),
            "StreamID": f"S{i % 3}",
            "TimesViewed": 2 + (i % 3),
        }

        if i < n_days // 2:
            records_part1.append(rec_uk)
            records_part2.append(rec_de)
        else:
            records_part1.append(rec_uk)
            records_part2.append(rec_de)

    # Add one negative adjustment row
    records_part1.append(
        {
            "country": "United Kingdom",
            "customer_id": None,
            "year": "2020",
            "month": "02",
            "day": "10",
            "invoice": "A500999",
            "price": -50.0,
            "stream_id": "B",
            "times_viewed": 1,
        }
    )

    (target_dir / "invoices-2020-part1.json").write_text(
        json.dumps(records_part1), encoding="utf-8"
    )
    (target_dir / "invoices-2020-part2.json").write_text(
        json.dumps(records_part2), encoding="utf-8"
    )
    return target_dir
