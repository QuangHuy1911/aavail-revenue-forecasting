"""Production and test logging utilities for AAVAIL Revenue Forecasting.

All training and prediction events are appended to structured CSV log files.
``test=False`` is the default; unit tests must pass ``test=True`` or an
explicit temporary ``log_dir`` so production logs are never touched.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR = Path("logs")
DEFAULT_TEST_LOG_DIR = Path("logs_test")

TRAIN_PROD_LOG = "train-production.log"
PREDICT_PROD_LOG = "predict-production.log"
TRAIN_TEST_LOG = "train-test.log"
PREDICT_TEST_LOG = "predict-test.log"

ALLOWED_LOG_FILES: frozenset[str] = frozenset(
    {
        TRAIN_PROD_LOG,
        PREDICT_PROD_LOG,
        TRAIN_TEST_LOG,
        PREDICT_TEST_LOG,
    }
)

TRAIN_HEADER = [
    "timestamp",
    "country",
    "date_start",
    "date_end",
    "mae",
    "rmse",
    "model_version",
    "model_version_note",
    "runtime",
]

PREDICT_HEADER = [
    "timestamp",
    "country",
    "date",
    "y_pred",
    "model_version",
    "runtime",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_log_dir(log_dir: str | Path | None, test: bool) -> Path:
    if log_dir is not None:
        return Path(log_dir)
    return DEFAULT_TEST_LOG_DIR if test else DEFAULT_LOG_DIR


def get_train_log_path(test: bool = False, log_dir: str | Path | None = None) -> Path:
    base = _resolve_log_dir(log_dir, test=test)
    fname = TRAIN_TEST_LOG if test else TRAIN_PROD_LOG
    return base / fname


def get_predict_log_path(test: bool = False, log_dir: str | Path | None = None) -> Path:
    base = _resolve_log_dir(log_dir, test=test)
    fname = PREDICT_TEST_LOG if test else PREDICT_PROD_LOG
    return base / fname


def resolve_safe_log_path(
    filename: str,
    log_dir: str | Path | None = None,
) -> Path:
    """Validate requested log filename against strict whitelist (blocks path traversal)."""
    if (
        not isinstance(filename, str)
        or filename not in ALLOWED_LOG_FILES
        or "/" in filename
        or "\\" in filename
        or ".." in filename
    ):
        raise ValueError(
            f"Log file '{filename}' is not allowed. "
            f"Allowed files: {sorted(ALLOWED_LOG_FILES)}"
        )

    is_test_file = filename in (TRAIN_TEST_LOG, PREDICT_TEST_LOG)
    base = _resolve_log_dir(log_dir, test=is_test_file).resolve()
    candidate = (base / filename).resolve()
    if candidate.parent != base:
        raise ValueError(f"Path traversal detected for '{filename}'.")
    return candidate


def _append_csv_row(file_path: Path, header: list[str], row: list[Any]) -> Path:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not file_path.exists() or file_path.stat().st_size == 0
    with file_path.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        if write_header:
            writer.writerow(header)
        writer.writerow(row)
    return file_path


def update_train_log(
    country: str,
    date_range: tuple[str, str],
    eval_metric: dict[str, float],
    runtime: float,
    model_version: str,
    model_version_note: str,
    test: bool = False,
    log_dir: str | Path | None = None,
) -> Path:
    """Append one training record to the train log."""
    log_path = get_train_log_path(test=test, log_dir=log_dir)
    row = [
        _utc_now_iso(),
        str(country),
        str(date_range[0]),
        str(date_range[1]),
        round(float(eval_metric.get("mae", 0.0)), 4),
        round(float(eval_metric.get("rmse", 0.0)), 4),
        str(model_version),
        str(model_version_note),
        round(float(runtime), 6),
    ]
    return _append_csv_row(log_path, TRAIN_HEADER, row)


def update_predict_log(
    country: str,
    y_pred: float,
    query_date: str,
    runtime: float,
    model_version: str,
    test: bool = False,
    log_dir: str | Path | None = None,
) -> Path:
    """Append one prediction record to the predict log."""
    log_path = get_predict_log_path(test=test, log_dir=log_dir)
    row = [
        _utc_now_iso(),
        str(country),
        str(query_date),
        round(float(y_pred), 4),
        str(model_version),
        round(float(runtime), 6),
    ]
    return _append_csv_row(log_path, PREDICT_HEADER, row)
