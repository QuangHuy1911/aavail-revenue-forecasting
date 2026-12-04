"""Unit tests for logger.py."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from logger import (
    DEFAULT_LOG_DIR,
    PREDICT_HEADER,
    TRAIN_HEADER,
    resolve_safe_log_path,
    update_predict_log,
    update_train_log,
)
from unittests import snapshot_directory


class LoggerTests(unittest.TestCase):
    """Verify train/predict logging, path-traversal blocking, and production isolation."""

    def setUp(self) -> None:
        self.prod_logs_before = snapshot_directory(DEFAULT_LOG_DIR)
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tmp_dir.name) / "logs"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()
        prod_logs_after = snapshot_directory(DEFAULT_LOG_DIR)
        self.assertEqual(
            self.prod_logs_before,
            prod_logs_after,
            "LoggerTests must never create, modify, or delete production logs.",
        )

    def test_update_train_log_writes_expected_columns(self) -> None:
        log_path = update_train_log(
            country="all",
            date_range=("2020-01-01", "2020-05-01"),
            eval_metric={"mae": 123.45, "rmse": 234.56},
            runtime=1.2345,
            model_version="1.0.0",
            model_version_note="unit test train",
            test=True,
            log_dir=self.log_dir,
        )
        self.assertTrue(log_path.is_file())
        with log_path.open("r", encoding="utf-8", newline="") as fp:
            rows = list(csv.reader(fp))
        self.assertEqual(rows[0], TRAIN_HEADER)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "all")
        self.assertEqual(rows[1][2], "2020-01-01")
        self.assertEqual(rows[1][3], "2020-05-01")
        self.assertEqual(rows[1][6], "1.0.0")

    def test_update_predict_log_writes_expected_columns(self) -> None:
        log_path = update_predict_log(
            country="United Kingdom",
            y_pred=4567.89,
            query_date="2020-04-01",
            runtime=0.0123,
            model_version="1.0.0",
            test=True,
            log_dir=self.log_dir,
        )
        self.assertTrue(log_path.is_file())
        with log_path.open("r", encoding="utf-8", newline="") as fp:
            rows = list(csv.reader(fp))
        self.assertEqual(rows[0], PREDICT_HEADER)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "United Kingdom")
        self.assertEqual(rows[1][2], "2020-04-01")
        self.assertEqual(rows[1][3], "4567.89")
        self.assertEqual(rows[1][4], "1.0.0")

    def test_resolve_safe_log_path_blocks_traversal_and_unknown_files(self) -> None:
        valid = resolve_safe_log_path("predict-test.log", log_dir=self.log_dir)
        self.assertEqual(valid.name, "predict-test.log")

        for bad_name in [
            "../app.py",
            "..\\model.py",
            "subdir/train-test.log",
            "secret.log",
            "",
        ]:
            with self.assertRaises(ValueError):
                resolve_safe_log_path(bad_name, log_dir=self.log_dir)


if __name__ == "__main__":
    unittest.main()
