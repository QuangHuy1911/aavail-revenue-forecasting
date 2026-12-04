"""Unit tests for app.py Flask API endpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app import create_app
from logger import DEFAULT_LOG_DIR
from model import DEFAULT_MODEL_DIR
from unittests import create_sample_json_dataset, snapshot_directory


class ApiTests(unittest.TestCase):
    """Verify /train, /predict, /logs/<filename>, error handling, and production isolation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.prod_models_before = snapshot_directory(DEFAULT_MODEL_DIR)
        cls.prod_logs_before = snapshot_directory(DEFAULT_LOG_DIR)

        cls.tmp_dir = tempfile.TemporaryDirectory()
        root = Path(cls.tmp_dir.name)
        cls.data_dir = create_sample_json_dataset(root / "sample_data", n_days=130)
        cls.model_dir = root / "models"
        cls.log_dir = root / "logs"

        cls.app = create_app(
            data_dir=cls.data_dir,
            model_dir=cls.model_dir,
            log_dir=cls.log_dir,
            test_mode=True,
        )
        cls.client = cls.app.test_client()

        # Train once in isolated temp directories for prediction and log tests
        resp = cls.client.post("/train", json={"test": True})
        if resp.status_code != 200:
            raise RuntimeError(f"Setup /train failed: {resp.status_code} {resp.get_data(as_text=True)}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()
        prod_models_after = snapshot_directory(DEFAULT_MODEL_DIR)
        prod_logs_after = snapshot_directory(DEFAULT_LOG_DIR)
        if cls.prod_models_before != prod_models_after:
            raise AssertionError("ApiTests modified production models/ directory.")
        if cls.prod_logs_before != prod_logs_after:
            raise AssertionError("ApiTests modified production logs/ directory.")

    def test_01_train_endpoint(self) -> None:
        resp = self.client.post("/train", json={"test": True})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "trained")
        self.assertIn("all", body["countries"])
        self.assertIn("United Kingdom", body["countries"])

    def test_02_predict_all_and_country(self) -> None:
        for country in ("all", "United Kingdom", "Germany"):
            resp = self.client.post(
                "/predict", json={"country": country, "date": "2020-03-15"}
            )
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            body = resp.get_json()
            self.assertEqual(body["country"], country)
            self.assertEqual(body["date"], "2020-03-15")
            self.assertIsInstance(body["y_pred"], float)

    def test_03_predict_invalid_requests_return_400(self) -> None:
        # Empty body
        r_empty = self.client.post("/predict", data="", content_type="application/json")
        self.assertEqual(r_empty.status_code, 400)

        # Non-existent country
        r_country = self.client.post(
            "/predict", json={"country": "Narnia", "date": "2020-03-15"}
        )
        self.assertEqual(r_country.status_code, 400)

        # Bad date format
        r_bad_fmt = self.client.post(
            "/predict", json={"country": "all", "date": "15-03-2020"}
        )
        self.assertEqual(r_bad_fmt.status_code, 400)

        # Out of range date
        r_oor = self.client.post(
            "/predict", json={"country": "all", "date": "2029-01-01"}
        )
        self.assertEqual(r_oor.status_code, 400)

    def test_04_logs_endpoint_and_path_traversal_block(self) -> None:
        # Ensure predict log exists
        self.client.post("/predict", json={"country": "all", "date": "2020-03-16"})

        r_train_log = self.client.get("/logs/train-test.log")
        self.assertEqual(r_train_log.status_code, 200)
        self.assertIn("timestamp,country,date_start", r_train_log.get_data(as_text=True))

        r_pred_log = self.client.get("/logs/predict-test.log")
        self.assertEqual(r_pred_log.status_code, 200)
        self.assertIn("timestamp,country,date,y_pred", r_pred_log.get_data(as_text=True))

        # Disallowed filename and path traversal attempts
        for bad_path in (
            "/logs/unknown.log",
            "/logs/../app.py",
            "/logs/..%2Fapp.py",
            "/logs/subdir/train-test.log",
        ):
            r_bad = self.client.get(bad_path)
            self.assertEqual(r_bad.status_code, 400, f"Expected 400 for {bad_path}")

    def test_05_production_directories_untouched(self) -> None:
        self.assertEqual(self.prod_models_before, snapshot_directory(DEFAULT_MODEL_DIR))
        self.assertEqual(self.prod_logs_before, snapshot_directory(DEFAULT_LOG_DIR))


if __name__ == "__main__":
    unittest.main()
