"""Unit tests for ingestion.py and model.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ingestion import convert_to_ts, fetch_data
from logger import DEFAULT_LOG_DIR
from model import (
    DEFAULT_MODEL_DIR,
    engineer_features,
    model_load,
    model_predict,
    model_train,
    temporal_train_val_split,
)
from unittests import create_sample_json_dataset, snapshot_directory


class ModelTests(unittest.TestCase):
    """Verify leak-free feature engineering, train/load/predict, and production isolation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.prod_models_before = snapshot_directory(DEFAULT_MODEL_DIR)
        cls.prod_logs_before = snapshot_directory(DEFAULT_LOG_DIR)

        cls.tmp_dir = tempfile.TemporaryDirectory()
        root = Path(cls.tmp_dir.name)
        cls.data_dir = create_sample_json_dataset(root / "sample_data", n_days=130)
        cls.model_dir = root / "models"
        cls.log_dir = root / "logs"

        cls.meta = model_train(
            data_dir=cls.data_dir,
            test=True,
            model_dir=cls.model_dir,
            log_dir=cls.log_dir,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()
        prod_models_after = snapshot_directory(DEFAULT_MODEL_DIR)
        prod_logs_after = snapshot_directory(DEFAULT_LOG_DIR)
        if cls.prod_models_before != prod_models_after:
            raise AssertionError("ModelTests modified production models/ directory.")
        if cls.prod_logs_before != prod_logs_after:
            raise AssertionError("ModelTests modified production logs/ directory.")

    def test_no_future_leakage_in_features_at_date_d(self) -> None:
        """Modifying revenue/purchases/views/invoices on date >= d must not change X(d)."""
        df = fetch_data(self.data_dir)
        ts_orig = convert_to_ts(df, country="all")
        X_orig, _, dates_orig = engineer_features(ts_orig, training=False)

        pivot_idx = 60
        ts_mutated = ts_orig.copy()
        ts_mutated.loc[pivot_idx:, "revenue"] = 999999.99
        ts_mutated.loc[pivot_idx:, "purchases"] = 8888
        ts_mutated.loc[pivot_idx:, "total_views"] = 77777
        ts_mutated.loc[pivot_idx:, "unique_invoices"] = 6666

        X_mut, _, dates_mut = engineer_features(ts_mutated, training=False)

        np.testing.assert_array_equal(dates_orig, dates_mut)
        np.testing.assert_allclose(
            X_orig.iloc[pivot_idx].to_numpy(dtype=np.float64),
            X_mut.iloc[pivot_idx].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=0.0,
            err_msg="Feature vector X(d) changed when modifying data at date >= d.",
        )

    def test_temporal_split_enforces_30_day_gap(self) -> None:
        df = fetch_data(self.data_dir)
        ts = convert_to_ts(df, country="all")
        X, y, dates = engineer_features(ts, training=True)
        _, _, d_train, _, _, d_val = temporal_train_val_split(X, y, dates, gap_days=30)
        import pandas as pd

        gap = (pd.Timestamp(d_val[0]) - pd.Timestamp(d_train[-1])).days
        self.assertGreaterEqual(gap, 30)

    def test_model_train_and_load(self) -> None:
        all_data, all_models = model_load(model_dir=self.model_dir, test=True)
        self.assertIn("all", all_models)
        self.assertIn("United Kingdom", all_models)
        self.assertIn("Germany", all_models)
        self.assertEqual(set(all_data.keys()), set(all_models.keys()))

    def test_model_predict_valid_all_and_country(self) -> None:
        all_data, all_models = model_load(model_dir=self.model_dir, test=True)
        res_all = model_predict(
            country="all",
            date_str="2020-03-15",
            all_models=all_models,
            all_data=all_data,
            test=True,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
        )
        res_uk = model_predict(
            country="United Kingdom",
            date_str="2020-03-15",
            all_models=all_models,
            all_data=all_data,
            test=True,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
        )
        self.assertIsInstance(res_all["y_pred"], float)
        self.assertIsInstance(res_uk["y_pred"], float)
        self.assertEqual(res_all["country"], "all")
        self.assertEqual(res_uk["country"], "United Kingdom")

    def test_model_predict_invalid_inputs_raise_value_error(self) -> None:
        all_data, all_models = model_load(model_dir=self.model_dir, test=True)
        with self.assertRaises(ValueError):
            model_predict(
                country="Atlantis",
                date_str="2020-03-15",
                all_models=all_models,
                all_data=all_data,
                test=True,
                log_dir=self.log_dir,
            )
        with self.assertRaises(ValueError):
            model_predict(
                country="all",
                date_str="2020/03/15",
                all_models=all_models,
                all_data=all_data,
                test=True,
                log_dir=self.log_dir,
            )
        with self.assertRaises(ValueError):
            model_predict(
                country="all",
                date_str="2025-01-01",
                all_models=all_models,
                all_data=all_data,
                test=True,
                log_dir=self.log_dir,
            )

    def test_production_directories_untouched(self) -> None:
        self.assertEqual(self.prod_models_before, snapshot_directory(DEFAULT_MODEL_DIR))
        self.assertEqual(self.prod_logs_before, snapshot_directory(DEFAULT_LOG_DIR))


if __name__ == "__main__":
    unittest.main()
