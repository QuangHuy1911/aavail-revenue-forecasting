"""Time-series feature engineering, per-country model selection, training and inference.

Target at date d:
    y(d) = sum of daily revenue over [d, d + 29] (30 days inclusive).

Features at date d:
    Computed strictly from observations strictly before d (<= d - 1) plus
    known calendar attributes of d. Modifying data at date >= d has zero
    effect on X(d).

Model selection policy (Option 2):
    For each series ('all' and each of the top-10 countries from cs-train),
    evaluate baseline_prev_30d and 3 scikit-learn regressors on a temporal
    validation split with a 30-day gap, then select the model with the lowest
    validation RMSE (including baseline_prev_30d when ML does not beat it).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ingestion import DEFAULT_TOP_N, convert_to_ts, fetch_data, get_top_countries, slugify_country

MODEL_VERSION = "1.0.0"
MODEL_VERSION_NOTE = "Per-country best validation RMSE (baseline + scikit-learn)"
RANDOM_STATE = 42
HORIZON_DAYS = 30
GAP_DAYS = 30
WARMUP_DAYS = 70
VAL_FRACTION = 0.20

DEFAULT_DATA_DIR = Path("data/cs-train")
DEFAULT_MODEL_DIR = Path("models")
DEFAULT_TEST_MODEL_DIR = Path("models_test")
DEFAULT_FIGURES_DIR = Path("reports/figures")

FEATURE_COLUMNS: list[str] = [
    "rev_prev_7",
    "rev_prev_14",
    "rev_prev_28",
    "rev_prev_30",
    "rev_prev_70",
    "rev_mean_prev_7",
    "rev_std_prev_28",
    "rev_momentum_7_28",
    "purchases_prev_30",
    "views_prev_30",
    "invoices_prev_30",
    "month_sin",
    "month_cos",
    "day_of_week",
]


class BaselinePrev30Regressor(BaseEstimator, RegressorMixin):
    """Naive persistence baseline predicting next 30d revenue = previous 30d revenue."""

    def __init__(self, feature_name: str = "rev_prev_30") -> None:
        self.feature_name = feature_name

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "BaselinePrev30Regressor":
        if isinstance(X, pd.DataFrame):
            if self.feature_name not in X.columns:
                raise ValueError(f"Column '{self.feature_name}' not found in X.")
            self.feature_index_ = list(X.columns).index(self.feature_name)
        else:
            self.feature_index_ = FEATURE_COLUMNS.index(self.feature_name)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X[self.feature_name].to_numpy(dtype=np.float64)
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, self.feature_index_]


def engineer_features(
    ts: pd.DataFrame,
    training: bool = True,
    warmup_days: int = WARMUP_DAYS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build leak-free features X(d) and forward 30-day target y(d)."""
    df = ts.sort_values("date").reset_index(drop=True)
    n = len(df)
    if n == 0:
        raise ValueError("Input time series is empty.")

    # Strict shift(1) guarantees no data from date >= d enters any rolling feature
    rev_past = df["revenue"].shift(1)
    purchases_past = df["purchases"].shift(1)
    views_past = df["total_views"].shift(1)
    invoices_past = df["unique_invoices"].shift(1)

    feats = pd.DataFrame(index=df.index)
    feats["rev_prev_7"] = rev_past.rolling(window=7, min_periods=1).sum().fillna(0.0)
    feats["rev_prev_14"] = rev_past.rolling(window=14, min_periods=1).sum().fillna(0.0)
    feats["rev_prev_28"] = rev_past.rolling(window=28, min_periods=1).sum().fillna(0.0)
    feats["rev_prev_30"] = rev_past.rolling(window=30, min_periods=1).sum().fillna(0.0)
    feats["rev_prev_70"] = rev_past.rolling(window=70, min_periods=1).sum().fillna(0.0)
    feats["rev_mean_prev_7"] = rev_past.rolling(window=7, min_periods=1).mean().fillna(0.0)
    feats["rev_std_prev_28"] = rev_past.rolling(window=28, min_periods=2).std().fillna(0.0)
    feats["rev_momentum_7_28"] = (feats["rev_prev_7"] / 7.0) - (feats["rev_prev_28"] / 28.0)
    feats["purchases_prev_30"] = purchases_past.rolling(window=30, min_periods=1).sum().fillna(0.0)
    feats["views_prev_30"] = views_past.rolling(window=30, min_periods=1).sum().fillna(0.0)
    feats["invoices_prev_30"] = invoices_past.rolling(window=30, min_periods=1).sum().fillna(0.0)

    dt = pd.to_datetime(df["date"])
    month = dt.dt.month.to_numpy(dtype=np.float64)
    feats["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    feats["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    feats["day_of_week"] = dt.dt.day_of_week.to_numpy(dtype=np.float64)

    # Target y(d) = sum of revenue[d .. d+29]
    rev_arr = df["revenue"].to_numpy(dtype=np.float64)
    y = np.full(n, np.nan, dtype=np.float64)
    if n >= HORIZON_DAYS:
        for i in range(n - HORIZON_DAYS + 1):
            y[i] = rev_arr[i : i + HORIZON_DAYS].sum()

    dates = dt.dt.strftime("%Y-%m-%d").to_numpy()

    if training:
        valid_mask = np.isfinite(y)
        valid_indices = np.flatnonzero(valid_mask)
        if len(valid_indices) == 0:
            raise ValueError(
                f"Time series has only {n} days; at least {HORIZON_DAYS} days are required."
            )
        effective_warmup = (
            warmup_days
            if len(valid_indices) > warmup_days + 40
            else min(7, max(0, len(valid_indices) - 10))
        )
        keep_mask = valid_mask & (np.arange(n) >= effective_warmup)
        X = feats.loc[keep_mask, FEATURE_COLUMNS].reset_index(drop=True)
        y_out = y[keep_mask]
        dates_out = dates[keep_mask]
        return X, y_out, dates_out

    return feats[FEATURE_COLUMNS].reset_index(drop=True), y, dates


def temporal_train_val_split(
    X: pd.DataFrame,
    y: np.ndarray,
    dates: np.ndarray,
    val_fraction: float = VAL_FRACTION,
    gap_days: int = GAP_DAYS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split time-ordered samples into train and validation with a strict 30-day gap."""
    n = len(X)
    if n < gap_days + 20:
        raise ValueError(
            f"Not enough samples ({n}) for temporal split with {gap_days}-day gap."
        )

    val_size = max(10, int(round(n * val_fraction)))
    val_start = n - val_size
    train_end = val_start - gap_days
    if train_end < 10:
        raise ValueError(
            f"Insufficient training samples ({train_end}) after applying {gap_days}-day gap."
        )

    X_train = X.iloc[:train_end].reset_index(drop=True)
    y_train = y[:train_end]
    dates_train = dates[:train_end]

    X_val = X.iloc[val_start:].reset_index(drop=True)
    y_val = y[val_start:]
    dates_val = dates[val_start:]

    last_train_dt = pd.Timestamp(dates_train[-1])
    first_val_dt = pd.Timestamp(dates_val[0])
    actual_gap = (first_val_dt - last_train_dt).days
    if actual_gap < gap_days:
        raise AssertionError(
            f"Temporal gap violated: actual={actual_gap} days < required={gap_days} days."
        )

    return X_train, y_train, dates_train, X_val, y_val, dates_val


def build_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return baseline and candidate scikit-learn regressors."""
    return {
        "baseline_prev_30d": BaselinePrev30Regressor(),
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=100.0)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=random_state,
        ),
    }


def evaluate_models_on_series(
    ts: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate baseline and candidate scikit-learn models on one time series."""
    X, y, dates = engineer_features(ts, training=True)
    X_train, y_train, dates_train, X_val, y_val, dates_val = temporal_train_val_split(
        X, y, dates
    )

    metrics: dict[str, dict[str, float]] = {}
    val_preds: dict[str, np.ndarray] = {}

    candidates = build_candidate_models(random_state=random_state)
    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_val)
        val_preds[name] = pred
        metrics[name] = {
            "mae": float(mean_absolute_error(y_val, pred)),
            "rmse": float(root_mean_squared_error(y_val, pred)),
        }

    split_info = {
        "n_total_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "train_start": str(dates_train[0]),
        "train_end": str(dates_train[-1]),
        "val_start": str(dates_val[0]),
        "val_end": str(dates_val[-1]),
        "gap_days": int((pd.Timestamp(dates_val[0]) - pd.Timestamp(dates_train[-1])).days),
        "val_dates": dates_val,
        "y_val": y_val,
    }
    return metrics, val_preds, split_info


def select_best_model_for_series(series_metrics: dict[str, dict[str, float]]) -> str:
    """Select the model with lowest validation RMSE (including baseline_prev_30d)."""
    return min(
        series_metrics.keys(),
        key=lambda m: (series_metrics[m]["rmse"], series_metrics[m]["mae"]),
    )


def _resolve_model_dir(model_dir: str | Path | None, test: bool) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    return DEFAULT_TEST_MODEL_DIR if test else DEFAULT_MODEL_DIR


def model_train(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    test: bool = False,
    model_dir: str | Path | None = None,
    countries: list[str] | None = None,
    model_name: str | None = None,
    max_train_date: str | pd.Timestamp | None = None,
    save_figures: bool = False,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    log_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train models for 'all' and top-10 countries and save serialized artifacts."""
    t0 = time.perf_counter()
    target_dir = _resolve_model_dir(model_dir, test=test)
    target_dir.mkdir(parents=True, exist_ok=True)

    df = fetch_data(data_dir)
    if max_train_date is not None:
        cutoff = pd.Timestamp(max_train_date)
        df = df[df["invoice_date"] < cutoff].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No data available strictly before {cutoff.date()}.")

    min_dt = pd.Timestamp(df["invoice_date"].min())
    max_dt = pd.Timestamp(df["invoice_date"].max())

    if countries is None:
        top_countries = get_top_countries(df, top_n=DEFAULT_TOP_N)
    else:
        top_countries = list(countries)

    all_keys = ["all"] + top_countries
    ts_map: dict[str, pd.DataFrame] = {}
    for key in all_keys:
        ts_map[key] = convert_to_ts(
            df,
            country=None if key == "all" else key,
            start_date=min_dt,
            end_date=max_dt,
            allow_empty=True,
        )

    metrics_by_country: dict[str, dict[str, dict[str, float]]] = {}
    selected_by_country: dict[str, str] = {}
    val_preds_all: dict[str, np.ndarray] = {}
    split_info_all: dict[str, Any] = {}

    valid_candidates = set(build_candidate_models(random_state=RANDOM_STATE).keys())
    if model_name is not None and model_name not in valid_candidates:
        raise ValueError(
            f"Unknown model_name '{model_name}'. Choose from {sorted(valid_candidates)}."
        )

    for key in all_keys:
        m, vp, sinfo = evaluate_models_on_series(ts_map[key], random_state=RANDOM_STATE)
        metrics_by_country[key] = m
        selected_by_country[key] = model_name or select_best_model_for_series(m)
        if key == "all":
            val_preds_all = vp
            split_info_all = sinfo

    # Refit each series' selected model on FULL valid cs-train data and save
    prefix = "test" if test else "sl"
    saved_files: dict[str, str] = {}

    for key in all_keys:
        t_country = time.perf_counter()
        chosen = selected_by_country[key]
        ts = ts_map[key]
        X_full, y_full, dates_full = engineer_features(ts, training=True)
        estimator = build_candidate_models(random_state=RANDOM_STATE)[chosen]
        estimator.fit(X_full, y_full)

        X_infer, _, dates_infer = engineer_features(ts, training=False)

        artifact = {
            "country": key,
            "model_name": chosen,
            "model_version": MODEL_VERSION,
            "model_version_note": MODEL_VERSION_NOTE,
            "feature_columns": FEATURE_COLUMNS,
            "estimator": estimator,
            "train_date_range": (str(dates_full[0]), str(dates_full[-1])),
            "data_date_range": (str(min_dt.date()), str(max_dt.date())),
            "val_metrics": metrics_by_country[key],
            "infer_dates": dates_infer,
            "infer_X": X_infer,
            "ts": ts,
        }
        fname = f"{prefix}-{slugify_country(key)}-{MODEL_VERSION.replace('.', '_')}.joblib"
        fpath = target_dir / fname
        joblib.dump(artifact, fpath)
        saved_files[key] = str(fpath)

        try:
            from logger import update_train_log

            update_train_log(
                country=key,
                date_range=(str(min_dt.date()), str(max_dt.date())),
                eval_metric=metrics_by_country[key][chosen],
                runtime=round(time.perf_counter() - t_country, 4),
                model_version=MODEL_VERSION,
                model_version_note=f"{chosen} | {MODEL_VERSION_NOTE}",
                test=test,
                log_dir=log_dir,
            )
        except ImportError:
            pass

    meta = {
        "model_version": MODEL_VERSION,
        "selected_by_country": selected_by_country,
        "countries": all_keys,
        "top_countries": top_countries,
        "data_date_range": [str(min_dt.date()), str(max_dt.date())],
        "split_info_all": {
            k: v
            for k, v in split_info_all.items()
            if k not in ("val_dates", "y_val")
        },
        "metrics_by_country": metrics_by_country,
        "saved_files": saved_files,
        "runtime_sec": round(time.perf_counter() - t0, 4),
    }
    meta_path = target_dir / f"{prefix}-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if save_figures:
        _save_comparison_figures(
            metrics_by_country=metrics_by_country,
            selected_by_country=selected_by_country,
            val_preds_all=val_preds_all,
            split_info_all=split_info_all,
            figures_dir=Path(figures_dir),
        )

    return meta


def _save_comparison_figures(
    metrics_by_country: dict[str, dict[str, dict[str, float]]],
    selected_by_country: dict[str, str],
    val_preds_all: dict[str, np.ndarray],
    split_info_all: dict[str, Any],
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # Figure 6: Bar chart comparing MAE and RMSE of all models vs baseline on 'all'
    all_m = metrics_by_country["all"]
    model_names = list(all_m.keys())
    maes = [all_m[m]["mae"] / 1e3 for m in model_names]
    rmses = [all_m[m]["rmse"] / 1e3 for m in model_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(model_names))
    colors = [
        "#2b6cb0" if m == selected_by_country["all"] else "#90cdf4"
        for m in model_names
    ]

    ax1.bar(x, maes, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=20, ha="right")
    ax1.set_ylabel("Validation MAE (thousands)")
    ax1.set_title("Validation MAE vs Baseline ('all', cs-train)")
    for i, v in enumerate(maes):
        ax1.text(i, v + max(maes) * 0.02, f"{v:.1f}k", ha="center", fontsize=9)

    ax2.bar(x, rmses, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=20, ha="right")
    ax2.set_ylabel("Validation RMSE (thousands)")
    ax2.set_title("Validation RMSE vs Baseline ('all', cs-train)")
    for i, v in enumerate(rmses):
        ax2.text(i, v + max(rmses) * 0.02, f"{v:.1f}k", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig6_model_comparison_all.png", dpi=150)
    plt.close(fig)

    # Figure 7: Actual vs Baseline vs Ridge vs Random Forest on Validation ('all')
    val_dates = pd.to_datetime(split_info_all["val_dates"])
    y_val = split_info_all["y_val"] / 1e3

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(val_dates, y_val, label="Actual 30d revenue", color="#1a202c", linewidth=2.2)
    ax.plot(
        val_dates,
        val_preds_all["baseline_prev_30d"] / 1e3,
        label="Baseline (prev 30d) [selected for 'all']",
        color="#2b6cb0",
        linestyle="--",
        linewidth=1.8,
    )
    ax.plot(
        val_dates,
        val_preds_all["ridge"] / 1e3,
        label="Ridge",
        color="#dd6b20",
        linewidth=1.5,
    )
    ax.plot(
        val_dates,
        val_preds_all["random_forest"] / 1e3,
        label="Random Forest",
        color="#38a169",
        linewidth=1.3,
        alpha=0.8,
    )
    ax.set_title("Validation Forecast vs Actual 30-Day Revenue ('all', cs-train)")
    ax.set_ylabel("30-Day Revenue (thousands)")
    ax.set_xlabel("Query Date")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig7_val_actual_vs_predicted_all.png", dpi=150)
    plt.close(fig)


def model_load(
    model_dir: str | Path | None = None,
    test: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load all trained model artifacts from disk."""
    target_dir = _resolve_model_dir(model_dir, test=test)
    if not target_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory '{target_dir}' does not exist. Train models first."
        )

    prefix = "test" if test else "sl"
    files = sorted(target_dir.glob(f"{prefix}-*.joblib"))
    if not files:
        raise FileNotFoundError(
            f"No trained model files matching '{prefix}-*.joblib' found in '{target_dir}'."
        )

    all_data: dict[str, dict[str, Any]] = {}
    all_models: dict[str, Any] = {}
    for fp in files:
        artifact = joblib.load(fp)
        key = artifact["country"]
        all_models[key] = artifact["estimator"]
        all_data[key] = {
            "country": key,
            "model_name": artifact["model_name"],
            "model_version": artifact["model_version"],
            "feature_columns": artifact["feature_columns"],
            "train_date_range": artifact["train_date_range"],
            "data_date_range": artifact["data_date_range"],
            "val_metrics": artifact.get("val_metrics", {}),
            "infer_dates": artifact["infer_dates"],
            "infer_X": artifact["infer_X"],
            "ts": artifact["ts"],
        }

    return all_data, all_models


def _parse_query_date(
    year: str | int | None = None,
    month: str | int | None = None,
    day: str | int | None = None,
    date_str: str | None = None,
) -> str:
    """Validate and normalize query date into YYYY-MM-DD."""
    if date_str is not None:
        if not isinstance(date_str, str) or len(date_str.strip()) != 10:
            raise ValueError(
                f"Invalid date format '{date_str}'. Expected 'YYYY-MM-DD'."
            )
        try:
            ts = pd.to_datetime(date_str.strip(), format="%Y-%m-%d", errors="raise")
        except Exception as exc:
            raise ValueError(
                f"Invalid calendar date '{date_str}'. Expected 'YYYY-MM-DD'."
            ) from exc
        return ts.strftime("%Y-%m-%d")

    if year is None or month is None or day is None:
        raise ValueError("Provide either 'date_str' or ('year', 'month', 'day').")
    try:
        y_i, m_i, d_i = int(year), int(month), int(day)
        ts = pd.Timestamp(year=y_i, month=m_i, day=d_i)
    except Exception as exc:
        raise ValueError(
            f"Invalid date components year={year}, month={month}, day={day}."
        ) from exc
    return ts.strftime("%Y-%m-%d")


def _resolve_country_key(country: str, available_keys: list[str]) -> str:
    if not isinstance(country, str) or not country.strip():
        raise ValueError("Country must be a non-empty string.")
    cleaned = country.strip()
    if cleaned in available_keys:
        return cleaned
    lower_map = {k.lower(): k for k in available_keys}
    slug_map = {slugify_country(k): k for k in available_keys}
    if cleaned.lower() in lower_map:
        return lower_map[cleaned.lower()]
    if slugify_country(cleaned) in slug_map:
        return slug_map[slugify_country(cleaned)]
    raise ValueError(
        f"Country '{country}' is not supported. Supported values: {sorted(available_keys)}"
    )


def model_predict(
    country: str,
    year: str | int | None = None,
    month: str | int | None = None,
    day: str | int | None = None,
    date_str: str | None = None,
    all_models: dict[str, Any] | None = None,
    all_data: dict[str, dict[str, Any]] | None = None,
    test: bool = False,
    model_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    ts_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Predict next 30-day revenue starting at the requested query date."""
    t0 = time.perf_counter()
    query_date = _parse_query_date(year=year, month=month, day=day, date_str=date_str)

    if all_models is None or all_data is None:
        all_data, all_models = model_load(model_dir=model_dir, test=test)

    key = _resolve_country_key(country, list(all_models.keys()))
    estimator = all_models[key]
    ctx = all_data[key]

    if ts_override is not None:
        X_infer, _, dates_infer = engineer_features(ts_override, training=False)
    else:
        X_infer = ctx["infer_X"]
        dates_infer = ctx["infer_dates"]

    matches = np.flatnonzero(dates_infer == query_date)
    if len(matches) == 0:
        min_d = str(dates_infer[0]) if len(dates_infer) > 0 else "N/A"
        max_d = str(dates_infer[-1]) if len(dates_infer) > 0 else "N/A"
        raise ValueError(
            f"Date '{query_date}' is out of range for '{key}'. "
            f"Available range: [{min_d}, {max_d}]."
        )

    idx = int(matches[0])
    X_row = X_infer.iloc[[idx]]
    y_pred = float(estimator.predict(X_row)[0])
    runtime = round(time.perf_counter() - t0, 6)

    try:
        from logger import update_predict_log

        update_predict_log(
            country=key,
            y_pred=y_pred,
            query_date=query_date,
            runtime=runtime,
            model_version=ctx["model_version"],
            test=test,
            log_dir=log_dir,
        )
    except ImportError:
        pass

    return {
        "country": key,
        "date": query_date,
        "y_pred": round(y_pred, 4),
        "model_name": ctx["model_name"],
        "model_version": ctx["model_version"],
        "runtime": runtime,
    }


def _print_evaluation_summary(meta: dict[str, Any]) -> None:
    sinfo = meta["split_info_all"]
    print("=" * 102)
    print("PART 2 MODEL SELECTION & TRAINING SUMMARY (STRICTLY ON data/cs-train, OPTION 2)")
    print("=" * 102)
    print(f"Data range      : {meta['data_date_range'][0]} to {meta['data_date_range'][1]}")
    print(
        f"Temporal split  : train=[{sinfo['train_start']} .. {sinfo['train_end']}] (n={sinfo['n_train']}), "
        f"gap={sinfo['gap_days']} days, "
        f"val=[{sinfo['val_start']} .. {sinfo['val_end']}] (n={sinfo['n_val']})"
    )
    print(f"Total runtime   : {meta['runtime_sec']:.2f}s")

    print("\n--- Validation Comparison on 'all' ---")
    print(f"{'Model':<22} {'MAE':>14} {'RMSE':>14} {'vs Base MAE':>13} {'vs Base RMSE':>14}")
    print("-" * 80)
    all_m = meta["metrics_by_country"]["all"]
    base_mae = all_m["baseline_prev_30d"]["mae"]
    base_rmse = all_m["baseline_prev_30d"]["rmse"]
    for mname, vals in all_m.items():
        d_mae = (vals["mae"] - base_mae) / base_mae * 100.0
        d_rmse = (vals["rmse"] - base_rmse) / base_rmse * 100.0
        print(
            f"{mname:<22} {vals['mae']:>14,.2f} {vals['rmse']:>14,.2f} "
            f"{d_mae:>+12.2f}% {d_rmse:>+13.2f}%"
        )

    print("\n--- Per-Country Validation: Selected Model (Lowest Val RMSE, Baseline Allowed) ---")
    print(
        f"{'Country':<16} {'Selected':<18} {'Base MAE':>11} {'Sel MAE':>11} "
        f"{'Base RMSE':>11} {'Sel RMSE':>11} {'RMSE Diff':>10}"
    )
    print("-" * 96)
    for key in meta["countries"]:
        chosen = meta["selected_by_country"][key]
        bm = meta["metrics_by_country"][key]["baseline_prev_30d"]
        sm = meta["metrics_by_country"][key][chosen]
        diff_pct = (
            (sm["rmse"] - bm["rmse"]) / bm["rmse"] * 100.0 if bm["rmse"] > 0 else 0.0
        )
        print(
            f"{key:<16} {chosen:<18} {bm['mae']:>11,.2f} {sm['mae']:>11,.2f} "
            f"{bm['rmse']:>11,.2f} {sm['rmse']:>11,.2f} {diff_pct:>+9.2f}%"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate AAVAIL revenue models.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--save-figures", action="store_true")
    args = parser.parse_args()

    meta = model_train(
        data_dir=args.data_dir,
        test=args.test,
        model_dir=args.model_dir,
        save_figures=args.save_figures,
    )
    _print_evaluation_summary(meta)

    sample_all = model_predict(
        country="all", date_str="2019-06-01", test=args.test, model_dir=args.model_dir
    )
    sample_uk = model_predict(
        country="United Kingdom",
        date_str="2019-06-01",
        test=args.test,
        model_dir=args.model_dir,
    )
    print(f"\nSanity prediction ('all', 2019-06-01): {sample_all}")
    print(f"Sanity prediction ('United Kingdom', 2019-06-01): {sample_uk}")
    return 0


if __name__ == "__main__":
    import model as _model_module

    raise SystemExit(_model_module.main())
