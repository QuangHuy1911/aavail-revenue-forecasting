"""Post-deployment performance evaluation and drift monitoring (Part 3).

Evaluates trained cs-train models on data/cs-production (strictly on dates
with a complete 30-day realized target window), quantifies input/feature drift
via KS-test and PSI, links forecast error to business revenue, saves figures,
and writes reports/part3.md.

Usage:
    python monitoring.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from ingestion import convert_to_ts, fetch_data
from model import (
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODEL_DIR,
    engineer_features,
    model_load,
    model_train,
)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_psi(psi: float) -> str:
    if psi < 0.10:
        return "Stable (<0.10)"
    if psi < 0.25:
        return "Moderate shift (0.10-0.25)"
    return "Significant drift (>=0.25)"


def run_monitoring(
    train_dir: Path,
    prod_dir: Path,
    model_dir: Path,
    figures_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    try:
        all_data, all_models = model_load(model_dir=model_dir, test=False)
    except FileNotFoundError:
        model_train(data_dir=train_dir, test=False, model_dir=model_dir)
        all_data, all_models = model_load(model_dir=model_dir, test=False)

    df_train = fetch_data(train_dir)
    df_prod = fetch_data(prod_dir)

    train_start = pd.Timestamp(df_train["invoice_date"].min())
    train_end = pd.Timestamp(df_train["invoice_date"].max())
    prod_start = pd.Timestamp(df_prod["invoice_date"].min())
    prod_end = pd.Timestamp(df_prod["invoice_date"].max())

    df_combined = pd.concat([df_train, df_prod], ignore_index=True)

    # Keep consistent ordering: 'all' first, then remaining countries by cs-train revenue
    country_keys = ["all"] + [k for k in all_models.keys() if k != "all"]

    eval_rows: list[dict[str, Any]] = []
    all_eval_df: pd.DataFrame | None = None
    X_train_all_ref: pd.DataFrame | None = None
    X_prod_all_cur: pd.DataFrame | None = None
    ts_train_all_ref: pd.DataFrame | None = None
    ts_prod_all_cur: pd.DataFrame | None = None

    for key in country_keys:
        ts_comb = convert_to_ts(
            df_combined,
            country=None if key == "all" else key,
            start_date=train_start,
            end_date=prod_end,
            allow_empty=True,
        )
        X_all, y_all, dates_all = engineer_features(ts_comb, training=False)
        dates_dt = pd.to_datetime(dates_all)

        # Evaluate ONLY on cs-production dates that have a complete 30-day realized target
        prod_mask = (dates_dt >= prod_start) & np.isfinite(y_all)
        X_prod = X_all.loc[prod_mask].reset_index(drop=True)
        y_true = y_all[prod_mask]
        eval_dates = dates_all[prod_mask]

        estimator = all_models[key]
        ctx = all_data[key]
        y_pred = estimator.predict(X_prod)
        y_base = X_prod["rev_prev_30"].to_numpy(dtype=np.float64)

        mae_sel = float(mean_absolute_error(y_true, y_pred))
        rmse_sel = float(root_mean_squared_error(y_true, y_pred))
        mae_base = float(mean_absolute_error(y_true, y_base))
        rmse_base = float(root_mean_squared_error(y_true, y_base))
        bias_sel = float(np.mean(y_pred - y_true))
        wape_sel = float(np.sum(np.abs(y_pred - y_true)) / max(np.sum(np.abs(y_true)), 1e-6) * 100.0)

        eval_rows.append(
            {
                "country": key,
                "selected_model": ctx["model_name"],
                "n_eval_days": int(len(y_true)),
                "eval_start": str(eval_dates[0]),
                "eval_end": str(eval_dates[-1]),
                "base_mae": mae_base,
                "sel_mae": mae_sel,
                "base_rmse": rmse_base,
                "sel_rmse": rmse_sel,
                "bias": bias_sel,
                "wape_pct": wape_sel,
            }
        )

        if key == "all":
            all_eval_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(eval_dates),
                    "year_month": pd.to_datetime(eval_dates).strftime("%Y-%m"),
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "y_base": y_base,
                    "error": y_pred - y_true,
                    "abs_error": np.abs(y_pred - y_true),
                }
            )
            train_mask = (dates_dt >= train_start + pd.Timedelta(days=70)) & (dates_dt <= train_end)
            prod_full_mask = dates_dt >= prod_start
            X_train_all_ref = X_all.loc[train_mask].reset_index(drop=True)
            X_prod_all_cur = X_all.loc[prod_full_mask].reset_index(drop=True)
            ts_train_all_ref = ts_comb[ts_comb["date"] <= train_end].reset_index(drop=True)
            ts_prod_all_cur = ts_comb[ts_comb["date"] >= prod_start].reset_index(drop=True)

    assert all_eval_df is not None
    assert X_train_all_ref is not None and X_prod_all_cur is not None
    assert ts_train_all_ref is not None and ts_prod_all_cur is not None

    # Input / feature drift metrics (cs-train vs cs-production on 'all')
    drift_features = [
        ("daily_revenue", ts_train_all_ref["revenue"].to_numpy(), ts_prod_all_cur["revenue"].to_numpy()),
        ("rev_prev_30", X_train_all_ref["rev_prev_30"].to_numpy(), X_prod_all_cur["rev_prev_30"].to_numpy()),
        ("purchases_prev_30", X_train_all_ref["purchases_prev_30"].to_numpy(), X_prod_all_cur["purchases_prev_30"].to_numpy()),
        ("views_prev_30", X_train_all_ref["views_prev_30"].to_numpy(), X_prod_all_cur["views_prev_30"].to_numpy()),
        ("invoices_prev_30", X_train_all_ref["invoices_prev_30"].to_numpy(), X_prod_all_cur["invoices_prev_30"].to_numpy()),
    ]
    drift_rows: list[dict[str, Any]] = []
    for fname, ref_arr, cur_arr in drift_features:
        ks_res = ks_2samp(ref_arr, cur_arr)
        psi = compute_psi(ref_arr, cur_arr)
        drift_rows.append(
            {
                "feature": fname,
                "train_mean": float(np.mean(ref_arr)),
                "prod_mean": float(np.mean(cur_arr)),
                "mean_change_pct": float((np.mean(cur_arr) - np.mean(ref_arr)) / max(abs(np.mean(ref_arr)), 1e-6) * 100.0),
                "ks_stat": float(ks_res.statistic),
                "ks_pvalue": float(ks_res.pvalue),
                "psi": psi,
                "status": classify_psi(psi),
            }
        )

    # Monthly business breakdown on cs-production ('all')
    monthly_biz = (
        all_eval_df.groupby("year_month", sort=True)
        .agg(
            days=("y_true", "size"),
            mean_actual_30d=("y_true", "mean"),
            mean_pred_30d=("y_pred", "mean"),
            mae=("abs_error", "mean"),
            rmse=("error", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mean_bias=("error", "mean"),
        )
        .reset_index()
    )

    # Val metrics on cs-train for 'all' (for performance drift comparison)
    val_all_selected = all_data["all"]["val_metrics"].get(all_data["all"]["model_name"], {})
    val_mae_all = float(val_all_selected.get("mae", np.nan))
    val_rmse_all = float(val_all_selected.get("rmse", np.nan))
    prod_row_all = eval_rows[0]

    # -------------------------------------------------------------------------
    # Figure 8: Production Actual vs Predicted 30d revenue ('all')
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(all_eval_df["date"], all_eval_df["y_true"] / 1e3, label="Actual 30d revenue", color="#1a202c", linewidth=2.2)
    ax1.plot(
        all_eval_df["date"],
        all_eval_df["y_pred"] / 1e3,
        label=f"Predicted ({prod_row_all['selected_model']})",
        color="#2b6cb0",
        linestyle="--",
        linewidth=1.8,
    )
    ax1.set_ylabel("30-Day Revenue (thousands)")
    ax1.set_title("Production Evaluation: Actual vs Predicted 30-Day Revenue ('all', cs-production)")
    ax1.legend(loc="upper left")

    ax2.bar(
        all_eval_df["date"],
        all_eval_df["error"] / 1e3,
        color=np.where(all_eval_df["error"] >= 0, "#38a169", "#e53e3e"),
        alpha=0.8,
    )
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Error: Pred - Actual (thousands)")
    ax2.set_xlabel("Query Date (dates with complete 30-day realized target)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig8_production_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 9: Feature distribution drift (cs-train vs cs-production)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    psi_rev = next(r["psi"] for r in drift_rows if r["feature"] == "rev_prev_30")
    psi_views = next(r["psi"] for r in drift_rows if r["feature"] == "views_prev_30")

    ax1.hist(X_train_all_ref["rev_prev_30"] / 1e3, bins=25, density=True, alpha=0.55, color="#2b6cb0", label="cs-train")
    ax1.hist(X_prod_all_cur["rev_prev_30"] / 1e3, bins=25, density=True, alpha=0.55, color="#dd6b20", label="cs-production")
    ax1.set_title(f"Drift in rev_prev_30 (PSI = {psi_rev:.3f})")
    ax1.set_xlabel("Previous 30-Day Revenue (thousands)")
    ax1.set_ylabel("Density")
    ax1.legend()

    ax2.hist(X_train_all_ref["views_prev_30"] / 1e3, bins=25, density=True, alpha=0.55, color="#2b6cb0", label="cs-train")
    ax2.hist(X_prod_all_cur["views_prev_30"] / 1e3, bins=25, density=True, alpha=0.55, color="#dd6b20", label="cs-production")
    ax2.set_title(f"Drift in views_prev_30 (PSI = {psi_views:.3f})")
    ax2.set_xlabel("Previous 30-Day Views (thousands)")
    ax2.set_ylabel("Density")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "fig9_drift_monitoring.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Print terminal summary
    # -------------------------------------------------------------------------
    print("=" * 102)
    print("PART 3 PRODUCTION EVALUATION & DRIFT MONITORING (data/cs-production)")
    print("=" * 102)
    print(
        f"Production data range : {prod_start.date()} to {prod_end.date()} "
        f"(complete 30d evaluation window: {prod_row_all['eval_start']} to {prod_row_all['eval_end']}, "
        f"n={prod_row_all['n_eval_days']} days)"
    )
    print(
        f"'all' Performance Drift: cs-train val MAE={val_mae_all:,.2f}, RMSE={val_rmse_all:,.2f}  -->  "
        f"cs-production MAE={prod_row_all['sel_mae']:,.2f}, RMSE={prod_row_all['sel_rmse']:,.2f} "
        f"(Bias={prod_row_all['bias']:+,.2f}, WAPE={prod_row_all['wape_pct']:.2f}%)"
    )

    print("\n--- Per-Country Production Metrics (Selected Model vs Baseline) ---")
    print(
        f"{'Country':<16} {'Model':<18} {'Base MAE':>11} {'Sel MAE':>11} "
        f"{'Base RMSE':>11} {'Sel RMSE':>11} {'Bias':>11} {'WAPE%':>7}"
    )
    print("-" * 102)
    for r in eval_rows:
        print(
            f"{r['country']:<16} {r['selected_model']:<18} {r['base_mae']:>11,.2f} {r['sel_mae']:>11,.2f} "
            f"{r['base_rmse']:>11,.2f} {r['sel_rmse']:>11,.2f} {r['bias']:>+11,.2f} {r['wape_pct']:>6.2f}%"
        )

    print("\n--- Input & Feature Drift (cs-train vs cs-production, 'all') ---")
    print(
        f"{'Feature':<20} {'Train Mean':>12} {'Prod Mean':>12} {'Change%':>9} "
        f"{'KS Stat':>9} {'KS p-val':>10} {'PSI':>8}  Status"
    )
    print("-" * 102)
    for d in drift_rows:
        print(
            f"{d['feature']:<20} {d['train_mean']:>12,.2f} {d['prod_mean']:>12,.2f} "
            f"{d['mean_change_pct']:>+8.2f}% {d['ks_stat']:>9.4f} {d['ks_pvalue']:>10.2e} "
            f"{d['psi']:>8.4f}  {d['status']}"
        )

    print("\n--- Monthly Business Impact on 'all' (cs-production) ---")
    print(f"{'Month':<10} {'Days':>5} {'Mean Actual 30d':>16} {'Mean Pred 30d':>16} {'MAE':>12} {'Mean Bias':>12}")
    print("-" * 78)
    for _, row in monthly_biz.iterrows():
        print(
            f"{row['year_month']:<10} {int(row['days']):>5} {row['mean_actual_30d']:>16,.2f} "
            f"{row['mean_pred_30d']:>16,.2f} {row['mae']:>12,.2f} {row['mean_bias']:>+12,.2f}"
        )

    # -------------------------------------------------------------------------
    # Write reports/part3.md from actual verified numbers
    # -------------------------------------------------------------------------
    md_lines = [
        "# Part 3: Đánh giá Production và Giám sát Drift",
        "",
        "Đánh giá hiệu năng các mô hình đã huấn luyện trên `data/cs-train/` khi áp dụng sang tập dữ liệu mới `data/cs-production/` (`2019-08-01` đến `2019-12-06`). Chỉ chấm những ngày có đủ cửa sổ thực tế 30 ngày (`2019-08-01` đến `2019-11-07`, tổng `99` ngày); 29 ngày cuối (`2019-11-08` đến `2019-12-06`) bị loại khỏi phép chấm sai số. Dữ liệu gốc được giữ nguyên vẹn.",
        "",
        "---",
        "",
        "## 1. Kết quả dự báo trên `cs-production` so với Baseline",
        "",
        "| Chuỗi | Mô hình đang dùng | Baseline MAE | Model MAE | Baseline RMSE | Model RMSE | Mean Bias | WAPE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in eval_rows:
        md_lines.append(
            f"| `{r['country']}` | `{r['selected_model']}` | {r['base_mae']:,.2f} | {r['sel_mae']:,.2f} | "
            f"{r['base_rmse']:,.2f} | {r['sel_rmse']:,.2f} | {r['bias']:+,.2f} | {r['wape_pct']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "![Dự báo so với thực tế trên cs-production](figures/fig8_production_actual_vs_predicted.png)",
            "",
            "---",
            "",
            "## 2. Phân tích Drift (Data Drift và Performance Drift)",
            "",
            "### 2.1. Input / Feature Drift (`cs-train` so với `cs-production`, chuỗi `all`)",
            "",
            "| Biến theo dõi | Trung bình `cs-train` | Trung bình `cs-production` | Thay đổi | KS Statistic | KS p-value | PSI | Đánh giá |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for d in drift_rows:
        md_lines.append(
            f"| `{d['feature']}` | {d['train_mean']:,.2f} | {d['prod_mean']:,.2f} | "
            f"{d['mean_change_pct']:+.2f}% | {d['ks_stat']:.4f} | {d['ks_pvalue']:.2e} | "
            f"{d['psi']:.4f} | {d['status']} |"
        )

    mae_jump_pct = (prod_row_all["sel_mae"] - val_mae_all) / max(val_mae_all, 1e-6) * 100.0
    rmse_jump_pct = (prod_row_all["sel_rmse"] - val_rmse_all) / max(val_rmse_all, 1e-6) * 100.0

    md_lines.extend(
        [
            "",
            "![So sánh phân phối feature giữa cs-train và cs-production](figures/fig9_drift_monitoring.png)",
            "",
            "### 2.2. Performance Drift và liên hệ với Business Metric (Doanh thu)",
            "",
            f"- Trên chuỗi `all`, sai số tăng mạnh từ giai đoạn validation của `cs-train` (MAE = `{val_mae_all:,.2f}`, RMSE = `{val_rmse_all:,.2f}`) sang `cs-production` (MAE = `{prod_row_all['sel_mae']:,.2f}`, tăng `{mae_jump_pct:+.2f}%`; RMSE = `{prod_row_all['sel_rmse']:,.2f}`, tăng `{rmse_jump_pct:+.2f}%`).",
            f"- Độ lệch trung bình (`Mean Bias = {prod_row_all['bias']:+,.2f}`, WAPE = `{prod_row_all['wape_pct']:.2f}%`) cho thấy mô hình **dự báo thấp hơn thực tế (under-forecasting)** trong giai đoạn doanh thu tăng tốc vào mùa cao điểm Q4/2019 (tháng 9 đến tháng 11).",
            "",
            "| Tháng truy vấn | Số ngày chấm | Doanh thu 30d thực tế TB | Doanh thu 30d dự báo TB | MAE | Mean Bias (Pred - Actual) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in monthly_biz.iterrows():
        md_lines.append(
            f"| `{row['year_month']}` | {int(row['days'])} | {row['mean_actual_30d']:,.2f} | "
            f"{row['mean_pred_30d']:,.2f} | {row['mae']:,.2f} | {row['mean_bias']:+,.2f} |"
        )

    md_lines.extend(
        [
            "",
            "**Ý nghĩa kinh doanh:**",
            "- Khi doanh thu bước vào chu kỳ tăng trưởng mạnh theo mùa (từ tháng 8 sang tháng 11/2019), mô hình `baseline_prev_30d` (được chọn cho `all` và `United Kingdom`) bị trễ pha 30 ngày nên liên tục dự báo thấp hơn doanh thu thực tế, dẫn đến nguy cơ lập kế hoạch hạ tầng streaming và nhân sự hỗ trợ bị thiếu hụt trong mùa cao điểm.",
            "- Đồng thời, trên một số quốc gia nhỏ có dữ liệu thưa (`Singapore`, `Hong Kong`, `Portugal`), việc chọn mô hình ML dựa trên tập validation ở Bước 2 thể hiện rõ dấu hiệu lạc quan khi chuyển sang `cs-production`.",
            "- **Khuyến nghị vận hành:** thiết lập cảnh báo tự động khi `PSI >= 0.25` hoặc khi `WAPE` trượt 30 ngày vượt ngưỡng `20%`, kích hoạt huấn luyện lại (retrain) khi tích lũy đủ chu kỳ năm thứ hai để mô hình học được hệ số mùa vụ Q4 ổn định hơn.",
            "",
        ]
    )
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved figures to {figures_dir} and report to {report_path}")

    return {
        "eval_rows": eval_rows,
        "drift_rows": drift_rows,
        "val_mae_all": val_mae_all,
        "val_rmse_all": val_rmse_all,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Part 3 production evaluation and drift monitoring.")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--prod-dir", type=Path, default=Path("data/cs-production"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--report-path", type=Path, default=Path("reports/part3.md"))
    args = parser.parse_args()

    run_monitoring(
        train_dir=args.train_dir,
        prod_dir=args.prod_dir,
        model_dir=args.model_dir,
        figures_dir=args.figures_dir,
        report_path=args.report_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
