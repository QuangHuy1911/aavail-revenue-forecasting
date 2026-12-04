"""Exploratory Data Analysis (EDA) for AAVAIL Revenue Forecasting (Part 1).

Generates figures into reports/figures/ and prints verified quantitative
statistics strictly from data/cs-train (with an optional summary of
adjustment/cancellation records in cs-production noted separately).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ingestion import DEFAULT_TOP_N, convert_to_ts, fetch_data, get_top_countries


def compute_forward_30d(revenue_series: pd.Series) -> pd.Series:
    """Compute forward 30-day revenue sum[d .. d+29] for each day d."""
    rev = revenue_series.to_numpy(dtype=np.float64)
    n = len(rev)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n - 29):
        out[i] = rev[i : i + 30].sum()
    return pd.Series(out, index=revenue_series.index)


def run_eda(train_dir: Path, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    df = fetch_data(train_dir)
    top10 = get_top_countries(df, top_n=DEFAULT_TOP_N)
    ts_all = convert_to_ts(df, country="all")

    total_rev = float(df["price"].sum())
    n_rows = len(df)
    n_days = len(ts_all)
    zero_days = int((ts_all["purchases"] == 0).sum())

    print("=" * 80)
    print("PART 1 EDA SUMMARY (STRICTLY ON data/cs-train)")
    print("=" * 80)
    print(f"Rows: {n_rows:,}")
    print(f"Date range: {ts_all['date'].min().date()} to {ts_all['date'].max().date()} ({n_days} calendar days)")
    print(f"Days with zero transactions: {zero_days} ({zero_days / n_days * 100:.2f}%)")
    print(f"Total revenue (sum of price): {total_rev:,.2f}")
    print(f"Missing customer_id: {df['customer_id'].isna().sum():,} ({df['customer_id'].isna().mean() * 100:.2f}%)")
    print(f"Unique countries: {df['country'].nunique()}")

    # Price distribution
    q = df["price"].quantile([0.0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    print("\n--- Price Distribution (cs-train) ---")
    for pct, val in q.items():
        print(f"  q={pct:<4.2f}: {val:,.2f}")
    print(f"  mean={df['price'].mean():,.2f}, std={df['price'].std():,.2f}")
    print(f"  price < 0 : {(df['price'] < 0).sum():,} rows, sum={df.loc[df['price'] < 0, 'price'].sum():,.2f}")
    print(f"  price == 0: {(df['price'] == 0).sum():,} rows")
    print(f"  price > 0 : {(df['price'] > 0).sum():,} rows, sum={df.loc[df['price'] > 0, 'price'].sum():,.2f}")

    # Top 10 countries
    print("\n--- Top 10 Countries by Revenue (cs-train) ---")
    print(f"{'Rank':<5} {'Country':<18} {'Rows':>10} {'Revenue':>15} {'Share%':>8} {'ActiveDays':>11}")
    country_stats = []
    for idx, c in enumerate(top10, 1):
        sub = df[df["country"] == c]
        rev = float(sub["price"].sum())
        share = rev / total_rev * 100.0
        active_days = int(sub["invoice_date"].nunique())
        country_stats.append((c, len(sub), rev, share, active_days))
        print(f"{idx:<5} {c:<18} {len(sub):>10,} {rev:>15,.2f} {share:>7.2f}% {active_days:>11}")
    top10_rev = sum(x[2] for x in country_stats)
    print(f"Top 10 combined share: {top10_rev:,.2f} ({top10_rev / total_rev * 100:.2f}% of total)")

    # Adjustment records analysis (prefix 'A' or price < 0)
    adj_df = df[df["is_adjustment"]].copy()
    print("\n--- Adjustment Records (prefix 'A' or price < 0) in cs-train ---")
    print(f"Count: {len(adj_df)} rows, sum(price)={adj_df['price'].sum():,.2f}")
    for _, row in adj_df.iterrows():
        print(
            f"  date={row['invoice_date'].date()} invoice_raw={row['invoice_raw']} "
            f"country={row['country']} stream_id={row['stream_id']} price={row['price']:,.2f}"
        )

    # Impact of adjustment records on daily and forward 30-day revenue
    ts_all["target_30d"] = compute_forward_30d(ts_all["revenue"])
    ts_all["rev_no_adj"] = ts_all["revenue"] - ts_all["adjustment_revenue"]
    ts_all["target_30d_no_adj"] = compute_forward_30d(ts_all["rev_no_adj"])
    ts_all["target_30d_diff"] = ts_all["target_30d"] - ts_all["target_30d_no_adj"]

    print("\n--- Impact of Adjustment Records on Daily & 30-Day Revenue (all) ---")
    adj_days = ts_all[ts_all["adjustment_rows"] > 0]
    for _, r in adj_days.iterrows():
        print(
            f"  Day {r['date'].date()}: daily_rev={r['revenue']:,.2f} vs no_adj={r['rev_no_adj']:,.2f} "
            f"(adj={r['adjustment_revenue']:,.2f})"
        )

    valid_30d = ts_all.dropna(subset=["target_30d"]).copy()
    affected_30d = valid_30d[valid_30d["target_30d_diff"].abs() > 1e-6].copy()
    affected_30d["pct_impact"] = (
        affected_30d["target_30d_diff"] / affected_30d["target_30d_no_adj"] * 100.0
    )
    print(
        f"Valid 30d windows: {len(valid_30d)}, affected by adjustments: {len(affected_30d)} "
        f"({len(affected_30d) / len(valid_30d) * 100:.2f}%)"
    )
    if not affected_30d.empty:
        print(
            f"  30d diff range: [{affected_30d['target_30d_diff'].min():,.2f}, "
            f"{affected_30d['target_30d_diff'].max():,.2f}]"
        )
        print(
            f"  30d relative impact range: [{affected_30d['pct_impact'].min():.2f}%, "
            f"{affected_30d['pct_impact'].max():.2f}%], "
            f"mean={affected_30d['pct_impact'].mean():.2f}%"
        )

    # Prefix 'C' records analysis
    c_df = df[df["is_cancellation"]]
    digit_df = df[df["invoice_raw"].str.isdigit()]
    other_df = df[~df["invoice_raw"].str.isdigit() & ~df["is_cancellation"] & ~df["is_adjustment"]]
    print("\n--- Invoice Prefix Analysis (cs-train) ---")
    print(
        f"Digit-only invoices : {len(digit_df):>8,} rows ({len(digit_df)/n_rows*100:5.2f}%), "
        f"sum={digit_df['price'].sum():>14,.2f}, mean={digit_df['price'].mean():>8.2f}, "
        f"median={digit_df['price'].median():>6.2f}, min={digit_df['price'].min():,.2f}, max={digit_df['price'].max():,.2f}"
    )
    print(
        f"Prefix 'C' invoices : {len(c_df):>8,} rows ({len(c_df)/n_rows*100:5.2f}%), "
        f"sum={c_df['price'].sum():>14,.2f} ({c_df['price'].sum()/total_rev*100:.2f}% of total rev), "
        f"mean={c_df['price'].mean():>8.2f}, median={c_df['price'].median():>6.2f}, "
        f"min={c_df['price'].min():,.2f}, max={c_df['price'].max():,.2f}"
    )
    print(
        f"  Prefix 'C' breakdown: price<0={(c_df['price']<0).sum()}, "
        f"price==0={(c_df['price']==0).sum()}, price>0={(c_df['price']>0).sum()}, "
        f"price>100={(c_df['price']>100).sum()}, price>1000={(c_df['price']>1000).sum()}"
    )
    print(
        f"Prefix 'A'/neg rows : {len(adj_df):>8,} rows ({len(adj_df)/n_rows*100:5.4f}%), "
        f"sum={adj_df['price'].sum():>14,.2f}"
    )
    print(f"Other non-digit rows: {len(other_df):>8,} rows")

    # Day of week & monthly seasonality
    ts_all["dow"] = ts_all["date"].dt.day_of_week
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_stats = ts_all.groupby("dow").agg(
        days=("revenue", "size"),
        zero_days=("purchases", lambda s: int((s == 0).sum())),
        mean_rev=("revenue", "mean"),
        median_rev=("revenue", "median"),
    )
    print("\n--- Day-of-Week Seasonality (all, cs-train) ---")
    for d_idx, row in dow_stats.iterrows():
        print(
            f"  {dow_names[d_idx]}: days={int(row['days']):>2}, zero_days={int(row['zero_days']):>2}, "
            f"mean_rev={row['mean_rev']:>10,.2f}, median_rev={row['median_rev']:>10,.2f}"
        )

    monthly = ts_all.groupby("year_month", sort=True).agg(
        revenue=("revenue", "sum"),
        purchases=("purchases", "sum"),
        total_views=("total_views", "sum"),
        days=("date", "size"),
    )
    print("\n--- Monthly Revenue (all, cs-train) ---")
    for ym, row in monthly.iterrows():
        print(
            f"  {ym}: days={int(row['days']):>2}, purchases={int(row['purchases']):>7,}, "
            f"revenue={row['revenue']:>12,.2f}"
        )

    # Correlations & autocorrelations
    corr_cols = ["purchases", "unique_invoices", "unique_streams", "total_views", "revenue"]
    corr = ts_all[corr_cols].corr()["revenue"]
    print("\n--- Daily Feature Correlations with Daily Revenue (all) ---")
    for col in corr_cols[:-1]:
        print(f"  corr({col}, revenue) = {corr[col]:.4f}")

    print("\n--- Autocorrelation of Daily Revenue & 30d Target (all) ---")
    for lag in (1, 7, 14, 28, 30):
        ac_daily = ts_all["revenue"].autocorr(lag=lag)
        ac_30d = valid_30d["target_30d"].autocorr(lag=lag)
        print(f"  lag={lag:>2}d: daily_rev_autocorr={ac_daily:.4f}, target_30d_autocorr={ac_30d:.4f}")

    # -------------------------------------------------------------------------
    # Figure 1: Monthly revenue and purchase volume (all)
    # -------------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(12, 5))
    x = np.arange(len(monthly))
    bars = ax1.bar(x, monthly["revenue"] / 1e3, color="#2b6cb0", alpha=0.85, label="Revenue (thousands)")
    ax1.set_ylabel("Monthly Revenue (thousands)", color="#2b6cb0")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly.index, rotation=45, ha="right")
    ax1.set_title("Monthly Revenue and Transaction Count (All Countries, cs-train)")

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["purchases"] / 1e3, color="#dd6b20", marker="o", linewidth=2, label="Purchases (thousands)")
    ax2.set_ylabel("Transactions (thousands)", color="#dd6b20")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_monthly_revenue_all.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Top 10 countries revenue (with and without UK)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    c_names = [x[0] for x in country_stats]
    c_revs = [x[2] / 1e3 for x in country_stats]

    ax1.barh(c_names[::-1], c_revs[::-1], color="#2b6cb0")
    ax1.set_title("Top 10 Countries by Total Revenue (cs-train)")
    ax1.set_xlabel("Total Revenue (thousands)")

    ax2.barh(c_names[1:][::-1], c_revs[1:][::-1], color="#38a169")
    ax2.set_title("Ranks 2 to 10 (Excluding United Kingdom)")
    ax2.set_xlabel("Total Revenue (thousands)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_top10_countries_revenue.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Daily revenue and forward 30-day target with adjustment markers
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    ax1.plot(ts_all["date"], ts_all["revenue"] / 1e3, linewidth=1.0, color="#2b6cb0", label="Daily revenue")
    if not adj_days.empty:
        ax1.scatter(
            adj_days["date"],
            adj_days["revenue"] / 1e3,
            color="#e53e3e",
            zorder=5,
            s=50,
            label="Day with adjustment (prefix A / price < 0)",
        )
    ax1.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax1.set_ylabel("Daily Revenue (thousands)")
    ax1.set_title("Daily Revenue and Forward 30-Day Target (All Countries, cs-train)")
    ax1.legend(loc="upper left")

    ax2.plot(
        valid_30d["date"],
        valid_30d["target_30d"] / 1e3,
        color="#2b6cb0",
        linewidth=1.5,
        label="Forward 30d revenue (raw, all rows kept)",
    )
    ax2.plot(
        valid_30d["date"],
        valid_30d["target_30d_no_adj"] / 1e3,
        color="#e53e3e",
        linewidth=1.2,
        linestyle="--",
        label="Forward 30d revenue (excluding adjustment rows)",
    )
    ax2.set_ylabel("30-Day Revenue (thousands)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_daily_and_30d_revenue_all.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: Day-of-week seasonality & daily views vs revenue
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.bar(dow_names, dow_stats["mean_rev"] / 1e3, color="#4a5568", alpha=0.85)
    ax1.set_title("Mean Daily Revenue by Day of Week (all)")
    ax1.set_ylabel("Mean Revenue (thousands)")

    active_ts = ts_all[ts_all["purchases"] > 0]
    ax2.scatter(
        active_ts["total_views"] / 1e3,
        active_ts["revenue"] / 1e3,
        alpha=0.5,
        s=18,
        color="#2b6cb0",
    )
    ax2.set_title(f"Daily Views vs Daily Revenue (r = {corr['total_views']:.3f})")
    ax2.set_xlabel("Total Views (thousands)")
    ax2.set_ylabel("Daily Revenue (thousands)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_seasonality_dow_and_views.png", dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 5: Prefix 'C' vs Digit-only price distribution (log scale)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    pos_digit = digit_df.loc[digit_df["price"] > 0, "price"]
    pos_c = c_df.loc[c_df["price"] > 0, "price"]

    bins = np.logspace(np.log10(0.01), np.log10(max(pos_digit.max(), pos_c.max())), 50)
    ax1.hist(pos_digit, bins=bins, density=True, alpha=0.6, color="#2b6cb0", label="Digit-only invoices")
    ax1.hist(pos_c, bins=bins, density=True, alpha=0.6, color="#dd6b20", label="Prefix 'C' invoices")
    ax1.set_xscale("log")
    ax1.set_xlabel("Unit/Line Price (log scale, price > 0)")
    ax1.set_ylabel("Density")
    ax1.set_title("Price Distribution: Digit-only vs Prefix 'C' (cs-train)")
    ax1.legend()

    if not affected_30d.empty:
        ax2.plot(
            affected_30d["date"],
            affected_30d["pct_impact"],
            marker=".",
            linestyle="none",
            color="#e53e3e",
        )
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("Relative Impact of Adjustment Rows on 30-Day Revenue")
    ax2.set_ylabel("% Change in 30-Day Revenue")
    ax2.set_xlabel("Date")
    fig.autofmt_xdate()

    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_adjustment_and_cancellation_analysis.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved 5 figures to {figures_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Part 1 EDA and save figures.")
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("data/cs-train"),
        help="Path to cs-train directory.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Directory to save generated figures.",
    )
    args = parser.parse_args()
    run_eda(args.train_dir, args.figures_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
