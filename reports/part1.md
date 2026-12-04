# Part 1: Business Problem, Data Ingestion, and Exploratory Data Analysis (EDA)

The analysis in this report focuses strictly on the training set `data/cs-train/` (21 JSON files, 815,011 transaction rows from `2017-11-28` to `2019-07-31`, 611 calendar days) to avoid leaking information from `data/cs-production/` into hypothesis formulation, top-10 country selection, and model design.

---

## 1. Business Problem

AAVAIL requires a system to forecast **total revenue over the next 30 days** starting from any query date $d$ (i.e., cumulative revenue over $[d, d + 29]$) at two levels: global (`all`) and each of the **top 10 revenue-generating countries** (selected strictly on `cs-train`).

30-day revenue forecasts directly support cash-flow planning, operating budget allocation, and regional streaming capacity planning. Two evaluation metrics are tied to the business objective: **MAE** (mean absolute error directly in revenue units) and **RMSE** (which penalizes large misses during peak seasons or sudden shocks).

---

## 2. Testable Hypotheses

The following hypotheses were formulated prior to modeling and are evaluated quantitatively in Part 2 (Modeling) and Part 3 (Production Monitoring):

1. **Short-term persistence:** Rolling past revenue sums (7, 14, 28, and 70 days prior to date $d$) carry strong predictive signal for the next 30 days because commercial activity evolves smoothly across monthly and quarterly cycles.
2. **Viewing and transaction activity:** Historical `total_views`, transaction counts (`purchases`), and `unique_invoices` add predictive information beyond lagged revenue (same-day Pearson correlations with `revenue` range from `0.4043` to `0.5253`).
3. **Country-level sparsity effects:** Machine learning models will outperform a simple baseline more reliably in data-rich markets (`all`, `United Kingdom`, `EIRE`, `Germany`, `France`), whereas extremely sparse markets (`Singapore`: 6 active days, `Hong Kong`: 9 active days, `Norway`: 19 active days) have high variance and risk overfitting.
4. **Seasonality:** Calendar features (month of year, Q4 holiday cycle) help capture late-year peaks (October to December), where monthly revenue is 2x to 3x higher than February troughs.

---

## 3. Ideal Data vs. Available Data

An ideal dataset for 30-day streaming revenue forecasting would provide:
- A uniform schema across all periods, currency codes, and explicit separation of gross revenue, discounts, refunds/credit notes, and accounting adjustments.
- Complete customer identifiers (`customer_id`) to separate recurring subscription revenue from one-off purchases, along with plan tiers and churn flags.
- At least 2 to 3 full years (24 to 36 months) of history to learn year-over-year seasonality reliably, plus exogenous promotional calendars and content release schedules.

Compared to this ideal, `data/cs-train/` has the following limitations:
- Spans only 20 months (`2017-11-28` to `2019-07-31`), covering only one complete Q4 peak season (2018).
- Heterogeneous JSON column names across months (4 schema variants involving `StreamID`/`stream_id`, `TimesViewed`/`times_viewed`, and `total_price`/`price`), now normalized in [ingestion.py](../ingestion.py).
- Missing `customer_id` on `189,762` rows (`23.28%`).
- No exogenous variables (promotions, pricing changes, marketing campaigns) and no official accounting documentation for invoice prefixes (`A`, `C`).

---

## 4. Schema Normalization and Aggregation Reconciliation

The ingestion pipeline in [ingestion.py](../ingestion.py) normalizes all column variants to a canonical schema, retains all negative and zero `price` rows, preserves `invoice_raw` before stripping letters from `invoice`, and adds boolean flags `is_adjustment` (prefix `A` or `price < 0`) and `is_cancellation` (prefix `C`).

Row counts and total revenue reconcile exactly (`Diff = 0.000000`) before and after daily aggregation (611 continuous calendar days, with `116` zero-transaction days filled with `0`) for `all` and every top-10 country selected from `cs-train`:

| Rank | Country | Rows (Raw = TS) | Total Revenue (`cs-train`) | Share | Active Days (/611) |
| --- | --- | ---: | ---: | ---: | ---: |
| - | `all` | 815,011 | 3,914,197.37 | 100.00% | 495 |
| 1 | `United Kingdom` | 751,228 | 3,521,513.50 | 89.97% | 495 |
| 2 | `EIRE` | 13,577 | 107,069.21 | 2.74% | 293 |
| 3 | `Germany` | 13,336 | 49,271.82 | 1.26% | 359 |
| 4 | `France` | 9,899 | 40,565.14 | 1.04% | 285 |
| 5 | `Norway` | 796 | 38,494.75 | 0.98% | 19 |
| 6 | `Spain` | 2,606 | 16,040.99 | 0.41% | 104 |
| 7 | `Hong Kong` | 276 | 14,452.57 | 0.37% | 9 |
| 8 | `Portugal` | 1,815 | 13,528.67 | 0.35% | 72 |
| 9 | `Singapore` | 310 | 13,175.92 | 0.34% | 6 |
| 10 | `Netherlands` | 4,024 | 12,322.80 | 0.31% | 133 |

The top 10 countries account for **97.76%** (`3,826,435.38`) of total `cs-train` revenue.

---

## 5. Key EDA Findings

### 5.1. Geographic Concentration and Sparsity

`United Kingdom` accounts for `89.97%` of total revenue and `92.17%` of rows, so the `all` series closely tracks the UK market. Among the remaining 9 top countries, `Norway` (19 active days), `Hong Kong` (9 active days), and `Singapore` (6 active days) are highly sparse, with revenue concentrated in a few large-value transactions.

![Top 10 countries by revenue](figures/fig2_top10_countries_revenue.png)

### 5.2. Monthly Seasonality, Day-of-Week Pattern, and Autocorrelation

- **Monthly seasonality:** Revenue surges in Q4 2018 (`2018-10`: `279,360.78`, `2018-11`: `335,170.91`, `2018-12`: `365,051.56`) and troughs in February (`2018-02`: `116,345.37`, `2019-02`: `128,476.94`).
- **Day-of-week pattern:** Saturdays have virtually no activity (`86 / 87` Saturdays have zero transactions; mean `16.59`, median `0.00`). Sundays are lower than weekdays (`mean = 3,646.98`), while Monday through Friday average between `6,622.78` and `10,581.78`.
- **Correlation and autocorrelation:** At the daily level, `purchases` (`r = 0.5253`) and `total_views` (`r = 0.4816`) correlate moderately with `revenue`. For the 30-day target (`target_30d`), autocorrelation is high at short lags (`lag=1`: `0.9849`, `lag=7`: `0.8600`, `lag=14`: `0.6412`) due to overlapping windows, and drops sharply to `0.1381` at `lag=30`. This confirms the need for a **30-day temporal gap** between train and validation splits to prevent target leakage.

![Monthly revenue and transaction count](figures/fig1_monthly_revenue_all.png)

![Day-of-week seasonality and views vs revenue](figures/fig4_seasonality_dow_and_views.png)

### 5.3. Impact of Adjustment Rows (Prefix `A`, `price < 0`)

In `cs-train`, exactly **3 rows** meet the adjustment condition (`is_adjustment`), representing `0.0004%` of rows but totaling **`-136,552.02`** (`-3.49%` of total `cs-train` revenue). All 3 rows belong to `United Kingdom` with `stream_id = "B"`:

| Date | `invoice_raw` | Country | Adjustment `price` | Daily Revenue (`all`, kept) | Daily Revenue (`all`, excl. adj.) |
| --- | --- | --- | ---: | ---: | ---: |
| `2018-04-26` | `A506401` | United Kingdom | -53,594.36 | -44,990.05 | +8,604.31 |
| `2018-07-16` | `A516228` | United Kingdom | -44,031.79 | -38,702.94 | +5,328.85 |
| `2018-10-17` | `A528059` | United Kingdom | -38,925.87 | -29,374.97 | +9,550.90 |

**Impact on daily and 30-day revenue:**
- At the **daily** level, each adjustment exceeds normal daily revenue by 4x to 8x, flipping the daily total deeply negative (`-29.4k` to `-45.0k`).
- At the **30-day target (`target_30d`)** level, because the 3 events are more than 30 days apart and do not overlap, they directly depress **90 / 582** valid 30-day windows (**15.46%** of training samples for `all` and `United Kingdom`).
- Relative reductions on `target_30d` range from **`-11.30%` to `-37.17%`**, averaging **`-25.09%`** across the 90 affected dates.
- Modeling implication: these rows are retained to preserve exact net revenue conservation, but as unpredictable accounting shocks they create an irreducible error floor and inflate RMSE during periods containing adjustments.

![Daily revenue and 30-day target with adjustment markers](figures/fig3_daily_and_30d_revenue_all.png)

### 5.4. Analysis of `price` for Prefix `C` Invoices

Inspecting `invoice_raw` in `cs-train` reveals an important characteristic of prefix `C` records (`is_cancellation`):

| Invoice Group | Rows | Row Share | Total `price` | Revenue Share | Mean | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digit-only (`0-9`) | 799,544 | 98.10% | 3,321,749.64 | 84.86% | 4.15 | 2.10 | 0.00 | 25,111.09 |
| Prefix `C` | 15,464 | 1.90% | 728,999.75 | 18.62% | 47.14 | 2.95 | 0.01 | 38,970.00 |
| Prefix `A` / `price < 0` | 3 | 0.0004% | -136,552.02 | -3.49% | -45,517.34 | -44,031.79 | -53,594.36 | -38,925.87 |

- All `15,464` prefix `C` rows have **`price > 0`** (0 negative rows, 0 zero rows).
- Despite representing only `1.90%` of rows, prefix `C` records contribute **`18.62%` of total revenue** (`728,999.75`), with a mean price of **`47.14`** (11.4x higher than digit-only invoices) due to a heavy right tail (`397` rows `> 100`, `111` rows `> 1,000`, max `38,970.00`).
- **Business implication:** In standard retail conventions, prefix `C` often denotes cancellations or credit notes, but in AAVAIL's JSON records `price` is strictly positive. Retaining all rows and stripping letters from `invoice` matches the capstone revenue definition, yet in a real deployment finance stakeholders should verify whether prefix `C` represents genuine revenue or unsigned cancellations, given its ~19% share of total revenue.

![Prefix C price distribution and adjustment impact](figures/fig5_adjustment_and_cancellation_analysis.png)

---

## 6. Summary and Next Step (Part 2)

- `cs-train` has been ingested cleanly with 100% row and revenue reconciliation across `all` and the top 10 countries.
- Part 2 (`model.py`) builds strictly past-only features (7, 14, 28, 30, and 70-day rolling windows, viewing/transaction counts, calendar features), applies a chronological train/validation split with a **30-day gap**, and compares a persistence baseline against `scikit-learn` models using MAE and RMSE.
