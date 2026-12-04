# Part 3: Production Evaluation and Drift Monitoring

Post-deployment evaluation of models trained on `data/cs-train/` when applied to `data/cs-production/` (`2019-08-01` to `2019-12-06`). Only dates with a complete 30-day realized target window (`2019-08-01` to `2019-11-07`, `99` days) are scored; the trailing 29 days (`2019-11-08` to `2019-12-06`) are excluded from error metrics. Raw data files are never modified.

---

## 1. Production Forecast Performance vs. Baseline (`cs-production`)

| Series | Active Model | Baseline MAE | Model MAE | Baseline RMSE | Model RMSE | Mean Bias | WAPE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | `baseline_prev_30d` | 60,503.07 | 60,503.07 | 65,657.03 | 65,657.03 | -51,959.36 | 25.17% |
| `EIRE` | `ridge` | 1,022.26 | 4,476.87 | 1,189.49 | 4,797.66 | +4,476.87 | 111.32% |
| `France` | `random_forest` | 5,903.79 | 4,854.90 | 7,937.85 | 7,358.64 | -4,036.93 | 67.57% |
| `Germany` | `ridge` | 1,207.25 | 1,959.21 | 1,605.02 | 2,525.64 | -1,766.71 | 43.07% |
| `Hong Kong` | `random_forest` | 3,264.62 | 2,212.94 | 3,964.75 | 3,126.34 | -917.00 | 116.30% |
| `Netherlands` | `random_forest` | 254.85 | 145.88 | 317.38 | 177.06 | +56.97 | 19.01% |
| `Norway` | `baseline_prev_30d` | 208.50 | 208.50 | 234.61 | 234.61 | -69.51 | 36.87% |
| `Portugal` | `gradient_boosting` | 1,116.02 | 1,232.69 | 1,437.71 | 1,631.75 | +50.41 | 130.82% |
| `Singapore` | `random_forest` | 6,487.52 | 3,706.30 | 8,895.51 | 6,698.93 | -3,685.59 | 99.39% |
| `Spain` | `baseline_prev_30d` | 413.96 | 413.96 | 488.92 | 488.92 | -223.37 | 36.56% |
| `United Kingdom` | `baseline_prev_30d` | 54,974.43 | 54,974.43 | 64,272.17 | 64,272.17 | -46,096.09 | 26.10% |

![Predicted vs actual 30-day revenue on cs-production](figures/fig8_production_actual_vs_predicted.png)

---

## 2. Drift Analysis (Data Drift and Performance Drift)

### 2.1. Input / Feature Drift (`cs-train` vs. `cs-production`, `all`)

| Monitored Feature | `cs-train` Mean | `cs-production` Mean | Change | KS Statistic | KS p-value | PSI | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `daily_revenue` | 6,406.22 | 8,190.67 | +27.86% | 0.2244 | 3.66e-05 | 0.2425 | Moderate shift (0.10-0.25) |
| `rev_prev_30` | 194,823.85 | 218,409.58 | +12.11% | 0.2578 | 1.49e-06 | 0.4031 | Significant drift (>=0.25) |
| `purchases_prev_30` | 40,348.75 | 53,059.54 | +31.50% | 0.4850 | 9.60e-23 | 2.0268 | Significant drift (>=0.25) |
| `views_prev_30` | 212,390.02 | 292,604.90 | +37.77% | 0.6323 | 7.37e-40 | 6.6939 | Significant drift (>=0.25) |
| `invoices_prev_30` | 2,114.75 | 2,392.12 | +13.12% | 0.3055 | 4.68e-09 | 1.8073 | Significant drift (>=0.25) |

![Feature distribution drift between cs-train and cs-production](figures/fig9_drift_monitoring.png)

### 2.2. Performance Drift and Link to Business Metric (Revenue)

- On `all`, forecast error rose sharply from `cs-train` validation (MAE = `23,710.85`, RMSE = `28,399.95`) to `cs-production` (MAE = `60,503.07`, `+155.17%`; RMSE = `65,657.03`, `+131.19%`).
- Mean bias (`-51,959.36`, WAPE = `25.17%`) shows systematic **under-forecasting** as revenue accelerated into the Q4 2019 peak season (September through November).

| Query Month | Scored Days | Mean Actual 30d Revenue | Mean Predicted 30d Revenue | MAE | Mean Bias (Pred - Actual) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2019-08` | 31 | 167,907.16 | 150,732.97 | 44,458.95 | -17,174.19 |
| `2019-09` | 30 | 226,868.64 | 168,869.35 | 57,999.29 | -57,999.29 |
| `2019-10` | 31 | 298,881.38 | 227,987.22 | 70,894.15 | -70,894.15 |
| `2019-11` | 7 | 359,784.53 | 263,516.08 | 96,268.45 | -96,268.45 |

**Business implications:**
- During strong seasonal acceleration (August to November 2019), `baseline_prev_30d` (active for `all` and `United Kingdom`) lags by 30 days and consistently under-forecasts realized revenue, creating a risk of under-provisioning streaming infrastructure and support capacity during peak demand.
- Across several smaller or sparse markets (`EIRE`, `Germany`, `Portugal`), validation-based model selection in Part 2 exhibited optimistic bias when generalized to `cs-production`.
- **Operational recommendation:** configure automated alerts when `PSI >= 0.25` or rolling 30-day `WAPE > 20%`, and trigger retraining once a second full seasonal cycle is accumulated so models can learn stable Q4 seasonality.
