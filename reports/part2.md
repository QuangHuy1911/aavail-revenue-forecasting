# Part 2: Model Development, Comparison, and Selection

All model evaluations and selections in this report use `data/cs-train/` exclusively (`2017-11-28` to `2019-07-31`), retaining all negative/zero `price` rows and prefix `C` invoices. `data/cs-production/` is never used for model selection or tuning.

---

## 1. Problem Formulation and Leakage Prevention

- **Target:** at date $d$, $y(d) = \sum_{k=0}^{29} \text{revenue}(d + k)$. The trailing 29 days (incomplete 30-day forward window) and leading 70 warm-up days are dropped during training (`n = 512` valid samples from `2018-02-06` to `2019-07-02`).
- **Features:** 14 leak-free features computed strictly from observations **before date $d$** (via `shift(1)` prior to all rolling aggregations): `rev_prev_7`, `rev_prev_14`, `rev_prev_28`, `rev_prev_30`, `rev_prev_70`, `rev_mean_prev_7`, `rev_std_prev_28`, `rev_momentum_7_28`, `purchases_prev_30`, `views_prev_30`, `invoices_prev_30`, plus known calendar attributes (`month_sin`, `month_cos`, `day_of_week`).
- **Chronological split (no shuffling):**
  - Train: `2018-02-06` to `2019-02-20` (`n = 380`).
  - Gap: `31` days (ensuring the last training target window does not overlap with validation).
  - Validation: `2019-03-23` to `2019-07-02` (`n = 102`).
- **Candidate models (`scikit-learn`, `random_state = 42`):**
  - `baseline_prev_30d`: naive persistence predicting next 30-day revenue as the previous 30-day sum (`rev_prev_30`).
  - `ridge`: `StandardScaler + Ridge(alpha=100.0)`.
  - `random_forest`: `RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=5)`.
  - `gradient_boosting`: `GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, min_samples_leaf=5, subsample=0.8)`.
- **Selection policy:** for each series (`all` and each of the top 10 countries selected on `cs-train`), select the model with the **lowest validation RMSE** (including `baseline_prev_30d` when ML does not beat it), then refit on all valid `cs-train` samples.

---

## 2. Validation Comparison Results (`cs-train`)

### 2.1. Global Series (`all`)

| Model | Validation MAE | Validation RMSE | vs. Baseline (MAE) | vs. Baseline (RMSE) |
| --- | ---: | ---: | ---: | ---: |
| `baseline_prev_30d` (selected) | **23,710.85** | **28,399.95** | +0.00% | +0.00% |
| `ridge` | 30,099.69 | 33,851.35 | +26.94% | +19.20% |
| `random_forest` | 43,313.18 | 48,868.19 | +82.67% | +72.07% |
| `gradient_boosting` | 43,192.57 | 50,525.20 | +82.16% | +77.91% |

**Key takeaway:** on `all`, **no ML model beat `baseline_prev_30d`** (the best ML model, `ridge`, had `+19.20%` higher RMSE, while both tree ensembles were `+72%` to `+78%` worse).

![Validation MAE and RMSE comparison on all](figures/fig6_model_comparison_all.png)

![Validation forecast vs actual 30-day revenue on all](figures/fig7_val_actual_vs_predicted_all.png)

### 2.2. Per-Country Model Selection

| Series | Selected Model | Baseline MAE | Selected MAE | Baseline RMSE | Selected RMSE | RMSE Diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `all` | `baseline_prev_30d` | 23,710.85 | 23,710.85 | 28,399.95 | 28,399.95 | +0.00% |
| `United Kingdom` | `baseline_prev_30d` | 20,000.43 | 20,000.43 | 25,537.47 | 25,537.47 | +0.00% |
| `EIRE` | `ridge` | 4,755.66 | 2,629.53 | 5,736.96 | 3,266.00 | -43.07% |
| `Germany` | `ridge` | 695.04 | 428.36 | 875.46 | 557.80 | -36.29% |
| `France` | `random_forest` | 1,135.39 | 737.37 | 1,366.08 | 1,009.71 | -26.09% |
| `Norway` | `baseline_prev_30d` | 736.13 | 736.13 | 1,040.08 | 1,040.08 | +0.00% |
| `Spain` | `baseline_prev_30d` | 286.54 | 286.54 | 350.18 | 350.18 | +0.00% |
| `Hong Kong` | `random_forest` | 1,090.00 | 1,445.43 | 2,246.41 | 2,044.58 | -8.98% |
| `Portugal` | `gradient_boosting` | 3,976.29 | 2,253.10 | 5,087.84 | 3,744.16 | -26.41% |
| `Singapore` | `random_forest` | 4,864.45 | 1,237.70 | 7,705.20 | 3,854.90 | -49.97% |
| `Netherlands` | `random_forest` | 333.91 | 258.77 | 420.50 | 318.53 | -24.25% |

`scikit-learn` models reduced validation RMSE over the baseline on `7/11` series (`EIRE`, `Germany`, `France`, `Hong Kong`, `Portugal`, `Singapore`, `Netherlands`), while `baseline_prev_30d` remained best on `4/11` series (`all`, `United Kingdom`, `Norway`, `Spain`).

---

## 3. Assumptions and Limitations

1. **Retained adjustment shocks and prefix `C` records:** The 3 large negative adjustments (`-136,552.02`) and the Q4 2018 holiday surge in the training window create a strong distribution shift relative to the stable spring/summer 2019 validation period, which explains why direct ML regressors underperformed `baseline_prev_30d` on `all` and `United Kingdom`.
2. **Validation selection bias:** Selecting the lowest-RMSE model independently per series on a single 102-day validation window can produce **optimistic** validation estimates, especially for sparse markets (`Hong Kong`, `Singapore`). Out-of-sample generalization is tested on `data/cs-production/` in Part 3 (`monitoring.py` and [part3.md](part3.md)).
3. **Short historical span:** Because `cs-train` includes only one complete Q4 peak season, models have limited evidence for learning multi-year seasonal effects.
