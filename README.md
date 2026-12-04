# AAVAIL Revenue Forecasting (IBM AI Workflow Capstone)

End-to-end system for forecasting **total revenue over the next 30 days** starting from any query date $d$ ($[d, d + 29]$) for `all` countries combined and each of the top 10 revenue-generating countries (selected on `cs-train`), served via a Flask API on port `8080` inside Docker.

---

## 1. Quick Start

### Local Setup (Python 3.12)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Run all unit tests (uses small synthetic data; works without downloading data/)
python run-tests.py

# 2. Download official data from pinned commit (21 cs-train files, 5 cs-production files)
python scripts/fetch_data.py

# 3. Run ingestion, EDA, model training, and drift monitoring
python ingestion.py
python eda.py
python model.py --save-figures
python monitoring.py
```

### Docker Build & Run (From a Fresh Clone)
`Dockerfile` automatically runs `scripts/fetch_data.py` (when `data/` is absent) and `python model.py` during image build:
```powershell
docker build -t aavail-capstone:latest .
docker run -d --name aavail-api -p 8080:8080 aavail-capstone:latest

# Run all unit tests inside the container
docker exec aavail-api python run-tests.py
```

### API Usage with `curl`
```bash
# Retrain models
curl -X POST http://127.0.0.1:8080/train -H "Content-Type: application/json" -d "{}"

# Predict for all countries combined and for a specific country (United Kingdom)
curl -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d '{"country":"all","date":"2019-06-01"}'
curl -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d '{"country":"United Kingdom","date":"2019-06-01"}'

# Inspect logs (whitelisted filenames only; blocks path traversal)
curl http://127.0.0.1:8080/logs/predict-production.log
curl http://127.0.0.1:8080/logs/train-production.log
```
*(On Windows PowerShell 5.1, for values containing spaces such as `United Kingdom`, pass JSON via stdin: `'{"country":"United Kingdom","date":"2019-06-01"}' | curl.exe -s -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" --data-binary "@-"`.)*

---

## 2. Modeling Results, Baseline Comparison, and Drift

- **Validation comparison on `cs-train`** (`train`: `2018-02-06`..`2019-02-20`, `31`-day gap, `val`: `2019-03-23`..`2019-07-02`; all negative/zero `price` rows and prefix `C` invoices retained):
  - On **`all`**, none of the ML models outperformed `baseline_prev_30d`: `baseline_prev_30d` (MAE `23,710.85`, RMSE `28,399.95`) beat `ridge` (RMSE `33,851.35`, `+19.20%`), `random_forest` (`48,868.19`, `+72.07%`), and `gradient_boosting` (`50,525.20`, `+77.91%`). Consequently, `all` and `United Kingdom` use `baseline_prev_30d`.
  - Selecting the lowest validation RMSE per series (including baseline): `4/11` series use `baseline_prev_30d` (`all`, `United Kingdom`, `Norway`, `Spain`) and `7/11` use ML (`EIRE`, `Germany`, `France`, `Hong Kong`, `Portugal`, `Singapore`, `Netherlands`). Note that per-series selection on a single validation window introduces optimistic selection bias.

![Validation MAE and RMSE comparison against baseline](reports/figures/fig6_model_comparison_all.png)

- **Production evaluation on `cs-production` and drift** (scored strictly on `99` dates with complete 30-day realized targets, `2019-08-01` to `2019-11-07`):
  - Error on `all` increased substantially from `cs-train` validation (MAE `23,710.85`, RMSE `28,399.95`) to `cs-production` (MAE `60,503.07`, RMSE `65,657.03`, `Mean Bias = -51,959.36`, `WAPE = 25.17%`), driven by strong Q4 2019 revenue acceleration causing under-forecasting lag.
  - Substantial input drift was observed between `cs-train` and `cs-production`: `views_prev_30` (`PSI = 6.6939`), `purchases_prev_30` (`PSI = 2.0268`), `invoices_prev_30` (`PSI = 1.8073`), and `rev_prev_30` (`PSI = 0.4031`, `KS p = 1.49e-06`). See [reports/part1.md](reports/part1.md), [reports/part2.md](reports/part2.md), and [reports/part3.md](reports/part3.md) for full details.

---

## 3. Peer Review Checklist (12 Criteria)

| # | Criterion | Evidence (File / Command) |
| --- | --- | --- |
| 1 | Are there unit tests for the API? | [unittests/ApiTests.py](unittests/ApiTests.py) (`python run-tests.py`, [reports/logs_step3.txt](reports/logs_step3.txt)) |
| 2 | Are there unit tests for the model? | [unittests/ModelTests.py](unittests/ModelTests.py) (includes leak-free feature check at date `d`; [reports/logs_step3.txt](reports/logs_step3.txt)) |
| 3 | Are there unit tests for the logging? | [unittests/LoggerTests.py](unittests/LoggerTests.py) (`python run-tests.py`, [reports/logs_step3.txt](reports/logs_step3.txt)) |
| 4 | Can all of the unit tests be run with a single script and do all of the unit tests pass? | [run-tests.py](run-tests.py) (`14/14` passing locally and inside Docker; [reports/logs_step3.txt](reports/logs_step3.txt), [reports/logs_step4.txt](reports/logs_step4.txt)) |
| 5 | Is there a mechanism to monitor performance? | [monitoring.py](monitoring.py) (`python monitoring.py`), [logger.py](logger.py), [reports/part3.md](reports/part3.md), [reports/logs_step5.txt](reports/logs_step5.txt) |
| 6 | Was there an attempt to isolate the read/write unit tests from production models and logs? | [unittests/__init__.py](unittests/__init__.py) (`tempfile.TemporaryDirectory` + `snapshot_directory` assertions on `models/` and `logs/` across all 3 test suites) |
| 7 | Does the API work as expected (a specific country and all countries combined)? | [app.py](app.py) (`/train`, `/predict` for `all` and `United Kingdom`, `/logs/<filename>`), verified via `curl.exe` in [reports/logs_step4.txt](reports/logs_step4.txt) |
| 8 | Does the data ingestion exist as a function or script to facilitate automation? | [ingestion.py](ingestion.py) (`fetch_data`, `convert_to_ts`, `fetch_ts`) and [scripts/fetch_data.py](scripts/fetch_data.py) |
| 9 | Were multiple models compared? | [model.py](model.py) (`baseline_prev_30d`, `ridge`, `random_forest`, `gradient_boosting` evaluated by MAE & RMSE), [reports/part2.md](reports/part2.md), [reports/logs_step2.txt](reports/logs_step2.txt) |
| 10 | Did the EDA investigation use visualizations? | [eda.py](eda.py), [reports/part1.md](reports/part1.md), `reports/figures/fig1..fig5.png` |
| 11 | Is everything containerized within a working Docker image? | [Dockerfile](Dockerfile), [.dockerignore](.dockerignore), [requirements.txt](requirements.txt), verified with `docker build --no-cache` from a fresh clone in [reports/logs_step4.txt](reports/logs_step4.txt) |
| 12 | Was a visualization used to compare the model to the baseline model? | [reports/figures/fig6_model_comparison_all.png](reports/figures/fig6_model_comparison_all.png) (embedded in Section 2 above) and [reports/figures/fig7_val_actual_vs_predicted_all.png](reports/figures/fig7_val_actual_vs_predicted_all.png) |
