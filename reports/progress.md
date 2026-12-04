# Project Progress - AAVAIL Revenue Forecasting Capstone

Last updated: 2026-12-04

| Stage | Milestone | Status | Evidence / Notes |
| --- | --- | --- | --- |
| Preparation & Step 0 | Data audit & planning | Completed | Official `data/cs-train/` (21 files) and `data/cs-production/` (5 files) inspected |
| Step 1 | Data ingestion & EDA | Completed (commit `50f9412`) | `scripts/fetch_data.py`, `ingestion.py`, `eda.py`, `reports/part1.md`, 5 figures |
| Step 2 | Modeling & comparison | Completed (commit `00d1c43`) | `model.py`, `reports/part2.md`, `reports/logs_step2.txt`, `fig6`, `fig7` |
| Step 3 | Logging, API, unit tests | Completed (commit `c341623`) | `logger.py`, `app.py`, `unittests/` (14/14 pass), `run-tests.py`, `reports/logs_step3.txt` |
| Step 5 | Monitoring & Part 3 | Completed (commit `5028eba`) | `monitoring.py`, `reports/part3.md`, `reports/logs_step5.txt`, `fig8`, `fig9` |
| Step 4 & README | Docker build/run/test/curl + README | Completed (commit `fa76de2`) | `Dockerfile`, `.dockerignore`, `requirements.txt`, `README.md`, `reports/logs_step4.txt` |
| Fresh clone check | Clean clone + `docker build --no-cache` + tests | Completed (commit `fabc316`) | Verified automatic data fetch from pinned commit and `14/14` tests passing inside container |
| English translation | Translate repo & remove Vietnamese guide | Completed | Translated docs/report generator to English, removed `LO_TRINH_ANTIGRAVITY.md`, verified tests + Docker |
