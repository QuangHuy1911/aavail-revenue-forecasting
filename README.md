# AAVAIL Revenue Forecasting (IBM AI Workflow Capstone)

Hệ thống dự báo **tổng doanh thu 30 ngày tiếp theo** tính từ ngày truy vấn $d$ ($[d, d+29]$) cho `all` và Top 10 quốc gia theo doanh thu trên `cs-train`, đóng gói thành Flask API trên cổng `8080` trong Docker.

---

## 1. Lệnh chạy nhanh

### Chạy cục bộ (Python 3.12)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 1. Chạy toàn bộ unit tests (dùng dữ liệu mẫu nhỏ, không cần tải data/ trước)
python run-tests.py

# 2. Tải dữ liệu thật từ commit cố định (21 file cs-train, 5 file cs-production)
python scripts/fetch_data.py

# 3. Chạy ingestion, EDA, train mô hình và giám sát drift
python ingestion.py
python eda.py
python model.py --save-figures
python monitoring.py
```

### Chạy bằng Docker (từ bản clone mới)
`Dockerfile` tự động gọi `scripts/fetch_data.py` (nếu thiếu `data/`) và `python model.py` trong lúc build:
```powershell
docker build -t aavail-capstone:latest .
docker run -d --name aavail-api -p 8080:8080 aavail-capstone:latest

# Chạy toàn bộ unit tests trong container
docker exec aavail-api python run-tests.py
```

### Gọi API bằng `curl`
```bash
# Train lại mô hình
curl -X POST http://127.0.0.1:8080/train -H "Content-Type: application/json" -d "{}"

# Dự báo cho all và United Kingdom
curl -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d '{"country":"all","date":"2019-06-01"}'
curl -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" -d '{"country":"United Kingdom","date":"2019-06-01"}'

# Xem log (chỉ cho phép tên file trong whitelist, chặn path traversal)
curl http://127.0.0.1:8080/logs/predict-production.log
curl http://127.0.0.1:8080/logs/train-production.log
```
*(Trên Windows PowerShell 5.1, với giá trị có khoảng trắng như `United Kingdom`, truyền JSON qua stdin: `'{"country":"United Kingdom","date":"2019-06-01"}' | curl.exe -s -X POST http://127.0.0.1:8080/predict -H "Content-Type: application/json" --data-binary "@-"`.)*

---

## 2. Kết quả mô hình, so sánh Baseline và Drift

- **So sánh trên tập validation của `cs-train`** (`train`: `2018-02-06`..`2019-02-20`, khoảng trống `31` ngày, `val`: `2019-03-23`..`2019-07-02`, giữ nguyên mọi dòng `price <= 0` và mã `C`):
  - Trên **`all`**, các mô hình ML **không vượt qua** `baseline_prev_30d`: `baseline_prev_30d` (MAE `23,710.85`, RMSE `28,399.95`) tốt hơn `ridge` (RMSE `33,851.35`, `+19.20%`), `random_forest` (`48,868.19`, `+72.07%`) và `gradient_boosting` (`50,525.20`, `+77.91%`). Vì vậy `all` và `United Kingdom` sử dụng `baseline_prev_30d`.
  - Chọn mô hình có RMSE validation thấp nhất cho từng chuỗi (gồm cả baseline): 4/11 chuỗi dùng `baseline_prev_30d` (`all`, `United Kingdom`, `Norway`, `Spain`), 7/11 chuỗi dùng ML (`EIRE`, `Germany`, `France`, `Hong Kong`, `Portugal`, `Singapore`, `Netherlands`). Lưu ý cách chọn theo từng chuỗi trên một tập validation có thể mang tính lạc quan (selection bias).

![So sánh MAE và RMSE các mô hình với baseline trên validation](reports/figures/fig6_model_comparison_all.png)

- **Đánh giá trên `cs-production` và Drift** (chấm trên `99` ngày đủ 30 ngày thực tế, `2019-08-01` đến `2019-11-07`):
  - Sai số trên `all` tăng mạnh từ validation (MAE `23,710.85`, RMSE `28,399.95`) lên production (MAE `60,503.07`, RMSE `65,657.03`, `Mean Bias = -51,959.36`, `WAPE = 25.17%`) do doanh thu tăng tốc mạnh vào mùa cao điểm Q4/2019 khiến dự báo bị trễ pha (under-forecasting).
  - Drift đầu vào rõ rệt giữa `cs-train` và `cs-production`: `views_prev_30` (`PSI = 6.6939`), `purchases_prev_30` (`PSI = 2.0268`), `invoices_prev_30` (`PSI = 1.8073`), `rev_prev_30` (`PSI = 0.4031`, `KS p = 1.49e-06`). Chi tiết xem [reports/part1.md](reports/part1.md), [reports/part2.md](reports/part2.md), [reports/part3.md](reports/part3.md).

---

## 3. Bảng đối chiếu 12 tiêu chí hoàn thành

| # | Tiêu chí | File / Lệnh làm bằng chứng |
| --- | --- | --- |
| 1 | Unit tests cho API | `unittests/ApiTests.py` (`python run-tests.py`, `reports/logs_step3.txt`) |
| 2 | Unit tests cho mô hình (gồm chống rò rỉ tại ngày $d$) | `unittests/ModelTests.py` (`python run-tests.py`, `reports/logs_step3.txt`) |
| 3 | Unit tests cho logging | `unittests/LoggerTests.py` (`python run-tests.py`, `reports/logs_step3.txt`) |
| 4 | Một script chạy toàn bộ unit tests và pass | `run-tests.py` (14/14 pass trên máy và trong container) |
| 5 | Test cô lập bằng thư mục tạm, không đụng production | `unittests/__init__.py` (`snapshot_directory` kiểm tra `models/` và `logs/` trong cả 3 file test) |
| 6 | Cơ chế logging và giám sát drift/hiệu năng | `logger.py`, `monitoring.py` (`python monitoring.py`), `reports/part3.md`, `reports/logs_step5.txt` |
| 7 | API `/train`, `/predict`, `/logs/<filename>` cho `all` và từng quốc gia | `app.py`, output `curl.exe` thật trong `reports/logs_step4.txt` |
| 8 | Script nạp dữ liệu chuẩn hóa schema | `ingestion.py`, `scripts/fetch_data.py` (khớp 100% số dòng & doanh thu trước/sau tổng hợp) |
| 9 | Phân tích EDA kèm hình ảnh trực quan | `eda.py`, `reports/part1.md`, `reports/figures/fig1..fig5.png` |
| 10 | So sánh nhiều mô hình với baseline (MAE, RMSE) | `model.py`, `reports/part2.md`, `reports/logs_step2.txt` |
| 11 | Biểu đồ so sánh mô hình với baseline nhúng trong README | `reports/figures/fig6_model_comparison_all.png` (nhúng ở mục 2 trên) |
| 12 | Đóng gói Docker chạy được từ bản clone mới | `Dockerfile`, `.dockerignore`, `requirements.txt`, `reports/logs_step4.txt` |
