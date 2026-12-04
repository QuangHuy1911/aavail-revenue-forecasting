# Tiến độ dự án AAVAIL Revenue Forecasting Capstone

Cập nhật lần cuối: 2026-12-04

| Giai đoạn | Bước | Trạng thái | Ghi chú / Bằng chứng |
| --- | --- | --- | --- |
| Chuẩn bị & Bước 0 | Khảo sát dữ liệu & lập kế hoạch | Hoàn thành | Đã tải `data/cs-train/` (21 file) và `data/cs-production/` (5 file) |
| Bước 1 | Nạp dữ liệu & EDA | Hoàn thành | `scripts/fetch_data.py`, `ingestion.py`, `eda.py`, `reports/part1.md`, 5 biểu đồ trong `reports/figures/` |
| Giai đoạn A (Bước 2) | Mô hình | Đang thực hiện | `model.py`, `reports/part2.md`, `reports/logs_step2.txt` |
| Giai đoạn B (Bước 3) | Logging, API, Unit test | Chưa làm | `logger.py`, `app.py`, `unittests/`, `run-tests.py`, `reports/logs_step3.txt` |
| Giai đoạn C | Cài Docker Desktop | Chưa làm | Cần kiểm tra hệ thống và chờ duyệt trước khi cài |
| Giai đoạn D (Bước 4) | Docker | Chưa làm | `requirements.txt`, `Dockerfile`, `.dockerignore` |
| Giai đoạn E (Bước 5) | Production & giám sát | Chưa làm | `monitoring.py`, `simulate_production.py`, `reports/part3.md` |
| Bước 6 | Rà soát cuối & README | Chưa làm | Dừng trước Bước 6 theo yêu cầu |
