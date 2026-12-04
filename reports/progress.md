# Tiến độ dự án AAVAIL Revenue Forecasting Capstone

Cập nhật lần cuối: 2026-12-04

| Giai đoạn | Bước | Trạng thái | Ghi chú / Bằng chứng |
| --- | --- | --- | --- |
| Chuẩn bị & Bước 0 | Khảo sát dữ liệu & lập kế hoạch | Hoàn thành | Đã tải `data/cs-train/` (21 file) và `data/cs-production/` (5 file) |
| Bước 1 | Nạp dữ liệu & EDA | Hoàn thành (commit `50f9412`) | `scripts/fetch_data.py`, `ingestion.py`, `eda.py`, `reports/part1.md`, 5 biểu đồ |
| Bước 2 | Mô hình (Phương án 2) | Hoàn thành (commit `00d1c43`) | `model.py`, `reports/part2.md`, `reports/logs_step2.txt`, `fig6`, `fig7` |
| Bước 3 | Logging, API, Unit test | Hoàn thành | `logger.py`, `app.py`, `unittests/` (14/14 pass), `run-tests.py`, `reports/logs_step3.txt` |
| Bước 5 (rút gọn) | Monitoring & Part 3 | Đang thực hiện | `monitoring.py`, `reports/part3.md`, `reports/logs_step5.txt` |
| Cài Docker & Bước 4 | Docker + README | Chờ duyệt cài Docker | Kiểm tra hệ thống và dừng chờ duyệt trước khi cài |
