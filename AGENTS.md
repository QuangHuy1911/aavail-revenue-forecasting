# AGENTS.md - AAVAIL Revenue Forecasting (IBM AI Workflow Capstone)

## Mục tiêu
Dự báo **tổng doanh thu 30 ngày tiếp theo** tính từ một ngày bất kỳ, cho `all` hoặc một quốc gia.
Đề gốc: https://github.com/aavail/ai-workflow-capstone

## Quy tắc làm việc
- Làm từng giai đoạn. Xong mỗi giai đoạn thì dừng, báo kết quả kèm output terminal, chờ người dùng duyệt.
- Không tạo dữ liệu giả để thay dữ liệu thật. Dữ liệu giả nhỏ chỉ được dùng trong unit test.
- Không bịa số liệu. Mọi metric trong README/report phải sinh ra từ script trong repo.
- Không xóa test, nới assert hoặc skip test để pass. Nếu bế tắc thì báo nguyên nhân.
- Không sao chép mã từ repo bài làm của học viên khác.
- Không viết `TODO`, `pass` thay cho logic.

## Dữ liệu
- `data/cs-train/` và `data/cs-production/`: file JSON hóa đơn từ repo chính thức.
- Tên cột giữa các file có thể không đồng nhất: đọc file thật rồi mới chuẩn hóa.
- Mã `invoice` có thể chứa chữ cái cần loại bỏ.
- Tổng hợp theo ngày, điền đủ cả ngày không có giao dịch.

## Mô hình
- Target tại ngày d: tổng doanh thu từ d đến d+29.
- Feature chỉ dùng dữ liệu trước ngày d (ví dụ tổng 7, 14, 28, 70 ngày trước).
- Chia train/validation theo thời gian, có khoảng trống 30 ngày. Không shuffle.
- Bỏ các dòng chưa đủ 30 ngày tương lai.
- So sánh baseline với ít nhất 2 mô hình bằng MAE và RMSE, chọn mô hình rồi train lại trên toàn bộ cs-train.
- Phạm vi: `all` và 10 quốc gia doanh thu cao nhất.

## API (Flask, host 0.0.0.0, port 8080)
- `POST /train`
- `POST /predict` với `{"country": "all", "date": "YYYY-MM-DD"}`
- `GET /logs/<filename>`: chỉ cho phép tên file trong danh sách, chặn path traversal.
- Đầu vào sai trả mã 400, kèm thông báo rõ ràng.

## Logging và test
- Log dự đoán: timestamp, country, date, y_pred, model_version, runtime.
- Log train: timestamp, country, khoảng ngày dữ liệu, metric, model_version, runtime.
- `test=False` là mặc định. Unit test luôn dùng `test=True` hoặc thư mục tạm.
- Test không được đọc, ghi hay xóa model và log production. Phải có test chứng minh điều này.
- `python run-tests.py` chạy toàn bộ test và trả exit code khác 0 khi lỗi.

## Hoàn thành khi
- Test pass, `docker build` và `docker run` chạy được, gọi API thật thành công.
- Có EDA kèm hình, bảng so sánh mô hình, biểu đồ dự báo so với thực tế trên cs-production.
- Có phân tích drift và liên hệ với business metric (doanh thu).
- README đủ để người chấm clone và chạy lại.
