# Lộ trình làm Capstone với Antigravity

Chuẩn bị: tạo repo, đặt `AGENTS.md` ở thư mục gốc, chép `cs-train/` và `cs-production/` từ
https://github.com/aavail/ai-workflow-capstone vào `data/`. Cài Python và Docker.

Dán lần lượt từng prompt. Chỉ sang bước sau khi đã kiểm tra xong bước trước.

## Bước 0 - Lập kế hoạch
```
Đọc AGENTS.md và liệt kê cấu trúc data/. Mở vài file JSON, báo tên cột của từng file.
Đề xuất kế hoạch và cấu trúc thư mục. Chưa viết code.
```
Tự kiểm tra: agent nêu đúng các tên cột khác nhau.

## Bước 1 - Nạp dữ liệu và EDA (Part 1)
```
Viết ingestion.py đọc mọi file JSON, chuẩn hóa cột, bắt lỗi đầu vào, tổng hợp theo ngày cho all và top 10 quốc gia.
Viết eda.py sinh hình vào reports/figures/. Viết reports/part1.md gồm bài toán kinh doanh, giả thuyết kiểm chứng được,
dữ liệu lý tưởng và phát hiện từ EDA.
```
Tự kiểm tra: tổng doanh thu trước và sau tổng hợp khớp nhau.

## Bước 2 - Mô hình (Part 2)
```
Viết model.py: tạo feature không rò rỉ, so sánh baseline với ít nhất 2 mô hình theo AGENTS.md,
có model_train, model_load, model_predict, hỗ trợ test=True. Viết reports/part2.md và biểu đồ so sánh với baseline.
```
Tự kiểm tra: feature không chứa dữ liệu từ ngày d trở đi; mô hình được chọn so với baseline ra sao.

## Bước 3 - Logging, API, unit test
```
Viết logger.py, app.py, unittests/ (ModelTests, ApiTests, LoggerTests) và run-tests.py.
Test cả quốc gia không tồn tại, ngày sai định dạng, ngày ngoài phạm vi, body rỗng, và việc không đụng file production.
Chạy python run-tests.py và dán nguyên output.
```
Tự kiểm tra: tự chạy lại test trên máy.

## Bước 4 - Docker
```
Viết requirements.txt (ghim phiên bản đã chạy được), Dockerfile, .dockerignore.
Build, chạy container, chạy test trong container, gọi /train, /predict, /logs bằng curl và dán output.
```

## Bước 5 - Mô phỏng production và giám sát (Part 3)
```
Viết monitoring.py (kiểm tra drift) và simulate_production.py: duyệt từng ngày trong cs-production,
chỉ dùng dữ liệu trước ngày đó, train lại hằng tuần, dự báo qua API, so sánh với doanh thu 30 ngày thực tế.
Bỏ qua khi chấm những ngày chưa đủ 30 ngày thực tế. Vẽ biểu đồ và viết reports/part3.md.
```

## Bước 6 - Rà soát cuối
```
Đóng vai người chấm peer review. Với từng tiêu chí tôi dán dưới đây, chỉ ra file và lệnh làm bằng chứng,
đánh dấu mục còn thiếu. Sau đó hoàn thiện README.md.
[DÁN TIÊU CHÍ CHẤM TỪ COURSERA]
```
Cuối cùng: clone repo sang thư mục mới và làm đúng theo README. Nếu chạy được thì mới nộp.
Kiểm tra repo ở chế độ public và không chứa khóa API.
