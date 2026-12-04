# Part 3: Đánh giá Production và Giám sát Drift

Đánh giá hiệu năng các mô hình đã huấn luyện trên `data/cs-train/` khi áp dụng sang tập dữ liệu mới `data/cs-production/` (`2019-08-01` đến `2019-12-06`). Chỉ chấm những ngày có đủ cửa sổ thực tế 30 ngày (`2019-08-01` đến `2019-11-07`, tổng `99` ngày); 29 ngày cuối (`2019-11-08` đến `2019-12-06`) bị loại khỏi phép chấm sai số. Dữ liệu gốc được giữ nguyên vẹn.

---

## 1. Kết quả dự báo trên `cs-production` so với Baseline

| Chuỗi | Mô hình đang dùng | Baseline MAE | Model MAE | Baseline RMSE | Model RMSE | Mean Bias | WAPE |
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

![Dự báo so với thực tế trên cs-production](figures/fig8_production_actual_vs_predicted.png)

---

## 2. Phân tích Drift (Data Drift và Performance Drift)

### 2.1. Input / Feature Drift (`cs-train` so với `cs-production`, chuỗi `all`)

| Biến theo dõi | Trung bình `cs-train` | Trung bình `cs-production` | Thay đổi | KS Statistic | KS p-value | PSI | Đánh giá |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `daily_revenue` | 6,406.22 | 8,190.67 | +27.86% | 0.2244 | 3.66e-05 | 0.2425 | Moderate shift (0.10-0.25) |
| `rev_prev_30` | 194,823.85 | 218,409.58 | +12.11% | 0.2578 | 1.49e-06 | 0.4031 | Significant drift (>=0.25) |
| `purchases_prev_30` | 40,348.75 | 53,059.54 | +31.50% | 0.4850 | 9.60e-23 | 2.0268 | Significant drift (>=0.25) |
| `views_prev_30` | 212,390.02 | 292,604.90 | +37.77% | 0.6323 | 7.37e-40 | 6.6939 | Significant drift (>=0.25) |
| `invoices_prev_30` | 2,114.75 | 2,392.12 | +13.12% | 0.3055 | 4.68e-09 | 1.8073 | Significant drift (>=0.25) |

![So sánh phân phối feature giữa cs-train và cs-production](figures/fig9_drift_monitoring.png)

### 2.2. Performance Drift và liên hệ với Business Metric (Doanh thu)

- Trên chuỗi `all`, sai số tăng mạnh từ giai đoạn validation của `cs-train` (MAE = `23,710.85`, RMSE = `28,399.95`) sang `cs-production` (MAE = `60,503.07`, tăng `+155.17%`; RMSE = `65,657.03`, tăng `+131.19%`).
- Độ lệch trung bình (`Mean Bias = -51,959.36`, WAPE = `25.17%`) cho thấy mô hình **dự báo thấp hơn thực tế (under-forecasting)** trong giai đoạn doanh thu tăng tốc vào mùa cao điểm Q4/2019 (tháng 9 đến tháng 11).

| Tháng truy vấn | Số ngày chấm | Doanh thu 30d thực tế TB | Doanh thu 30d dự báo TB | MAE | Mean Bias (Pred - Actual) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2019-08` | 31 | 167,907.16 | 150,732.97 | 44,458.95 | -17,174.19 |
| `2019-09` | 30 | 226,868.64 | 168,869.35 | 57,999.29 | -57,999.29 |
| `2019-10` | 31 | 298,881.38 | 227,987.22 | 70,894.15 | -70,894.15 |
| `2019-11` | 7 | 359,784.53 | 263,516.08 | 96,268.45 | -96,268.45 |

**Ý nghĩa kinh doanh:**
- Khi doanh thu bước vào chu kỳ tăng trưởng mạnh theo mùa (từ tháng 8 sang tháng 11/2019), mô hình `baseline_prev_30d` (được chọn cho `all` và `United Kingdom`) bị trễ pha 30 ngày nên liên tục dự báo thấp hơn doanh thu thực tế, dẫn đến nguy cơ lập kế hoạch hạ tầng streaming và nhân sự hỗ trợ bị thiếu hụt trong mùa cao điểm.
- Đồng thời, trên một số quốc gia nhỏ có dữ liệu thưa (`Singapore`, `Hong Kong`, `Portugal`), việc chọn mô hình ML dựa trên tập validation ở Bước 2 thể hiện rõ dấu hiệu lạc quan khi chuyển sang `cs-production`.
- **Khuyến nghị vận hành:** thiết lập cảnh báo tự động khi `PSI >= 0.25` hoặc khi `WAPE` trượt 30 ngày vượt ngưỡng `20%`, kích hoạt huấn luyện lại (retrain) khi tích lũy đủ chu kỳ năm thứ hai để mô hình học được hệ số mùa vụ Q4 ổn định hơn.
