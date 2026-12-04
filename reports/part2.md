# Part 2: Xây dựng, So sánh và Chọn mô hình

Mọi đánh giá và lựa chọn mô hình trong tài liệu này chỉ sử dụng `data/cs-train/` (`2017-11-28` đến `2019-07-31`), giữ nguyên mọi dòng `price` âm, bằng `0` và mã hóa đơn tiền tố `C`. Không sử dụng `data/cs-production/` để chọn hay chỉnh mô hình.

---

## 1. Thiết lập bài toán và chống rò rỉ dữ liệu

- **Mục tiêu (target):** tại ngày $d$, $y(d) = \sum_{k=0}^{29} \text{revenue}(d + k)$. Loại bỏ 29 ngày cuối không đủ 30 ngày tương lai và 70 ngày warm-up đầu tiên (`n = 512` mẫu hợp lệ từ `2018-02-06` đến `2019-07-02`).
- **Đặc trưng (features):** 14 đặc trưng chỉ lấy dữ liệu **trước ngày $d$** (dùng `shift(1)` trước mọi phép tính trượt): `rev_prev_7`, `rev_prev_14`, `rev_prev_28`, `rev_prev_30`, `rev_prev_70`, `rev_mean_prev_7`, `rev_std_prev_28`, `rev_momentum_7_28`, `purchases_prev_30`, `views_prev_30`, `invoices_prev_30`, cùng đặc trưng lịch biết trước (`month_sin`, `month_cos`, `day_of_week`).
- **Chia tập theo thời gian (không shuffle):**
  - Train: `2018-02-06` đến `2019-02-20` (`n = 380`).
  - Khoảng trống (gap): `31` ngày (đảm bảo target của mẫu train cuối cùng không chồng lấn với tập validation).
  - Validation: `2019-03-23` đến `2019-07-02` (`n = 102`).
- **Các mô hình so sánh (`scikit-learn`, `random_state = 42`):**
  - `baseline_prev_30d`: dự báo bằng tổng doanh thu 30 ngày liền trước (`rev_prev_30`).
  - `ridge`: `StandardScaler + Ridge(alpha=100.0)`.
  - `random_forest`: `RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=5)`.
  - `gradient_boosting`: `GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, min_samples_leaf=5, subsample=0.8)`.
- **Quy tắc chọn (Phương án 2):** với từng chuỗi (`all` và Top 10 quốc gia chọn trên `cs-train`), chọn mô hình có **RMSE validation thấp nhất**, bao gồm cả `baseline_prev_30d`, rồi huấn luyện lại trên toàn bộ `cs-train` hợp lệ.

---

## 2. Kết quả so sánh trên tập validation (`cs-train`)

### 2.1. Tổng thể trên chuỗi `all`

| Mô hình | Validation MAE | Validation RMSE | So với Baseline (MAE) | So với Baseline (RMSE) |
| --- | ---: | ---: | ---: | ---: |
| `baseline_prev_30d` (được chọn) | **23,710.85** | **28,399.95** | +0.00% | +0.00% |
| `ridge` | 30,099.69 | 33,851.35 | +26.94% | +19.20% |
| `random_forest` | 43,313.18 | 48,868.19 | +82.67% | +72.07% |
| `gradient_boosting` | 43,192.57 | 50,525.20 | +82.16% | +77.91% |

**Nhận xét thẳng thắn:** trên chuỗi `all`, **không có mô hình ML nào vượt qua `baseline_prev_30d`** (mô hình ML tốt nhất là `ridge` vẫn có RMSE cao hơn baseline `+19.20%`, còn hai mô hình cây cao hơn `+72%` đến `+78%`).

![So sánh MAE và RMSE trên validation (all)](figures/fig6_model_comparison_all.png)

![Dự báo so với thực tế trên validation (all)](figures/fig7_val_actual_vs_predicted_all.png)

### 2.2. Kết quả chọn mô hình theo từng quốc gia

| Chuỗi | Mô hình được chọn | Baseline MAE | Selected MAE | Baseline RMSE | Selected RMSE | Chênh lệch RMSE |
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

Các mô hình `scikit-learn` cải thiện RMSE so với baseline trên `7/11` chuỗi (`EIRE`, `Germany`, `France`, `Hong Kong`, `Portugal`, `Singapore`, `Netherlands`), trong khi `baseline_prev_30d` giữ ưu thế ở `4/11` chuỗi (`all`, `United Kingdom`, `Norway`, `Spain`).

---

## 3. Giả định và hạn chế

1. **Giữ nguyên dữ liệu điều chỉnh và mã `C`:** 3 dòng điều chỉnh âm lớn trong tập train (`-136,552.02`) cùng cao điểm Q4/2018 làm phân phối tập train của `all` và `United Kingdom` khác biệt rõ so với giai đoạn validation (tháng 3 đến tháng 7/2019), là nguyên nhân chính khiến mô hình ML bị lệch cao hơn so với `baseline_prev_30d`.
2. **Thiên lệch chọn mô hình trên validation (selection bias):** việc chọn mô hình có RMSE thấp nhất riêng cho từng chuỗi dựa trên một tập validation cố định (102 ngày) có thể tạo ra đánh giá **lạc quan** trên chính tập validation đó, đặc biệt ở các thị trường rất thưa (`Hong Kong`, `Singapore`). Đánh giá khách quan hơn sẽ được kiểm chứng trên tập `data/cs-production/` ở phần giám sát (`monitoring.py` và `reports/part3.md`).
3. **Giới hạn độ dài lịch sử:** `cs-train` chỉ chứa 1 mùa cao điểm Q4 duy nhất nên các mô hình chưa đủ chu kỳ năm để học vững tính mùa vụ dài hạn.
