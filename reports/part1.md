# Part 1: Bài toán kinh doanh, Nạp dữ liệu và Khám phá dữ liệu (EDA)

Phạm vi dữ liệu trong báo cáo này tập trung vào tập huấn luyện `data/cs-train/` (21 file JSON, 815,011 dòng giao dịch từ `2017-11-28` đến `2019-07-31`, 611 ngày lịch) nhằm tránh rò rỉ thông tin từ tập `data/cs-production/` vào quá trình hình thành giả thuyết, chọn Top 10 quốc gia và thiết kế mô hình.

---

## 1. Bài toán kinh doanh

AAVAIL cần hệ thống dự báo **tổng doanh thu 30 ngày tiếp theo** tính từ một ngày truy vấn $d$ bất kỳ (tức tổng doanh thu trong khoảng $[d, d + 29]$) ở hai cấp độ: toàn hệ thống (`all`) và từng quốc gia trong **Top 10 quốc gia có doanh thu cao nhất** (xác định trên `cs-train`).

Dự báo 30 ngày phục vụ trực tiếp cho kế hoạch dòng tiền, phân bổ ngân sách vận hành và năng lực hạ tầng theo thị trường. Hai tiêu chí đánh giá kỹ thuật được gắn với bài toán kinh doanh là **MAE** (sai số tuyệt đối trung bình tính trực tiếp bằng đơn vị tiền tệ) và **RMSE** (phạt nặng các sai số lớn ở giai đoạn cao điểm hoặc khi có biến động đột ngột).

---

## 2. Giả thuyết kiểm chứng được

Các giả thuyết sau được đặt ra trước khi xây dựng mô hình và sẽ được kiểm chứng định lượng ở Bước 2 (Mô hình) và Bước 5 (Production):

1. **Giả thuyết về tính liên tục ngắn hạn:** Tổng doanh thu trượt trong các cửa sổ quá khứ gần (7, 14, 28, 70 ngày trước ngày $d$) mang tín hiệu mạnh cho doanh thu 30 ngày tiếp theo, vì mức hoạt động thương mại thay đổi dần theo chu kỳ tháng và quý.
2. **Giả thuyết về hành vi xem và giao dịch:** Lượng lượt xem (`total_views`), số lượng dòng giao dịch (`purchases`) và số hóa đơn duy nhất (`unique_invoices`) trong quá khứ gần bổ sung thông tin dự báo cho doanh thu tương lai bên cạnh chuỗi doanh thu trễ (tương quan cùng ngày với `revenue` đạt từ `0.4043` đến `0.5253`).
3. **Giả thuyết về phân hóa theo quốc gia:** Mô hình học máy sẽ vượt baseline đơn giản rõ rệt hơn ở các thị trường dày dữ liệu (`all`, `United Kingdom`, `EIRE`, `Germany`, `France`), trong khi ở các thị trường cực thưa (`Singapore`: 6 ngày hoạt động, `Hong Kong`: 9 ngày, `Norway`: 19 ngày), phương sai cao có thể khiến mô hình phức tạp dễ quá khớp (overfit).
4. **Giả thuyết về mùa vụ:** Đặc trưng lịch (tháng trong năm, chu kỳ cuối năm Q4) giúp cải thiện sai số ở giai đoạn cao điểm tháng 10 đến tháng 12, vốn có mức doanh thu cao gấp 2 đến 3 lần tháng 2.

---

## 3. Dữ liệu lý tưởng so với dữ liệu hiện có

Một bộ dữ liệu lý tưởng cho bài toán dự báo doanh thu 30 ngày của dịch vụ streaming nên có:
- Schema nhất quán giữa tất cả các kỳ, có mã đơn vị tiền tệ, phân tách rõ doanh thu gộp, chiết khấu, hoàn tiền (refund/credit note) và bút toán điều chỉnh kế toán.
- Định danh khách hàng (`customer_id`) đầy đủ để tách doanh thu từ thuê bao định kỳ (recurring) và giao dịch lẻ (one-off), cùng trạng thái gói cước và tỷ lệ rời bỏ (churn).
- Dữ liệu ít nhất 2 đến 3 năm đầy đủ (24 đến 36 tháng) để học vững tính mùa vụ năm (YoY), kèm lịch khuyến mãi và sự kiện phát hành nội dung mới.

So với lý tưởng, dữ liệu hiện có trong `data/cs-train/` có các giới hạn cụ thể:
- Chỉ kéo dài 20 tháng (`2017-11-28` đến `2019-07-31`), nên chỉ có một mùa cao điểm Q4 trọn vẹn (năm 2018).
- Tên cột không đồng nhất giữa các file JSON (4 biến thể schema với `StreamID`/`stream_id`, `TimesViewed`/`times_viewed`, `total_price`/`price`), đã được chuẩn hóa trong [ingestion.py](file:///d:/code/capstone%20project/ingestion.py).
- Thiếu `customer_id` ở `189,762` dòng (`23.28%`).
- Không có biến ngoại sinh (lịch khuyến mãi, thay đổi giá gói, chiến dịch marketing) và thiếu chú thích chính thức về ngữ nghĩa kế toán của các tiền tố mã hóa đơn (`A`, `C`).

---

## 4. Kết quả chuẩn hóa và đối chiếu tổng hợp

Quá trình nạp dữ liệu trong [ingestion.py](file:///d:/code/capstone%20project/ingestion.py) chuẩn hóa toàn bộ cột về schema chung, giữ nguyên mọi dòng `price` âm và bằng `0`, lưu cột `invoice_raw` trước khi loại chữ cái ở `invoice`, và gắn cờ `is_adjustment` (tiền tố `A` hoặc `price < 0`) và `is_cancellation` (tiền tố `C`).

Đối chiếu tổng số dòng và tổng doanh thu trước và sau khi tổng hợp theo ngày (611 ngày lịch liên tục, điền `0` cho `116` ngày không có giao dịch) khớp tuyệt đối (`Diff = 0.000000`) cho `all` và toàn bộ Top 10 quốc gia chọn trên `cs-train`:

| Hạng | Quốc gia | Số dòng (Raw = TS) | Tổng doanh thu (`cs-train`) | Tỷ trọng | Số ngày có giao dịch (/611) |
| --- | --- | ---: | ---: | ---: | ---: |
| - | `all` | 815,011 | 3,914,197.37 | 100.00% | 495 |
| 1 | `United Kingdom` | 751,228 | 3,521,513.50 | 89.97% | 495 |
| 2 | `EIRE` | 13,577 | 107,069.21 | 2.74% | 293 |
| 3 | `Germany` | 13,336 | 49,271.82 | 1.26% | 359 |
| 4 | `France` | 9,899 | 40,565.14 | 1.04% | 285 |
| 5 | `Norway` | 796 | 38,494.75 | 0.98% | 19 |
| 6 | `Spain` | 2,606 | 16,040.99 | 0.41% | 104 |
| 7 | `Hong Kong` | 276 | 14,452.57 | 0.37% | 9 |
| 8 | `Portugal` | 1,815 | 13,528.67 | 0.35% | 72 |
| 9 | `Singapore` | 310 | 13,175.92 | 0.34% | 6 |
| 10 | `Netherlands` | 4,024 | 12,322.80 | 0.31% | 133 |

Top 10 quốc gia chiếm **97.76%** (`3,826,435.38`) tổng doanh thu toàn tập `cs-train`.

---

## 5. Phát hiện chính từ EDA

### 5.1. Tập trung địa lý và tính thưa dữ liệu

`United Kingdom` chiếm `89.97%` doanh thu và `92.17%` số dòng giao dịch, nên chuỗi `all` chịu chi phối gần như hoàn toàn bởi thị trường Anh. Trong 9 quốc gia còn lại của Top 10, `Norway` (19 ngày), `Hong Kong` (9 ngày) và `Singapore` (6 ngày) có mức độ thưa rất cao, với doanh thu tập trung vào một số ít giao dịch giá trị lớn.

![Top 10 quốc gia theo doanh thu](figures/fig2_top10_countries_revenue.png)

### 5.2. Tính mùa vụ theo tháng, thứ trong tuần và tự tương quan

- **Mùa vụ tháng:** Doanh thu tăng mạnh trong quý 4 năm 2018 (`2018-10`: `279,360.78`, `2018-11`: `335,170.91`, `2018-12`: `365,051.56`) và chạm đáy vào tháng 2 (`2018-02`: `116,345.37`, `2019-02`: `128,476.94`).
- **Mùa vụ theo thứ trong tuần:** Thứ 7 hầu như không phát sinh giao dịch (`86 / 87` ngày thứ 7 có 0 giao dịch, doanh thu trung bình `16.59`, median `0.00`). Chủ nhật đạt mức thấp hơn ngày làm việc (`mean = 3,646.98`), trong khi Thứ 2 đến Thứ 6 dao động từ `6,622.78` đến `10,581.78`.
- **Tương quan và tự tương quan:** Ở cấp ngày, `purchases` (`r = 0.5253`) và `total_views` (`r = 0.4816`) có tương quan dương vừa phải với `revenue`. Với mục tiêu 30 ngày (`target_30d`), tự tương quan rất cao ở độ trễ ngắn (`lag=1`: `0.9849`, `lag=7`: `0.8600`, `lag=14`: `0.6412`) do cửa sổ 30 ngày chồng lấn, và giảm nhanh xuống `0.1381` ở `lag=30`. Điều này xác nhận cần có **khoảng trống 30 ngày** giữa tập train và tập validation khi chia theo thời gian để loại bỏ rò rỉ nhãn.

![Doanh thu và số giao dịch theo tháng](figures/fig1_monthly_revenue_all.png)

![Mùa vụ theo thứ và tương quan lượt xem](figures/fig4_seasonality_dow_and_views.png)

### 5.3. Đánh giá ảnh hưởng của dòng điều chỉnh (mã `A`, `price < 0`)

Trong `cs-train`, chỉ có đúng **3 dòng** thỏa điều kiện điều chỉnh (`is_adjustment`), chiếm `0.0004%` số dòng nhưng có tổng giá trị **`-136,552.02`** (tương đương `-3.49%` tổng doanh thu `cs-train`). Cả 3 dòng đều thuộc `United Kingdom` với `stream_id = "B"`:

| Ngày | `invoice_raw` | Quốc gia | `price` điều chỉnh | Doanh thu ngày (`all`, giữ) | Doanh thu ngày (`all`, bỏ điều chỉnh) |
| --- | --- | --- | ---: | ---: | ---: |
| `2018-04-26` | `A506401` | United Kingdom | -53,594.36 | -44,990.05 | +8,604.31 |
| `2018-07-16` | `A516228` | United Kingdom | -44,031.79 | -38,702.94 | +5,328.85 |
| `2018-10-17` | `A528059` | United Kingdom | -38,925.87 | -29,374.97 | +9,550.90 |

**Tác động lên doanh thu ngày và doanh thu 30 ngày:**
- Ở cấp **doanh thu ngày**, mỗi bút toán điều chỉnh lớn hơn doanh thu cả ngày thông thường từ 4 đến 8 lần, làm đảo dấu hoàn toàn doanh thu ngày đó sang âm sâu (`-29.4k` đến `-45.0k`).
- Ở cấp **doanh thu 30 ngày (`target_30d`)**, vì 3 sự kiện cách nhau hơn 30 ngày nên không chồng lấn, chúng làm lệch trực tiếp **90 / 582** cửa sổ 30 ngày hợp lệ (**15.46%** tổng số mẫu của `all` và `United Kingdom`).
- Mức kéo giảm tương đối trên `target_30d` dao động từ **`-11.30%` đến `-37.17%`**, trung bình **`-25.09%`** trên 90 ngày bị ảnh hưởng.
- Hệ quả cho mô hình: ta giữ nguyên các dòng này trong dữ liệu tổng hợp để bảo toàn tổng doanh thu thực tế, nhưng cần lưu ý rằng đây là các cú sốc kế toán không thể dự báo từ hành vi khách hàng, nên chúng tạo ra một ngưỡng sàn sai số nhất định (đặc biệt làm tăng RMSE trên những khoảng thời gian chứa sự kiện điều chỉnh).

![Doanh thu ngày và mục tiêu 30 ngày với điểm điều chỉnh](figures/fig3_daily_and_30d_revenue_all.png)

### 5.4. Khảo sát `price` của các mã hóa đơn bắt đầu bằng `C`

Phân tích cột `invoice_raw` trên `cs-train` cho thấy một đặc điểm quan trọng của nhóm mã `C` (`is_cancellation`):

| Nhóm hóa đơn | Số dòng | Tỷ lệ dòng | Tổng `price` | Tỷ trọng doanh thu | Mean | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chỉ gồm chữ số (`0-9`) | 799,544 | 98.10% | 3,321,749.64 | 84.86% | 4.15 | 2.10 | 0.00 | 25,111.09 |
| Tiền tố `C` | 15,464 | 1.90% | 728,999.75 | 18.62% | 47.14 | 2.95 | 0.01 | 38,970.00 |
| Tiền tố `A` / `price < 0` | 3 | 0.0004% | -136,552.02 | -3.49% | -45,517.34 | -44,031.79 | -53,594.36 | -38,925.87 |

- Toàn bộ `15,464` dòng mang tiền tố `C` đều có **`price > 0`** (0 dòng âm, 0 dòng bằng 0).
- Dù chỉ chiếm `1.90%` số dòng, nhóm mã `C` đóng góp tới **`18.62%` tổng doanh thu** (`728,999.75`), với giá trị trung bình **`47.14`** (cao gấp 11.4 lần nhóm hóa đơn chỉ gồm chữ số) do đuôi phải rất nặng (`397` dòng `> 100`, `111` dòng `> 1,000`, giá trị lớn nhất `38,970.00`).
- **Hàm ý nghiệp vụ:** Nếu xét theo quy ước bán lẻ thông thường, mã `C` thường biểu thị đơn hủy hoặc phiếu ghi có (cancellation/credit note), nhưng trong tập JSON đã được AAVAIL chuẩn bị, cột `price` của mã `C` mang dấu dương. Khi bỏ chữ cái ở `invoice` và giữ toàn bộ dòng theo chuẩn bài toán, nhóm này đang được cộng dương vào doanh thu. Khi triển khai thực tế với bộ phận tài chính, cần xác minh rõ mã `C` là doanh thu thật hay giao dịch hủy bị mất dấu âm, vì sai khác ngữ nghĩa này chiếm gần `19%` tổng doanh thu.

![Phân phối price mã C và tác động dòng điều chỉnh](figures/fig5_adjustment_and_cancellation_analysis.png)

---

## 6. Tóm tắt và hướng triển khai Bước 2

- Dữ liệu `cs-train` đã được nạp sạch, bảo toàn 100% số dòng và tổng doanh thu sau tổng hợp theo ngày cho `all` và Top 10 quốc gia.
- Bước 2 (`model.py`) sẽ xây dựng đặc trưng thuần quá khứ (tổng doanh thu 7, 14, 28, 70 ngày trước; lượt xem và số giao dịch quá khứ; đặc trưng lịch), chia train/validation theo thời gian với **khoảng trống 30 ngày**, và so sánh baseline với các mô hình `scikit-learn` trên `cs-train` bằng MAE và RMSE.
