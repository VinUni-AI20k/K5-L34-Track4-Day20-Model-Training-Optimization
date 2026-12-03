# <Tên nhóm / tên bạn> · Ca đêm

> Thay mọi dòng bắt đầu bằng `>` bằng nội dung của bạn (verify.py bỏ qua chúng). Mỗi mục 3–10 câu, có số, có lệnh.

## 1. Bài toán và dữ liệu

> Model + dữ liệu nào (của bạn / construction-ppe / khác, nguồn + license), bài toán và metric, điều kiện khó là gì
> (đêm hay điều kiện khác của bạn, vì sao), bao nhiêu ảnh mỗi split, chia theo gì để không rò rỉ,
> "đêm" là thật hay giả (make_night.py, strength bao nhiêu). Robot / người dùng nào chịu hậu quả khi model sai
> trong điều kiện khó?

## 2. Baseline

> Model, epochs, imgsz, batch, optimizer + LR **thật sự** (xem dòng `optimizer:` trong log), thiết bị, phút/run.
> Metric (mAP50-95, accuracy, IoU…) ở điều kiện thường và điều kiện khó, trên val. Lệnh chạy lại.

## 3. Chẩn đoán

> Đường cong nói gì? Dùng `n20_curves.png` hoặc biểu đồ từ log của framework bạn dùng. Underfit, overfit, chưa hội tụ hay lệch miền? Đưa 2–3 ví dụ sai trên val đêm. Với lệnh mẫu, lấy dự đoán và nhãn từ `runs/_val/base_s0_val_night/`.
> Từ đó: 2–3 giả thuyết vì sao đêm tụt.

## 4. Thí nghiệm

> Bảng: mỗi dòng một run. Mỗi kỹ thuật đổi **một** thứ so với baseline. Ghi tên metric bạn dùng (ví dụ mAP50-95, accuracy hoặc IoU) và cả kỹ thuật thất bại.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric ngày | Metric đêm | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | | | | |
| | | | | | | |

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: DoiTenCauHinh

> Hai dòng trên ghi tên cấu hình trước hậu tố `_s<seed>` trong bảng. So sánh baseline và cấu hình chốt trên ít nhất hai seed chung.
> Ghi hiệu từng cặp seed và khoảng tin cậy cho cả điều kiện thường lẫn điều kiện khó. Dùng `compare.py` hoặc tự tính.
> Khoảng tin cậy có chứa 0 không? Bạn tin kết quả đến đâu?

## 6. Ngưỡng cho ca đêm

> Nếu metric không có ngưỡng cần hiệu chỉnh, ghi không áp dụng và lý do. Với bài có ngưỡng, ghi quy tắc chọn và recall đêm ở từng ngưỡng chọn trên val
> (có thể dùng `threshold.png` hoặc biểu đồ của bạn). Robot nên dùng ngưỡng nào ban đêm?

## 7. Test (một lần)

> Ghi đúng tên run đã đo (ví dụ `mix_s0`), ngưỡng đã khóa trên val nếu áp dụng, và số test ngày và đêm. Ghi số lượt, ví dụ `1 lần`, theo `runs/TEST_LOG.txt`. Test khác val
> nhiều không, vì sao?

## 8. Hạn chế và bước tiếp

> Đêm giả vs đêm thật, ít seed, ít ảnh, một nguồn... Nếu có thêm 20 giờ GPU hoặc 200 ảnh đêm thật, bạn làm gì trước?

## 9. Cách chạy lại

> Lệnh đầy đủ từ repo sạch đến bảng ở mục 4, phiên bản (Python, torch, ultralytics), thiết bị.

```bash
pip install -r requirements.txt
```
