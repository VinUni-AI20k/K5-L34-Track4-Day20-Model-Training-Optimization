# <Tên nhóm / tên bạn> · Lab N20

> Thay mọi dòng bắt đầu bằng `>` bằng nội dung của bạn (verify.py bỏ qua chúng). Mỗi mục 3–10 câu, có số, có lệnh.

## 1. Bài toán và dữ liệu

> Model + dữ liệu nào (của bạn / construction-ppe / khác, nguồn + license), bài toán và metric, bao nhiêu ảnh mỗi
> split, chia theo gì để không rò rỉ (ảnh cùng video / buổi chụp phải cùng split). Ai dùng model này, và lỗi nào
> (bỏ sót hay báo nhầm) đắt hơn với họ?

## 2. Baseline

> Model, epochs, imgsz, batch, optimizer + LR **thật sự** (xem dòng `optimizer:` trong log), thiết bị, phút/run.
> Metric (mAP50-95, mAP50, precision, recall… hoặc accuracy, IoU) trên val. Lệnh chạy lại.

## 3. Chẩn đoán

> Đường cong nói gì? Dùng `n20_curves.png` hoặc biểu đồ từ log của framework bạn dùng. Underfit, overfit, chưa hội tụ,
> LR quá cao, pipeline hỏng? Ví dụ 2–3 ảnh val model sai (lớp nào, vật nhỏ hay lớn, bị che…). Từ đó: 2–3 giả thuyết
> kiểm được.

## 4. Thí nghiệm

> Bảng: mỗi dòng một run. Mỗi kỹ thuật đổi **một** thứ so với baseline. Ghi tên metric bạn dùng (ví dụ mAP50-95, accuracy hoặc IoU) và cả kỹ thuật thất bại.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | val metric chính | val recall | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | | | | |
| | | | | | | |

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: DoiTenCauHinh

> Hai dòng trên ghi tên cấu hình trước hậu tố `_s<seed>` trong bảng. So sánh baseline và cấu hình chốt trên ít nhất
> hai seed chung: dán output `compare.py` (metric chính, và một metric thứ hai như recall để chắc không đổi cái này lấy
> cái kia), hoặc tự tính hiệu từng cặp seed và khoảng của chúng. Khoảng [min, max] hoặc CI có cắt 0 không? Bạn tin
> kết quả đến đâu?

## 6. Ngưỡng

> Nếu metric không có ngưỡng cần hiệu chỉnh, ghi không áp dụng và lý do. Với bài có ngưỡng: quy tắc chọn (F1, hay
> recall ≥ mục tiêu, vì sao), ngưỡng chọn trên val và precision / recall ở ngưỡng đó, so với mặc định 0.25 của thư
> viện (dán `threshold.png` hoặc biểu đồ của bạn). Người dùng ở mục 1 nên dùng ngưỡng nào?

## 7. Test (một lần)

> Ghi đúng tên run đã đo (ví dụ `wsd_s0`), ngưỡng đã khóa trên val nếu áp dụng, và số trên test. Ghi số lượt, ví dụ
> `1 lần`, theo `runs/TEST_LOG.txt`. Test khác val nhiều không, vì sao?

## 8. Hạn chế và bước tiếp

> Ít seed, ít epoch, ít ảnh, một nguồn dữ liệu, val nhỏ đã bị chọn nhiều lần... Nếu có thêm 20 giờ GPU hoặc 500 ảnh
> có nhãn, bạn làm gì trước?

## 9. Cách chạy lại

> Lệnh đầy đủ từ repo sạch đến bảng ở mục 4, phiên bản (Python, torch, ultralytics), thiết bị.

```bash
pip install -r requirements.txt
```
