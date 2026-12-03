# Nộp bài Day 20 Track 4

## Tên repo và kênh nộp

Dùng fork **Public** theo [Bước 0](README.md#bước-0-tạo-fork-và-chuẩn-bị-máy). Thay `<Level>` bằng `L3` hoặc `L4` theo lớp. Viết tên không dấu và không có khoảng trắng.

- Cá nhân dùng `K5-<Level>-Track4-DAY20-HoVaTen-MSSV-ModelTrainingOptimization`.
- Nếu lớp giao làm nhóm, nhóm trưởng tạo fork `K5-<Level>-Track4-DAY20-TenNhom-ModelTrainingOptimization`. Tạo `TEAM.md` ở gốc fork và ghi họ tên, MSSV, tài khoản GitHub và phần việc của từng thành viên.

Nộp URL trang chính của fork vào mục Day 20 Track 4 trên kênh Coach thông báo. Nếu lớp yêu cầu từng thành viên gửi link, mỗi người gửi URL của cùng fork nhóm. Hạn mặc định là **23:59 giờ Việt Nam cùng ngày lab**, theo thông báo của lớp nếu có thay đổi.

## Hồ sơ trên fork

| Tệp | Cần có |
|---|---|
| `REPORT.md` | Đủ 9 mục trong mẫu, bảng thí nghiệm, số đo, hình và lệnh chạy lại. |
| `runs/<cấu_hình>_s<seed>/` | Mỗi dòng trong bảng có một thư mục tương ứng. Giữ `results.csv` hoặc `training.log` và `eval_val.json`. Với Ultralytics, giữ thêm `run.json` và `args.yaml`. |
| Kết quả ghép cặp | Ghi hiệu từng cặp seed và khoảng min–max (2–4 cặp) hoặc CI bootstrap (từ 5 cặp) cho metric chính và metric phụ trên val trong REPORT. Nếu dùng `compare.py`, giữ thêm `runs/compare_*.json`. |
| Mã hoặc notebook tự viết | Đưa vào fork nếu mục Cách chạy lại cần đến chúng. |
| Run cuối đã chọn | Giữ `eval_test.json`, `threshold.json` nếu bài có chọn ngưỡng, và `runs/TEST_LOG.txt`. Ghi số lượt trong mục Test, ví dụ `1 lần`. |

Mục So sánh cần hai dòng theo mẫu `Baseline: base` và `Cấu hình chốt: wsd`. Dùng phần tên trước `_s<seed>` của run, thay `wsd` bằng cấu hình nhóm thực sự đã chọn. Giữ ít nhất ba cấu hình kỹ thuật ngoài baseline và ít nhất hai seed chung giữa baseline và cấu hình chốt.

Với framework riêng, lưu `training.log` nếu không có `results.csv`. Xuất `eval_val.json` và `eval_test.json` với chỉ số ở cấp ngoài cùng, ví dụ `{"acc":0.91,"macro_f1":0.88}`.

Trong `eval_test.json`, thêm tên run vào trường `"run"`, ví dụ `"wsd_s0"`. Mỗi lần bắt đầu đo test, thêm một dòng như `YYYY-MM-DD HH:MM:SS  wsd_s0` vào `runs/TEST_LOG.txt`. Nếu có ngưỡng, thêm `threshold=0.27` vào dòng log và `"threshold": 0.27` vào JSON. Điền thời điểm, run và ngưỡng thực tế. Bộ kiểm đối chiếu từng `eval_test.json` với thư mục run và log. Chép tệp vào đúng run đã đo. Nếu bạn lưu `threshold.json`, ghi ngưỡng ở trường `chosen.conf` để bộ kiểm đối chiếu. Nếu bài không có ngưỡng riêng, nêu lý do trong REPORT.

## Kiểm và gửi

1. Sao chép `runs/` từ máy chạy bài vào clone của fork. Ô xuất ZIP trên Colab mặc định chỉ chứa `runs/`. Nếu viết báo cáo trên máy, giữ `REPORT.md` đã điền. Nếu viết báo cáo trên Colab, bật `INCLUDE_COLAB_REPORT` để ZIP có thêm `REPORT-colab.md`. Sau khi giải nén, mở tệp đó và chép nội dung vào `REPORT.md` nếu muốn dùng bản Colab.
2. Chạy `python verify.py` từ thư mục gốc và đọc lại [rubric](RUBRIC.md). Đối chiếu link hình trong REPORT. Chỉ đưa hình được phép chia sẻ vào fork Public.
3. Thêm REPORT và hồ sơ trong `runs/`. Git đã bỏ qua ảnh sinh tự động từ train/val, dữ liệu và trọng số. Nếu làm nhóm, thêm `TEAM.md`. Nếu REPORT dẫn ảnh lỗi, lưu bản được phép chia sẻ vào `figures/` và thêm từng ảnh đã chọn. Biểu đồ so sánh của lệnh README nằm ở `runs/val_bars.png`.

```bash
git add -- REPORT.md runs/
git diff --cached --name-only
```

Nếu dùng mã hoặc notebook tự viết, thêm tệp mà mục Cách chạy lại sử dụng. Ví dụ, chạy `git add -- my_train.py`
nếu lệnh train gọi tệp này. Chạy lại `git diff --cached --name-only` để kiểm.

Nếu danh sách còn tệp đã stage từ trước và không được phép chia sẻ, bỏ tệp đó bằng `git restore --staged -- <đường-dẫn>`. Khi danh sách đúng, commit và push.

```bash
git commit -m "Nop lab Day 20 Track 4"
git push -u origin main
```

Mở fork trong cửa sổ ẩn danh, kiểm tra REPORT và log rồi nộp URL trang chính của fork.
