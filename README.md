# Lab N20 · Train tốt hơn, chứng minh trung thực

**Đề bài, cả lab chỉ có một câu:** lấy một detector nhỏ và **một** bộ dữ liệu, dùng **ít nhất 3 kỹ thuật training**
để nó tốt hơn trên val, và **chứng minh** điều đó bằng một phép so sánh công bằng.

**Model và dataset là tuỳ chọn: dùng của riêng bạn.** Bài toán (detection, classification, segmentation, pose…),
framework, kỹ thuật, thứ tự thử: **bạn chọn.** Một dataset, một val, một test. Không có điểm sàn cho mAP. Điểm nằm ở
việc bạn chẩn đoán đúng, thay đổi có lý do, và đo trung thực, kể cả khi kỹ thuật bạn thử **không** giúp gì.

![Năm bước: chạy thử, baseline, chẩn đoán, cải tiến, chứng minh](assets/journey.svg)

> **Hướng dẫn tương tác (copilot):** mở [`guide/index.html`](guide/index.html) trong trình duyệt (tải repo về, bấm
> đúp file). Mỗi trang một việc: mang model và dữ liệu của bạn, chọn dữ liệu, dựng lệnh train, đọc đường cong, vẽ
> lịch LR, lập ngân sách GPU, mô phỏng may rủi giữa các seed, chọn ngưỡng trên val, tự chấm theo rubric.
>
> [![Trang đầu của hướng dẫn](assets/guide-cover.jpg)](guide/index.html)

Làm theo hình thức cá nhân hoặc nhóm được giao trong lớp. Xem [tên fork và kênh nộp](SUBMISSION.md#tên-repo-và-kênh-nộp) trước khi bắt đầu.

## Bước 0. Tạo fork và chuẩn bị máy

1. Đăng nhập GitHub, mở [repo đề](https://github.com/VinUni-AI20k/K5-L34-Track4-Day20-Model-Training-Optimization) và bấm **Fork**.
2. Đặt tên theo [mẫu cá nhân hoặc nhóm](SUBMISSION.md#tên-repo-và-kênh-nộp), chọn **Create fork**, rồi kiểm tra fork hiện **Public**.
3. Trên fork, chọn **Code → HTTPS** và clone URL đó. Chạy `git clone <URL-HTTPS-của-fork>` rồi mở terminal ở thư mục vừa clone. Nếu dùng Colab, tải notebook của fork lên Colab và dán URL HTTPS của fork vào ô đầu.
4. Trên máy local, tạo và kích hoạt môi trường ảo.
   - Windows PowerShell dùng `py -m venv .venv`, rồi `.\.venv\Scripts\Activate.ps1`. Nếu PowerShell chặn lệnh kích hoạt, dùng `.\.venv\Scripts\python.exe` thay cho `python` trong các lệnh dưới.
   - macOS/Linux dùng `python3 -m venv .venv`, rồi `source .venv/bin/activate`.
   - Chạy `python -m pip install -r requirements.txt`. Nếu dùng GPU NVIDIA, kiểm tra `python -c "import torch; print(torch.cuda.is_available())"`. Nếu trả về `False`, xem [hướng dẫn cài PyTorch CUDA](https://pytorch.org/get-started/locally/).

## Cần có khi nộp

| # | Cần có | Ý nghĩa |
|---|---|---|
| 1 | **Baseline có số đo trên val** | Một model, một bộ dữ liệu đã chia sạch, một lệnh chạy lại được. Metric của bài bạn (mAP, accuracy, IoU…) trên val, kèm LR thật sự. |
| 2 | **Chẩn đoán** | Đường cong train/val nói gì (underfit, overfit, chưa hội tụ, LR quá cao, pipeline hỏng)? Ảnh sai nói gì? Viết thành giả thuyết. |
| 3 | **≥ 3 kỹ thuật, mỗi lần đổi một thứ** | Mỗi kỹ thuật có lý do (giả thuyết nào), lệnh chạy, và kết quả, dù tốt hay xấu. |
| 4 | **So sánh công bằng** | Kỹ thuật tốt nhất so với baseline trên **≥ 2 seed ghép cặp**. Ngưỡng (nếu bài có ngưỡng) chọn trên **val**. Test chỉ đo **một lần**, cho model đã chốt. |
| 5 | **`REPORT.md` + log** | Theo khung có sẵn: bảng thí nghiệm, số, ảnh lỗi, giới hạn, lệnh chạy lại. Mỗi run một thư mục trong `runs/` có log train và số đo (không nộp file trọng số). |

## Mọi thứ khác là tự do

- **Dữ liệu (tuỳ chọn):** dataset của bạn (từ N18 hay bất kỳ đâu, ghi nguồn và license). Không có thì dùng
  `construction-ppe` (1,000 ảnh công trường, 12 lớp, CC BY 4.0, tự tải, chia lại 600/200/200).
- **Model (tuỳ chọn):** YOLO26, RT-DETR, detector torchvision, classifier timm, model Hugging Face, model bạn tự viết…
  Chọn cỡ nhỏ để train được nhiều lần.
- **Kỹ thuật:** trong menu dưới đây hoặc thứ bạn tự đọc được. Thử 3 thứ thất bại và giải thích đúng vì sao cũng là
  bài tốt.
- **Chạy ở đâu:** Colab T4, Kaggle, laptop có GPU, Mac M-series (MPS), máy lab.

`tools/` là **bộ đồ nghề tuỳ chọn** (viết cho Ultralytics), không phải đáp án: chia dữ liệu không rò rỉ, train với
lịch WSD hay LP-FT, đánh giá trên val, so sánh ghép cặp, chọn ngưỡng, vẽ biểu đồ. Bạn có thể bỏ và tự viết.

## Dùng model và dữ liệu của riêng bạn

Với framework riêng, dùng lệnh train và đánh giá của bạn. Chọn công cụ bên dưới theo định dạng đầu ra.

| Công cụ | Với model / dataset của bạn |
|---|---|
| `prepare_data.py` | chạy được trên mọi thư mục `images/` + `labels/` (nhãn YOLO); classification: tự chia theo thư mục lớp |
| `compare.py` | đọc metric từ `runs/<tên>_s<seed>/eval_val.json` theo dạng tối thiểu bên dưới; dùng `--metric` để chỉ định metric |
| `plots.py` | đường cong dùng `results.csv` theo định dạng Ultralytics; `--bars` đọc `map50_95` trong `eval_val.json`. Với accuracy hoặc IoU, vẽ từ log của framework bạn dùng |
| `calibrate.py` | chỉ dùng khi cần chốt ngưỡng; cần thêm đường precision / recall theo ngưỡng trong `eval_val.json` (khoá `curves`: `conf`, `precision`, `recall`); không có thì tự vẽ |
| `verify.py` | kiểm REPORT, log và số đo của từng run, ≥ 3 cấu hình kỹ thuật, ≥ 2 seed ghép cặp và bằng chứng test |

`eval_val.json` tối thiểu: một khoá cho mỗi metric, ở mức trên cùng (tên tuỳ bạn; `compare.py --metric acc`):

```json
{"acc": 0.91}
```

Detector của Ultralytics thì `evaluate.py` ghi sẵn `{"map50_95": …, "map50": …, "precision": …, "recall": …, "curves": {…}}`,
và `compare.py` mặc định dùng `map50_95`. Nếu tự tính thay vì dùng `compare.py`, ghi hiệu từng cặp seed và khoảng của
chúng trong REPORT. Cách chuẩn bị `eval_test.json` và `runs/TEST_LOG.txt` cho framework riêng: xem
[hướng dẫn nộp](SUBMISSION.md#hồ-sơ-trên-fork).

## Đường đi: năm bước

Các lệnh dưới đây dùng `construction-ppe`. Nếu dùng dữ liệu phát hiện vật thể YOLO từ N18, xem [cách đổi đường dẫn](#dùng-dữ-liệu-n18).

```bash
python -m pip install -r requirements.txt             # Python 3.10–3.13, trong môi trường ảo

# 0 · chạy thử 1 phút, chỉ để biết máy chạy được
python tools/prepare_data.py --source coco8
python tools/train.py --name smoke data=data/coco8/data.yaml epochs=3 imgsz=320

# 1 · baseline: chia dữ liệu sạch, train, đo trên val (ví dụ với dataset mặc định; thay bằng của bạn)
python tools/prepare_data.py --source construction-ppe          # dữ liệu N18: xem mục "Dùng dữ liệu N18" bên dưới
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml

# 2 · chẩn đoán
python tools/plots.py runs/base_s0

# 3 · thử ba kỹ thuật, mỗi lần một thay đổi và giữ seed 0
python tools/train.py --name hsv_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002 hsv_v=0.6 hsv_s=0.9
python tools/train.py --name ep60_s0 data=data/construction-ppe/data.yaml epochs=60 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml
python tools/evaluate.py runs/ep60_s0 --data data/construction-ppe/data.yaml
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml

# 4 · chứng minh: chọn theo val, seed thứ hai cho baseline và kỹ thuật đã chọn, so sánh ghép cặp, ngưỡng trên val,
#     test một lần. Ví dụ nếu chọn WSD: giữ nguyên cấu hình ở trên, chỉ đổi seed.
python tools/train.py --name base_s1 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=1 optimizer=AdamW lr0=0.002
python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=1 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml
python tools/evaluate.py runs/wsd_s1 --data data/construction-ppe/data.yaml
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*"            # mặc định --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall
python tools/plots.py runs/base_s0 runs/base_s1 runs/wsd_s0 runs/wsd_s1 --bars
python tools/calibrate.py runs/wsd_s0                                   # F1; hoặc --rule recall --target 0.6
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final
python verify.py
```

Xem ảnh dự đoán và nhãn trên val trong `runs/base_s0/val_batch*_pred.jpg` và `val_batch*_labels.jpg` (Ultralytics vẽ
sẵn khi train). Đưa 2–3 ví dụ vào REPORT. Chỉ chọn ảnh được phép công khai.

[Notebook Colab](notebooks/n20_colab.ipynb) có ô lưu `runs/` vào Drive và xuất ZIP. Nếu viết báo cáo trên máy, dùng tùy chọn xuất mặc định để lấy `runs/` và giữ báo cáo đang viết. Nếu viết trên Colab, xem cách lấy `REPORT-colab.md` trong [hướng dẫn nộp](SUBMISSION.md#kiểm-và-gửi).

Hai lệnh so sánh lưu thành hai tệp `compare_*.json` (tên tệp có split và metric). Lệnh test đọc ngưỡng đã chọn trên val
từ `threshold.json` để tính precision và recall; mAP vẫn dùng toàn bộ thứ hạng dự đoán.

### Dùng dữ liệu N18

Ví dụ này chỉ dành cho **dữ liệu phát hiện vật thể định dạng YOLO có nhãn bounding box**. Nếu bài N18 của bạn là phân loại ảnh, xem mục [Dùng model và dữ liệu của riêng bạn](#dùng-model-và-dữ-liệu-của-riêng-bạn) để làm theo framework bạn chọn.

Thay lệnh chuẩn bị dữ liệu ở bước 1 bằng lệnh dưới đây. Đổi `path/to/n18/data.yaml` thành đường dẫn YAML của bạn và kiểm tra đã có tập test độc lập trước khi chọn kỹ thuật.

```bash
python tools/prepare_data.py --source "path/to/n18/data.yaml" --keep-splits --name n18
```

Lệnh đầu tạo `data/n18/data.yaml`. Trong các lệnh train và đánh giá ở những bước sau, đổi `data/construction-ppe/` thành `data/n18/`. Dùng `data/n18/data.yaml` cho mọi run và mọi phép đánh giá.

Nếu ảnh đến từ video hay phiên chụp, thêm `--group '^(.+?)_f\d+$'` và chỉnh regex theo tên file. Lệnh báo lỗi nếu cùng mã nguồn xuất hiện ở nhiều split. Nếu đổi dữ liệu hoặc tham số, dùng tên dataset và cấu hình mới để giữ log cũ. `prepare_data.py` không ghi đè thư mục `data/<tên>/` đã có.

## Menu kỹ thuật

Chọn ≥ 3. Cột "để kiểm giả thuyết" là lý do bạn viết trong REPORT; đừng chọn vì tên nghe hay.

| Nhóm | Kỹ thuật | Lệnh (với `tools/train.py`) | Để kiểm giả thuyết |
|---|---|---|---|
| Dữ liệu | **Augmentation độ sáng / màu** | `hsv_v=0.6 hsv_s=0.9` | ánh sáng nơi triển khai biến thiên rộng hơn train |
| Dữ liệu | Tắt augmentation sai luật | `fliplr=0` (khi có chữ, biển chỉ hướng) | augmentation đang dạy nhãn sai |
| Dữ liệu | Mosaic / mixup | `close_mosaic=5`, `mixup=0.1` | overfit, hoặc mosaic tắt quá muộn |
| Điểm xuất phát | **Model lớn hơn / pretrained khác** | `model=yolo26s.pt` | n quá nhỏ (underfit) |
| Điểm xuất phát | **LP-FT**: đóng băng backbone rồi mở | `--lpft 10 --freeze-layers 10` | fine-tune toàn bộ làm hỏng đặc trưng pretrained |
| Lịch học | **Lịch LR: cosine, WSD, constant** | `--schedule wsd --decay 0.2` | lịch linear decay quá sớm hoặc quá muộn |
| Lịch học | **LR thật sự** (`optimizer=auto` bỏ qua `lr0`!) | `optimizer=AdamW lr0=0.002` | LR tự chọn không hợp dữ liệu nhỏ |
| Lịch học | Epoch, warmup, patience | `epochs=60 warmup_epochs=1 patience=20` | chưa hội tụ |
| Regularization | Weight decay, dropout, label smoothing | `weight_decay=0.001` | overfit (val loss tăng) |
| Tune | **Tìm LR trong ngân sách** | 4–6 giá trị `lr0`, 1 seed, ít epoch, rồi chạy lại người thắng | LR mặc định không tối ưu |
| Độ phân giải | `imgsz` lớn hơn / nhỏ hơn | `imgsz=800` | vật nhỏ bị mất chi tiết |
| Tốc độ | AMP, `batch`, `cache=ram`, `workers` | `batch=32 cache=ram` | để chạy được nhiều thí nghiệm hơn trong cùng giờ GPU |
| Triển khai (tuỳ chọn) | Export ONNX / INT8, đo ms/ảnh | `yolo export model=... format=onnx` | nhanh hơn có làm tụt recall? |

![Bốn lịch LR mà tools/train.py hỗ trợ, cùng warmup 3 epoch](assets/lr-schedules.svg)

## Ba điều quyết định điểm

**1. `coco128` là bẫy.** File `coco128.yaml` dùng **cùng 128 ảnh** cho train và val, và cả 128 ảnh nằm trong COCO
train2017, đúng dữ liệu `yolo26*.pt` đã học. Điểm val trên đó đo trí nhớ, không đo khả năng tổng quát. Dùng coco8
chỉ để chạy thử; đo trên dữ liệu N18 của bạn hoặc `construction-ppe`.

**2. Biết LR thật sự.** Với `optimizer=auto` (mặc định), Ultralytics **bỏ qua `lr0`** và tự chọn optimizer + LR (dòng
`optimizer:` trong log). Baseline để `auto` rồi kỹ thuật đặt `lr0` tay thì thứ thay đổi thật là LR, không phải kỹ
thuật. Đặt `optimizer=` và `lr0=` cho mọi run, và ghi LR thật vào REPORT.

**3. Một run thắng chưa phải bằng chứng.** Đổi seed là số đổi. So sánh **ghép cặp** (cùng seed cho baseline và kỹ
thuật), báo cáo hiệu từng cặp và khoảng của chúng. Với 2 seed thì p nhỏ nhất có thể là 0.5 và `compare.py` chỉ in
[min, max] của hai hiệu: bạn thấy được *hướng* và *độ dao động*, chưa "chứng minh" được gì. Viết đúng như vậy là đủ
điểm. Khoảng cắt 0 nghĩa là "chưa đủ bằng chứng", **không** phải "bằng nhau".

## Một ví dụ thật: chạy trên MacBook M4

Baseline (`optimizer=AdamW lr0=0.002`) so với để `optimizer=auto` trên `construction-ppe` (val 200 ảnh), `yolo26n`,
12 epoch, `imgsz=416`, batch 16, 2 seed. Với 600 ảnh train và 12 lớp, `auto` chọn AdamW với **lr 0.000625**, nhỏ hơn
khoảng 3 lần. Đây là ví dụ để bạn biết đầu ra trông thế nào, **không phải đáp án**: chỉ 12 epoch, chỉ 2 seed.

| Run | LR | val mAP50-95 | mAP50 | Precision | Recall | Phút |
|---|---|---:|---:|---:|---:|---:|
| base_s0 | AdamW 0.002 | 0.378 | 0.584 | 0.816 | 0.537 | 4.9 |
| base_s1 | AdamW 0.002 | 0.388 | 0.595 | 0.851 | 0.528 | 5.1 |
| auto_s0 | auto → AdamW 0.000625 | 0.382 | 0.572 | 0.814 | 0.520 | 4.0 |
| auto_s1 | auto → AdamW 0.000625 | 0.383 | 0.579 | 0.805 | 0.531 | 3.9 |

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/auto_s*"
metric: map50_95 (val)   pairs: 2 seeds [0, 1]
  seed 0:  A 0.3785  B 0.3819  B-A +0.0035
  seed 1:  A 0.3880  B 0.3832  B-A -0.0048
mean B-A -0.0007   [min, max] of 2 paired differences [-0.0048, +0.0035] (too few seeds for a CI)   sign-flip p = 1.000 (smallest possible with n=2: 0.500)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')
```

Đọc đúng mức: hai seed ngược dấu, khoảng [−0.0048, +0.0035] cắt 0, nên **chưa đủ bằng chứng** theo chiều nào. Câu
đúng là "LR nhỏ hơn 3 lần không tạo khác biệt thấy được với 2 seed và 12 epoch", không phải "hai cái như nhau". Recall
(`--metric recall`): trung bình −0.0069, [−0.0168, +0.0030], cũng cắt 0. Đường LR trong hình trái: đỉnh của base là
0.00165 chứ không phải `lr0=0.002`, vì lịch linear đã giảm trong lúc warmup.

Ngưỡng (`calibrate.py runs/base_s0`, quy tắc F1, trên val): chọn **0.29** → P 0.80, R 0.55; mặc định thư viện 0.25 →
P 0.77, R 0.56. Cần recall ≥ 0.6 (`--rule recall --target 0.6`): ngưỡng 0.13 → P 0.62, R 0.60.

| Đường cong train (seed 0) | val mAP50-95 từng run |
|---|---|
| ![](assets/demo-curves.png) | ![](assets/demo-bars.png) |

![Precision, recall và F1 theo ngưỡng trên val của base_s0: ngưỡng chọn 0.29 và mặc định 0.25](assets/demo-threshold.png)

| Trong hướng dẫn: kéo ngưỡng trên số thật của demo | Trong hướng dẫn: vì sao cần seed ghép cặp |
|---|---|
| [![](assets/guide-thresh.jpg)](guide/index.html#thresh) | [![](assets/guide-seeds.jpg)](guide/index.html#seeds) |

## Ngân sách thời gian

Một epoch trên 600 ảnh, `yolo26n`: khoảng **0.4 phút ở `imgsz=416` và 0.6–0.9 phút ở 640 trên MacBook M4** (đo
2026-12-03, gồm cả val). Colab T4: đo lần đầu rồi tự lập kế hoạch; trang *Ngân sách GPU* trong hướng dẫn tính giúp.
`model.tune()` mặc định chạy **300 lần train**; đừng bấm nó trên Colab.

| Mốc (4 giờ chiều) | Gợi ý |
|---|---|
| 0:00 | chạy thử coco8, chọn và chia dữ liệu |
| 0:20 | baseline seed 0, đọc đường cong, viết giả thuyết |
| 0:50 | kỹ thuật 1, 2, 3 (seed 0); trong lúc chờ, viết REPORT mục 1–3 |
| 2:30 | seed 1 cho baseline và kỹ thuật tốt nhất; `compare.py`; chọn ngưỡng trên val |
| 3:20 | test **một lần**; ảnh lỗi; hoàn thiện REPORT; `verify.py` |

## Vài luật nhỏ

- **Chốt trên val.** Chọn epoch, ngưỡng, kỹ thuật và seed trước khi chạy test. `evaluate.py --split test --final`
  đọc ngưỡng đã chọn trên val từ `threshold.json` và tính precision/recall ở ngưỡng đó. mAP vẫn dùng thứ hạng dự đoán.
  Lệnh ghi giờ, run và ngưỡng vào `runs/TEST_LOG.txt`. Nếu lần đo bị lỗi trước khi lưu kết quả, chạy lại và ghi số lượt cùng lý do. Khi đã có kết quả, dùng lại số đo đó.
- **License.** Ultralytics và AlbumentationsX là AGPL-3.0: dùng cho lab thì được; đưa vào sản phẩm đóng thì phải
  xem license. Ghi license dữ liệu trong REPORT.
- **Không nộp `.pt`, không nộp dataset.** `.gitignore` chỉ cho Git thêm các tệp hồ sơ đã liệt kê trong `runs/`. Đặt ảnh lỗi được phép chia sẻ ở `figures/`.

## Cấu trúc

```
README.md  SUBMISSION.md  REPORT.md  RUBRIC.md  verify.py  requirements.txt
guide/index.html          hướng dẫn tương tác (mở bằng trình duyệt)
notebooks/n20_colab.ipynb bản Colab
tools/                    đồ nghề tuỳ chọn (mỗi file có --help)
assets/                   hình cho README
data/                     dữ liệu local
runs/                     nộp log và số đo theo SUBMISSION.md
```

## Nộp bài

[Xem hướng dẫn nộp](SUBMISSION.md). Chạy `python verify.py` sau khi hoàn thiện REPORT. Đưa REPORT và log lên fork Public rồi nộp URL theo thông báo của lớp.

## Góp ý bài lab (30 giây)

[Mở form góp ý K5](https://docs.google.com/forms/d/e/1FAIpQLSd8Mh7YkGEn-hnaePgbli4KqJ8-rkzCrFOIjr3YyCcrDs1UHA/viewform).
Chọn đúng Level và Day 20, ghi **Track 4 · Train tốt hơn, chứng minh trung thực** trong phần góp ý để tránh nhầm với lab Day 20 khác.
Nếu form chưa có mục L4 Day 20, gửi góp ý qua kênh lớp do Coach thông báo.
