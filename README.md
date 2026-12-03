# Lab N20 · Ca đêm của bạn

Lấy một model nhỏ và đo trên điều kiện thường và điều kiện khó. Thử **ít nhất 3 kỹ thuật training** để cải thiện
điều kiện khó, rồi so sánh với baseline trên cả hai điều kiện. Báo cáo cả những kỹ thuật chưa cải thiện.

**Model và dataset là tuỳ chọn: dùng của riêng bạn.** Bài toán (detection, classification, segmentation, pose…),
framework, kỹ thuật, thứ tự thử: **bạn chọn.** "Đêm" chỉ là điều kiện khó mặc định; bài của bạn có thể là mưa, ảnh
nhoè, camera mới, góc nhìn khác. Không có điểm sàn cho mAP. Điểm nằm ở
việc bạn chẩn đoán đúng, thay đổi có lý do, và đo trung thực, kể cả khi kỹ thuật bạn thử **không** giúp gì.

![Năm bước: chạy thử, baseline, chẩn đoán, cải tiến, chứng minh](assets/journey.svg)

> **Hướng dẫn tương tác (copilot):** mở [`guide/index.html`](guide/index.html) trong trình duyệt (tải repo về, bấm
> đúp file). Mỗi trang một việc: mang model và dữ liệu của bạn, chọn dữ liệu, xem "đêm" giả lập, dựng lệnh train, đọc đường cong, vẽ lịch LR,
> lập ngân sách GPU, mô phỏng may rủi giữa các seed, chọn ngưỡng cho ca đêm, tự chấm theo rubric.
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
| 1 | **Baseline có số ngày và đêm** | Một model, một bộ dữ liệu, một lệnh chạy lại được. Metric của bài bạn (mAP, accuracy, IoU…) trên val điều kiện thường và val điều kiện khó ("đêm"). |
| 2 | **Chẩn đoán** | Đường cong train/val nói gì (underfit, overfit, lệch miền)? Vì sao ban đêm tụt? Viết thành giả thuyết. |
| 3 | **≥ 3 kỹ thuật, mỗi lần đổi một thứ** | Mỗi kỹ thuật có lý do (giả thuyết nào), lệnh chạy, và kết quả, dù tốt hay xấu. |
| 4 | **So sánh công bằng** | Kỹ thuật tốt nhất so với baseline trên **≥ 2 seed ghép cặp**. Ngưỡng (nếu bài có ngưỡng) chọn trên val đêm. Test chỉ đo **một lần**, cho model đã chốt. |
| 5 | **`REPORT.md` + log** | Theo khung có sẵn: bảng thí nghiệm, số, ảnh lỗi, giới hạn, lệnh chạy lại. Mỗi run một thư mục trong `runs/` có log train và số đo (không nộp file trọng số). |

## Mọi thứ khác là tự do

- **Dữ liệu (tuỳ chọn):** dataset của bạn (từ N18 hay bất kỳ đâu, ghi nguồn và license). Không có thì dùng
  `construction-ppe` (1,000 ảnh công trường, 12 lớp, CC BY 4.0, tự tải). Điều kiện khó thật thì càng tốt; không có
  thì `tools/make_night.py` làm "đêm giả" từ ảnh của bất kỳ dataset nào.
- **Model (tuỳ chọn):** YOLO26, RT-DETR, detector torchvision, classifier timm, model Hugging Face, model bạn tự viết…
  Chọn cỡ nhỏ để train được nhiều lần.
- **Kỹ thuật:** trong menu dưới đây hoặc thứ bạn tự đọc được. Thử 3 thứ thất bại và giải thích đúng vì sao cũng là
  bài tốt.
- **Chạy ở đâu:** Colab T4, Kaggle, laptop có GPU, Mac M-series (MPS), máy lab.

`tools/` là **bộ đồ nghề tuỳ chọn** (viết cho Ultralytics), không phải đáp án: chia dữ liệu không rò rỉ, làm ảnh đêm, train với lịch WSD
hay LP-FT, đánh giá ngày/đêm, so sánh ghép cặp, chọn ngưỡng, vẽ biểu đồ. Bạn có thể bỏ và tự viết.

## Dùng model và dữ liệu của riêng bạn

Với framework riêng, dùng lệnh train và đánh giá của bạn. Chọn công cụ bên dưới theo định dạng đầu ra.

| Công cụ | Với model / dataset của bạn |
|---|---|
| `prepare_data.py`, `make_night.py` | chạy được trên mọi thư mục `images/` + `labels/` (nhãn YOLO) hoặc chỉ ảnh; classification: tự chia theo thư mục lớp, chỉ dùng `make_night.py` để làm bản "đêm" |
| `compare.py` | Đọc metric từ `runs/<tên>_s<seed>/eval_val.json`. Dùng `--metric` để chỉ định metric. |
| `plots.py` | Đường cong dùng `results.csv` theo định dạng Ultralytics. Chế độ `--bars` đọc `day.map50_95` và `night.map50_95`. Với accuracy hoặc IoU, vẽ từ log của framework bạn dùng. |
| `calibrate.py` | Chỉ dùng khi cần chốt ngưỡng. Script cần `day.curves` và `night.curves` trong `eval_val.json`, gồm `conf`, `precision` và `recall` theo cùng dãy ngưỡng. |
| `verify.py` | kiểm REPORT, log và số đo của từng run, ≥ 3 cấu hình kỹ thuật, ≥ 2 seed ghép cặp và bằng chứng test |

Ví dụ `eval_val.json` cho bài đo accuracy

```json
{"day": {"acc": 0.91}, "night": {"acc": 0.74}}
```

Nếu dùng `compare.py`, ví dụ với `base` và `mix` đã chạy trên cùng ít nhất hai seed, chạy cả hai lệnh sau.

```bash
python tools/compare.py --a "runs/base_s*" --b "runs/mix_s*" --metric day.acc
python tools/compare.py --a "runs/base_s*" --b "runs/mix_s*" --metric night.acc
```

Nếu tự tính, ghi hiệu từng cặp seed và khoảng tin cậy cho cả hai điều kiện trong REPORT.

Điều kiện khó không phải đêm? Viết rõ trong REPORT mục 1 bạn chọn điều kiện gì, vì sao nó quan trọng với người
dùng, và val/test của điều kiện đó lấy từ đâu.

## Đường đi: năm bước

Các lệnh dưới đây dùng `construction-ppe`. Nếu dùng dữ liệu phát hiện vật thể YOLO từ N18, xem [cách đổi đường dẫn](#dùng-dữ-liệu-n18).

```bash
python -m pip install -r requirements.txt             # Python 3.10–3.13, trong môi trường ảo

# 0 · chạy thử 1 phút, chỉ để biết máy chạy được
python tools/prepare_data.py --source coco8
python tools/train.py --name smoke data=data/coco8/data.yaml epochs=3 imgsz=320

# 1 · baseline: dữ liệu sạch, "đêm", train, đo ngày + đêm (ví dụ với dataset mặc định; thay bằng của bạn)
python tools/prepare_data.py --source construction-ppe
python tools/make_night.py --data data/construction-ppe/data.yaml --preview
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --night-preview

# 2 · chẩn đoán
python tools/plots.py runs/base_s0

# 3 · thử ba kỹ thuật, mỗi lần một thay đổi và giữ seed 0
python tools/make_night.py --data data/construction-ppe/data.yaml --train-mix 0.5
python tools/train.py --name mix_s0 data=data/construction-ppe/data_mix.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/train.py --name hsv_s0 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002 hsv_v=0.7
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=0 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/mix_s0 --data data/construction-ppe/data.yaml
python tools/evaluate.py runs/hsv_s0 --data data/construction-ppe/data.yaml
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml

# 4 · chọn theo val và chạy seed thứ hai cho baseline và kỹ thuật đã chọn
# Ví dụ nếu chọn WSD. Giữ nguyên cấu hình ở trên, chỉ đổi seed.
python tools/train.py --name base_s1 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=1 optimizer=AdamW lr0=0.002
python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 data=data/construction-ppe/data.yaml epochs=30 imgsz=640 seed=1 optimizer=AdamW lr0=0.002
python tools/evaluate.py runs/base_s1 --data data/construction-ppe/data.yaml
python tools/evaluate.py runs/wsd_s1 --data data/construction-ppe/data.yaml
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*"
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric day.map50_95
python tools/calibrate.py runs/wsd_s0 --rule recall --target 0.45
python tools/evaluate.py runs/wsd_s0 --data data/construction-ppe/data.yaml --split test --final
python verify.py
```

Xem ảnh dự đoán và nhãn của **val đêm** trong `runs/_val/base_s0_val_night/`. Đưa 2–3 ví dụ vào REPORT. Nếu dùng ảnh thật, chỉ chọn ảnh được phép công khai.

[Notebook Colab](notebooks/n20_colab.ipynb) có ô lưu `runs/` vào Drive và xuất ZIP. Nếu viết báo cáo trên máy, dùng tùy chọn xuất mặc định để lấy `runs/` và giữ báo cáo đang viết. Nếu viết trên Colab, xem cách lấy `REPORT-colab.md` trong [hướng dẫn nộp](SUBMISSION.md#kiểm-và-gửi).

Hai lệnh so sánh lưu thành hai tệp `compare_*.json`. Lệnh test đọc ngưỡng từ `threshold.json` để tính precision và recall. mAP vẫn dùng toàn bộ thứ hạng dự đoán.

### Dùng dữ liệu N18

Ví dụ này chỉ dành cho **dữ liệu phát hiện vật thể định dạng YOLO có nhãn bounding box**. Nếu bài N18 của bạn là phân loại ảnh, xem mục [Dùng model và dữ liệu của riêng bạn](#dùng-model-và-dữ-liệu-của-riêng-bạn) để làm theo framework bạn chọn.

Thay hai lệnh chuẩn bị dữ liệu và tạo ảnh đêm ở bước 1 bằng lệnh dưới đây. Đổi `path/to/n18/data.yaml` thành đường dẫn YAML của bạn và kiểm tra đã có tập test độc lập trước khi chọn kỹ thuật.

```bash
python tools/prepare_data.py --source "path/to/n18/data.yaml" --keep-splits --name n18
python tools/make_night.py --data data/n18/data.yaml --preview
```

Lệnh đầu tạo `data/n18/data.yaml`. Trong các lệnh train và đánh giá ở những bước sau, đổi `data/construction-ppe/` thành `data/n18/`. Dùng `data/n18/data.yaml` cho baseline, HSV, WSD và mọi phép đánh giá. Với run trộn ảnh đêm, thêm `--train-mix 0.5` ở bước 3 để tạo `data/n18/data_mix.yaml`, rồi dùng YAML đó để train run `mix`.

Nếu ảnh đến từ video hay phiên chụp, thêm `--group '^(.+?)_f\d+$'` và chỉnh regex theo tên file. Lệnh báo lỗi nếu cùng mã nguồn xuất hiện ở nhiều split. Nếu đổi dữ liệu hoặc tham số, dùng tên dataset và cấu hình mới để giữ log cũ. Nếu dùng ảnh đêm thật, tạo `data_night.yaml` cạnh YAML ngày trước khi chạy `make_night.py`. Lệnh `--train-mix` giữ nguyên tập đo khó.

## Menu kỹ thuật

Chọn ≥ 3. Cột "để kiểm giả thuyết" là lý do bạn viết trong REPORT; đừng chọn vì tên nghe hay.

| Nhóm | Kỹ thuật | Lệnh (với `tools/train.py`) | Để kiểm giả thuyết |
|---|---|---|---|
| Dữ liệu | **Trộn ảnh đêm vào train** | `make_night.py --train-mix 0.5`, rồi `data=.../data_mix.yaml` | model chưa từng thấy ảnh tối |
| Dữ liệu | **Augmentation độ sáng / màu** | `hsv_v=0.7 hsv_s=0.9` | biến thiên ánh sáng trong train quá hẹp |
| Dữ liệu | Tắt augmentation sai luật | `fliplr=0` (khi có chữ, biển chỉ hướng) | augmentation đang dạy nhãn sai |
| Điểm xuất phát | **Model lớn hơn / pretrained khác** | `model=yolo26s.pt` | n quá nhỏ (underfit) |
| Điểm xuất phát | **LP-FT**: đóng băng backbone rồi mở | `--lpft 10 --freeze-layers 10` | fine-tune toàn bộ làm hỏng đặc trưng pretrained |
| Lịch học | **Lịch LR: cosine, WSD, constant** | `--schedule wsd --decay 0.2` | lịch linear decay quá sớm hoặc quá muộn |
| Lịch học | **LR thật sự** (`optimizer=auto` bỏ qua `lr0`!) | `optimizer=AdamW lr0=0.002` | LR tự chọn không hợp dữ liệu nhỏ |
| Lịch học | Epoch, warmup, `close_mosaic` | `epochs=60 warmup_epochs=1 close_mosaic=5` | chưa hội tụ / mosaic tắt quá muộn |
| Regularization | Weight decay, dropout, label smoothing | `weight_decay=0.001` | overfit (val loss tăng) |
| Tune | **Tìm LR trong ngân sách** | 4–6 giá trị `lr0`, 1 seed, ít epoch, rồi chạy lại người thắng | LR mặc định không tối ưu |
| Độ phân giải | `imgsz` lớn hơn / nhỏ hơn | `imgsz=800` | vật nhỏ ban đêm bị mất chi tiết |
| Tốc độ | AMP, `batch`, `cache=ram`, `workers` | `batch=32 cache=ram` | để chạy được nhiều thí nghiệm hơn trong cùng giờ GPU |
| Ra robot (tuỳ chọn) | Export ONNX / INT8, đo ms/ảnh | `yolo export model=... format=onnx` | nhanh hơn có làm tụt recall đêm? |

![Bốn lịch LR mà tools/train.py hỗ trợ, cùng warmup 3 epoch](assets/lr-schedules.svg)

## Ba điều quyết định điểm

**1. `coco128` là bẫy.** File `coco128.yaml` dùng **cùng 128 ảnh** cho train và val, và cả 128 ảnh nằm trong COCO
train2017, đúng dữ liệu `yolo26*.pt` đã học. Điểm val trên đó đo trí nhớ, không đo khả năng tổng quát. Dùng coco8
chỉ để chạy thử; đo trên dữ liệu N18 của bạn hoặc `construction-ppe`.

**2. Đêm giả không phải đêm thật.** Nếu bạn train trên ảnh do `make_night.py` sinh ra rồi đo cũng trên ảnh nó sinh
ra, một phần cải thiện chỉ là "học thuộc bộ lọc". Nói rõ điều này trong mục *Hạn chế*. Có ảnh đêm thật, dù 20 ảnh,
đo trên đó.

![Trên: ảnh ngày. Dưới: cùng ảnh qua make_night.py. Nhãn giữ nguyên.](assets/night-preview.jpg)

**3. Một run thắng chưa phải bằng chứng.** Đổi seed là số đổi. So sánh **ghép cặp** (cùng seed cho baseline và kỹ
thuật), báo cáo hiệu từng cặp và khoảng tin cậy. Với 2 seed thì p nhỏ nhất có thể là 0.5: bạn chỉ thấy được *hướng*
và *độ dao động*, chưa "chứng minh" được gì. Viết đúng như vậy là đủ điểm.

## Một ví dụ thật: chạy trên MacBook M4

Baseline và "trộn ảnh đêm 50%" trên `construction-ppe`, `yolo26n`, 12 epoch, `imgsz=416`, AdamW lr 0.002, 2 seed.
Đây là ví dụ để bạn biết đầu ra trông thế nào, **không phải đáp án**: chỉ 12 epoch và đêm là đêm giả.

| Run | Ngày mAP50-95 | Đêm mAP50-95 | Chênh ngày − đêm | Phút |
|---|---:|---:|---:|---:|
| base_s0 | 0.378 | 0.256 | 0.122 | 4.9 |
| base_s1 | 0.388 | 0.272 | 0.116 | 5.1 |
| mix_s0 | 0.402 | 0.339 | 0.063 | 7.8 |
| mix_s1 | 0.403 | 0.336 | 0.067 | 6.4 |

`compare.py` (đêm): hiệu +0.083 và +0.065, trung bình **+0.074**; ngày cũng +0.019. Đọc đúng mức: hai seed cùng
hướng, p nhỏ nhất có thể là 0.5, đêm là đêm giả cùng bộ lọc với train. Và một **cái bẫy thật**: `data_mix.yaml` có
900 ảnh train thay vì 600, nên mỗi epoch có nhiều bước hơn 1.5×. Phần ngày tăng có thể chỉ nhờ train lâu hơn.
Muốn tách hai hiệu ứng: thêm một run baseline với `epochs=18` (cùng số bước).

Ngưỡng (`calibrate.py`, F1): chọn trên val ngày là 0.29 → recall đêm 0.35; chọn trên val đêm là 0.16 → recall đêm
0.41. Đường LR trong hình trái: đỉnh 0.00165 chứ không phải `lr0=0.002`, vì lịch linear đã giảm trong lúc warmup.

| Đường cong train (seed 0) | mAP ngày vs đêm, từng run |
|---|---|
| ![](assets/demo-curves.png) | ![](assets/demo-day-night.png) |

| Trong hướng dẫn: kéo ngưỡng trên số thật của demo | Trong hướng dẫn: vì sao cần seed ghép cặp |
|---|---|
| [![](assets/guide-thresh.jpg)](guide/index.html#thresh) | [![](assets/guide-seeds.jpg)](guide/index.html#seeds) |

## Ngân sách thời gian

Một epoch trên 600 ảnh, `yolo26n`: khoảng **0.4 phút ở `imgsz=416` và 0.6–0.9 phút ở 640 trên MacBook M4** (đo 2026-12-03, gồm cả val). Colab T4: đo
lần đầu rồi tự lập kế hoạch; trang *Ngân sách GPU* trong hướng dẫn tính giúp. `model.tune()` mặc định chạy
**300 lần train**; đừng bấm nó trên Colab.

| Mốc (4 giờ chiều) | Gợi ý |
|---|---|
| 0:00 | chạy thử coco8, chọn dữ liệu, tạo "đêm" |
| 0:20 | baseline seed 0, đọc đường cong, viết giả thuyết |
| 0:50 | kỹ thuật 1, 2, 3 (seed 0); trong lúc chờ, viết REPORT mục 1–3 |
| 2:30 | seed 1 cho baseline và kỹ thuật tốt nhất; `compare.py`; chọn ngưỡng trên val đêm |
| 3:20 | test **một lần**; ảnh lỗi; hoàn thiện REPORT; `verify.py` |

## Vài luật nhỏ

- **Chốt trên val.** Chọn epoch, ngưỡng, kỹ thuật và seed trước khi chạy test. `evaluate.py --split test --final`
  đọc ngưỡng val đêm từ `threshold.json` và tính precision/recall ở ngưỡng đó. mAP vẫn dùng thứ hạng dự đoán.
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
Chọn đúng Level và Day 20, ghi **Track 4 · Ca đêm của bạn** trong phần góp ý để tránh nhầm với lab Day 20 khác.
Nếu form chưa có mục L4 Day 20, gửi góp ý qua kênh lớp do Coach thông báo.
