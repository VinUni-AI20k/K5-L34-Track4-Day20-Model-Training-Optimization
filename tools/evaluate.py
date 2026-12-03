"""Evaluate one trained run on day and night, with the same code for every run.

    python tools/evaluate.py runs/base_s0 --data data/coco128/data.yaml
    python tools/evaluate.py runs/base_s0 --data data/coco128/data.yaml --split test --final
    python tools/evaluate.py runs/base_s0/weights/best_openvino_model --data ... --tag int8   # an exported model

Default split is val. Use --split test only once, for the model you have already chosen; the script refuses
--split test without --final, and records every test evaluation in runs/TEST_LOG.txt.

Writes runs/<run>/eval_<split>[_<tag>].json with, for day and night:
  map50_95, map50 and precision/recall. Only val includes confidence curves for tools/calibrate.py.
Precision/recall use the fixed threshold on final test. mAP still uses the full ranked predictions.
By default final test uses the threshold chosen on hard val in the run's threshold.json;
pass --threshold if you fixed an operating point on val without using calibrate.py.
--reuse checks the contents of the evaluation images and labels before using saved numbers.
--night-preview saves predictions and labels from hard val for the diagnostic report.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import time
from pathlib import Path

import numpy as np

from common import RUNS, default_device, env_info, file_digest, load_yaml, read_json, write_json


def split_digest(yaml_path: Path, split: str) -> str:
    """Hash the manifest and each image and YOLO label used for this split."""
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths

    sources = check_det_dataset(yaml_path, split=split)[split]
    paths = []
    for source in sources if isinstance(sources, list) else [sources]:
        path = Path(source)
        if path.is_dir():
            paths.extend(glob.iglob(str(Path(glob.escape(path)) / "**" / "*.*"), recursive=True))
        elif path.suffix[1:].lower() in IMG_FORMATS:
            paths.append(str(path))
        else:
            for line in path.read_text(encoding="utf-8").strip().splitlines():
                paths.append(str(path.parent / line[2:]) if line.startswith("./") else line)
    images = sorted(path.replace("/", os.sep) for path in paths if path.rpartition(".")[-1].lower() in IMG_FORMATS)
    if not images:
        raise ValueError(f"{yaml_path}: tập {split} không có ảnh để đánh giá.")

    digest = hashlib.sha256(file_digest(yaml_path).encode("ascii"))
    for image, label in zip(images, img2label_paths(images)):
        for path in (Path(image), Path(label)):
            checksum = file_digest(path) if path.is_file() else "-"
            digest.update(os.fsencode(path))
            digest.update(b"\0")
            digest.update(checksum.encode("ascii"))
            digest.update(b"\0")
    return digest.hexdigest()


def metrics_dict(m, threshold: float | None = None) -> dict:
    b = m.box
    # Ultralytics reports a row per class with ground truth, even if recall is zero.
    pc_rows, rc_rows = np.asarray(b.p_curve), np.asarray(b.r_curve)
    conf = np.asarray(getattr(b, "px", []))
    if len(pc_rows):
        pc, rc = pc_rows.mean(0), rc_rows.mean(0)
        if len(conf) != len(pc):
            conf = np.linspace(0, 1, len(pc))
    else:
        conf = np.linspace(0, 1, 1000)
        pc = rc = np.zeros_like(conf)
    f1 = 2 * pc * rc / (pc + rc + 1e-16)
    precision = float(np.interp(threshold, conf, pc)) if threshold is not None else float(b.mp)
    recall = float(np.interp(threshold, conf, rc)) if threshold is not None else float(b.mr)
    points = np.unique(np.r_[np.arange(0, len(conf), 10), len(conf) - 1])
    return {"map50_95": float(b.map), "map50": float(b.map50), "precision": precision, "recall": recall,
            "n_classes_seen": len(pc_rows),
            "curves": {"conf": conf[points].round(4).tolist(),
                       "precision": pc[points].round(4).tolist(), "recall": rc[points].round(4).tolist(),
                       "f1": f1[points].round(4).tolist()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="runs/<name> (uses weights/best.pt), a .pt file, or an exported model (dir/file)")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. int8 -> eval_val_int8.json")
    ap.add_argument("--data", required=True, help="DAY data.yaml; the night yaml next to it is found automatically")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, help="confidence threshold already chosen on val")
    ap.add_argument("--reuse", action="store_true", help="reuse saved results only when the evaluation inputs match")
    ap.add_argument("--night-preview", action="store_true", help="write prediction and label images from hard val")
    a = ap.parse_args()
    if a.night_preview and a.split != "val":
        ap.error("--night-preview chỉ dùng cho val.")
    if a.split == "test" and not a.final:
        raise SystemExit("test is for the final model only: add --final (it will be logged in runs/TEST_LOG.txt)")

    from ultralytics import YOLO

    run = Path(a.run)
    if (run / "weights" / "best.pt").exists():
        w, out_dir = run / "weights" / "best.pt", run
    elif run.exists():
        w = run  # a .pt or an exported model (onnx file, openvino dir, ...)
        out_dir = run.parent.parent if run.parent.name == "weights" else run.parent
    else:
        raise SystemExit(f"not found: {run}")
    day = Path(a.data).resolve()
    night = day.parent / "data_night.yaml"
    for y in (day, night):
        if not y.is_file():
            raise SystemExit(f"thiếu {y}. Chuẩn bị đủ YAML cho điều kiện thường và khó.")
        cfg = load_yaml(y)
        if not cfg or not cfg.get(a.split):
            raise SystemExit(f"{y} chưa khai báo tập {a.split}.")

    threshold = a.threshold
    threshold_path = out_dir / "threshold.json"
    if a.split == "test":
        if threshold_path.is_file():
            saved = read_json(threshold_path)
            chosen = saved.get("chosen_on_night", {}).get("threshold")
            if chosen is None:
                raise SystemExit(f"Không thấy ngưỡng val khó trong {threshold_path}.")
            chosen = float(chosen)
            if threshold is not None and threshold != chosen:
                ap.error("--threshold khác ngưỡng đã chốt trên val trong threshold.json.")
            threshold = chosen
        elif threshold is None:
            raise SystemExit("Chọn ngưỡng trên val khó bằng calibrate.py trước, hoặc truyền --threshold đã chốt.")
    if threshold is not None and not 0.001 <= threshold <= 1:
        raise SystemExit("--threshold phải từ 0.001 đến 1.")

    output = out_dir / f"eval_{a.split}{'_' + a.tag if a.tag else ''}.json"
    device = a.device or default_device()
    inputs = {
        "weights_sha256": file_digest(w) if w.is_file() else None,
        "day_split_sha256": split_digest(day, a.split),
        "night_split_sha256": split_digest(night, a.split),
        "threshold": threshold,
        "imgsz_override": a.imgsz,
        "device": str(device),
        "night_preview": a.night_preview,
    }
    preview_dir = RUNS / "_val" / f"{out_dir.name}_val_night"
    if output.is_file() and (a.reuse or a.split == "test"):
        saved = read_json(output) if a.reuse else {}
        preview_exists = not a.night_preview or any(preview_dir.glob("val_batch*_pred.jpg"))
        if (a.reuse and inputs["weights_sha256"] and saved.get("run") == out_dir.name
                and saved.get("split") == a.split and saved.get("inputs") == inputs and preview_exists):
            print(f"Dùng lại số đo đã lưu ở {output}.")
            return
        if a.split == "test":
            ap.error(f"đã có {output}. Giữ kết quả test và kiểm tra checkpoint, dữ liệu và ngưỡng đã chốt.")
        ap.error(f"{output} có thiết lập khác hoặc thiếu ảnh xem trước. "
                 "Để đo lại val, chạy lệnh riêng và bỏ --reuse.")

    model = YOLO(str(w))
    ckpt = getattr(model, "ckpt", None) or {}
    if not isinstance(ckpt, dict):
        ckpt = {}
    imgsz = a.imgsz or int((ckpt.get("train_args") or {}).get("imgsz", 640))
    res = {"run": out_dir.name, "weights": str(w), "split": a.split, "imgsz": imgsz,
           "env": env_info(), "inputs": inputs}
    if threshold is not None:
        res["threshold"] = threshold
        print(f"P/R tại ngưỡng đã khóa {threshold:.4f}. mAP đo trên toàn bộ thứ hạng dự đoán.")

    if a.split == "test":
        RUNS.mkdir(parents=True, exist_ok=True)
        with (RUNS / "TEST_LOG.txt").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{out_dir.name}\tthreshold={threshold}\n")

    for tag, y in (("day", day), ("night", night)):
        # Keep the prediction floor low for AP. Read P/R from the curve at the fixed point.
        m = model.val(data=str(y), split=a.split, imgsz=imgsz, device=device,
                      conf=0.001, plots=a.night_preview and tag == "night", verbose=False,
                      project=str(RUNS / "_val"), name=f"{out_dir.name}_{a.split}_{tag}", exist_ok=True)
        res[tag] = metrics_dict(m, threshold)
        if a.split == "test":
            del res[tag]["curves"]
        print(f"{tag:5s} {a.split}: mAP50-95 {res[tag]['map50_95']:.3f}  mAP50 {res[tag]['map50']:.3f}  "
              f"P {res[tag]['precision']:.3f}  R {res[tag]['recall']:.3f}")
    if "day" in res and "night" in res:
        res["night_drop_map50_95"] = round(res["day"]["map50_95"] - res["night"]["map50_95"], 4)
        print(f"night drop (mAP50-95): {res['night_drop_map50_95']:+.3f}")
    write_json(res, output)
    if a.night_preview:
        print(f"Ảnh dự đoán và nhãn trên val khó: {preview_dir}")
    if a.split == "test":
        n = len((RUNS / "TEST_LOG.txt").read_text(encoding="utf-8").splitlines())
        if n > 1:
            print(f"NOTE: test has now been evaluated {n} times (runs/TEST_LOG.txt). Report that number honestly.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
