"""Evaluate one trained run on val (or, once, on test), with the same code for every run.

    python tools/evaluate.py runs/base_s0 --data data/coco128/data.yaml
    python tools/evaluate.py runs/base_s0 --data data/coco128/data.yaml --split test --final
    python tools/evaluate.py runs/base_s0/weights/best_openvino_model --data ... --tag int8   # an exported model

Default split is val. Use --split test only once, for the model you have already chosen; the script refuses
--split test without --final, and records every test evaluation (time, run, threshold) in runs/TEST_LOG.txt.

Writes runs/<run>/eval_<split>[_<tag>].json with map50_95, map50, precision/recall and, on val, the
precision/recall/F1 curves against confidence (100 points), which tools/calibrate.py uses to choose a threshold.
On val, precision/recall are at max-F1. On final test they are read at the threshold chosen on val
(runs/<run>/threshold.json from tools/calibrate.py, or --threshold if you fixed it on val another way);
mAP still uses the full ranked predictions.
--reuse checks the weights and the contents of the evaluation images and labels before using saved numbers.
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
    # Ultralytics reports a row per class with ground truth, even if recall is zero: keep every row.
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
            "curves": {"conf": conf[points].round(3).tolist(),
                       "precision": pc[points].round(4).tolist(), "recall": rc[points].round(4).tolist(),
                       "f1": f1[points].round(4).tolist()}}


def chosen_threshold(path: Path) -> float | None:
    """Threshold chosen on val by tools/calibrate.py (threshold.json: {"chosen": {"conf": ...}})."""
    saved = read_json(path)
    chosen = saved.get("chosen") if isinstance(saved, dict) else None
    value = chosen.get("conf") if isinstance(chosen, dict) else None
    return None if value is None else float(value)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="runs/<name> (uses weights/best.pt), a .pt file, or an exported model (dir/file)")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. int8 -> eval_val_int8.json")
    ap.add_argument("--data", required=True, help="data.yaml with train/val/test splits (from tools/prepare_data.py)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, help="confidence threshold already chosen on val")
    ap.add_argument("--reuse", action="store_true", help="reuse saved results only when the evaluation inputs match")
    a = ap.parse_args()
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
    data = Path(a.data).resolve()
    if not data.is_file():
        raise SystemExit(f"missing {data}")
    cfg = load_yaml(data)
    if not cfg or not cfg.get(a.split):
        raise SystemExit(f"{data} chưa khai báo tập {a.split}.")

    threshold = a.threshold
    threshold_path = out_dir / "threshold.json"
    if a.split == "test":
        if threshold_path.is_file():
            chosen = chosen_threshold(threshold_path)
            if chosen is None:
                raise SystemExit(f"Không thấy ngưỡng đã chọn trên val trong {threshold_path}.")
            if threshold is not None and threshold != chosen:
                ap.error("--threshold khác ngưỡng đã chốt trên val trong threshold.json.")
            threshold = chosen
        elif threshold is None:
            raise SystemExit("Chọn ngưỡng trên val bằng calibrate.py trước, hoặc truyền --threshold đã chốt.")
    if threshold is not None and not 0.001 <= threshold <= 1:
        raise SystemExit("--threshold phải từ 0.001 đến 1.")

    output = out_dir / f"eval_{a.split}{'_' + a.tag if a.tag else ''}.json"
    device = a.device or default_device()
    inputs = {
        "weights_sha256": file_digest(w) if w.is_file() else None,
        "split_sha256": split_digest(data, a.split),
        "threshold": threshold,
        "imgsz_override": a.imgsz,
        "device": str(device),
    }
    if output.is_file() and (a.reuse or a.split == "test"):
        saved = read_json(output) if a.reuse else {}
        if (a.reuse and inputs["weights_sha256"] and saved.get("run") == out_dir.name
                and saved.get("split") == a.split and saved.get("inputs") == inputs):
            print(f"Dùng lại số đo đã lưu ở {output}.")
            return
        if a.split == "test":
            ap.error(f"đã có {output}. Giữ kết quả test và kiểm tra checkpoint, dữ liệu và ngưỡng đã chốt.")
        ap.error(f"{output} có thiết lập khác. Để đo lại val, chạy lệnh riêng và bỏ --reuse.")

    model = YOLO(str(w))
    ckpt = getattr(model, "ckpt", None) or {}
    if not isinstance(ckpt, dict):
        ckpt = {}
    imgsz = a.imgsz or int((ckpt.get("train_args") or {}).get("imgsz", 640))  # evaluate at the training size
    res = {"run": out_dir.name, "weights": str(w), "split": a.split, "imgsz": imgsz,
           "env": env_info(), "inputs": inputs}
    if threshold is not None:
        res["threshold"] = threshold
        print(f"P/R tại ngưỡng đã khóa {threshold:.4f}. mAP đo trên toàn bộ thứ hạng dự đoán.")

    if a.split == "test":
        RUNS.mkdir(parents=True, exist_ok=True)
        with (RUNS / "TEST_LOG.txt").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{out_dir.name}\tthreshold={threshold}\n")

    # Keep the prediction floor low for AP. Read P/R from the curve at the fixed point.
    m = model.val(data=str(data), split=a.split, imgsz=imgsz, device=device, conf=0.001,
                  plots=False, verbose=False, project=str(RUNS / "_val"), name=f"{out_dir.name}_{a.split}",
                  exist_ok=True)
    metrics = metrics_dict(m, threshold)
    if a.split == "test":
        del metrics["curves"]
    res.update(metrics)
    print(f"{a.split}: mAP50-95 {res['map50_95']:.3f}  mAP50 {res['map50']:.3f}  "
          f"P {res['precision']:.3f}  R {res['recall']:.3f}")
    write_json(res, output)
    if a.split == "test":
        n = len((RUNS / "TEST_LOG.txt").read_text(encoding="utf-8").splitlines())
        if n > 1:
            print(f"NOTE: test has now been evaluated {n} times (runs/TEST_LOG.txt). Report that number honestly.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
