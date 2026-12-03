"""Evaluate one trained run on val (or, once, on test), with the same code for every run.

    python tools/evaluate.py runs/base_s0 --data data/coco128/data.yaml
    python tools/evaluate.py runs/base_s0 --data data/coco128/data.yaml --split test --final
    python tools/evaluate.py runs/base_s0/weights/best_openvino_model --data ... --tag int8   # an exported model

Default split is val. Use --split test only once, for the model you have already chosen; the script refuses
--split test without --final, and records every test evaluation in runs/TEST_LOG.txt.

Writes runs/<run>/eval_<split>[_<tag>].json with map50_95, map50, precision/recall at max-F1, and the
precision/recall/F1 curves against confidence (100 points), which tools/calibrate.py uses to choose a threshold.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import RUNS, default_device, env_info, write_json


def metrics_dict(m) -> dict:
    b = m.box
    present = [i for i in range(len(b.p_curve)) if np.asarray(b.r_curve[i]).max() > 0] if len(b.p_curve) else []
    pc = np.asarray(b.p_curve)[present].mean(0) if present else np.zeros(1000)
    rc = np.asarray(b.r_curve)[present].mean(0) if present else np.zeros(1000)
    f1 = 2 * pc * rc / (pc + rc + 1e-16)
    return {"map50_95": float(b.map), "map50": float(b.map50), "precision": float(b.mp), "recall": float(b.mr),
            "n_classes_seen": len(present),
            "curves": {"conf": np.linspace(0, 1, 1000)[::10].round(3).tolist(),
                       "precision": pc[::10].round(4).tolist(), "recall": rc[::10].round(4).tolist(),
                       "f1": f1[::10].round(4).tolist()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="runs/<name> (uses weights/best.pt), a .pt file, or an exported model (dir/file)")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. int8 -> eval_val_int8.json")
    ap.add_argument("--data", required=True, help="data.yaml with train/val/test splits (from tools/prepare_data.py)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default=None)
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
    if not data.exists():
        raise SystemExit(f"missing {data}")
    model = YOLO(str(w))
    ckpt = getattr(model, "ckpt", None) or {}
    if not isinstance(ckpt, dict):
        ckpt = {}
    imgsz = a.imgsz or int((ckpt.get("train_args") or {}).get("imgsz", 640))  # evaluate at the training size
    m = model.val(data=str(data), split=a.split, imgsz=imgsz, device=a.device or default_device(),
                  plots=False, verbose=False, project=str(RUNS / "_val"), name=out_dir.name, exist_ok=True)
    res = {"weights": str(w), "split": a.split, "imgsz": imgsz, "env": env_info(), **metrics_dict(m)}
    print(f"{a.split}: mAP50-95 {res['map50_95']:.3f}  mAP50 {res['map50']:.3f}  "
          f"P {res['precision']:.3f}  R {res['recall']:.3f}")
    write_json(res, out_dir / f"eval_{a.split}{'_' + a.tag if a.tag else ''}.json")
    if a.split == "test":
        with open(RUNS / "TEST_LOG.txt", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {w}\n")
        n = sum(1 for _ in open(RUNS / "TEST_LOG.txt"))
        if n > 1:
            print(f"NOTE: test has now been evaluated {n} times (runs/TEST_LOG.txt). Report that number honestly.")


if __name__ == "__main__":
    main()
