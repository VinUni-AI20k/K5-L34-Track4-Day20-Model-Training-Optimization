"""Train with Ultralytics, plus the techniques the plain `yolo train` command does not expose.

    python tools/train.py --name base_s0 data=data/coco128/data.yaml model=yolo26n.pt epochs=30 imgsz=416 seed=0
    python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=... epochs=30 seed=0
    python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 data=... epochs=30 seed=0

Any `key=value` is passed straight to `YOLO(model).train(...)`: lr0, optimizer, batch, imgsz, fliplr, mosaic,
hsv_v, freeze, cos_lr, warmup_epochs, patience, ... (see the Ultralytics train docs for your pinned version).

Extra techniques:
  --schedule linear|cosine|wsd|constant   LR shape after warmup (linear = Ultralytics default)
  --decay F                               WSD: last fraction of epochs spent decaying (default 0.2)
  --lpft N                                LP-FT: first N epochs with the first --freeze-layers frozen,
                                          then unfreeze everything and continue with lr0 x --ft-lr-mult
Writes runs/<name>/ (Ultralytics output) and runs/<name>/run.json (what you ran, versions, git hash).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
import types

from common import RUNS, default_device, env_info, file_digest, read_json, split_digest, write_json


def parse_kv(items: list[str]) -> dict:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"expected key=value, got {it!r}")
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        else:
            if v in ("True", "False", "true", "false"):
                v = v.lower() == "true"
            elif v in ("None", "none", "null"):
                v = None
        out[k] = v
    return out


def lr_shape(kind: str, epochs: int, lrf: float, decay: float):
    """Multiplier of lr0 per epoch (warmup is applied on top by Ultralytics during the first warmup_epochs)."""
    if kind == "constant":
        return lambda x: 1.0
    if kind == "cosine":
        return lambda x: lrf + (1 - lrf) * 0.5 * (1 + math.cos(math.pi * x / epochs))
    if kind == "wsd":
        start = epochs * (1 - decay)

        def f(x):
            if x < start:
                return 1.0
            p = min((x - start) / max(epochs - start, 1e-9), 1.0)
            return lrf + (1 - lrf) * (1 - math.sqrt(p))  # "1-sqrt" cooldown
        return f
    return lambda x: max(1 - x / epochs, 0) * (1.0 - lrf) + lrf  # Ultralytics default (linear)


def install_schedule(model, kind: str, decay: float):
    """Replace the trainer's LR schedule. Hooked before the optimizer is built, so every rebuild uses it too."""
    if kind == "linear":
        return

    def on_start(trainer):
        def _setup_scheduler(self):
            import torch
            self.lf = lr_shape(kind, self.epochs, self.args.lrf, decay)
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)
        trainer._setup_scheduler = types.MethodType(_setup_scheduler, trainer)

    model.add_callback("on_pretrain_routine_start", on_start)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name, e.g. base_s0 (end with _s<seed> to pair runs)")
    ap.add_argument("--reuse", action="store_true", help="reuse an existing complete run with matching settings")
    ap.add_argument("--schedule", default="linear", choices=["linear", "cosine", "wsd", "constant"])
    ap.add_argument("--decay", type=float, default=0.2, help="WSD decay fraction")
    ap.add_argument("--lpft", type=int, default=0, help="LP-FT: epochs of stage 1 (frozen backbone)")
    ap.add_argument("--freeze-layers", type=int, default=10, help="layers frozen in LP-FT stage 1")
    ap.add_argument("--ft-lr-mult", type=float, default=0.1, help="LP-FT stage 2 lr0 multiplier")
    ap.add_argument("kv", nargs="*", help="Ultralytics train arguments as key=value")
    a = ap.parse_args()

    kv = parse_kv(a.kv)
    kv.setdefault("model", "yolo26n.pt")
    kv.setdefault("device", default_device())
    kv.setdefault("plots", True)
    model_path = kv.pop("model")
    data = kv.get("data")
    data_file = Path(data) if isinstance(data, str) else None
    if data_file is not None and data_file.is_file():
        try:
            # The best checkpoint depends on both the training data and validation scores.
            data_splits = {split: split_digest(data_file.resolve(), split) for split in ("train", "val")}
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    else:
        data_splits = None
    record = {"name": a.name, "model": model_path, "schedule": a.schedule, "decay": a.decay,
              "lpft": a.lpft, "args": dict(kv),
              "data_sha256": file_digest(data_file) if data_splits else None,
              "data_splits_sha256": data_splits}
    if a.lpft:
        record.update(freeze_layers=a.freeze_layers, ft_lr_mult=a.ft_lr_mult)

    directory = RUNS / a.name
    run_json = directory / "run.json"
    if directory.exists() or directory.is_symlink():
        if a.reuse and data_splits and all(path.is_file() for path in (
            run_json, directory / "weights" / "best.pt", directory / "results.csv"
        )):
            try:
                saved = read_json(run_json)
            except (OSError, ValueError):
                ap.error(f"không đọc được {run_json}. Giữ log cũ và dùng --name mới.")
            if isinstance(saved, dict) and all(key in saved and saved[key] == value for key, value in record.items()):
                print(f"Dùng lại run đã hoàn tất ở {directory}.")
                return
        ap.error(f"{directory} đã tồn tại. Chỉ dùng lại run đã hoàn tất với cùng dữ liệu và cấu hình. Giữ log cũ và dùng --name mới.")
    if a.lpft and (RUNS / (a.name + "_stage1")).exists():
        ap.error("đã có log giai đoạn 1 của LP-FT. Giữ log cũ và dùng --name mới.")

    from ultralytics import YOLO

    common = dict(project=str(RUNS), exist_ok=True)
    t0 = time.time()
    record["env"] = env_info()
    if a.lpft:
        total = int(kv.get("epochs", 100))
        if kv.get("optimizer", "auto") == "auto":
            kv["optimizer"] = "AdamW"  # 'auto' would silently ignore lr0 (see README: "auto ignores lr0")
            kv.setdefault("lr0", 0.002)
        lr0 = float(kv.get("lr0", 0.002))
        s1 = dict(kv, epochs=a.lpft, freeze=a.freeze_layers)
        m = YOLO(model_path)
        install_schedule(m, a.schedule, a.decay)
        m.train(name=a.name + "_stage1", **s1, **common)
        best1 = RUNS / (a.name + "_stage1") / "weights" / "best.pt"
        s2 = dict(kv, epochs=max(total - a.lpft, 1), lr0=lr0 * a.ft_lr_mult, freeze=None, warmup_epochs=0)
        m2 = YOLO(str(best1))
        install_schedule(m2, a.schedule, a.decay)
        m2.train(name=a.name, **s2, **common)
        record["stages"] = {"stage1": s1, "stage2": s2}
    else:
        m = YOLO(model_path)
        install_schedule(m, a.schedule, a.decay)
        m.train(name=a.name, **kv, **common)

    record["minutes"] = round((time.time() - t0) / 60, 2)
    write_json(record, RUNS / a.name / "run.json")
    print(f"done in {record['minutes']} min -> {RUNS / a.name}")


if __name__ == "__main__":
    main()
