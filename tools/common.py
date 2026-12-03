"""Shared helpers for the N20 lab tools: dataset yaml I/O, run metadata, small math."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import yaml

LAB = Path(__file__).resolve().parents[1]
RUNS = LAB / "runs"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yaml(p: str | Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(d: dict, p: str | Path) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)


def split_dir(data_yaml: str | Path, split: str) -> Path | None:
    """Absolute image directory of one split of a YOLO data.yaml (None if the split is absent)."""
    data_yaml = Path(data_yaml).resolve()
    d = load_yaml(data_yaml)
    rel = d.get(split)
    if not rel:
        return None
    if not isinstance(rel, str):
        raise ValueError(f"{data_yaml}: split {split} phải trỏ tới một thư mục ảnh")
    root = data_yaml.parent / (d.get("path") or ".")
    return (root / rel).resolve()


def label_for(img: Path) -> Path | None:
    """YOLO convention: .../images/... -> .../labels/..., same stem, .txt. None if there is no images/ folder
    (e.g. a classification dataset laid out as split/class/img.jpg)."""
    parts = list(img.parts)
    if "images" not in parts:
        return None
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def images_in(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)


def git_hash() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=LAB, capture_output=True, text=True,
                           timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=LAB, capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return (h + ("-dirty" if dirty else "")) or "no-git"
    except Exception:
        return "no-git"


def env_info() -> dict:
    import torch
    try:
        import ultralytics
        uv = ultralytics.__version__
    except Exception:
        uv = None
    dev = "cpu"
    if torch.cuda.is_available():
        dev = torch.cuda.get_device_name(0)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        dev = "mps"
    return {"python": sys.version.split()[0], "torch": torch.__version__, "ultralytics": uv,
            "device": dev, "platform": platform.platform(), "git": git_hash()}


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
        raise ValueError(f"{yaml_path}: tập {split} không có ảnh.")

    digest = hashlib.sha256(file_digest(yaml_path).encode("ascii"))
    for image, label in zip(images, img2label_paths(images)):
        for path in (Path(image), Path(label)):
            checksum = file_digest(path) if path.is_file() else "-"
            digest.update(os.fsencode(path))
            digest.update(b"\0")
            digest.update(checksum.encode("ascii"))
            digest.update(b"\0")
    return digest.hexdigest()


def write_json(d: dict, p: str | Path) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)


def read_json(p: str | Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if os.environ.get("N20_NO_MPS") != "1" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
