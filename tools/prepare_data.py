"""Make a clean dataset with separate train / val / test splits.

    python tools/prepare_data.py --source coco8                 # 1-minute smoke test (4 train / 4 val)
    python tools/prepare_data.py --source construction-ppe      # fallback dataset (CC BY 4.0), re-split 60/20/20
    python tools/prepare_data.py --source coco128               # 128 COCO images re-split (see the warning below)
    python tools/prepare_data.py --source path/to/day18/data.yaml --keep-splits   # your N18 dataset as it is
    python tools/prepare_data.py --source path/to/images_and_labels --group "^(.+?)_\\d+"   # split by source

Why: Ultralytics' coco128.yaml uses the SAME 128 images for train and val, so its val score measures
memory, not generalisation. And coco8/coco128 come from COCO train2017, which the pretrained yolo26*.pt
weights were trained on: with COCO weights, even a clean re-split of coco128 is "seen before". Use coco8
only as a smoke test; measure on your own N18 data or on construction-ppe. This script never lets one image (or one group, e.g. one video) sit in two splits.
Output: data/<name>/{images,labels}/{train,val,test} + data/<name>/data.yaml (absolute path).
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from common import LAB, images_in, label_for, load_yaml, save_yaml, split_dir


def gather_from_yaml(src: Path) -> tuple[dict[str, list[Path]], dict]:
    d = load_yaml(src)
    out = {}
    for s in ("train", "val", "test"):
        p = split_dir(src, s)
        if p and p.exists():
            out[s] = images_in(p)
    return out, d.get("names")


BUILTIN = ("coco8", "coco128", "construction-ppe", "african-wildlife", "kitti", "signature", "medical-pills")


def resolve_builtin(name: str) -> Path:
    """Download an Ultralytics sample dataset and return a yaml pointing at it."""
    from ultralytics.data.utils import check_det_dataset
    info = check_det_dataset(f"{name}.yaml")
    root = Path(info["path"])
    y = root / f"_{name}_src.yaml"
    cfg = {"path": str(root), "train": str(info["train"]), "val": str(info["val"]), "names": info["names"]}
    if info.get("test"):
        cfg["test"] = str(info["test"])
    save_yaml(cfg, y)
    return y


def copy_image(src: Path, dst: Path, max_side: int) -> None:
    """Copy, downscaling the long side to max_side. YOLO labels are normalised, so they stay valid."""
    if max_side <= 0:
        shutil.copy2(src, dst)
        return
    from PIL import Image, ImageOps
    im = Image.open(src)
    if max(im.size) <= max_side:
        shutil.copy2(src, dst)
        return
    im = ImageOps.exif_transpose(im) if im.getexif().get(0x0112, 1) != 1 else im
    im.thumbnail((max_side, max_side))
    im.convert("RGB").save(dst, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="coco8 | coco128 | data.yaml | folder with images/ + labels/")
    ap.add_argument("--name", help="output name under data/ (default: from source)")
    ap.add_argument("--split", nargs=3, type=float, default=[0.6, 0.2, 0.2], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--group", help="regex on the file stem; group(1) = source id (video, session). Keeps groups whole")
    ap.add_argument("--keep-splits", action="store_true", help="keep the source's own train/val/test (e.g. N18 data)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=960, help="downscale long side when copying (0 = keep)")
    a = ap.parse_args()

    src = a.source
    name = a.name or Path(src).stem.replace("data", "").strip("_-") or "mydata"
    names = None
    if src in BUILTIN:
        y = resolve_builtin(src)
        splits, names = gather_from_yaml(y)
        name = a.name or src
        if src == "coco8":
            a.keep_splits = True  # 4 train / 4 val, disjoint already; there is no test
            print("coco8: smoke test only (8 images, and they are part of the COCO data the weights saw)")
        elif src == "coco128":
            splits = {"all": splits["train"]}  # train == val in the original yaml
            print("coco128: its yaml uses the SAME images for train and val -> re-splitting into train/val/test")
            print("WARNING: coco128 is part of COCO train2017; COCO-pretrained weights have seen every image")
        elif not a.keep_splits:
            splits = {"all": sorted({p for v in splits.values() for p in v})}
    elif Path(src).suffix in (".yaml", ".yml"):
        splits, names = gather_from_yaml(Path(src))
        if not a.keep_splits:
            splits = {"all": sorted({p for v in splits.values() for p in v})}
    else:
        root = Path(src)
        splits = {"all": images_in(root / "images" if (root / "images").exists() else root)}
        cls = root / "classes.txt"
        names = cls.read_text().split() if cls.exists() else None

    if not a.keep_splits:
        imgs = splits["all"]
        groups = defaultdict(list)
        for p in imgs:
            m = re.match(a.group, p.stem) if a.group else None
            groups[m.group(1) if m else p.stem].append(p)
        keys = sorted(groups)
        random.Random(a.seed).shuffle(keys)
        n = len(keys)
        n_tr = round(n * a.split[0] / sum(a.split))
        n_va = round(n * a.split[1] / sum(a.split))
        part = {"train": keys[:n_tr], "val": keys[n_tr:n_tr + n_va], "test": keys[n_tr + n_va:]}
        splits = {s: [p for k in ks for p in groups[k]] for s, ks in part.items()}
        print(f"{n} groups ({len(imgs)} images) -> " + ", ".join(f"{s} {len(v)}" for s, v in splits.items()))

    out = LAB / "data" / name
    if out.exists():
        shutil.rmtree(out)
    for s, ims in splits.items():
        for p in ims:
            dst = out / "images" / s / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            copy_image(p, dst, a.max_side)
            lab = label_for(p)
            ldst = out / "labels" / s / (p.stem + ".txt")
            ldst.parent.mkdir(parents=True, exist_ok=True)
            if lab is not None and lab.exists():
                shutil.copy2(lab, ldst)
            else:
                ldst.write_text("")  # background image
    if isinstance(names, list):
        names = dict(enumerate(names))
    cfg = {"path": str(out), "train": "images/train", "val": "images/val"}
    if splits.get("test"):
        cfg["test"] = "images/test"
    cfg["names"] = names or {}
    save_yaml(cfg, out / "data.yaml")
    # leakage check: identical file names across splits
    seen = {}
    for s, ims in splits.items():
        for p in ims:
            if p.name in seen and seen[p.name] != s:
                print(f"WARNING: {p.name} is in both {seen[p.name]} and {s}")
            seen[p.name] = s
    print(f"wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
