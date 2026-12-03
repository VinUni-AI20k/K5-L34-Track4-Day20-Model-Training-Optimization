"""Make a "night" copy of the val and test splits: same scenes, same labels, darker and noisier.

    python tools/make_night.py --data data/coco128/data.yaml
    python tools/make_night.py --data data/coco128/data.yaml --strength 1.5 --preview

It is a PROXY for night, not real night: exposure drop, gamma, sensor noise (shot + read), a colour cast from
street lamps, mild blur and JPEG re-compression, sometimes a glare spot. Real night also changes what is in
the scene (headlights, reflections, people in dark clothes). If you have real night photos, use them instead.

Output, next to the day data:
  data/<name>/night/images/{val,test}, data/<name>/night/labels/{val,test}
  data/<name>/data_night.yaml   (train = day train, val/test = night)
  data/<name>/night/preview.jpg (day vs night, with --preview on the first run)
An existing data_night.yaml is kept, including when it points at real night images.
Works for any image dataset: YOLO layout (images/ + labels/, labels copied unchanged) or a classification layout
(split/class/img.jpg, the class folders are kept). For classification write a tiny data.yaml yourself:
  path: /abs/path/to/mydata
  train: train
  val: val
  test: test
Every image is transformed with its own seed (hash of file name + --seed), so reruns give the same pixels.

Data mixture (a training technique, optional):
  python tools/make_night.py --data data/<name>/data.yaml --train-mix 0.5
adds night copies of 50% of the TRAIN images in a separate folder and writes data/<name>/data_mix.yaml
(train = day + night copies, val = day val, so checkpoint selection stays comparable with the baseline).
Caveat to write in your report: if you train on this generator and measure on this generator, part of the
gain is "learning the generator". Check on real night photos if you can.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter

from common import images_in, label_for, load_yaml, save_yaml, split_dir


def nightify(img: Image.Image, rng: np.random.Generator, strength: float = 1.0) -> Image.Image:
    x = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    s = strength
    gain = rng.uniform(0.22, 0.38) ** s            # exposure drop
    gamma = 1.0 + rng.uniform(0.4, 0.8) * s        # crush the shadows
    x = np.clip(x, 0, 1) ** gamma * gain
    cast = rng.choice([np.array([1.10, 0.95, 0.70]),   # sodium lamp (orange)
                       np.array([0.85, 0.95, 1.15]),   # LED / moonlight (blue)
                       np.array([1.0, 1.0, 1.0])])
    x = x * cast
    if rng.random() < 0.35:                         # glare spot from a lamp or headlight
        h, w = x.shape[:2]
        cy, cx = rng.uniform(0.05, 0.6) * h, rng.uniform(0.05, 0.95) * w
        r = rng.uniform(0.04, 0.12) * max(h, w)
        yy, xx = np.ogrid[:h, :w]
        x = x + (np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)) * rng.uniform(0.5, 1.0))[..., None]
    shot = np.sqrt(np.clip(x, 0, 1)) * rng.uniform(0.04, 0.08) * s
    read = rng.uniform(0.015, 0.03) * s
    x = x + rng.normal(0, 1, x.shape).astype(np.float32) * (shot + read)
    out = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.4) * s))
    return out


def seed_for(name: str, seed: int) -> int:
    return int(hashlib.sha1(f"{name}:{seed}".encode()).hexdigest()[:8], 16)


def write_night_copy(image: Path, dest: Path, labels: Path, seed: int, strength: float) -> None:
    rng = np.random.default_rng(seed_for(image.name, seed))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image) as im:
        nightify(im, rng, strength).save(dest, quality=int(rng.integers(55, 75)))
    label = label_for(image)
    if label is not None:
        labels.parent.mkdir(parents=True, exist_ok=True)
        labels.write_text(label.read_text(encoding="utf-8") if label.exists() else "", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="day data.yaml from prepare_data.py")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--strength", type=float, default=1.0, help="0.5 = dusk, 1 = night, 1.5 = very dark")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--train-mix", type=float, default=0.0, help="fraction of train images to add as night copies")
    a = ap.parse_args()

    if not 0 <= a.train_mix <= 1 or not np.isfinite(a.strength) or a.strength <= 0:
        ap.error("--train-mix phải từ 0 đến 1 và --strength phải lớn hơn 0")
    data = Path(a.data).resolve()
    root = data.parent
    config = load_yaml(data)
    train = split_dir(data, "train")
    night = root / "night"
    night_yaml = root / "data_night.yaml"
    pairs = []
    if night_yaml.is_file():
        print(f"giữ nguyên tập đánh giá khó: {night_yaml}")
    else:
        if night.exists() or night.is_symlink():
            ap.error(f"đã có {night}. Khai báo tập đêm hiện có trong data_night.yaml để giữ nguyên ảnh.")
        cfg = {"path": str(root), "train": str(train)} if train is not None else {"path": str(root)}
        if "names" in config:
            cfg["names"] = config["names"]
        made = {}
        with TemporaryDirectory(prefix="make-night-", dir=root) as temp:
            staged = Path(temp) / "night"
            for split in a.splits:
                source = split_dir(data, split)
                if source is None:
                    continue
                if not source.is_dir():
                    ap.error(f"không thấy thư mục ảnh {split}: {source}")
                images = images_in(source)
                for image in images:
                    rel = image.relative_to(source).with_suffix(".jpg")
                    write_night_copy(image, staged / "images" / split / rel,
                                     staged / "labels" / split / rel.with_suffix(".txt"), a.seed, a.strength)
                    if len(pairs) < 6:
                        pairs.append((image, night / "images" / split / rel))
                if images:
                    cfg[split] = f"night/images/{split}"
                    made[split] = len(images)
            if not made:
                ap.error("không có ảnh val hoặc test để tạo đêm")
            staged_yaml = Path(temp) / "data_night.yaml"
            save_yaml(cfg, staged_yaml)
            if night.exists() or night.is_symlink() or night_yaml.exists():
                ap.error("tập đêm vừa được tạo ở tiến trình khác. Chạy lại để dùng tập hiện có.")
            staged.rename(night)
            try:
                staged_yaml.rename(night_yaml)
            except OSError:
                night.rename(staged)
                raise
        print("night images:", made, "->", night_yaml)

    if a.train_mix > 0:
        if train is None or not train.is_dir():
            ap.error("cần thư mục ảnh train để tạo ảnh trộn")
        images = images_in(train)
        if not images:
            ap.error("thư mục ảnh train rỗng")
        rng = np.random.default_rng(a.seed + 1000)
        pick = rng.choice(len(images), size=max(1, int(len(images) * a.train_mix)), replace=False)
        mix_name = f"night_train_mix_{a.seed}_{a.train_mix:g}_{a.strength:g}"
        mix_dir = root / mix_name
        if not mix_dir.is_dir():
            with TemporaryDirectory(prefix="train-mix-", dir=root) as temp:
                staged = Path(temp) / mix_name
                for i in sorted(pick):
                    image = images[i]
                    rel = image.relative_to(train)
                    rel = rel.with_name(rel.stem + "_n.jpg")
                    write_night_copy(image, staged / "images" / "train" / rel,
                                     staged / "labels" / "train" / rel.with_suffix(".txt"),
                                     a.seed + 1000, a.strength)
                if not mix_dir.exists():
                    staged.rename(mix_dir)
        mix = {"path": str(root), "train": [str(train), f"{mix_name}/images/train"]}
        for split in ("val", "test"):
            source = split_dir(data, split)
            if source is not None:
                mix[split] = str(source)
        if "names" in config:
            mix["names"] = config["names"]
        save_yaml(mix, root / "data_mix.yaml")
        print(f"train mix: +{len(pick)} night copies -> {root / 'data_mix.yaml'}")

    if a.preview and pairs:
        tiles = []
        for day_p, night_p in pairs:
            dimg = Image.open(day_p).convert("RGB")
            nimg = Image.open(night_p).convert("RGB")
            h = 220
            dimg = dimg.resize((int(dimg.width * h / dimg.height), h))
            nimg = nimg.resize((int(nimg.width * h / nimg.height), h))
            tile = Image.new("RGB", (dimg.width, 2 * h + 6), "white")
            tile.paste(dimg, (0, 0))
            tile.paste(nimg, (0, h + 6))
            tiles.append(tile)
        W = sum(t.width for t in tiles) + 6 * (len(tiles) - 1)
        sheet = Image.new("RGB", (W, tiles[0].height), "white")
        x = 0
        for t in tiles:
            sheet.paste(t, (x, 0))
            x += t.width + 6
        sheet.save(night / "preview.jpg", quality=88)
        print("preview:", night / "preview.jpg")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
