"""Kiểm tra trước khi nộp. Chỉ kiểm tra những thứ bắt buộc, không quan tâm bạn dùng công nghệ gì.

    python verify.py

FAIL: REPORT.md thiếu mục hoặc còn trống, bảng thí nghiệm có < 4 run, run trong bảng không có log,
      không có so sánh nhiều seed, test bị chạy mà không ghi lại.
INFO: gợi ý để report tốt hơn (không trừ điểm).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SECTIONS = ["Bài toán", "Baseline", "Chẩn đoán", "Thí nghiệm", "So sánh", "Ngưỡng", "Test", "Hạn chế", "Cách chạy"]


def sections(text: str) -> dict[str, str]:
    out = {}
    for p in re.split(r"^##\s+", text, flags=re.M)[1:]:
        head, _, body = p.partition("\n")
        body = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith(">")).strip()
        out[head.strip()] = body
    return out


def table_runs(body: str) -> list[str]:
    runs = []
    for line in body.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0] and not set(cells[0]) <= set("-: ") and cells[0].lower() != "run":
            runs.append(cells[0].strip("`"))
    return runs


def main() -> int:
    fails, infos = [], []
    rp = ROOT / "REPORT.md"
    if not rp.exists():
        print("FAIL  không có REPORT.md")
        return 1
    text = rp.read_text(encoding="utf-8")
    if text.lstrip().startswith("# <"):
        fails.append("đặt tên nhóm / tên bạn ở dòng tiêu đề đầu REPORT")
    sec = sections(text)
    found = {}
    for name in SECTIONS:
        key = next((h for h in sec if name.lower() in h.lower()), None)
        found[name] = sec.get(key, "") if key else None
        if key is None:
            fails.append(f"REPORT thiếu mục “{name}”")
        elif name != "Thí nghiệm" and len(found[name].split()) < 12:
            fails.append(f"mục “{name}” gần như trống ({len(found[name].split())} từ)")

    runs = table_runs(found.get("Thí nghiệm") or "")
    if len(runs) < 4:
        fails.append(f"bảng thí nghiệm có {len(runs)} run; cần baseline + ≥ 3 kỹ thuật")
    rdir = ROOT / "runs"
    missing = [r for r in runs if not (rdir / r).is_dir() or not any((rdir / r).iterdir())]
    if runs and missing:
        fails.append("run trong bảng không có log trong runs/: " + ", ".join(missing[:6]))
    no_eval = [r for r in runs if r not in missing and not (rdir / r / "eval_val.json").exists()]
    if no_eval:
        infos.append("run chưa có eval_val.json (tools/evaluate.py, hoặc tự ghi nếu dùng model khác): " + ", ".join(no_eval[:6]))

    seeds = {}
    for r in runs:
        m = re.match(r"(.+)_s(\d+)$", r)
        if m:
            seeds.setdefault(m.group(1), set()).add(m.group(2))
    paired = [k for k, v in seeds.items() if len(v) >= 2]
    cmp_files = list(rdir.glob("compare_*.json")) if rdir.exists() else []
    if len(paired) < 2 and not cmp_files:
        fails.append("chưa có so sánh ≥ 2 seed cho baseline và kỹ thuật chốt (đặt tên run *_s0, *_s1; chạy tools/compare.py)")
    so_sanh = found.get("So sánh") or ""
    if not re.search(r"\d", so_sanh):
        fails.append("mục “So sánh công bằng” chưa có con số nào")

    log = rdir / "TEST_LOG.txt"
    n_test = sum(1 for _ in open(log)) if log.exists() else 0
    test_txt = found.get("Test") or ""
    if n_test == 0:
        infos.append("chưa chạy test (tools/evaluate.py ... --split test --final) — làm một lần, cuối cùng")
    elif not re.search(rf"\b{n_test}\b", test_txt):
        fails.append(f"runs/TEST_LOG.txt ghi {n_test} lần chạy test; mục “Test” chưa nói con số này")

    if not any(p.suffix in {".png", ".jpg", ".svg"} for p in (ROOT / "docs").rglob("*")) if (ROOT / "docs").exists() else True:
        if "![" not in text:
            infos.append("REPORT chưa có hình nào (đường cong, ảnh lỗi, threshold.png)")
    if "optimizer" not in text.lower() and "lr" not in (found.get("Baseline") or "").lower():
        infos.append("mục Baseline chưa ghi LR thật sự (dòng `optimizer:` trong log)")
    big = [p for p in ROOT.rglob("*.pt") if ".venv" not in p.parts]
    if big:
        infos.append(f"có {len(big)} file .pt trong repo: đừng commit (đã có trong .gitignore)")

    for f in fails:
        print("FAIL ", f)
    for i in infos:
        print("INFO ", i)
    if fails:
        print(f"\nCHƯA ĐỦ: {len(fails)} mục cần sửa.")
        return 1
    print("\nĐỦ ĐỂ NỘP. Đọc lại RUBRIC.md trước khi nộp.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
