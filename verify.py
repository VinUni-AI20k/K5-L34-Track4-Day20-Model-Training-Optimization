"""Kiểm cấu trúc và bằng chứng bài nộp N20 trước khi push. Coach chấm nội dung theo RUBRIC.md.

    python verify.py

FAIL: REPORT.md thiếu mục hoặc còn trống, run trong bảng thiếu log hoặc số đo, < 3 cấu hình kỹ thuật,
      < 2 seed ghép cặp giữa baseline và cấu hình chốt, test không khớp log hoặc ngưỡng đã chốt trên val.
INFO: gợi ý để report tốt hơn (không trừ điểm).
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
SECTIONS = ["Bài toán", "Baseline", "Chẩn đoán", "Thí nghiệm", "So sánh", "Ngưỡng", "Test", "Hạn chế", "Cách chạy"]
CONFIG = r"[A-Za-z0-9][A-Za-z0-9_-]*"
RUN_NAME = re.compile(rf"({CONFIG})_s(\d+)")


def sections(text: str) -> dict[str, str]:
    out = {}
    for part in re.split(r"^##\s+", text, flags=re.M)[1:]:
        heading, _, body = part.partition("\n")
        out[heading.strip()] = "\n".join(line for line in body.splitlines()
                                         if not line.lstrip().startswith(">")).strip()
    return out


def table_runs(body: str) -> list[str]:
    runs = []
    for line in body.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0] and not set(cells[0]) <= set("-: ") and cells[0].lower() != "run":
            runs.append(cells[0].strip("\x60"))
    return runs


def load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def has_scores(path: Path) -> bool:
    """eval_<split>.json has at least one finite metric at the top level, e.g. {"map50_95": 0.38} or {"acc": 0.91}."""
    data = load_json(path)
    return any(type(number) in (int, float) and math.isfinite(number)
               for key, number in data.items() if key not in ("imgsz", "n_classes_seen", "threshold"))


def has_training_log(run: Path) -> bool:
    results = run / "results.csv"
    if results.is_file() and len(results.read_text(encoding="utf-8").splitlines()) >= 2:
        return True
    log = run / "training.log"
    return log.is_file() and bool(log.read_text(encoding="utf-8").strip())


def check_test_evidence(run: Path, log: list[str]) -> str | None:
    matching = [line for line in log if run.name in re.split(r"[\s\\/]+", line)]
    if not matching:
        return f"{run.name}: TEST_LOG.txt chưa ghi lượt test của run này"

    test = load_json(run / "eval_test.json")
    if test.get("split", "test") != "test":
        return f"{run.name}: eval_test.json phải chứa kết quả của tập test"
    reported_run = test.get("run", run.name)
    if reported_run != run.name:
        return f"{run.name}: eval_test.json ghi run {reported_run!r}"

    # Older evaluator results include the checkpoint path but no run field.
    weights = test.get("weights")
    if isinstance(weights, str):
        checkpoint_dir = PurePosixPath(weights.replace("\\", "/")).parent
        checkpoint_run = checkpoint_dir.parent.name if checkpoint_dir.name == "weights" else checkpoint_dir.name
        if RUN_NAME.fullmatch(checkpoint_run) and checkpoint_run != run.name:
            return f"{run.name}: eval_test.json dùng checkpoint của {checkpoint_run}"

    threshold_path = run / "threshold.json"
    if "threshold" not in test and not threshold_path.exists():
        return None
    threshold = test.get("threshold")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        return f"{run.name}: eval_test.json thiếu ngưỡng test hợp lệ"
    if threshold_path.exists():
        chosen = load_json(threshold_path).get("chosen")
        selected = chosen.get("conf") if isinstance(chosen, dict) else None
        if type(selected) not in (int, float) or not math.isclose(threshold, selected, rel_tol=0, abs_tol=1e-9):
            return f"{run.name}: ngưỡng trong eval_test.json khác ngưỡng val trong threshold.json"

    for line in matching:
        token = re.search(r"(?:^|\s)threshold=(\S+)", line)
        if token:
            try:
                recorded = float(token[1])
            except ValueError:
                continue
            # Older evaluator logs printed confidence to four decimal places.
            tolerance = 0.00005 if "\t" not in line else 1e-9
            if math.isclose(threshold, recorded, rel_tol=0, abs_tol=tolerance):
                return None
    return f"{run.name}: ngưỡng trong TEST_LOG.txt không khớp eval_test.json"


def main() -> int:
    report = ROOT / "REPORT.md"
    if not report.is_file():
        print("FAIL  không có REPORT.md")
        return 1
    text = report.read_text(encoding="utf-8")
    fails, infos = [], []
    if not text.startswith("# ") or text.lstrip().startswith("# <"):
        fails.append("điền tên nhóm hoặc tên bạn ở tiêu đề REPORT")
    headings = sections(text)
    found = {name: next((value for head, value in headings.items() if name.casefold() in head.casefold()), None)
             for name in SECTIONS}
    for name, body in found.items():
        if body is None:
            fails.append(f"REPORT thiếu mục “{name}”")
        elif not body:
            fails.append(f"mục “{name}” còn trống")

    rdir = ROOT / "runs"
    runs = table_runs(found["Thí nghiệm"] or "")
    if len(runs) != len(set(runs)):
        fails.append("bảng thí nghiệm lặp tên run")
    seeds = {}
    valid_runs = []
    for name in dict.fromkeys(runs):
        match = RUN_NAME.fullmatch(name)
        if not match:
            fails.append(f"{name}: đặt tên run dạng cấu hình_s<seed>, ví dụ base_s0")
            continue
        config, seed = match[1], int(match[2])
        run = rdir / name
        if not has_training_log(run):
            fails.append(f"{name}: thiếu results.csv có số liệu hoặc training.log")
        if not has_scores(run / "eval_val.json"):
            fails.append(f"{name}: eval_val.json chưa có số đo nào (ví dụ map50_95 hoặc acc)")
        metadata = load_json(run / "run.json")
        args = metadata.get("args")
        if isinstance(args, dict) and "seed" in args and args["seed"] != seed:
            fails.append(f"{name}: seed trong run.json không khớp tên run")
        seeds.setdefault(config, set()).add(seed)
        valid_runs.append((config, run))

    comparison = found["So sánh"] or ""
    baseline = re.search(rf"(?im)^\s*Baseline:\s*({CONFIG})\s*$", comparison)
    winner = re.search(rf"(?im)^\s*Cấu hình chốt:\s*({CONFIG})\s*$", comparison)
    if not baseline or not winner or baseline[1] == winner[1] or baseline[1] not in seeds or winner[1] not in seeds:
        fails.append("mục So sánh cần hai dòng «Baseline: base» và «Cấu hình chốt: wsd» theo tên cấu hình trong bảng")
    else:
        if len(set(seeds) - {baseline[1]}) < 3:
            fails.append("cần ít nhất 3 cấu hình kỹ thuật khác nhau ngoài baseline")
        paired = seeds[baseline[1]] & seeds[winner[1]]
        if len(paired) < 2:
            fails.append(f"baseline và cấu hình chốt chỉ có {len(paired)} seed ghép cặp; cần ít nhất 2")

    test_log = rdir / "TEST_LOG.txt"
    log = [line.strip() for line in test_log.read_text(encoding="utf-8").splitlines()
           if line.strip()] if test_log.is_file() else []
    n_test = len(log)
    if n_test == 0:
        fails.append("thiếu runs/TEST_LOG.txt ghi lượt đánh giá test")
    elif not re.search(rf"(?<![\d.,]){n_test}\s+lần\b", found["Test"] or "", flags=re.I):
        fails.append(f"mục Test cần ghi số lượt theo log, ví dụ «{n_test} lần»")
    elif n_test > 1:
        infos.append("test chạy nhiều lần; ghi lý do và mọi thay đổi để Coach đối chiếu rubric")
    if winner:
        final_runs = [run for config, run in valid_runs if config == winner[1] and has_scores(run / "eval_test.json")]
        if not final_runs:
            fails.append("thiếu eval_test.json có số đo của cấu hình chốt")
        elif log:
            errors = [check_test_evidence(run, log) for run in final_runs]
            if None not in errors:
                fails.extend(errors)

    if "![" not in text:
        infos.append("thêm hình đường cong và ảnh lỗi vào REPORT")
    if "optimizer" not in text.lower() and "lr" not in (found["Baseline"] or "").lower():
        infos.append("ghi optimizer và LR thật sự trong mục Baseline")

    for error in fails:
        print("FAIL ", error)
    for note in infos:
        print("INFO ", note)
    if fails:
        print(f"\nCHƯA ĐỦ: {len(fails)} mục cần sửa.")
        return 1
    print("\nHỒ SƠ QUA KIỂM TRA CẤU TRÚC. Đọc lại RUBRIC.md và nộp theo SUBMISSION.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
