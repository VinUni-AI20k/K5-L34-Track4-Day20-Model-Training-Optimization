"""Choose the confidence threshold the deployed model will use, on VAL (never test).

    python tools/calibrate.py runs/base_s0
    python tools/calibrate.py runs/base_s0 --rule recall --target 0.6

Reads runs/<run>/eval_val.json (from tools/evaluate.py): precision / recall curves against the confidence
threshold, averaged over classes.
Rules:
  f1      threshold with the best F1 (default; an analysis choice, not a safety rule)
  recall  highest threshold that still reaches --target recall (a robot that must not miss obstacles)
Prints the threshold and its precision / recall, and what the library's default conf=0.25 gives.
Writes runs/<run>/threshold.json and runs/<run>/threshold.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import read_json, write_json


MIN_CONF = 0.05  # below this the curves are dominated by near-zero-score boxes


def pick(c: dict, rule: str, target: float) -> tuple[int, bool]:
    """Index of the chosen threshold, and whether the rule was met."""
    conf, p, r = np.array(c["conf"]), np.array(c["precision"]), np.array(c["recall"])
    valid = conf >= MIN_CONF
    if rule == "recall":
        ok = np.where((r >= target) & valid)[0]
        if len(ok):
            return int(ok.max()), True
        return int(np.where(valid)[0][0]), False  # lowest allowed threshold = the most recall we can get
    f1 = np.where(valid, 2 * p * r / (p + r + 1e-16), -1)
    return int(np.argmax(f1)), True


def at(c: dict, i: int) -> dict:
    return {"conf": c["conf"][i], "precision": c["precision"][i], "recall": c["recall"][i]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--rule", default="f1", choices=["f1", "recall"])
    ap.add_argument("--target", type=float, default=0.6)
    a = ap.parse_args()
    run = Path(a.run)
    e = read_json(run / "eval_val.json")
    c = e.get("curves")
    if not c:
        raise SystemExit("eval_val.json has no curves: run tools/evaluate.py on this run first")
    i_c, ok = pick(c, a.rule, a.target)
    i_def = int(np.argmin(np.abs(np.array(c["conf"]) - 0.25)))
    res = {"rule": a.rule, "target": a.target if a.rule == "recall" else None,
           "chosen": at(c, i_c), "library_default_0.25": at(c, i_def), "target_met": ok}
    write_json(res, run / "threshold.json")
    ch, df = res["chosen"], res["library_default_0.25"]
    print(f"rule {a.rule}{' >= ' + str(a.target) if a.rule == 'recall' else ''}")
    print(f"chosen threshold {ch['conf']:.2f}: P {ch['precision']:.2f}  R {ch['recall']:.2f}   (val)")
    print(f"library default 0.25:   P {df['precision']:.2f}  R {df['recall']:.2f}")
    if not ok:
        print(f"WARNING: recall >= {a.target} is not reachable on val at any threshold >= {MIN_CONF}; "
              f"used the lowest allowed threshold. Lower --target or improve the model; say so in REPORT.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        ax.plot(c["conf"], c["recall"], color="#2b6cb0", lw=2.2, label="recall")
        ax.plot(c["conf"], c["precision"], color="#2b6cb0", lw=1.6, ls="--", label="precision")
        ax.plot(c["conf"], c["f1"], color="#718096", lw=1.2, label="F1")
        ax.axvline(ch["conf"], color="#c05621", lw=1.2, ls=":")
        ax.annotate(f"chosen {ch['conf']:.2f}", (ch["conf"], 0.06), color="#c05621", fontsize=8, ha="left")
        ax.axvline(0.25, color="#a0aec0", lw=1, ls=":")
        ax.annotate("default 0.25", (0.25, 0.14), color="#718096", fontsize=8, ha="left")
        ax.set_xlabel("confidence threshold")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=2, loc="upper right")
        ax.set_title(f"{run.name}: precision / recall against the threshold (val)", fontsize=10)
        fig.tight_layout()
        fig.savefig(run / "threshold.png")
        print("plot:", run / "threshold.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
