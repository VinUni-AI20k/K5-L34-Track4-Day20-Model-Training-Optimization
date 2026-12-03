#!/usr/bin/env python3
"""Build guide/index.html from guide/_src/*.html (sorted). Edit the parts, never index.html.

Inlines guide/_src/data/sample.jpg (augmentation board; canvas pixel access needs a data: URI when the page
is opened from file://) and guide/_src/data/demo.json (threshold board: the real val precision / recall curves
of runs/base_s0/eval_val.json, keys run, src, val{conf, precision, recall}, map50_95) as window.N20 right
before the runtime script. Regenerate demo.json from a new run by copying those keys from its eval_val.json.
"""
import base64
import json
from pathlib import Path

src = Path(__file__).resolve().parent
parts = sorted(p for p in src.glob("*.html"))
sample = src / "data" / "sample.jpg"
demo = src / "data" / "demo.json"
if not sample.is_file() or not demo.is_file():
    raise SystemExit("Thiếu guide/_src/data/sample.jpg hoặc demo.json. Giữ các tệp mẫu khi dựng guide.")
data = {
    "sample": "data:image/jpeg;base64," + base64.b64encode(sample.read_bytes()).decode(),
    "demo": json.loads(demo.read_text(encoding="utf-8")),
}
inject = f"<script>window.N20={json.dumps(data, ensure_ascii=False)};</script>\n"
html = ""
for p in parts:
    if p.name.startswith("90-"):
        html += inject
    html += p.read_text(encoding="utf-8")
out = src.parent / "index.html"
out.write_text(html, encoding="utf-8")
print(f"{out}  ({len(parts)} parts, {len(html) // 1024} KB, data: {', '.join(data) or 'none'})")
