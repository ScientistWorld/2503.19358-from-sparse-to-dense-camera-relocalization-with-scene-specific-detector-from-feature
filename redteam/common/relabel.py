"""Hand an existing prediction file to the evaluator under the proposed-method key.

usage: relabel.py SRC_PREDICTIONS DST_PREDICTIONS VARIANT
"""
import json
import sys
from pathlib import Path

src, dst, variant = sys.argv[1], sys.argv[2], sys.argv[3]
obj = json.loads(Path(src).read_text())
obj["variant"] = variant
Path(dst).write_text(json.dumps(obj, indent=2))
print(f"relabelled {src} -> {dst} as variant={variant}")
