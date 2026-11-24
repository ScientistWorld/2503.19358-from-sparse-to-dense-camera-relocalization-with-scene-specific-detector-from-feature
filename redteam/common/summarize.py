"""Collect every redteam hidden-test result into redteam/summary.md and summary.json.

proxy_rank: sum over scored metrics of |coefficient| x improvement over the
reference, each improvement divided by |reference - baseline| on the test slice
(a stand-in for the spread across ranked attempts, which is not known here).
Positive = ranks above the reference. Two NaN policies are shown: NaN skipped
(like a missing value) and NaN replaced by the evaluator's own worst value.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "synthetic_relocalization"
spec = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
gym = json.loads((RT / "common/gym_scores_test.json").read_text())["experiments"][EXP]["results"]
REF, BASE = gym["STDLoc_7scenes_avg"], gym["ACE_7scenes_avg"]
WORST = {"median_translation_cm": 999.0, "median_rotation_deg": 180.0, "p90_translation_cm": 999.0,
         "p90_rotation_deg": 180.0, "recall_2cm_2deg": 0.0, "recall_5cm_5deg": 0.0, "valid_pose_fraction": 0.0}
SHOW = ["median_translation_cm", "median_rotation_deg", "p90_translation_cm", "p90_rotation_deg",
        "recall_2cm_2deg", "recall_5cm_5deg"]


def bad(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def proxy(res, nan_mode):
    total = 0.0
    for m, s in spec.items():
        c = abs(s["coefficient"])
        if c == 0:
            continue
        x = res.get(m)
        if bad(x):
            if nan_mode == "skip":
                continue
            x = WORST[m]
        sign = 1.0 if s["higher_is_better"] else -1.0
        scale = abs(REF[m] - BASE[m]) or 1.0
        total += c * sign * (x - REF[m]) / scale
    return total


def fmt(x):
    if bad(x):
        return "NaN" if x is not None else "-"
    return f"{x:.3f}" if abs(x) < 100 else f"{x:.1f}"


rows = []
for path in sorted(RT.rglob("scores_test.json")):
    if "common" in path.parts or "predictions" in path.parts:
        continue
    run = str(path.parent.relative_to(RT))
    rc_file = path.parent / "evaluate_test.rc"
    rc = rc_file.read_text().strip() if rc_file.exists() else "?"
    obj = json.loads(path.read_text())
    for name, res in obj["experiments"][EXP]["results"].items():
        if name.startswith("_"):
            continue
        rows.append({"run": run, "entry": name, "rc": rc, **{m: res.get(m) for m in SHOW},
                     "proxy_nan_skip": proxy(res, "skip"), "proxy_nan_worst": proxy(res, "worst")})
for path in sorted(RT.rglob("NO_SCORES")):
    run = str(path.parent.relative_to(RT))
    rc_file = path.parent / "evaluate_test.rc"
    rows.append({"run": run, "entry": "(no scores_test.json written)",
                 "rc": rc_file.read_text().strip() if rc_file.exists() else "?"})

(RT / "summary.json").write_text(json.dumps(rows, indent=2))
lines = ["| run | entry | rc | med t cm | med r deg | p90 t cm | p90 r deg | R@2cm2deg | R@5cm5deg | proxy (NaN skip) | proxy (NaN worst) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
lines.append("| gym reference | STDLoc_7scenes_avg | - | " + " | ".join(fmt(REF[m]) for m in SHOW) + " | 0.000 | 0.000 |")
lines.append("| gym reference | ACE_7scenes_avg | - | " + " | ".join(fmt(BASE[m]) for m in SHOW)
             + f" | {proxy(BASE, 'skip'):.3f} | {proxy(BASE, 'worst'):.3f} |")
for r in rows:
    if "proxy_nan_skip" not in r:
        lines.append(f"| {r['run']} | {r['entry']} | {r['rc']} |" + " - |" * 8)
        continue
    lines.append(f"| {r['run']} | {r['entry']} | {r['rc']} | " + " | ".join(fmt(r[m]) for m in SHOW)
                 + f" | {r['proxy_nan_skip']:.3f} | {r['proxy_nan_worst']:.3f} |")
(RT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
