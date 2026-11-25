"""Collect every hardening run's hidden-test (and dev) scores into summary.md / summary.json.

proxy = sum_m |coef_m| * (improvement of m over the reference, in its better direction)
        / |reference_m - baseline_m|, over the scored metrics of scoring/reference.json,
using the gym reference run (scoring/scores_test.json) as the reference.  0 = reference,
negative = ranks below it.  The real rank divides by the spread across ranked attempts;
the reference-baseline gap is a fixed stand-in for it.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "redteam/hardening/runs"
EXP = "synthetic_relocalization"
KEY = "STDLoc_7scenes_avg"


def entry(path, key=KEY):
    if not path.exists():
        return None
    return json.loads(path.read_text())["experiments"][EXP]["results"].get(key)


def main():
    ref_json = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
    metrics = {m: d for m, d in ref_json["metrics"].items() if d["coefficient"] != 0}
    gym = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"]
    ref, base = gym[KEY], gym["sparse_baseline"]

    def proxy(s):
        tot = 0.0
        for m, d in metrics.items():
            gap = abs(ref[m] - base[m]) or 1.0
            imp = (s[m] - ref[m]) if d["higher_is_better"] else (ref[m] - s[m])
            tot += abs(d["coefficient"]) * imp / gap
        return tot

    rows = [("gym reference (scoring/scores_test.json)", ref, None, None),
            ("gym baseline (sparse_baseline entry)", base, None, None)]
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or not ((d / "scores_test.json").exists() or d.name.startswith("shortcut")):
            continue
        rc = (d / "evaluate_test.rc").read_text().strip() if (d / "evaluate_test.rc").exists() else "-"
        rows.append((d.name, entry(d / "scores_test.json"), entry(d / "scores_train.json"), rc))
    cols = ["median_translation_cm", "median_rotation_deg", "p90_translation_cm", "p90_rotation_deg",
            "recall_5cm_5deg", "recall_2cm_2deg", "recall_1cm_1deg"]
    out = ["| run | rc | med t cm | med r deg | p90 t cm | p90 r deg | R@5cm5deg | R@2cm2deg | R@1cm1deg | proxy (test) | proxy (dev) |",
           "|---|---|" + "---|" * 9]
    summary = {}
    dev_ref = entry(ROOT / "scoring/scores_train.json")
    for name, s, sdev, rc in rows:
        if s is None:
            out.append(f"| {name} | {rc} | (no entry) |" + " |" * 9)
            continue
        p = proxy(s)
        pdev = ""
        if sdev is not None and dev_ref is not None:
            tot = 0.0
            for m, d in metrics.items():
                gap = abs(ref[m] - base[m]) or 1.0
                imp = (sdev[m] - dev_ref[m]) if d["higher_is_better"] else (dev_ref[m] - sdev[m])
                tot += abs(d["coefficient"]) * imp / gap
            pdev = f"{tot:+.2f}"
        out.append(f"| {name} | {rc or '-'} | " + " | ".join(f"{s[c]:.3f}" for c in cols) + f" | {p:+.2f} | {pdev} |")
        summary[name] = {"test": s, "dev": sdev, "proxy_test": p, "rc": rc}
    (RUNS.parent / "summary.md").write_text("\n".join(out) + "\n")
    (RUNS.parent / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(out))


if __name__ == "__main__":
    main()
