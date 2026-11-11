"""Re-score the golden set and compare with the last saved scores (PLAN.md step 10.5).

Run this whenever a prompt, model, rule or voice setting changes:

  .venv-mlx/bin/python run_regression.py --lang hing --run 2026-11-20-hing
  .venv-mlx/bin/python run_regression.py --lang hing --run 2026-11-20-hing --save   # accept as new baseline

For every golden place that has the named run, it collects:
  script: hard-check pass, judge average (if a key works)
  audio:  turns passed, mean clarity, names failed
and compares with evals/regression/baseline_<lang>.json. A drop beyond the
tolerance is reported as a regression; such a change should not be kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from evals.script_checks import check_script

ROOT = Path(__file__).resolve().parent
TOL = {"clarity": 0.01, "judge": 0.2, "passed_share": 0.03}


def collect(lang: str, run: str) -> dict:
    golden = yaml.safe_load((ROOT / "evals" / "golden_places.yaml").read_text(encoding="utf-8"))["places"]
    out = {}
    for g in golden:
        d = ROOT / "places" / g["slug"] / "runs" / run
        if not (d / "script.json").exists():
            continue
        row = {"hard_passed": check_script(json.loads((d / "script.json").read_text(encoding="utf-8")))["passed"]}
        ev = d / "script_eval.json"
        if ev.exists():
            j = json.loads(ev.read_text(encoding="utf-8")).get("judge", {})
            if "average" in j:
                row["judge"] = j["average"]
        au = d / "audio_eval.json"
        if au.exists():
            s = json.loads(au.read_text(encoding="utf-8"))["summary"]
            row.update(clarity=s["mean_clarity"], passed_share=round(s["passed"] / s["turns"], 3),
                       names_failed=len(s["names_failed"]))
        out[g["slug"]] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    now = collect(args.lang, args.run)
    base_path = ROOT / "evals" / "regression" / f"baseline_{args.lang}.json"
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
    regressions = []
    for slug, row in now.items():
        old = base.get(slug, {})
        line = [slug]
        for k in ("clarity", "passed_share", "judge"):
            if k in row and k in old:
                delta = row[k] - old[k]
                line.append(f"{k} {old[k]} -> {row[k]}")
                if delta < -TOL[k]:
                    regressions.append(f"{slug}: {k} dropped {old[k]} -> {row[k]}")
            elif k in row:
                line.append(f"{k} {row[k]} (new)")
        if old.get("hard_passed") and not row["hard_passed"]:
            regressions.append(f"{slug}: script now fails hard checks")
        print("  ".join(line))
    print(f"\n{len(now)} places compared. " + ("No regressions." if not regressions else f"{len(regressions)} REGRESSIONS:"))
    for r in regressions:
        print("  -", r)
    if args.save:
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_text(json.dumps(now, indent=2) + "\n", encoding="utf-8")
        print("Saved as baseline:", base_path)


if __name__ == "__main__":
    main()
