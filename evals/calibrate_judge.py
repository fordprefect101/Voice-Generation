"""Compare the judge model with Parth's ratings (PLAN.md step 6.3).

  .venv-mlx/bin/python evals/calibrate_judge.py                 # judge all calibration scripts, compare
  .venv-mlx/bin/python evals/calibrate_judge.py --ratings-only  # summarise Parth's ratings only

Agreement is reported as rank correlation (Spearman, -1..1) between Parth's average
per script and the judge's average, plus per dimension. Results are saved to
evals/judge_calibration/agreement.json. Above about 0.7 the judge orders scripts
much like Parth does.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.script_judge import DIMENSIONS  # noqa: E402

CAL = ROOT / "evals" / "judge_calibration"


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _rank(a), _rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return round(cov / (va * vb), 3) if va and vb else 0.0


def parth_ratings() -> dict[str, dict]:
    p = CAL / "h4_ratings.json"
    if not p.exists():
        raise SystemExit(f"No {p}. Parth rates the scripts at H4 first.")
    return json.loads(p.read_text(encoding="utf-8"))["ratings"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings-only", action="store_true")
    args = ap.parse_args()
    ratings = parth_ratings()
    key = json.loads((CAL / "key.json").read_text(encoding="utf-8"))
    ids = sorted(i for i in ratings if all(ratings[i].get(d) for d in DIMENSIONS))
    parth_avg = {i: sum(ratings[i][d] for d in DIMENSIONS) / len(DIMENSIONS) for i in ids}
    print("Parth's averages:")
    for i in sorted(ids, key=lambda x: -parth_avg[x]):
        print(f"  {i} {key[i]['intended']:<18} {parth_avg[i]:.2f}  {ratings[i].get('note', '')}")
    if args.ratings_only:
        return
    from evals.script_judge import judge
    judged = {}
    for i in ids:
        s = json.loads((CAL / "scripts" / f"{i}.json").read_text(encoding="utf-8"))
        judged[i] = judge(s, tag=f"calibrate-{i}")
    j_avg = [judged[i]["average"] for i in ids]
    result = {"overall": spearman([parth_avg[i] for i in ids], j_avg), "per_dimension": {}}
    for d in DIMENSIONS:
        result["per_dimension"][d] = spearman([ratings[i][d] for i in ids],
                                              [judged[i]["scores"][d]["score"] for i in ids])
    result["scripts"] = {i: {"parth": round(parth_avg[i], 2), "judge": judged[i]["average"]} for i in ids}
    (CAL / "agreement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
