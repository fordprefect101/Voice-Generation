"""Make episodes for many places in one go (PLAN.md step 10.3).

  .venv-mlx/bin/python run_batch.py --golden --lang hing           # every golden place
  .venv-mlx/bin/python run_batch.py amber-fort humayuns-tomb --lang en

Each place runs through run_episode.py in its own process (one model in memory at
a time). A place that fails is reported and the batch moves on. Run names default
to <date>-<lang>, so re-running the same day resumes where each place stopped.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("places", nargs="*")
    ap.add_argument("--golden", action="store_true", help="all places in evals/golden_places.yaml for this language")
    ap.add_argument("--lang", required=True, choices=["en", "hing", "es"])
    ap.add_argument("--run", default=None, help="run name (default: <date>-<lang>)")
    args = ap.parse_args()

    places = list(args.places)
    if args.golden:
        golden = yaml.safe_load((ROOT / "evals" / "golden_places.yaml").read_text(encoding="utf-8"))["places"]
        places += [g["slug"] for g in golden if args.lang in g.get("langs", [])]
    run = args.run or f"{time.strftime('%Y-%m-%d')}-{args.lang}"
    results = []
    for slug in places:
        t0 = time.time()
        print(f"\n===== {slug} ({args.lang}) =====", flush=True)
        p = subprocess.run([sys.executable, str(ROOT / "run_episode.py"), slug, "--lang", args.lang, "--run", run],
                           cwd=ROOT)
        ok = p.returncode == 0 and (ROOT / "places" / slug / "runs" / run / "episode.mp3").exists()
        results.append((slug, ok, round((time.time() - t0) / 60, 1)))
    print("\nBatch summary:")
    for slug, ok, mins in results:
        print(f"  {'done  ' if ok else 'FAILED'} {slug:<22} {mins} min")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
