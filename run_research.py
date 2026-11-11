"""Research one place: fact sheet + name list (PLAN.md Phase 4).

  .venv-mlx/bin/python run_research.py amber-fort
  .venv-mlx/bin/python run_research.py my-new-place --name "My New Place" --city Udaipur --country India

Put any notes or data you have for the place in places/<slug>/source/ first.
"""
from __future__ import annotations

import argparse

from pipeline.research import build_dossier


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug")
    ap.add_argument("--name")
    ap.add_argument("--city", default="")
    ap.add_argument("--country", default="")
    a = ap.parse_args()
    d = build_dossier(a.slug, a.name, a.city, a.country)
    usable = sum(f["confidence"] != "low" for f in d["facts"])
    print(f"{len(d['facts'])} facts ({usable} usable) -> places/{a.slug}/dossier.json")


if __name__ == "__main__":
    main()
