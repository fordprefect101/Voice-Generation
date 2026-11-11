"""Cost and time record per episode run (PLAN.md step 10.4).

run_episode.py calls start()/stage_done()/finish(); the result is
places/<place>/runs/<run>/cost.json:
  {"stages": {"voice": {"seconds": 361.2}, ...}, "llm_usd": 0.03, "total_seconds": 420.5}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from pipeline.llm import spent


class RunLog:
    def __init__(self, run_dir: Path):
        self.path = run_dir / "cost.json"
        old = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.data = {"stages": old.get("stages", {}), "llm_usd": old.get("llm_usd", 0.0)}
        self.t0 = time.time()
        self.spend0 = spent()
        self._stage_t = None

    def stage_start(self) -> None:
        self._stage_t = time.time()

    def stage_done(self, stage: str) -> None:
        self.data["stages"][stage] = {"seconds": round(time.time() - (self._stage_t or self.t0), 1),
                                      "at": time.strftime("%Y-%m-%d %H:%M")}
        self.save()

    def save(self) -> None:
        self.data["llm_usd"] = round(self.data.get("llm_usd", 0.0) + (spent() - self.spend0), 4)
        self.spend0 = spent()
        self.data["total_seconds"] = round(sum(s["seconds"] for s in self.data["stages"].values()), 1)
        self.path.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
