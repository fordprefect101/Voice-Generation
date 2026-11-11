"""Stage 2: pick the episode's angle (hook + 3-4 story beats) from the fact sheet."""
from __future__ import annotations

import json

from pipeline.llm import chat_json

ANGLE_SYSTEM = """You plan episodes of a two-host travel audio show (4-5 minutes).
From the fact sheet, propose THREE different angles. An angle is:
- hook: the first 15 seconds. A question, a surprise or a scene. Never "Welcome to".
- beats: 3-4 story beats in order, each naming the fact ids it uses.
- surprise: the one thing a listener will repeat to a friend.
- close: the line that stays, plus a pull toward the next episode.
Use only facts with confidence high or medium. Facts arrive inside moments and stories,
never as lists. Prefer people, conflict, and things a visitor can see or taste.
Then pick the strongest and say why in one sentence.
Return JSON: {"angles": [{"title","hook","beats":[{"beat","facts":[ids]}],"surprise","close"}, ...],
"chosen": <index>, "why": "..."}"""


def usable_facts(dossier: dict) -> list[dict]:
    return [f for f in dossier["facts"] if f["confidence"] in ("high", "medium")]


def pick_angle(dossier: dict) -> dict:
    facts = json.dumps(usable_facts(dossier), ensure_ascii=False)
    out = chat_json(ANGLE_SYSTEM, f"Place: {dossier['place']}\nFacts:\n{facts}", tag="angle")
    return {**out["angles"][out.get("chosen", 0)], "why": out.get("why", ""), "all": out["angles"]}
