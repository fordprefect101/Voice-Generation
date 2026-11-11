"""Stage 3: write the episode script natively in one language from the fact sheet.

Output format (also what evals/script_checks.py reads):
  {"place": slug, "lang": "en"|"hing"|"es", "angle": {...},
   "turns": [{"host": "M"|"F", "text": "...", "facts": [ids]}]}

Hinglish is written as Hinglish from the start, never translated from English.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from pipeline.angle import usable_facts
from pipeline.hosts import hosts_brief_for_prompt
from pipeline.llm import chat_json

ROOT = Path(__file__).resolve().parents[1]

SHAPE = """EPISODE SHAPE (about 650-750 spoken words):
- Hook, first 15 seconds: a question, a surprise or a scene. Never "Welcome to".
- Beat 1 (~60 s): put the listener there: what they see and hear.
- Beat 2 (~75 s): the main story.
- Beat 3 (~75 s): the surprising or little-known thing.
- Beat 4 (~45 s): what to do, eat or look for.
- Close (~15 s): one line that stays, and a pull toward the next episode."""

HOST_RULES = """THE HOSTS: M knows the place; F asks what the listener would ask. They interrupt,
react, tease a little and disagree now and then. A host may not know something and find out.
No turn over 45 words. No sentence over 25 words. Neither host over 60% of words.
Facts arrive inside a moment or a story, never as a list. Every beat has something seen,
heard, smelled or tasted. Nothing that could be said about any other place.
Only use the facts given. Each turn lists the ids of the facts it uses. Facts marked with
a note must follow the note (for example 'say around 1990'). Numbers as words, never digits."""


def style(lang: str) -> str:
    p = ROOT / "config" / "style" / f"{lang}.md"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def writer_system(lang: str) -> str:
    return f"""You write scripts for a two-host travel audio show.
{hosts_brief_for_prompt()}

{SHAPE}

{HOST_RULES}

LANGUAGE RULES:
{style(lang)}

Return JSON: {{"turns": [{{"host": "M", "text": "...", "facts": ["id", ...]}}, ...]}}"""


def names_block(slug: str, lang: str) -> str:
    p = ROOT / "places" / slug / "names.yaml"
    if not p.exists():
        return ""
    names = yaml.safe_load(p.read_text(encoding="utf-8"))["names"]
    key = "devanagari" if lang == "hing" else "latin"
    return "Write names exactly like this:\n" + "\n".join(f"- {n[key]} ({n['what']})" for n in names)


def draft(dossier: dict, angle: dict, lang: str) -> dict:
    user = (f"Place: {dossier['place']}\nAngle:\n{json.dumps(angle, ensure_ascii=False)}\n\n"
            f"Facts:\n{json.dumps(usable_facts(dossier), ensure_ascii=False)}\n\n"
            f"{names_block(dossier['slug'], lang)}")
    out = chat_json(writer_system(lang), user, tag=f"draft-{lang}")
    return {"place": dossier["slug"], "lang": lang, "angle": angle, "turns": out["turns"]}
