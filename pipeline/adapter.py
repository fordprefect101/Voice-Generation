"""Adapt a script the user provided into another language, turn by turn.

Unlike pipeline/writer.py, this does not write a new conversation. Speakers, turn
order, points and flow come from the source script. Only the wording may change,
and only where a direct translation would sound unnatural.

Output has the same shape as the writer's, plus:
  "mode": "adapt"
  each turn: "source" (the original line) and "changes" (what was reworded and why)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from pipeline.llm import chat_json
from pipeline.parse_script import parse_script_file
from pipeline.writer import names_block, style

ROOT = Path(__file__).resolve().parents[1]
MAX_REPAIRS = 2
# The only words the listening host may add. They carry no information.
REACTIONS = ("हम्म", "अच्छा", "हाँ", "हाँ हाँ", "सही", "सही में", "अरे वाह", "वाह", "सच में?", "ओहो", "बिल्कुल")

ADAPT_RULES = """You adapt a finished two-host travel script into another language.
This is an adaptation, not a rewrite.

KEEP, for every turn:
- The same speaker and the same turn number. Never merge, split, add or remove a turn.
- Every point, example, name, list item, question and reaction, in the original order.
- The speaker's energy and intent.

CHANGE only what would sound unnatural if translated directly:
- Idioms, brochure phrases and stiff wording may become what a person would really say,
  as long as the point stays the same.
- Sentence structure may follow the target language.
- A very long sentence may be broken into shorter ones inside the same turn.

WORD CHOICE:
- If everyday Hindi has a natural word for something, use it instead of the English word:
  sunset = सूरज ढलना, earthy smell = सोंधी खुशबू, bullock cart = बैलगाड़ी, meal = खाना.
- Keep English words that urban Indians really say in English, such as potters, artisans,
  ride, souvenir, experience and plan.

NEVER:
- Add a fact, story, joke, example, detail or new question.
- Correct or remove a claim, even if you doubt it. Keep it as written.

The language rules below decide how the words should sound. Their limits on turn length
and their advice on content do not apply here: the source script decides the content."""


def find_source_script(slug: str) -> Path:
    """The one file in places/<slug>/source/ that contains speaker-labelled turns."""
    folder = ROOT / "places" / slug / "source"
    found = [p for p in sorted(folder.glob("*")) if p.is_file() and p.suffix in {".txt", ".md"}
             and len(parse_script_file(p)) >= 2]
    if len(found) != 1:
        raise SystemExit(f"Expected one script with 'Speaker 1:' lines in {folder}, found {len(found)}")
    return found[0]


def source_turns(slug: str) -> list[dict]:
    return [{"turn": t.index, "host": t.speaker, "text": t.text}
            for t in parse_script_file(find_source_script(slug))]


def _system(lang: str) -> str:
    return f"""{ADAPT_RULES}

LANGUAGE RULES:
{style(lang)}

Return JSON: {{"turns": [{{"turn": 1, "text": "adapted line",
"changes": "the wording you changed from a direct translation and why, or 'direct'"}}]}}"""


def _by_turn(rows: list[dict], wanted: list[int]) -> dict[int, dict]:
    out = {int(r["turn"]): r for r in rows}
    missing = [n for n in wanted if n not in out]
    if missing:
        raise RuntimeError(f"The model left out turns {missing}")
    return out


def adapt(slug: str, lang: str) -> dict:
    """Adapt the whole script in one call, so wording stays consistent across turns."""
    source = source_turns(slug)
    user = f"Source script:\n{json.dumps(source, ensure_ascii=False, indent=1)}\n\n{names_block(slug, lang)}"
    rows = _by_turn(chat_json(_system(lang), user, tag=f"adapt-{lang}")["turns"],
                    [s["turn"] for s in source])
    return {"place": slug, "lang": lang, "mode": "adapt", "angle": None,
            "turns": [{"host": s["host"], "text": rows[s["turn"]]["text"], "facts": [],
                       "source": s["text"], "changes": rows[s["turn"]].get("changes", "")}
                      for s in source]}


def repair(script: dict, issues: dict[int, list[str]]) -> dict:
    """Fix only the turns a check complained about. Other turns are left untouched."""
    lang, slug = script["lang"], script["place"]
    bad = [{"turn": n, "host": script["turns"][n - 1]["host"], "source": script["turns"][n - 1]["source"],
            "current": script["turns"][n - 1]["text"], "problems": probs}
           for n, probs in sorted(issues.items())]
    user = ("Fix these adapted turns so each one says everything in its source and nothing more. "
            "Change as little as possible.\n"
            f"{json.dumps(bad, ensure_ascii=False, indent=1)}\n\n{names_block(slug, lang)}")
    rows = _by_turn(chat_json(_system(lang), user, tag=f"adapt-repair-{lang}")["turns"], sorted(issues))
    turns = [dict(t) for t in script["turns"]]
    for n, row in rows.items():
        if n in issues:
            turns[n - 1]["text"] = row["text"]
            turns[n - 1]["changes"] = row.get("changes", turns[n - 1].get("changes", ""))
    return {**script, "turns": turns}


def _segments(text: str) -> list[str]:
    """Cut a long turn at sentence ends: one break from 30 words, two from 48."""
    sentences = re.split(r"(?<=[.!?।…])\s+", text.strip())
    counts = [len(s.split()) for s in sentences]
    total = sum(counts)
    breaks = min(0 if total < 30 else 1 if total < 48 else 2, len(sentences) - 1)
    if not breaks:
        return [text.strip()]
    ends = [sum(counts[:k]) for k in range(1, len(sentences))]
    cuts: list[int] = []
    for b in range(1, breaks + 1):
        options = [k for k in range(len(ends)) if k not in cuts]
        cuts.append(min(options, key=lambda k: abs(ends[k] - total * b / (breaks + 1))))
    edges = [0, *[k + 1 for k in sorted(cuts)], len(sentences)]
    return [" ".join(sentences[a:b]) for a, b in zip(edges, edges[1:])]


def merged_turns(script: dict) -> list[dict]:
    """The script as one row per source turn, with the small reactions set aside."""
    if not any("source_turn" in t for t in script["turns"]):
        return script["turns"]
    out: list[dict] = []
    for t in script["turns"]:
        if t.get("kind") == "reaction":
            out[-1]["display"] += f" *({t['host']}: {t['text']})*"
        elif out and out[-1]["source_turn"] == t["source_turn"]:
            out[-1]["text"] += " " + t["text"]
            out[-1]["display"] += " " + t["text"]
        else:
            out.append({**t, "display": t["text"]})
    return out


def add_reactions(script: dict) -> dict:
    """Split long turns and let the other host react in between. The model only picks a
    word from REACTIONS for each break, so it cannot change the script's own words."""
    slots = []
    pieces = []
    for n, t in enumerate(script["turns"], 1):
        segs = _segments(t["text"])
        pieces.append(segs)
        for k in range(len(segs) - 1):
            slots.append({"id": f"{n}.{k}", "before": segs[k], "after": segs[k + 1]})
    picks: dict[str, str] = {}
    if slots:
        system = ("Two friends are talking. At each slot the listener makes one tiny reaction while "
                  f"the other keeps talking. Pick the best fit from exactly this list: {list(REACTIONS)}. "
                  "Match the moment and vary them. "
                  'Return JSON: {"reactions": [{"id": "1.0", "text": "हम्म"}]}')
        rows = chat_json(system, json.dumps(slots, ensure_ascii=False), tag="adapt-reactions")["reactions"]
        picks = {str(r["id"]): r["text"] for r in rows}
    out, last = [], None
    for n, (t, segs) in enumerate(zip(script["turns"], pieces), 1):
        listener = "F" if t["host"] == "M" else "M"
        for k, seg in enumerate(segs):
            out.append({**t, "text": seg, "source_turn": n, "kind": "line"})
            if k < len(segs) - 1:
                word = picks.get(f"{n}.{k}")
                if word not in REACTIONS or word == last:
                    word = next(w for w in REACTIONS if w != last)
                last = word
                out.append({"host": listener, "text": word, "facts": [], "source_turn": n, "kind": "reaction"})
    return {**script, "turns": out}


def adapt_checked(slug: str, lang: str) -> tuple[dict, list[dict]]:
    """Adapt, check, repair failing turns, then add reactions. Returns the script and each
    check's result."""
    from evals.adapt_checks import check_adaptation, issues_by_turn
    script = adapt(slug, lang)
    history = []
    for attempt in range(MAX_REPAIRS + 1):
        result = check_adaptation(script)
        history.append(result)
        if result["passed"] or attempt == MAX_REPAIRS:
            break
        script = repair(script, issues_by_turn(result))
    if history[-1]["passed"]:
        script = add_reactions(script)
    return script, history
