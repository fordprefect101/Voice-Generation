"""Check that an adapted script stayed faithful to the script the user provided.

Two layers:
  structure  no model involved: same turns, same speakers, names kept, sensible length
  meaning    a model compares each turn with its source: added, dropped, changed, moved

Doubtful claims are never changed. They are listed in "fact_flags" for the user to decide.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from pipeline.adapter import REACTIONS, merged_turns, source_turns
from pipeline.llm import chat_json

ROOT = Path(__file__).resolve().parents[1]
# Adapted turn length compared with the source, in words. Outside this, content probably changed.
LENGTH_RATIO = (0.6, 1.6)

MEANING_SYSTEM = """You audit a script adaptation. For each turn, compare ADAPTED with SOURCE.

Report only real content differences:
- added: a fact, detail, example, joke or question that is not in the source
- dropped: a point, list item, name, question or reaction from the source that is missing
- changed_meaning: something now says a different thing
- moved: points that appear in a different order inside the turn

These are NOT problems: natural rephrasing, a replaced idiom with the same point, Hindi word
order, one sentence broken into two, or small spoken words such as "अरे", "ना", "basically".

Separately, list fact_flags: claims in the SOURCE that conflict with the fact sheet, rest only
on a low-confidence fact, or are not covered by it and could be wrong. Skip opinions and feelings.

Return JSON: {"turns": [{"turn": 1, "added": [], "dropped": [], "changed_meaning": [], "moved": []}],
"fact_flags": [{"turn": 1, "claim": "...", "why": "..."}]}"""

_KINDS = ("added", "dropped", "changed_meaning", "moved")
_VOWEL_SIGNS = "ािीुूेैोौंँ"


def _name_stem(devanagari: str) -> str:
    """Hindi changes word endings (घाघरा, घाघरे), so compare without the last vowel sign."""
    return devanagari.rstrip(_VOWEL_SIGNS)


def check_structure(script: dict) -> dict[int, list[str]]:
    source = source_turns(script["place"])
    turns = merged_turns(script)
    if len(turns) != len(source):
        return {0: [f"{len(turns)} turns, the source has {len(source)}"]}
    p = ROOT / "places" / script["place"] / "names.yaml"
    names = yaml.safe_load(p.read_text(encoding="utf-8"))["names"] if p.exists() else []
    issues: dict[int, list[str]] = {}
    for i, (s, t) in enumerate(zip(source, turns), 1):
        probs = []
        if s["host"] != t["host"]:
            probs.append(f"speaker is {t['host']}, the source has {s['host']}")
        ratio = len(t["text"].split()) / max(len(s["text"].split()), 1)
        if not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
            probs.append(f"length is {ratio:.0%} of the source line")
        if script["lang"] == "hing":
            for n in names:
                if re.search(rf"\b{re.escape(n['latin'])}", s["text"], re.I) and _name_stem(n["devanagari"]) not in t["text"]:
                    probs.append(f"name missing: {n['devanagari']}")
        if probs:
            issues[i] = probs
    # Reactions may only be listed words, spoken by the listener, in the middle of a turn.
    rows = script["turns"]
    for k, t in enumerate(rows):
        if t.get("kind") != "reaction":
            continue
        n = t["source_turn"]
        neighbours = rows[k - 1:k] + rows[k + 1:k + 2]
        if (t["text"] not in REACTIONS or len(neighbours) != 2
                or any(x["host"] == t["host"] or x["source_turn"] != n for x in neighbours)):
            issues.setdefault(n, []).append(f"bad reaction: {t['text']}")
    return issues


def check_meaning(script: dict) -> dict:
    dossier = json.loads((ROOT / "places" / script["place"] / "dossier.json").read_text(encoding="utf-8"))
    facts = [{k: f.get(k) for k in ("id", "confidence", "claim", "text", "note") if f.get(k)} for f in dossier["facts"]]
    pairs = [{"turn": i, "source": t["source"], "adapted": t["text"]} for i, t in enumerate(merged_turns(script), 1)]
    user = f"Turns:\n{json.dumps(pairs, ensure_ascii=False, indent=1)}\n\nFact sheet:\n{json.dumps(facts, ensure_ascii=False)}"
    return chat_json(MEANING_SYSTEM, user, tag="adapt-check")


def check_adaptation(script: dict) -> dict:
    structure = check_structure(script)
    meaning = check_meaning(script)
    differences = [r for r in meaning.get("turns", []) if any(r.get(k) for k in _KINDS)]
    return {"passed": not structure and not differences,
            "structure": {str(k): v for k, v in structure.items()},
            "differences": differences,
            "fact_flags": meaning.get("fact_flags", [])}


def issues_by_turn(result: dict) -> dict[int, list[str]]:
    """All problems per turn, in the form the repair step needs."""
    out: dict[int, list[str]] = {}
    for k, v in result["structure"].items():
        if int(k) > 0:
            out.setdefault(int(k), []).extend(v)
    for row in result["differences"]:
        for kind in _KINDS:
            out.setdefault(int(row["turn"]), []).extend(f"{kind}: {x}" for x in row.get(kind) or [])
    return out


def write_review(script: dict, result: dict, path: Path) -> None:
    """A readable page: every original line beside its adaptation."""
    diffs = {int(r["turn"]): r for r in result["differences"]}
    flags: dict[int, list[dict]] = {}
    for f in result["fact_flags"]:
        flags.setdefault(int(f["turn"]), []).append(f)
    lines = [f"# Script review: {script['place']} ({script['lang']})", "",
             f"**Faithfulness check:** {'passed' if result['passed'] else 'FAILED'}  ",
             f"**Facts to check:** {len(result['fact_flags'])}", ""]
    for i, t in enumerate(merged_turns(script), 1):
        lines += [f"## Turn {i} ({t['host']})", "", f"**Original:** {t['source']}", "",
                  f"**Hinglish:** {t.get('display', t['text'])}", ""]
        if t.get("changes") and t["changes"].strip().lower() != "direct":
            lines += [f"**Reworded:** {t['changes']}", ""]
        for kind in _KINDS:
            for x in diffs.get(i, {}).get(kind) or []:
                lines += [f"**Problem ({kind}):** {x}", ""]
        for f in flags.get(i, []):
            lines += [f"**Check this fact:** {f['claim']} ({f['why']})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
