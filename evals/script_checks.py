"""Hard checks on a script (PLAN.md Phase 6, Layer A). Pass or fail, no LLM.

A script is JSON (see pipeline/writer.py):
  {"place": "chokhi-dhani", "lang": "hing", "angle": {...},
   "turns": [{"host": "M", "text": "...", "facts": ["cd-01", "kb-04"]}, ...]}

Every turn that states a fact lists the fact IDs it uses. The checks:
  facts      every listed ID exists in the fact sheet and is not low confidence;
             turns with digits/names/years but no IDs are flagged for review
  names      names from places/<place>/names.yaml are written the right way for the language
  length     total words in range for 4-5 minutes
  turns      no turn over 45 words, no sentence over 25 words
  phrases    no banned brochure phrases
  hinglish   English share in range, no bookish Hindi
  digits     no digits (numbers are written as words)
  balance    neither host over 60% of words; no host with 3+ turns in a row
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from evals.text_normalize import strip_tags  # noqa: E402

# Starting values (PLAN.md). Word ranges per language: Hindi packs fewer words per minute
# than English in many voices; re-measure with the chosen voices and record in PROGRESS.md.
WORD_RANGE = {"en": (600, 800), "hing": (600, 820), "es": (600, 800)}
MAX_TURN_WORDS = 45
MAX_SENTENCE_WORDS = 25
ENGLISH_SHARE = (0.10, 0.45)  # Hinglish, mixed form: hard fail outside this
ENGLISH_TARGET = (0.20, 0.35)  # warning outside this; tune with Parth's ratings (H4)
MAX_HOST_SHARE = 0.60

BANNED = [
    r"sweep you off your feet", r"pure magic", r"unforgettable(?: culinary)? journey",
    r"symphony of flavou?rs", r"hidden gem", r"must[- ]visit", r"rich culture and heritage",
    r"feast for the senses", r"step back in time", r"let the magic", r"something for everyone",
    r"a world of its own", r"like never before", r"in the heart of",
]
HINDI_BLOCKLIST = [
    "आगंतुक", "पुनर्निर्माण", "मंत्रमुग्ध", "प्रामाणिक", "अविस्मरणीय", "दर्शनीय", "समृद्ध", "धरोहर",
    "अद्भुत", "विरासत", "सांस्कृतिक", "पर्यटक", "कृपया", "ध्यान दें", "अत्यंत", "मनमोहक",
]

_SENT = re.compile(r"(?<=[.!?।…])\s+")
_LATIN_WORD = re.compile(r"\b[A-Za-z][A-Za-z'\-]*\b")
_DEVA_WORD = re.compile(r"[ऀ-ॿ]+")
_DIGIT = re.compile(r"[0-9०-९]")
# Signs that a turn states a fact: years, dates, records, superlatives, "built by".
_CLAIM = re.compile(
    r"\b(?:(?:nineteen|eighteen|seventeen|sixteen|fifteen|fourteen|twenty|two thousand)\s+\w+|"
    r"UNESCO|century|centuries|built|founded|established|oldest|largest|first|million|"
    r"kilomet\w*|percent)\b|सदी|सदियों|बनवाया|बनाया|बसाया|बना था|सबसे पुराना|सबसे बड़ा|किलोमीटर",
    re.I)


def _words(text: str) -> list[str]:
    return strip_tags(text).replace("…", " ").split()


def load_place(slug: str) -> tuple[dict, list[dict]]:
    base = ROOT / "places" / slug
    dossier = json.loads((base / "dossier.json").read_text(encoding="utf-8"))
    names = yaml.safe_load((base / "names.yaml").read_text(encoding="utf-8"))["names"] if (base / "names.yaml").exists() else []
    return dossier, names


def check_script(script: dict, dossier: dict | None = None, names: list[dict] | None = None) -> dict:
    if dossier is None:
        dossier, names = load_place(script["place"])
    lang = script.get("lang", "en")
    turns = script["turns"]
    facts = {f["id"]: f for f in dossier["facts"]}
    problems: dict[str, list[str]] = {k: [] for k in
                                      ("facts", "names", "length", "turns", "phrases", "hinglish", "digits", "balance")}
    warnings: list[str] = []

    # facts
    used = set()
    for i, t in enumerate(turns, 1):
        for fid in t.get("facts") or []:
            used.add(fid)
            if fid not in facts:
                problems["facts"].append(f"turn {i}: unknown fact id {fid}")
            elif facts[fid]["confidence"] == "low":
                problems["facts"].append(f"turn {i}: uses low-confidence fact {fid}")
        if not t.get("facts") and _CLAIM.search(strip_tags(t["text"])):
            problems["facts"].append(f"turn {i}: states a fact but lists no fact id")
    # names
    for i, t in enumerate(turns, 1):
        text = strip_tags(t["text"])
        for n in names or []:
            if lang == "hing" and re.search(rf"\b{re.escape(n['latin'])}\b", text, re.I):
                problems["names"].append(f"turn {i}: '{n['latin']}' should be written {n['devanagari']}")
    # length / turns
    total = sum(len(_words(t["text"])) for t in turns)
    lo, hi = WORD_RANGE.get(lang, (600, 800))
    if not lo <= total <= hi:
        problems["length"].append(f"{total} words, want {lo}-{hi}")
    for i, t in enumerate(turns, 1):
        n = len(_words(t["text"]))
        if n > MAX_TURN_WORDS:
            problems["turns"].append(f"turn {i}: {n} words")
        for s in _SENT.split(strip_tags(t["text"])):
            if len(s.split()) > MAX_SENTENCE_WORDS:
                problems["turns"].append(f"turn {i}: sentence of {len(s.split())} words")
    # phrases
    blob = " ".join(strip_tags(t["text"]) for t in turns)
    for pat in BANNED:
        if re.search(pat, blob, re.I):
            problems["phrases"].append(pat)
    # hinglish
    if lang == "hing":
        latin = len(_LATIN_WORD.findall(blob))
        deva = len(_DEVA_WORD.findall(blob))
        share = latin / (latin + deva) if latin + deva else 0
        if not ENGLISH_SHARE[0] <= share <= ENGLISH_SHARE[1]:
            problems["hinglish"].append(f"English share {share:.0%}, want {ENGLISH_SHARE[0]:.0%}-{ENGLISH_SHARE[1]:.0%}")
        if not ENGLISH_TARGET[0] <= share <= ENGLISH_TARGET[1]:
            warnings.append(f"English share {share:.0%}, target {ENGLISH_TARGET[0]:.0%}-{ENGLISH_TARGET[1]:.0%}")
        for w in HINDI_BLOCKLIST:
            if w in blob:
                problems["hinglish"].append(f"bookish word {w}")
    else:
        share = None
    # digits
    for i, t in enumerate(turns, 1):
        if _DIGIT.search(strip_tags(t["text"])):
            problems["digits"].append(f"turn {i}")
    # balance
    by_host: dict[str, int] = {}
    for t in turns:
        by_host[t["host"]] = by_host.get(t["host"], 0) + len(_words(t["text"]))
    for h, n in by_host.items():
        if total and n / total > MAX_HOST_SHARE:
            problems["balance"].append(f"host {h} has {n / total:.0%} of words")
    run = 1
    for a, b in zip(turns, turns[1:]):
        run = run + 1 if a["host"] == b["host"] else 1
        if run >= 3:
            problems["balance"].append("same host 3 turns in a row")
            break
    if not used:
        warnings.append("no fact ids listed at all")

    return {
        "passed": not any(problems.values()),
        "problems": {k: v for k, v in problems.items() if v},
        "warnings": warnings,
        "stats": {"words": total, "turns": len(turns), "facts_used": sorted(used),
                  "english_share": round(share, 3) if share is not None else None,
                  "host_words": by_host},
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Hard checks on a script JSON")
    ap.add_argument("script", type=Path)
    args = ap.parse_args()
    script = json.loads(args.script.read_text(encoding="utf-8"))
    print(json.dumps(check_script(script), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
