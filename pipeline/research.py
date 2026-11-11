"""Stage 1: research a place and write its fact sheet and name list (PLAN.md Phase 4).

Reads places/<slug>/source/* (any text format), searches the web through the
LLM provider's search tool, and writes:
  places/<slug>/dossier.json   facts, each with sources and a confidence mark
  places/<slug>/names.yaml     every name with Latin and Devanagari spelling

Confidence: high = two independent sources agree or one official source;
medium = one reasonable source; low = one weak source or sources disagree
(kept in the file, never used by the writer).

Needs OpenAI (Responses API with web_search) for now. If no key works, the
stage stops; the model running PLAN.md then researches in-session and saves
the same format (see places/chokhi-dhani/dossier.json for an example).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from pipeline.llm import LLMUnavailable, _extract_json, _load_env, _spend, settings

ROOT = Path(__file__).resolve().parents[1]

RESEARCH_PROMPT = """Research the place below for a two-host travel audio episode (4-5 minutes).
Search the web. Collect 25-35 facts, each a single checkable claim. This is material for
storytelling, not a guidebook. Aim for this mix:
- at least 3 surprises: things most visitors do not know, myths that turn out false, odd details;
- at least 8 stories with people in them: who built it, who fought over it, legends, rituals;
- at least 5 senses: what a visitor sees, hears, smells and tastes there, specifically;
- 3-5 local words and what they mean;
- at most 4 practical details (timings, dress rules) - never addresses, phone numbers,
  coordinates, ticket prices or official contact pages;
- numbers and dates only where they make a story (with a source).
Prefer fewer, richer facts over many dry ones.
For every fact give its source URLs and a confidence mark:
  high = two independent sources agree, or one official source
  medium = one reasonable source
  low = one weak source, or sources disagree
Where sources disagree, say so in "note" and mark low or medium.
Treat the visitor's own notes below as claims to check, not as facts.

Also list every name likely to be spoken: places, people, dishes, dances, local words,
with the normal Latin spelling, the correct Devanagari spelling, and what it is.

Return JSON:
{"facts": [{"id": "x-01", "claim": "...", "kind": "history|story|people|place|senses|culture|food|language|practical|surprise",
            "confidence": "high|medium|low", "sources": ["url", ...], "note": "optional"}],
 "names": [{"latin": "...", "devanagari": "...", "what": "..."}]}"""


def _source_text(slug: str, limit: int = 20000) -> str:
    d = ROOT / "places" / slug / "source"
    if not d.exists():
        return ""
    parts = []
    for p in sorted(d.iterdir()):
        if p.suffix.lower() in (".txt", ".md", ".json", ".csv", ".yaml", ".yml"):
            parts.append(f"--- {p.name}\n{p.read_text(encoding='utf-8', errors='ignore')}")
    return "\n".join(parts)[:limit]


def build_dossier(slug: str, place: str | None = None, city: str = "", country: str = "") -> dict:
    golden = yaml.safe_load((ROOT / "evals" / "golden_places.yaml").read_text(encoding="utf-8"))["places"]
    meta = next((g for g in golden if g["slug"] == slug), {})
    place = place or meta.get("name") or slug.replace("-", " ").title()
    city = city or meta.get("city", "")
    country = country or meta.get("country", "")
    provider, model = settings()
    _load_env()
    if provider != "openai" or not os.environ.get("OPENAI_API_KEY"):
        raise LLMUnavailable("research needs a working OPENAI_API_KEY (web search)")
    import openai
    user = f"Place: {place}, {city}, {country}\n\nVisitor's own notes:\n{_source_text(slug) or '(none)'}"
    try:
        resp = openai.OpenAI().responses.create(
            model=model, tools=[{"type": "web_search"}],
            input=[{"role": "system", "content": RESEARCH_PROMPT}, {"role": "user", "content": user}])
    except openai.AuthenticationError:
        raise LLMUnavailable("OpenAI key rejected (401). Add a working OPENAI_API_KEY to .env") from None
    _spend(model, resp.usage.input_tokens, resp.usage.output_tokens, f"research-{slug}")
    data = _extract_json(resp.output_text)
    dossier = {"place": place, "slug": slug, "city": city, "country": country,
               "method": f"pipeline/research.py ({model} + web_search)", "facts": data["facts"]}
    base = ROOT / "places" / slug
    base.mkdir(parents=True, exist_ok=True)
    (base / "dossier.json").write_text(json.dumps(dossier, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not (base / "names.yaml").exists():
        (base / "names.yaml").write_text(yaml.safe_dump({"names": data.get("names", [])}, allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")
    return dossier
