"""Judge model for scripts (PLAN.md Phase 6, Layer B).

Scores a script 1-5 on seven dimensions with one sentence of reasoning each.
Calibrated against Parth's ratings in evals/judge_calibration/ (step 6.3):
JUDGE_NOTES below is where calibration adjustments go.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.llm import chat_json  # noqa: E402

DIMENSIONS = {
    "hook": "Would a listener stay past the first 15 seconds?",
    "specificity": "Could this script be about any other place? (5 = only this place)",
    "surprise": "Is there something the listener will repeat to a friend?",
    "senses": "Can the listener picture being there: sights, sounds, smells, tastes?",
    "chemistry": "Two real people talking, or one essay split in two?",
    "spoken": "Would a person really say these sentences aloud?",
    "pull": "Does the ending make them want the next episode?",
}

# Adjustments learned from calibration against Parth's ratings go here.
JUDGE_NOTES = """- Be harsh. A 3 is an ordinary competent script. A 5 is rare.
- Brochure language ("rich heritage", "magical", "vibrant") caps specificity and spoken at 2.
- A fact list with reactions in between is not chemistry: cap at 2.
"""


def judge_system(lang: str) -> str:
    dims = "\n".join(f"- {k}: {q}" for k, q in DIMENSIONS.items())
    style = (ROOT / "config" / "style" / f"{lang}.md")
    style_text = style.read_text(encoding="utf-8") if style.exists() else ""
    return f"""You judge scripts for a two-host travel audio show, 4-5 minutes per episode.
Listeners hear it once, with no visuals. Score each dimension 1-5:
{dims}

{JUDGE_NOTES}
Language rules the script must follow:
{style_text}

Return JSON: {{"scores": {{"<dimension>": {{"score": n, "why": "one sentence"}}, ...}},
"weakest_moments": ["quote a weak line and say why", ...], "average": n}}"""


def judge(script: dict, *, tag: str = "judge") -> dict:
    lang = script.get("lang", "en")
    body = "\n".join(f"{t['host']}: {t['text']}" for t in script["turns"])
    out = chat_json(judge_system(lang), body, tag=tag, temperature=0.2)
    scores = [v["score"] for v in out.get("scores", {}).values() if isinstance(v, dict)]
    out["average"] = round(sum(scores) / len(scores), 2) if scores else 0
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("script", type=Path)
    a = ap.parse_args()
    print(json.dumps(judge(json.loads(a.script.read_text(encoding="utf-8"))), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
