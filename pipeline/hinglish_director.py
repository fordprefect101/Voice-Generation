"""Hinglish director: decide how each line should be performed (expressiveness plan, step 2).

The writing model reads the whole conversation and returns, per turn:
  emotion     one of EMOTIONS
  intensity   1 (light) .. 3 (strong)
  fish_text   the SAME words, with Fish S2 acting tags placed in them:
              at most one delivery tag at the start, [emphasis] before 1-2 key words,
              [short pause] where a speaker would really stop

Then for_engine() turns that into what each voice engine understands:
  fish_mlx    fish_text as is (free-form [tags])
  maya_mlx    one start tag Maya documents ([excited], [laughs], [whispers]) + [pause] tags
  rumik_mlx   a delivery description ("excited, Hindi accent, fast pace") + <laugh>/<chuckle>

The words are never changed: if the model alters them, that turn falls back to
the original text with only a start tag.
"""
from __future__ import annotations

import json
import re

from evals.text_normalize import strip_tags
from pipeline.llm import chat_json

EMOTIONS = ["excited", "curious", "amused", "warm", "awed", "surprised", "calm", "teasing"]
FISH_START = {
    "excited": "[excited]", "curious": "[curious]", "amused": "[chuckle]", "warm": "[warm]",
    "awed": "[soft awe]", "surprised": "[surprised]", "calm": None, "teasing": "[playful]",
}

SYSTEM = f"""You direct two hosts of a Hinglish travel audio show, voiced by a text-to-speech engine.
For every turn, decide the performance. The listener hears it once, so delivery carries the
fun: reactions should sound like reactions, reveals like reveals, jokes like jokes.

Return for each turn:
- "emotion": one of {EMOTIONS}
- "intensity": 1 (light), 2 (clear), 3 (strong). Vary it; not everything is 3.
- "fish_text": the turn's text with acting tags inserted. Rules:
  * Keep every word, letter and punctuation mark exactly as given. Only insert tags.
  * At most one delivery tag at the very start, e.g. [excited], [curious], [chuckle], [surprised],
    [soft awe], [playful], [warm], [low voice]. Omit it for calm turns.
  * [emphasis] directly before the 1-2 words that carry the point (a name, a surprise, a punchline).
  * [short pause] only where a person would really stop: before a reveal or after "सुनो".
  * At most 4 tags per turn.
Return JSON: {{"turns": [{{"i": 1, "emotion": "...", "intensity": 2, "fish_text": "..."}}, ...]}}"""


def _same_words(a: str, b: str) -> bool:
    norm = lambda s: re.sub(r"\s+", " ", strip_tags(s)).strip()
    return norm(a) == norm(b)


def direct(turns: list[dict], *, tag: str = "hinglish-director") -> list[dict]:
    """turns: [{"host": "M", "text": "..."}] -> same list with emotion, intensity, fish_text."""
    body = "\n".join(f"{i}. {t['host']}: {strip_tags(t['text'])}" for i, t in enumerate(turns, 1))
    out = chat_json(SYSTEM, body, tag=tag, temperature=0.4)
    by_i = {int(r["i"]): r for r in out.get("turns", [])}
    result = []
    for i, t in enumerate(turns, 1):
        r = by_i.get(i, {})
        emotion = r.get("emotion") if r.get("emotion") in EMOTIONS else "calm"
        intensity = min(3, max(1, int(r.get("intensity") or 1)))
        text = strip_tags(t["text"])
        fish = r.get("fish_text") or ""
        fell_back = not _same_words(fish, text)
        if fell_back:
            start = FISH_START.get(emotion)
            fish = f"{start} {text}" if start else text
        result.append({**t, "emotion": emotion, "intensity": intensity, "fish_text": fish,
                       "director_fallback": fell_back})
    return result


# --- Per-engine rendering -----------------------------------------------------------

_RUMIK_TONE = {"excited": "excited", "surprised": "excited", "amused": "happy", "teasing": "happy",
               "warm": "happy", "curious": "happy", "awed": "happy", "calm": "professional"}
_RUMIK_PACE = {"excited": "fast", "surprised": "fast", "teasing": "fast", "awed": "slow", "calm": "steady"}


def for_engine(turn: dict, engine: str) -> tuple[str, str | None]:
    """Return (text to speak, delivery description or None) for one directed turn."""
    plain = strip_tags(turn["text"])
    emo, level = turn.get("emotion", "calm"), int(turn.get("intensity", 1))
    if engine == "fish_mlx":
        return turn["fish_text"], None
    if engine == "maya_mlx":
        start = {"excited": "[excited]", "surprised": "[excited]", "amused": "[laughs]" if level >= 2 else None,
                 "teasing": "[laughs]" if level >= 3 else None, "awed": "[whispers]" if level >= 3 else None}.get(emo)
        text = re.sub(r"\[short pause\]", "[pause 0.4s]", turn["fish_text"])
        text = re.sub(r"\[(?!pause )[^\]]*\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return (f"{start} {text}" if start else text), None
    if engine == "rumik_mlx":
        desc = f"{_RUMIK_TONE.get(emo, 'happy')}, Hindi accent, {_RUMIK_PACE.get(emo, 'steady')} pace"
        laugh = {3: "<laugh> ", 2: "<chuckle> "}.get(level, "") if emo in ("amused", "teasing") else ""
        return laugh + plain, desc
    return plain, None


def main() -> None:
    """Direct the Hinglish test lines: writes evals/hinglish_lines_directed.json."""
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parents[1]
    lines = yaml.safe_load((root / "evals" / "hinglish_lines.yaml").read_text(encoding="utf-8"))["lines"]
    turns = [{"id": l["id"], "host": l["host"], "text": l["mixed"]} for l in lines]
    directed = direct(turns, tag="direct-test-lines")
    out = root / "evals" / "hinglish_lines_directed.json"
    out.write_text(json.dumps(directed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for d in directed:
        print(d["id"], d["host"], d["emotion"], d["intensity"], "FALLBACK" if d["director_fallback"] else "", d["fish_text"])


if __name__ == "__main__":
    main()
