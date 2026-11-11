"""Listen-back: did the voice engine say what the script says?

score_clip() transcribes a clip, folds both texts to one common form
(evals/text_normalize.py) and reports:
  clarity     1 - character error rate between script and transcript (0..1)
  names       pass/fail per name, by best partial match in the transcript
  audio       basic health checks (evals/audio_checks.py)
  passed      clarity, every name, and audio all pass
"""
from __future__ import annotations

from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from evals.audio_checks import check_audio
from evals.text_normalize import drop_numbers, fold, strip_tags, word_count
from evals.transcribe import transcribe

# Starting thresholds from PLAN.md; tuned values are recorded in PROGRESS.md.
CLARITY_PASS = 0.85
NAME_PASS = 80.0


def clarity(script: str, transcript: str) -> float:
    """1 - character error rate, after folding. Numbers are left out on both
    sides: Whisper writes "1990" where the script says "Nineteen ninety"."""
    a = drop_numbers(fold(script)).replace(" ", "")
    b = drop_numbers(fold(transcript)).replace(" ", "")
    if not a:
        return 0.0
    return max(0.0, 1.0 - Levenshtein.distance(a, b) / len(a))


def name_score(name: str, transcript: str) -> float:
    """Best match of the name against same-length word groups of the transcript.

    Comparing against whole word groups (not any substring) stops short names
    matching look-alike fragments. Spaces are ignored inside a group, because
    speech recognition may split or join compound names ("Chokidahani").
    """
    n = fold(name).replace(" ", "")
    words = fold(transcript).split()
    if not n:
        return 100.0
    if not words:
        return 0.0
    k = max(1, len(fold(name).split()))
    best = 0.0
    for size in range(max(1, k - 1), k + 2):
        for i in range(0, max(1, len(words) - size + 1)):
            best = max(best, fuzz.ratio(n, "".join(words[i:i + size])))
    return best


def score_text(script: str, transcript: str, names: list[str] | None = None,
               clarity_pass: float = CLARITY_PASS, name_pass: float = NAME_PASS) -> dict:
    c = clarity(script, transcript)
    name_rows = []
    for nm in names or []:
        s = name_score(nm, transcript)
        name_rows.append({"name": nm, "score": round(s, 1), "ok": s >= name_pass})
    return {
        "clarity": round(c, 3),
        "clarity_ok": c >= clarity_pass,
        "names": name_rows,
        "names_ok": all(r["ok"] for r in name_rows),
    }


def score_clip(path: str | Path, script: str, *, names: list[str] | None = None,
               language: str = "hi", asr_model: str | None = None,
               clarity_pass: float = CLARITY_PASS, name_pass: float = NAME_PASS) -> dict:
    transcript = transcribe(path, language=language, model=asr_model)
    row = score_text(script, transcript, names, clarity_pass, name_pass)
    audio = check_audio(path, words=word_count(script))
    row.update({
        "clip": str(path),
        "script": strip_tags(script),
        "transcript": transcript,
        "audio": audio,
        "passed": row["clarity_ok"] and row["names_ok"] and audio["ok"],
    })
    return row
