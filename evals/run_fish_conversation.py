"""Speak a whole script with Fish S2 Pro as one conversation.

Both hosts are generated in order, and every new section hears all the text and audio
before it. Each section is saved as soon as it is made, then all are joined and checked.

  .venv-mlx/bin/python evals/run_fish_conversation.py <source run folder> <new run folder> [--direct]

--direct adds acting notes to each main line (the words stay the same) and saves them in
directed.json, so running again reuses the same notes.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from pydub import AudioSegment  # noqa: E402

from evals.delivery_metrics import measure  # noqa: E402
from evals.listen_back import score_clip  # noqa: E402
from evals.text_normalize import strip_tags  # noqa: E402
from pipeline.backends.base import get_engine, seed_everything  # noqa: E402
from pipeline.hinglish_director import direct  # noqa: E402
from pipeline.mix import overlay_section_beds  # noqa: E402
from pipeline.stitch import normalize_loudness  # noqa: E402

REFS = ROOT / "voices" / "refs" / "hinglish_lively"
GEN = {"temperature": 0.9, "top_p": 0.85, "chunk_length": 600}
SECTION_GAP_MS = 120
SPEAKER_TAG = "<|speaker:"
# Spellings Fish says more accurately. Only this engine uses them; the script is not changed.
FISH_SPELLINGS = {"पॉटर्स": "potters", "pure": "प्योर", "puppets": "पपेट्स", "puppet": "पपेट"}


def both_voices_ref(out: Path) -> tuple[Path, str]:
    """Fish takes one reference, so it gets both voices in one clip with each one's words tagged."""
    texts = json.loads((REFS / "ref_texts.json").read_text(encoding="utf-8"))
    male = AudioSegment.from_wav(REFS / "male_ref.wav").set_frame_rate(44100).set_channels(1)
    female = AudioSegment.from_wav(REFS / "female_ref.wav").set_frame_rate(44100).set_channels(1)
    path = out / "both_voices_ref.wav"
    (male + AudioSegment.silent(duration=300, frame_rate=44100) + female).export(path, format="wav")
    return path, f"{SPEAKER_TAG}0|>{texts['male']}\n{SPEAKER_TAG}1|>{texts['female']}"


def plain(section: str) -> str:
    """A section's words without the speaker labels or acting notes."""
    return strip_tags(re.sub(r"<\|speaker:\d+\|>", " ", section))


def fish_spelling(text: str) -> str:
    for old, new in FISH_SPELLINGS.items():
        text = re.sub(rf"(?<![A-Za-z]){re.escape(old)}(?![A-Za-z])", new, text, flags=re.I)
    return text


def spoken_lines(script: dict, run: Path, directed: bool) -> list[str]:
    """Each row as Fish should read it. Reactions get an ending mark so they are not skipped."""
    rows = [{"host": t["host"], "text": fish_spelling(t["spoken"])} for t in script["turns"]]
    if directed:
        cache = run / "directed.json"
        if not cache.exists():
            cache.write_text(json.dumps(direct(rows, tag="fish-conversation-director"), ensure_ascii=False, indent=2)
                             + "\n", encoding="utf-8")
        notes = json.loads(cache.read_text(encoding="utf-8"))
        if [n["text"] for n in notes] != [r["text"] for r in rows]:
            raise ValueError(f"{cache} does not match this script")
    out = []
    for i, (turn, row) in enumerate(zip(script["turns"], rows)):
        if turn["kind"] == "reaction":
            words = row["text"]
            out.append(words if words[-1] in "?!.।" else words + ("!" if "वाह" in words or words == "ओहो" else "."))
        else:
            out.append(notes[i]["fish_text"] if directed else row["text"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--direct", action="store_true", help="add acting notes to the main lines")
    args = ap.parse_args()
    parts = args.run / "sections"
    parts.mkdir(parents=True, exist_ok=True)
    for name in ("script.json", "spoken.json", "script_eval.json", "script_review.md"):
        shutil.copy(args.source / name, args.run / name)
    script = json.loads((args.run / "spoken.json").read_text(encoding="utf-8"))
    lines = spoken_lines(script, args.run, args.direct)
    text = "\n".join(f"{SPEAKER_TAG}{0 if t['host'] == 'M' else 1}|>{line}" for t, line in zip(script["turns"], lines))

    engine = get_engine("fish_mlx", None)
    engine.load()
    seed_everything(0)
    ref, ref_text = both_voices_ref(args.run)
    sections = engine._model._split_generation_text(text, GEN["chunk_length"])
    print(f"{len(sections)} sections", flush=True)
    t0 = time.time()
    wavs = []
    for i, result in enumerate(engine._model.generate(text=text, ref_audio=engine._ref(str(ref)), ref_text=ref_text,
                                                      verbose=False, **GEN), 1):
        wav = parts / f"section_{i:03d}.wav"
        engine.write(np.asarray(result.audio), wav)
        wavs.append(wav)
        print(f"  section {i}/{len(sections)}: {result.audio_duration} audio, "
              f"{(time.time() - t0) / 60:.1f} min so far, memory peak {result.peak_memory_usage:.1f} GB", flush=True)
    minutes = round((time.time() - t0) / 60, 1)
    engine.unload()

    episode = AudioSegment.empty()
    for wav in wavs:
        if len(episode):
            episode += AudioSegment.silent(duration=SECTION_GAP_MS, frame_rate=44100)
        episode += AudioSegment.from_wav(wav).set_frame_rate(44100).set_channels(1)
    mixed = overlay_section_beds(episode, [(0, len(episode), "default")])
    full = args.run / "episode.wav"
    mixed.export(full, format="wav")
    normalize_loudness(full, args.run / "episode.mp3")

    rows = []
    for i, (wav, section) in enumerate(zip(wavs, sections), 1):
        words = plain(section)
        heard = score_clip(wav, words, names=[], language="hi")
        rows.append({"section": i, "clarity": heard["clarity"], "passed": heard["passed"], "script": words,
                     "transcript": heard["transcript"], **measure(wav, words=len(words.split()))})
        print(f"  checked section {i}: clarity={heard['clarity']:.2f}", flush=True)
    summary = {"sections": len(rows), "passed": sum(r["passed"] for r in rows),
               "mean_clarity": round(float(np.mean([r["clarity"] for r in rows])), 3),
               "minutes": minutes, "episode_minutes": round(len(episode) / 60000, 2), "engine": "fish_mlx_conversation"}
    (args.run / "audio_eval.json").write_text(
        json.dumps({"summary": summary, "sections": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("DONE", summary, flush=True)


if __name__ == "__main__":
    main()
