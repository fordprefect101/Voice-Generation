"""Does giving the voice engine the previous line make delivery better?

Speaks the same short section of a script three ways:
  A  Maya, every line on its own
  B  Maya, each host continuing from their own last spoken line
  C  Fish S2 Pro, both hosts generated together as one conversation

Writes output/context_test/results.json and three MP3s with neutral names, so they can
be compared by ear without knowing which is which (the answer is in blind_key.json).

  .venv-mlx/bin/python evals/run_context_test.py <run folder> --turns 3 4 5
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from pydub import AudioSegment  # noqa: E402

from evals.delivery_metrics import measure, speaker_embedding  # noqa: E402
from evals.listen_back import score_clip  # noqa: E402
from pipeline.backends.base import Voice, get_engine  # noqa: E402
from pipeline.mix import trim_silence  # noqa: E402
from pipeline.stitch import normalize_loudness  # noqa: E402
from run_bakeoff import run_line  # noqa: E402
from run_episode import PART_GAP_MS, split_for_voice  # noqa: E402

OUT = ROOT / "output" / "context_test"
MAYA_VOICES = {"M": "Anirban", "F": "Vaidehi"}
REF_SECONDS = (3.0, 10.0)  # the length Maya's documentation asks for
FISH_REFS = ROOT / "voices" / "refs" / "hinglish_lively"
FISH_GEN = {"temperature": 0.9, "top_p": 0.85, "chunk_length": 600}


def names_in(text: str, names: list[dict]) -> list[str]:
    return [n["devanagari"] for n in names if n["devanagari"] in text]


def build_section(rows: list[dict], clips: list[Path], out: Path) -> Path:
    """Join the row clips using the script's own pauses."""
    section = AudioSegment.empty()
    for row, clip in zip(rows, clips):
        section += trim_silence(AudioSegment.from_wav(clip)).set_frame_rate(44100).set_channels(1)
        section += AudioSegment.silent(duration=int(row.get("pause_after_ms") or 300), frame_rate=44100)
    wav = out / "section.wav"
    section.export(wav, format="wav")
    return wav


def run_maya(rows: list[dict], names: list[dict], out: Path, with_context: bool) -> tuple[Path, list[Path], list[dict]]:
    out.mkdir(parents=True, exist_ok=True)
    engine = get_engine("maya_mlx", None)
    refs: dict[str, tuple[str, str]] = {}
    clips, reports = [], []
    for i, row in enumerate(rows, 1):
        host = row["host"]
        joined = AudioSegment.empty()
        for k, part in enumerate(split_for_voice(row["spoken"])):
            if with_context and host in refs:
                voice = Voice(ref_audio=refs[host][0], ref_text=refs[host][1], ref_lang="hi")
            else:
                voice = Voice(builtin=MAYA_VOICES[host])
            r = run_line(engine, voice, part, names_in(part, names), out / f"row_{i:03d}_{host}_p{k}.wav",
                         lang="hi", asr_lang="hi")
            reports.append({"row": i, "host": host, "clarity": r["clarity"], "passed": r["passed"], "tries": r["tries"]})
            print(f"  {out.name} row {i} part {k}: clarity={r['clarity']:.2f} pass={r['passed']}", flush=True)
            audio = AudioSegment.from_wav(r["clip"])
            if k:
                joined += AudioSegment.silent(duration=PART_GAP_MS, frame_rate=joined.frame_rate)
            joined += trim_silence(audio)
            # Only a clean clip of a real line may become the next line's context.
            if row["kind"] == "line" and r["passed"] and REF_SECONDS[0] <= len(audio) / 1000 <= REF_SECONDS[1]:
                refs[host] = (str(r["clip"]), part)
        path = out / f"row_{i:03d}_{host}.wav"
        joined.export(path, format="wav")
        clips.append(path)
    engine.unload()
    return build_section(rows, clips, out), clips, reports


def run_fish(rows: list[dict], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    wav = out / "section.wav"
    if wav.exists():
        return wav
    texts = json.loads((FISH_REFS / "ref_texts.json").read_text(encoding="utf-8"))
    # Fish takes one reference, so it gets both voices in one clip with each one's words tagged.
    male = AudioSegment.from_wav(FISH_REFS / "male_ref.wav").set_frame_rate(44100).set_channels(1)
    female = AudioSegment.from_wav(FISH_REFS / "female_ref.wav").set_frame_rate(44100).set_channels(1)
    ref = out / "both_voices_ref.wav"
    (male + AudioSegment.silent(duration=300, frame_rate=44100) + female).export(ref, format="wav")
    voice = Voice(ref_audio=str(ref), ref_text=f"<|speaker:0|>{texts['male']}\n<|speaker:1|>{texts['female']}")
    text = "\n".join(f"<|speaker:{0 if r['host'] == 'M' else 1}|>{r['spoken']}" for r in rows)
    engine = get_engine("fish_mlx", None)
    audio = engine.synthesize(text, voice, lang="hi", seed=0, **FISH_GEN)
    engine.write(audio, wav)
    engine.unload()
    return wav


def voice_stability(rows: list[dict], clips: list[Path]) -> dict:
    """How far each host's later lines wander from that host's first line (0 = identical)."""
    out = {}
    for host in "MF":
        paths = [c for r, c in zip(rows, clips) if r["host"] == host and r["kind"] == "line"]
        if len(paths) < 2:
            continue
        first = speaker_embedding(paths[0])
        dist = [1 - float(np.dot(first, e) / (np.linalg.norm(first) * np.linalg.norm(e)))
                for e in map(speaker_embedding, paths[1:])]
        out[host] = {"mean": round(float(np.mean(dist)), 3), "max": round(float(np.max(dist)), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--turns", type=int, nargs="+", default=[3, 4, 5])
    args = ap.parse_args()
    script = json.loads((args.run / "spoken.json").read_text(encoding="utf-8"))
    rows = [t for t in script["turns"] if t["source_turn"] in args.turns]
    rows[-1] = {**rows[-1], "pause_after_ms": 300}
    names = yaml.safe_load((ROOT / "places" / script["place"] / "names.yaml").read_text(encoding="utf-8"))["names"]
    full_text = " ".join(r["spoken"] for r in rows)
    words = len(full_text.split())

    sections, stability, line_reports = {}, {}, {}
    for key, with_context in (("A_maya", False), ("B_maya_context", True)):
        print(f"[{key}]", flush=True)
        sections[key], clips, line_reports[key] = run_maya(rows, names, OUT / key, with_context)
        try:
            stability[key] = voice_stability(rows, clips)
        except Exception as e:  # noqa: BLE001  (the speaker model may be unavailable)
            stability[key] = {"skipped": str(e)}
    print("[C_fish_conversation]", flush=True)
    sections["C_fish_conversation"] = run_fish(rows, OUT / "C_fish_conversation")

    results = {}
    for key, wav in sections.items():
        heard = score_clip(wav, full_text, names=names_in(full_text, names), language="hi")
        results[key] = {**measure(wav, words=words), "clarity": heard["clarity"], "transcript": heard["transcript"],
                        "voice_stability": stability.get(key), "lines": line_reports.get(key)}
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    labels = ["X", "Y", "Z"]
    random.shuffle(labels)
    blind = OUT / "blind"
    shutil.rmtree(blind, ignore_errors=True)
    blind.mkdir(parents=True)
    key_map = {}
    for label, (key, wav) in zip(labels, sections.items()):
        normalize_loudness(wav, blind / f"version_{label}.mp3")
        key_map[label] = key
    (OUT / "blind_key.json").write_text(json.dumps(key_map, indent=2) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
