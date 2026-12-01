"""One command: place + language in, episode out (PLAN.md Phase 10).

Stages, each reading the previous stage's saved file in the run folder:
  research     places/<slug>/dossier.json, names.yaml      (needs an LLM key)
  angle        runs/<run>/angle.json                       (needs an LLM key)
  write        runs/<run>/script.json                      (needs an LLM key)
  script_eval  runs/<run>/script_eval.json                 (hard checks; judge if a key works)
  direct       runs/<run>/directed.json                    (tags and pauses per language rules)
  pronounce    runs/<run>/spoken.json                      (speak-forms per language)
  voice        runs/<run>/clips/turn_###_M.wav             (listen-back + retries per clip)
  assemble     runs/<run>/episode.wav, episode.mp3         (gaps, beds, loudness)

A stage whose output exists is skipped. --from <stage> re-runs from that stage on.

  .venv-mlx/bin/python run_episode.py chokhi-dhani --lang hing --run 2026-11-11-hing
  .venv-mlx/bin/python run_episode.py chokhi-dhani --lang hing --run 2026-11-11-hing --from voice

Voice settings come from config/languages/<lang>.yaml (engine, model, voices, form, tags),
or from a bake-off setup with --setup A1 (evals/hinglish_matrix.yaml, round A).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
STAGES = ["research", "angle", "write", "script_eval", "direct", "pronounce", "voice", "assemble"]


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _write(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def voice_config(lang: str, setup: str | None) -> dict:
    if setup:
        rnd, name = (setup.split("/") + [None])[:2] if "/" in setup else ("A", setup)
        matrix = yaml.safe_load((ROOT / "evals" / "hinglish_matrix.yaml").read_text(encoding="utf-8"))
        s = matrix["rounds"][rnd]["setups"][name]
        return {"engine": s["engine"], "model": s.get("model"), "voices": s["voices"],
                "form": s.get("form", matrix["rounds"][rnd].get("form", "mixed")),
                "tags": s.get("tags", matrix["rounds"][rnd].get("tags", False)), "tts_lang": s.get("lang", "hi"),
                "context_lines": s.get("context_lines", 0)}
    p = ROOT / "config" / "languages" / f"{lang}.yaml"
    if not p.exists():
        raise SystemExit(f"No {p}. Run the Phase 2 bake-off first, or pass --setup.")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


# --- Stages ------------------------------------------------------------------------

def stage_research(slug: str, run_dir: Path, lang: str) -> None:
    d = ROOT / "places" / slug / "dossier.json"
    if d.exists():
        return
    from pipeline.research import build_dossier
    build_dossier(slug)


def stage_angle(slug: str, run_dir: Path, lang: str) -> None:
    from pipeline.angle import pick_angle
    _write(run_dir / "angle.json", pick_angle(_read(ROOT / "places" / slug / "dossier.json")))


def stage_write(slug: str, run_dir: Path, lang: str) -> None:
    from pipeline.critic import improve
    from pipeline.writer import draft
    dossier = _read(ROOT / "places" / slug / "dossier.json")
    script = draft(dossier, _read(run_dir / "angle.json"), lang)
    script, history = improve(script)
    _write(run_dir / "script.json", script)
    _write(run_dir / "critique_history.json", history)


def stage_adapt(slug: str, run_dir: Path, lang: str) -> None:
    """Used instead of research, angle and write when the user's own script must be kept."""
    from pipeline.adapter import adapt_checked
    script, history = adapt_checked(slug, lang)
    _write(run_dir / "script.json", script)
    _write(run_dir / "adaptation_history.json", history)


def stage_adapt_eval(run_dir: Path, script: dict) -> None:
    """Faithfulness to the source decides pass or fail. Length, turn size, brochure-phrase
    and fact-id rules are for scripts we write ourselves, so they do not apply here."""
    from evals.adapt_checks import check_adaptation, write_review
    from evals.script_checks import check_script
    hard = check_script(script)
    hard["problems"] = {k: v for k, v in hard["problems"].items() if k in ("names", "hinglish", "digits")}
    hard["passed"] = not hard["problems"]
    adaptation = check_adaptation(script)
    _write(run_dir / "script_eval.json", {"hard": hard, "adaptation": adaptation})
    write_review(script, adaptation, run_dir / "script_review.md")
    if not hard["passed"] or not adaptation["passed"]:
        raise SystemExit(f"Adapted script failed checks. See {run_dir / 'script_review.md'}")


def stage_script_eval(slug: str, run_dir: Path, lang: str) -> None:
    from evals.script_checks import check_script
    script = _read(run_dir / "script.json")
    if script.get("mode") == "adapt":
        stage_adapt_eval(run_dir, script)
        return
    result = {"hard": check_script(script)}
    try:
        from evals.script_judge import judge
        result["judge"] = judge(script)
    except Exception as e:  # noqa: BLE001  (no key: hard checks only)
        result["judge"] = {"skipped": str(e)}
    _write(run_dir / "script_eval.json", result)
    if not result["hard"]["passed"]:
        raise SystemExit(f"Script failed hard checks: {result['hard']['problems']}")


def stage_direct(slug: str, run_dir: Path, lang: str, cfg: dict) -> None:
    """Per-language directing. Hinglish/Spanish: delivery tags from turn-level 'tag'
    fields when the language config enables tags (Phase 8 decides the rules).
    English: the existing Fish director handles its own scripts."""
    from pipeline.fish_timeline import assign_pause_after_ms
    from pipeline.models import ParsedTurn
    script = _read(run_dir / "script.json")
    turns = script["turns"]
    parsed = [ParsedTurn(index=i + 1, speaker=t["host"], text=t["text"]) for i, t in enumerate(turns)]
    pauses = assign_pause_after_ms(parsed)
    out = []
    for k, (t, p) in enumerate(zip(turns, pauses)):
        # Reactions land quickly: a short gap before one, and a short gap back to the speaker.
        if t.get("kind") == "reaction":
            p = 120
        elif k + 1 < len(turns) and turns[k + 1].get("kind") == "reaction":
            p = 80
        text = t["text"]
        if not cfg.get("tags"):
            from evals.text_normalize import strip_tags
            text = strip_tags(text)
        out.append({**t, "text": text, "pause_after_ms": p})
    _write(run_dir / "directed.json", {**script, "turns": out})


def stage_pronounce(slug: str, run_dir: Path, lang: str) -> None:
    from pipeline.pronounce import apply_pronunciations, lexicon_path, place_speak_forms
    script = _read(run_dir / "directed.json")
    extra = place_speak_forms(slug, lang)
    out = []
    for t in script["turns"]:
        text = apply_pronunciations(t["text"], path=str(lexicon_path(lang)))
        for row in sorted(extra, key=lambda r: -len(r["from"])):
            text = text.replace(row["from"], row["to"])
        out.append({**t, "spoken": text})
    _write(run_dir / "spoken.json", {**script, "turns": out})


MAX_PART_WORDS = 28
PART_GAP_MS = 180
MAX_CONTEXT_CLIP_MS = 12000


def split_for_voice(text: str) -> list[str]:
    """Break a long turn at sentence ends into parts of at most about MAX_PART_WORDS words.
    The words themselves never change."""
    parts: list[str] = []
    for sentence in re.split(r"(?<=[.!?।…])\s+", text.strip()):
        if parts and len(parts[-1].split()) + len(sentence.split()) <= MAX_PART_WORDS:
            parts[-1] += " " + sentence
        else:
            parts.append(sentence)
    return parts


def join_parts(results: list[dict], parts: list[str], wav: Path) -> dict:
    """Join a turn's spoken parts into one clip and combine their listen-back results."""
    from pydub import AudioSegment

    from pipeline.mix import trim_silence
    joined = AudioSegment.empty()
    for k, r in enumerate(results):
        if k:
            joined += AudioSegment.silent(duration=PART_GAP_MS, frame_rate=joined.frame_rate)
        joined += trim_silence(AudioSegment.from_wav(r["clip"]))
    joined.export(wav, format="wav")
    weights = [len(p.split()) for p in parts]
    return {"clarity": sum(r["clarity"] * w for r, w in zip(results, weights)) / sum(weights),
            "passed": all(r["passed"] for r in results),
            "tries": max(r["tries"] for r in results),
            "names": [n for r in results for n in r["names"]],
            "audio": {"problems": [x for r in results for x in r["audio"]["problems"]]},
            "transcript": " ".join(r["transcript"] for r in results)}


def stage_voice(slug: str, run_dir: Path, lang: str, cfg: dict) -> None:
    from pipeline.backends.base import get_engine
    from run_bakeoff import run_line, voice_from
    script = _read(run_dir / "spoken.json")
    names = yaml.safe_load((ROOT / "places" / slug / "names.yaml").read_text(encoding="utf-8"))["names"]
    key = "devanagari" if lang == "hing" else "latin"
    speak_key = {"en": "en_speak", "es": "es_speak"}.get(lang)
    engine = get_engine(cfg["engine"], cfg.get("model"))
    voices = {h: voice_from(v) for h, v in cfg["voices"].items()}
    asr_lang = {"hing": "hi", "en": "en", "es": "es"}[lang]
    rows, t0 = [], time.time()
    from pydub import AudioSegment
    context_lines = int(cfg.get("context_lines") or 0)
    conversation: list[tuple[str, str, str]] = []

    def speak(text: str, wav: Path) -> dict:
        # A name is present if its true spelling or its speak-form is in the line;
        # listen-back always checks for the true name.
        present = [n[key] for n in names
                   if n[key] in text or (speak_key and n.get(speak_key) and n[speak_key] in text)]
        gen = {"history": conversation[-context_lines:]} if context_lines and conversation else None
        r = run_line(engine, voices[t["host"]], text, present, wav,
                     lang=cfg.get("tts_lang", "hi" if lang == "hing" else lang), asr_lang=asr_lang, gen=gen)
        # Only clean, reasonably short clips are passed on as context for the next lines.
        if context_lines and r["passed"] and len(AudioSegment.from_wav(r["clip"])) <= MAX_CONTEXT_CLIP_MS:
            conversation.append((voices[t["host"]].builtin, text, str(r["clip"])))
        return r

    for i, t in enumerate(script["turns"], 1):
        wav = run_dir / "clips" / f"turn_{i:03d}_{t['host']}.wav"
        # Adapted scripts keep the user's long turns, so those are spoken in parts and joined.
        parts = split_for_voice(t["spoken"]) if script.get("mode") == "adapt" else [t["spoken"]]
        if len(parts) == 1:
            r = speak(parts[0], wav)
        else:
            part_results = [speak(p, run_dir / "clips" / "parts" / f"turn_{i:03d}_{t['host']}_p{k}.wav")
                            for k, p in enumerate(parts, 1)]
            r = join_parts(part_results, parts, wav)
        rows.append({"turn": i, "host": t["host"], "clarity": r["clarity"], "passed": r["passed"],
                     "tries": r["tries"], "names": r["names"], "audio": r["audio"]["problems"],
                     "transcript": r["transcript"]})
        print(f"  turn {i:>3} {t['host']}: clarity={r['clarity']:.2f} pass={r['passed']} tries={r['tries']}", flush=True)
    engine.unload()
    n = len(rows)
    _write(run_dir / "audio_eval.json", {
        "summary": {"turns": n, "passed": sum(r["passed"] for r in rows),
                    "mean_clarity": round(sum(r["clarity"] for r in rows) / n, 3),
                    "mean_tries": round(sum(r["tries"] for r in rows) / n, 2),
                    "names_failed": [f"turn {r['turn']}: {x['name']}" for r in rows for x in r["names"] if not x["ok"]],
                    "minutes": round((time.time() - t0) / 60, 1),
                    "engine": cfg["engine"], "voices": cfg["voices"]},
        "turns": rows})


def stage_assemble(slug: str, run_dir: Path, lang: str, with_beds: bool = True) -> None:
    from pydub import AudioSegment

    from pipeline.fish_timeline import clamp
    from pipeline.mix import append_with_crossfade, ensure_placeholder_beds, load_mix_config, overlay_section_beds, trim_silence
    from pipeline.stitch import normalize_loudness
    script = _read(run_dir / "spoken.json")
    cfg = load_mix_config()
    ensure_placeholder_beds()
    episode, spans = AudioSegment.empty(), []
    for i, t in enumerate(script["turns"], 1):
        clip = trim_silence(AudioSegment.from_wav(run_dir / "clips" / f"turn_{i:03d}_{t['host']}.wav"))
        clip = clip.set_frame_rate(44100).set_channels(1)
        start = len(episode)
        episode = append_with_crossfade(episode, clip, int(cfg["crossfade_ms"]))
        episode += AudioSegment.silent(duration=clamp(int(t.get("pause_after_ms") or 300), 0, 3000), frame_rate=44100)
        spans.append((start, len(episode), t.get("section") or "default"))
    if with_beds:
        episode = overlay_section_beds(episode, spans)
    wav = run_dir / "episode.wav"
    episode.export(wav, format="wav")
    normalize_loudness(wav, run_dir / "episode.mp3")
    print(f"Wrote {run_dir / 'episode.mp3'} ({len(episode) / 60000:.1f} min)")


OUTPUTS = {"angle": "angle.json", "write": "script.json", "script_eval": "script_eval.json",
           "direct": "directed.json", "pronounce": "spoken.json", "voice": "audio_eval.json",
           "assemble": "episode.mp3"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("place")
    ap.add_argument("--lang", required=True, choices=["en", "hing", "es"])
    ap.add_argument("--run", required=True, help="run folder name under places/<place>/runs/")
    ap.add_argument("--from", dest="from_stage", choices=STAGES, default=None)
    ap.add_argument("--until", choices=STAGES, default="assemble")
    ap.add_argument("--setup", default=None, help="use a bake-off setup instead of config/languages")
    ap.add_argument("--no-beds", action="store_true")
    ap.add_argument("--adapt", action="store_true",
                    help="keep the script in places/<place>/source/ and only adapt its wording")
    args = ap.parse_args()
    if args.adapt and args.lang == "en":
        ap.error("--adapt needs a target language other than English")

    run_dir = ROOT / "places" / args.place / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    start = STAGES.index(args.from_stage) if args.from_stage else 0
    stop = STAGES.index(args.until)
    from pipeline.runlog import RunLog
    log = RunLog(run_dir)
    cfg = None
    for k, stage in enumerate(STAGES[: stop + 1]):
        out = OUTPUTS.get(stage)
        forced = args.from_stage is not None and k >= start
        if args.from_stage is not None and k < start:
            continue
        if args.adapt and stage in ("research", "angle"):
            print(f"[{stage}] not used when adapting")
            continue
        if stage == "research":
            if (ROOT / "places" / args.place / "dossier.json").exists() and not (forced and start == 0):
                print("[research] exists, skipped")
                continue
        elif not forced and (run_dir / out).exists():
            print(f"[{stage}] exists, skipped")
            continue
        print(f"[{stage}] running")
        log.stage_start()
        if stage in ("direct", "voice"):
            cfg = cfg or voice_config(args.lang, args.setup)
            globals()[f"stage_{stage}"](args.place, run_dir, args.lang, cfg)
        elif stage == "assemble":
            stage_assemble(args.place, run_dir, args.lang, with_beds=not args.no_beds)
        elif stage == "write" and args.adapt:
            stage_adapt(args.place, run_dir, args.lang)
        else:
            globals()[f"stage_{stage}"](args.place, run_dir, args.lang)
        log.stage_done(stage)


if __name__ == "__main__":
    main()
