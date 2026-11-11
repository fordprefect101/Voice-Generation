"""Test a place's names before generating an episode (PLAN.md Phase 7).

For each name in places/<slug>/names.yaml, the voice engine speaks it inside a
short carrier sentence, listen-back checks the name, and up to 3 spellings are
tried. Results go to places/<slug>/name_check_<lang>.json; names that still fail
are listed for Parth in places/<slug>/name_check_<lang>.md with their clips.

  .venv-mlx/bin/python run_name_check.py chokhi-dhani --lang hing
  .venv-mlx/bin/python run_name_check.py chokhi-dhani --lang en --engine fish_mlx

Spellings: the stored speak-form first, then rule-based variants (an LLM can
propose better ones once a working key is configured; see pipeline/llm.py).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

from evals.listen_back import NAME_PASS, name_score
from evals.transcribe import transcribe
from pipeline.backends.base import get_engine
from run_bakeoff import voice_from

ROOT = Path(__file__).resolve().parent
CARRIER = {
    "hing": "अच्छा, तो अब हम चलते हैं {name} की तरफ़।",
    "en": "Okay, so next we are heading to {name}.",
    "es": "Bueno, ahora vamos hacia {name}.",
}
ASR_LANG = {"hing": "hi", "en": "en", "es": "es"}


def spellings(name: dict, lang: str) -> list[str]:
    if lang == "hing":
        base = [name["devanagari"], name["latin"]]
    elif lang == "es":
        base = [name.get("es_speak") or name["latin"], name["latin"]]
    else:
        base = [name.get("en_speak") or name["latin"], name["latin"]]
    # Rule-based variant: lengthen open vowels, which English voices tend to clip.
    v = re.sub(r"(?<![aeiou])a(?=[^aeiou\s]|$)", "aa", base[-1]) if lang != "hing" else None
    out = []
    for s in base + ([v] if v else []):
        if s and s not in out:
            out.append(s)
    return out[:3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("place")
    ap.add_argument("--lang", default="hing", choices=list(CARRIER))
    ap.add_argument("--engine", default=None, help="default: from config/languages/<lang>.yaml")
    ap.add_argument("--voice", default=None, help="built-in voice name (overrides the language config)")
    args = ap.parse_args()

    cfg_path = ROOT / "config" / "languages" / f"{args.lang}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    engine_name = args.engine or cfg.get("engine", "maya_mlx")
    voice_spec = {"builtin": args.voice} if args.voice else ((cfg.get("voices") or {}).get("M") or {"builtin": "Abhay"})
    engine = get_engine(engine_name, cfg.get("model"))
    voice = voice_from(voice_spec)
    tts_lang = cfg.get("tts_lang", "hi" if args.lang == "hing" else args.lang)

    names = yaml.safe_load((ROOT / "places" / args.place / "names.yaml").read_text(encoding="utf-8"))["names"]
    out_dir = ROOT / "output" / "name_check" / args.place / args.lang
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, n in enumerate(names, 1):
        tries = []
        for j, sp in enumerate(spellings(n, args.lang)):
            wav = out_dir / f"{i:02d}_{j}.wav"
            engine.write(engine.synthesize(CARRIER[args.lang].format(name=sp), voice, lang=tts_lang, seed=j), wav)
            heard = transcribe(wav, language=ASR_LANG[args.lang])
            # Score against the true name in any script: the best of Latin and Devanagari.
            score = max(name_score(n["latin"], heard), name_score(n["devanagari"], heard))
            tries.append({"spelling": sp, "score": round(score, 1), "heard": heard, "clip": str(wav)})
            if score >= NAME_PASS:
                break
        best = max(tries, key=lambda t: t["score"])
        status = "listen_back" if best["score"] >= NAME_PASS else "failing"
        results.append({"name": n["latin"], "what": n["what"], "status": status, "best": best, "tries": tries})
        print(f"{status:<12} {n['latin']:<22} {best['score']:>5}  via '{best['spelling']}'  heard: {best['heard'][:60]}")
    engine.unload()

    base = ROOT / "places" / args.place
    (base / f"name_check_{args.lang}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failing = [r for r in results if r["status"] == "failing"]
    md = [f"# Names that need a human ear: {args.place} ({args.lang})", "",
          f"{len(results) - len(failing)}/{len(results)} passed listen-back.", ""]
    if failing:
        md += ["Play each clip and say whether the name sounds right.", "",
               "| Name | Best spelling | Score | What the tool heard | Clip |", "|---|---|---|---|---|"]
        md += [f"| {r['name']} | {r['best']['spelling']} | {r['best']['score']} | {r['best']['heard'][:60]} | {r['best']['clip']} |"
               for r in failing]
    (base / f"name_check_{args.lang}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n{len(results) - len(failing)}/{len(results)} passed. Report: {base / f'name_check_{args.lang}.md'}")


if __name__ == "__main__":
    main()
