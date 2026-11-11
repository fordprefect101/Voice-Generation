"""Prove listen-back works before trusting it (PLAN.md step 1.3).

Builds a trial set of clips whose words are known, then scores:
  good pairs:  each clip against its own text            -> should score high
  bad pairs:   each clip against another clip's text     -> should score low
  name swaps:  each clip against its text with one name replaced by another
               name from the list                        -> that name should fail

Passes when every good pair scores above every bad pair (no overlap) and
swapped names are caught. Compares Whisper models if several are given.

  .venv-mlx/bin/python evals/run_trial.py --make      # generate trial clips (Maya + macOS say)
  .venv-mlx/bin/python evals/run_trial.py --asr mlx-community/whisper-large-v3-turbo
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from evals.listen_back import name_score, score_text  # noqa: E402
from evals.transcribe import transcribe  # noqa: E402

TRIAL = ROOT / "evals" / "trial_set"

EN_LINES = [
    "Welcome back. Tonight we are walking through Chokhi Dhani, just outside Jaipur.",
    "Listen to that drum. The Kalbelia dancers are about to start.",
    "The puppet show tells the story of Amar Singh Rathore.",
    "Dinner is dal baati churma, served on leaf plates.",
    "Ghoomar dancers spin until their skirts open like wheels.",
    "Honestly, I did not expect a camel ride after dinner.",
]
SWAP_NAMES = ["चोखी ढाणी", "कालबेलिया", "घूमर", "मनुहार", "कठपुतली", "दाल बाटी चूरमा", "जयपुर"]
EN_SWAP = ["Chokhi Dhani", "Kalbelia", "Ghoomar", "Amar Singh Rathore", "dal baati churma", "Jaipur"]


def make() -> None:
    TRIAL.mkdir(parents=True, exist_ok=True)
    items = []
    # macOS say, Indian-English voice: words are exactly the text.
    for i, t in enumerate(EN_LINES, 1):
        aiff = TRIAL / f"say_en_{i:02d}.aiff"
        wav = aiff.with_suffix(".wav")
        subprocess.run(["say", "-v", "Aman", "-o", str(aiff), t], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@24000", str(aiff), str(wav)], check=True)
        aiff.unlink()
        names = [n for n in EN_SWAP if n.lower() in t.lower()]
        items.append({"clip": wav.name, "text": t, "names": names, "language": "en", "source": "say"})
    # Existing reference clips with known transcripts.
    hosts = yaml.safe_load((ROOT / "config" / "hosts.yaml").read_text(encoding="utf-8"))
    for h in ("male", "female"):
        items.append({"clip": f"../../voices/refs/{h}_ref.wav", "text": " ".join(hosts[h]["ref_sample"].split()),
                      "names": [], "language": "en", "source": "qwen_ref"})
    hi = json.loads((ROOT / "voices" / "refs" / "hi" / "ref_texts.json").read_text(encoding="utf-8"))
    for h in ("male", "female"):
        items.append({"clip": f"../../voices/refs/hi/{h}_ref.wav", "text": hi[h], "names": ["चोखी ढाणी"] if "चोखी" in hi[h] else [],
                      "language": "hi", "source": "indicf5_ref"})
    # Maya, built-in voices, 12 Hinglish lines (mixed form).
    from pipeline.backends.base import Voice
    from pipeline.backends.maya_mlx import MayaMLX
    lines = yaml.safe_load((ROOT / "evals" / "hinglish_lines.yaml").read_text(encoding="utf-8"))["lines"]
    eng = MayaMLX()
    voices = {"M": Voice(builtin="Ritvik"), "F": Voice(builtin="Ishwari")}
    for ln in lines:
        wav = TRIAL / f"maya_hi_{ln['id']:02d}.wav"
        if not wav.exists():
            eng.write(eng.synthesize(ln["mixed"], voices[ln["host"]], lang="hi", seed=0), wav)
        items.append({"clip": wav.name, "text": ln["mixed"], "names": ln.get("names") or [],
                      "language": "hi", "source": "maya"})
    eng.unload()
    (TRIAL / "manifest.yaml").write_text(yaml.safe_dump({"clips": items}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(len(items), "trial clips ->", TRIAL / "manifest.yaml")


def run(asr: str, out_tag: str) -> dict:
    items = yaml.safe_load((TRIAL / "manifest.yaml").read_text(encoding="utf-8"))["clips"]
    rng = random.Random(3)
    for it in items:
        it["transcript"] = transcribe(TRIAL / it["clip"], language=it["language"], model=asr)
    good, bad, swaps = [], [], []
    for i, it in enumerate(items):
        good.append(score_text(it["text"], it["transcript"])["clarity"])
        same_lang = [j for j, o in enumerate(items) if j != i and o["language"] == it["language"]]
        for j in rng.sample(same_lang, min(3, len(same_lang))):
            bad.append(score_text(items[j]["text"], it["transcript"])["clarity"])
        pool = EN_SWAP if it["language"] == "en" else SWAP_NAMES
        for nm in it["names"]:
            others = [p for p in pool if p.lower() != nm.lower()]
            fake = rng.choice(others)
            swaps.append({"clip": it["clip"], "real": nm, "fake": fake,
                          "real_score": round(name_score(nm, it["transcript"]), 1),
                          "fake_score": round(name_score(fake, it["transcript"]), 1)})
    res = {
        "asr": asr,
        "good_min": round(min(good), 3), "good_mean": round(sum(good) / len(good), 3),
        "bad_max": round(max(bad), 3), "bad_mean": round(sum(bad) / len(bad), 3),
        "separated": min(good) > max(bad),
        "real_names_pass_80": sum(s["real_score"] >= 80 for s in swaps), "names_total": len(swaps),
        "fake_names_caught_80": sum(s["fake_score"] < 80 for s in swaps),
        "per_clip": [{"clip": it["clip"], "source": it["source"], "clarity": g, "transcript": it["transcript"]}
                     for it, g in zip(items, good)],
        "swaps": swaps,
    }
    (TRIAL / f"result_{out_tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--asr", nargs="*", default=[])
    args = ap.parse_args()
    if args.make:
        make()
    for asr in args.asr:
        r = run(asr, asr.split("/")[-1])
        print(json.dumps({k: v for k, v in r.items() if k not in ("per_clip", "swaps")}, ensure_ascii=False))
        for row in r["per_clip"]:
            print(f"  {row['clarity']:.2f}  {row['source']:<11} {row['clip']:<34} {row['transcript'][:70]}")


if __name__ == "__main__":
    main()
