"""Score a set of generated clips with listen-back.

Input is a manifest file (JSON or YAML) listing clips and what they should say:

  - clip: path/to/utt_001.wav
    text: "अरे वाह, आ गए हम! ये है चोखी ढाणी।"
    names: ["चोखी ढाणी"]
    language: hi          # Whisper language: hi | en | es  (default hi)

Writes <out>.json (every row) and <out>.md (a readable table).

Run inside .venv-mlx:
  .venv-mlx/bin/python run_audio_eval.py manifest.yaml --out output/eval/report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from evals.listen_back import CLARITY_PASS, NAME_PASS, score_clip


def load_manifest(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if isinstance(data, dict):
        data = data.get("clips") or []
    base = path.parent
    rows = []
    for r in data:
        clip = Path(r["clip"])
        if not clip.is_absolute() and not clip.exists():
            clip = base / clip
        rows.append({**r, "clip": str(clip)})
    return rows


def write_markdown(rows: list[dict], out: Path) -> None:
    lines = [
        "| Clip | Clarity | Names | Audio | Pass | Transcript |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        bad_names = ", ".join(n["name"] for n in r["names"] if not n["ok"]) or "ok"
        audio = ", ".join(r["audio"]["problems"]) or "ok"
        lines.append(
            f"| {Path(r['clip']).name} | {r['clarity']:.2f} | {bad_names} | {audio} | "
            f"{'yes' if r['passed'] else 'NO'} | {r['transcript'][:90]} |"
        )
    n = len(rows)
    passed = sum(r["passed"] for r in rows)
    mean = sum(r["clarity"] for r in rows) / n if n else 0
    lines += ["", f"{passed}/{n} passed. Mean clarity {mean:.3f}."]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="report path without extension")
    ap.add_argument("--asr", default=None, help="Whisper model repo (default: large-v3-turbo)")
    ap.add_argument("--clarity-pass", type=float, default=CLARITY_PASS)
    ap.add_argument("--name-pass", type=float, default=NAME_PASS)
    args = ap.parse_args()

    rows = []
    for item in load_manifest(args.manifest):
        row = score_clip(
            item["clip"], item["text"], names=item.get("names"),
            language=item.get("language", "hi"), asr_model=args.asr,
            clarity_pass=args.clarity_pass, name_pass=args.name_pass,
        )
        row["id"] = item.get("id")
        rows.append(row)
        print(f"{Path(item['clip']).name}: clarity={row['clarity']:.2f} pass={row['passed']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(rows, args.out.with_suffix(".md"))
    print("Wrote", args.out.with_suffix(".json"), "and", args.out.with_suffix(".md"))


if __name__ == "__main__":
    main()
