"""Hinglish voice bake-off (PLAN.md Phase 2).

Generates the test lines in evals/hinglish_lines.yaml with one or more voice
setups, scores every clip with listen-back, retries failures with new seeds,
keeps the best take, and writes a report per setup.

Run inside .venv-mlx:

  # Audition every built-in voice of an engine on three lines per host
  .venv-mlx/bin/python run_bakeoff.py audition --engine maya_mlx

  # Run one round of evals/hinglish_matrix.yaml (all setups, or --only A1,A3)
  .venv-mlx/bin/python run_bakeoff.py round A

Output: output/bakeoff/<round>/<setup>/line_XX.wav plus report.json / report.md.
Finished clips are skipped on re-run, so a stopped run resumes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import yaml

from evals.listen_back import score_clip
from pipeline.backends.base import Voice, get_engine

ROOT = Path(__file__).resolve().parent
LINES = ROOT / "evals" / "hinglish_lines.yaml"
MATRIX = ROOT / "evals" / "hinglish_matrix.yaml"
OUT = ROOT / "output" / "bakeoff"
MAX_TRIES = 3


def load_lines(path: Path = LINES) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["lines"]


# Round B tags: one delivery tag at the start, a pause tag after "…".
# Fish takes free-form [tags]; Maya documents [excited], [laughs], [sighs], [whispers], [sad].
TAG_MAP = {
    "fish_mlx": {"excited": "[excited]", "curious": "[curious]", "low voice": "[low voice]",
                 "chuckle": "[chuckle]", "soft awe": "[soft awe]", "pause": "[short pause]"},
    "maya_mlx": {"excited": "[excited]", "chuckle": "[laughs]", "low voice": "[whispers]", "pause": "[pause 0.4s]"},
}


def line_text(line: dict, form: str, tags: bool, engine: str = "fish_mlx") -> str:
    text = line[form]
    if not tags:
        return text
    vocab = TAG_MAP.get(engine, {})
    if vocab.get("pause"):
        text = text.replace("…", "… " + vocab["pause"])
    start = vocab.get(line.get("start_tag") or "")
    return f"{start} {text}" if start else text


def _rank(row: dict) -> tuple:
    return (row["passed"], row["names_ok"], row["clarity"])


def run_line(engine, voice: Voice, text: str, names: list[str], out_wav: Path, *,
             lang: str = "hi", asr_lang: str = "hi", tries: int = MAX_TRIES, gen: dict | None = None) -> dict:
    """Generate up to `tries` takes; keep the best by listen-back."""
    report_path = out_wav.with_suffix(".json")
    if out_wav.exists() and report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    tmp_dir = out_wav.parent / "_takes"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    attempts = []
    best = None
    for seed in range(tries):
        t0 = time.time()
        audio = engine.synthesize(text, voice, lang=lang, seed=seed, **(gen or {}))
        gen_s = time.time() - t0
        take = engine.write(audio, tmp_dir / f"{out_wav.stem}_seed{seed}.wav")
        row = score_clip(take, text, names=names, language=asr_lang)
        dur = len(audio) / engine.sample_rate if len(audio) else 0.0
        row.update({"seed": seed, "gen_s": round(gen_s, 1),
                    "x_realtime": round(gen_s / dur, 2) if dur else None})
        attempts.append(row)
        if best is None or _rank(row) > _rank(best):
            best = row
        if row["passed"]:
            break
    shutil.copy(best["clip"], out_wav)
    result = {**best, "clip": str(out_wav), "tries": len(attempts),
              "attempts": [{k: a[k] for k in ("seed", "clarity", "passed", "transcript", "gen_s")}
                           for a in attempts]}
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def voice_from(spec: dict) -> Voice:
    ref_text = spec.get("ref_text")
    if spec.get("ref_text_file"):
        data = json.loads((ROOT / spec["ref_text_file"]).read_text(encoding="utf-8"))
        ref_text = data[spec["ref_text_key"]]
    ref_audio = spec.get("ref_audio")
    if ref_audio and not Path(ref_audio).is_absolute():
        ref_audio = str(ROOT / ref_audio)
    return Voice(builtin=spec.get("builtin"), ref_audio=ref_audio, ref_text=ref_text,
                 ref_lang=spec.get("ref_lang"), description=spec.get("description"))


DRIFT_FLAG = 0.35  # voice identity this far from the host's average = wandered


def add_consistency(rows: list[dict]) -> None:
    """Per host: distance of each clip's voice from the host's average voice."""
    import numpy as np

    from evals.delivery_metrics import speaker_embedding
    by_host: dict[str, list[dict]] = {}
    for r in rows:
        by_host.setdefault(r["host"], []).append(r)
    for host_rows in by_host.values():
        embs = [speaker_embedding(r["clip"]) for r in host_rows]
        centre = np.mean(embs, axis=0)
        centre /= np.linalg.norm(centre)
        for r, e in zip(host_rows, embs):
            r["drift"] = round(float(1 - np.dot(e, centre) / np.linalg.norm(e)), 3)


def write_report(rows: list[dict], out_dir: Path, title: str) -> dict:
    try:
        add_consistency(rows)
    except Exception as e:  # noqa: BLE001
        print("consistency check skipped:", e)
    n = len(rows)
    summary = {
        "title": title,
        "clips": n,
        "passed": sum(r["passed"] for r in rows),
        "mean_clarity": round(sum(r["clarity"] for r in rows) / n, 3) if n else 0,
        "names_failed": [f"line {r['line_id']}: {nm['name']}" for r in rows for nm in r["names"] if not nm["ok"]],
        "mean_tries": round(sum(r["tries"] for r in rows) / n, 2) if n else 0,
        "mean_x_realtime": round(sum((r.get("x_realtime") or 0) for r in rows) / n, 2) if n else 0,
        "max_drift": max((r.get("drift") or 0) for r in rows) if n else 0,
        "drifted": [f"line {r['line_id']}" for r in rows if (r.get("drift") or 0) > DRIFT_FLAG],
    }
    (out_dir / "report.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [f"# {title}", "",
          f"{summary['passed']}/{n} passed · mean clarity {summary['mean_clarity']} · "
          f"mean tries {summary['mean_tries']} · {summary['mean_x_realtime']}x real time · "
          f"max voice drift {summary['max_drift']}", "",
          "| Line | Host | Clarity | Names failed | Audio | Tries | Drift | Transcript |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        bad = ", ".join(x["name"] for x in r["names"] if not x["ok"]) or "-"
        md.append(f"| {r['line_id']} | {r['host']} | {r['clarity']:.2f} | {bad} | "
                  f"{', '.join(r['audio']['problems']) or 'ok'} | {r['tries']} | {r.get('drift', '-')} | {r['transcript'][:80]} |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def run_setup(name: str, setup: dict, lines: list[dict], out_dir: Path, *,
              form: str, tags: bool, engine=None) -> dict:
    own = engine is None
    engine = engine or get_engine(setup["engine"], setup.get("model"))
    voices = {h: voice_from(v) for h, v in setup["voices"].items()}
    directed = {}
    if setup.get("directed"):
        from pipeline.hinglish_director import for_engine
        directed = {d["id"]: d for d in json.loads((ROOT / "evals" / "hinglish_lines_directed.json").read_text(encoding="utf-8"))}
    rows = []
    only_lines = set(setup.get("lines") or [])
    for line in lines:
        host = line["host"]
        if host not in voices or (only_lines and line["id"] not in only_lines):
            continue
        gen = dict(setup.get("gen") or {})
        if directed:
            text, desc = for_engine(directed[line["id"]], setup["engine"])
            if desc:
                gen["description"] = desc
        else:
            text = line_text(line, setup.get("form", form), setup.get("tags", tags), setup["engine"])
        r = run_line(engine, voices[host], text, line.get("names") or [],
                     out_dir / f"line_{line['id']:02d}_{host}.wav",
                     lang=setup.get("lang", "hi"), gen=gen)
        r.update({"line_id": line["id"], "host": host, "setup": name})
        rows.append(r)
        print(f"  [{name}] line {line['id']:>2} {host}: clarity={r['clarity']:.2f} "
              f"pass={r['passed']} tries={r['tries']}", flush=True)
    summary = write_report(rows, out_dir, f"{name}: {setup.get('label', '')}")
    if own:
        engine.unload()
    return summary


# --- Modes -----------------------------------------------------------------------

AUDITION_LINES = {"M": [1, 5, 7], "F": [2, 6, 8]}


def audition(engine_name: str, voices_by_host: dict[str, list[str]]) -> None:
    lines = {l["id"]: l for l in load_lines()}
    engine = get_engine(engine_name)
    results = []
    for host, names in voices_by_host.items():
        for v in names:
            out_dir = OUT / "audition" / engine_name / v
            setup = {"engine": engine_name, "voices": {host: {"builtin": v}}, "label": f"{v} ({host})"}
            pick = [lines[i] for i in AUDITION_LINES[host]]
            s = run_setup(v, setup, pick, out_dir, form="mixed", tags=False, engine=engine)
            results.append({"voice": v, "host": host, **s})
    engine.unload()
    results.sort(key=lambda r: (r["host"], -r["passed"], -r["mean_clarity"]))
    out = OUT / "audition" / engine_name
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = ["| Host | Voice | Passed | Mean clarity | Names failed | Tries |", "|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| {r['host']} | {r['voice']} | {r['passed']}/{r['clips']} | {r['mean_clarity']} | "
                  f"{len(r['names_failed'])} | {r['mean_tries']} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def run_round(round_id: str, only: list[str] | None) -> None:
    matrix = yaml.safe_load(MATRIX.read_text(encoding="utf-8"))
    rnd = matrix["rounds"][round_id]
    lines = load_lines()
    summaries = {}
    # Group setups by engine so each model loads once.
    setups = [(k, v) for k, v in rnd["setups"].items() if not only or k in only]
    setups.sort(key=lambda kv: (kv[1]["engine"], kv[1].get("model") or ""))
    engine = None
    for name, setup in setups:
        if setup.get("skip"):
            print(f"skip {name}: {setup['skip']}")
            continue
        key = (setup["engine"], setup.get("model"))
        if engine is None or (engine.name, engine.model_id) != (key[0], key[1] or engine.model_id):
            if engine is not None:
                engine.unload()
            engine = get_engine(*key)
        print(f"\n=== {round_id}/{name}: {setup.get('label', '')}", flush=True)
        summaries[name] = run_setup(name, setup, lines, OUT / round_id / name,
                                    form=rnd.get("form", "mixed"), tags=rnd.get("tags", False),
                                    engine=engine)
    if engine is not None:
        engine.unload()
    path = OUT / round_id / "summary.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(summaries)
    path.write_text(json.dumps(old, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, s in old.items():
        print(f"{k}: {s['passed']}/{s['clips']} passed, clarity {s['mean_clarity']}, tries {s['mean_tries']}")


REF_DIR = ROOT / "voices" / "refs" / "hinglish"


def make_refs(male: str, female: str, takes: int = 4, lively: bool = False) -> None:
    """Step 2.4: native-Hindi Maya voices speak the Hinglish reference lines.

    The take with the best listen-back clarity becomes voices/refs/hinglish/<host>_ref.wav,
    with its exact text in ref_texts.json (Fish needs the transcript next to the clip).
    """
    """lively=True: an [excited] tag on the line, and among takes that pass listen-back the one
    with the widest pitch range wins (expressiveness plan, step 3). Saved to voices/refs/hinglish_lively/."""
    from evals.delivery_metrics import measure
    ref_dir = ROOT / "voices" / "refs" / ("hinglish_lively" if lively else "hinglish")
    hosts = yaml.safe_load((ROOT / "config" / "hindi_hosts.yaml").read_text(encoding="utf-8"))
    engine = get_engine("maya_mlx")
    ref_dir.mkdir(parents=True, exist_ok=True)
    texts, report = {}, {}
    for key, voice_name in (("male", male), ("female", female)):
        text = " ".join(hosts[key]["hinglish_ref_sample"].split())
        spoken = f"[excited] {text}" if lively else text
        rows = []
        for seed in range(takes):
            wav = ref_dir / "candidates" / f"{voice_name}_take{seed:02d}.wav"
            engine.write(engine.synthesize(spoken, Voice(builtin=voice_name), lang="hi", seed=seed), wav)
            r = score_clip(wav, text, names=["चोखी ढाणी"] if key == "male" else ["कालबेलिया"])
            m = measure(wav)
            rows.append({"seed": seed, "clip": str(wav.relative_to(ROOT)), "clarity": r["clarity"],
                         "passed": r["passed"], "duration_s": r["audio"]["duration_s"], "transcript": r["transcript"],
                         "pitch_range_st": m["pitch_range_st"], "pitch_move_st": m["pitch_move_st"]})
            print(f"  {key} {voice_name} take {seed}: clarity={r['clarity']:.2f} pass={r['passed']} "
                  f"pitch_range={m['pitch_range_st']} {r['audio']['duration_s']}s", flush=True)
        if lively:
            best = max(rows, key=lambda r: (r["passed"], r["pitch_range_st"] + 5 * r["pitch_move_st"]))
        else:
            best = max(rows, key=lambda r: (r["passed"], r["clarity"]))
        shutil.copy(ROOT / best["clip"], ref_dir / f"{key}_ref.wav")
        texts[key] = text
        report[key] = {"voice": voice_name, "best": best, "takes": rows}
    engine.unload()
    (ref_dir / "ref_texts.json").write_text(json.dumps(
        {**texts, "backend": "maya_mlx", "model": engine.model_id, "language": "hi", "script": "mixed",
         "voices": {"male": male, "female": female}, "picked_by": "liveliness" if lively else "clarity"},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ref_dir / "takes.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote", ref_dir / "male_ref.wav", ref_dir / "female_ref.wav")


DESIGN_LINES = {
    "es": {
        "male": "[a warm adult male voice, excited] ¡Llegamos! Yo estoy encantado, ¿eh? Te cuento un secreto: este pueblo "
                "no es tan antiguo como parece. Ven, vamos despacio, que no hay prisa.",
        "female": "[curious] Espera, espera… ¿en serio no es antiguo? Porque todo aquí parece de hace siglos. "
                  "Ay, bueno, cuéntame del baile, que de verdad quiero saber.",
    },
}


def design(lang: str, tries: int = 6, hosts: list[str] | None = None, first_seed: int = 100) -> None:
    """Phase 9.3: Fish invents voices (no reference). Keep clear tries with the right pitch
    range per host; Parth picks one male and one female by ear."""
    from evals.delivery_metrics import measure
    from evals.text_normalize import strip_tags
    engine = get_engine("fish_mlx")
    out = ROOT / "voices" / "refs" / lang / "candidates"
    design_file = out / "design.json"
    rows = json.loads(design_file.read_text(encoding="utf-8")) if design_file.exists() else []
    for host, text in DESIGN_LINES[lang].items():
        if hosts and host not in hosts:
            continue
        for k in range(tries):
            seed = first_seed + k
            wav = out / f"fish_{host}_seed{seed}.wav"
            if not wav.exists():
                engine.write(engine.synthesize(text, Voice(), lang=lang, seed=seed), wav)
            r = score_clip(wav, text, language=lang)
            m = measure(wav)
            f0 = m.get("mean_f0") or 0
            gender_ok = (f0 < 165) if host == "male" else (f0 > 165)
            rows = [r for r in rows if not (r["host"] == host and r["seed"] == seed)]
            rows.append({"host": host, "seed": seed, "clip": str(wav.relative_to(ROOT)), "clarity": r["clarity"],
                         "passed": r["passed"], "mean_f0": f0, "pitch_ok_for_host": gender_ok,
                         "pitch_range_st": m["pitch_range_st"], "spoken_text": strip_tags(text)})
            print(f"  {host} seed {seed}: clarity={r['clarity']:.2f} f0={f0} ok={gender_ok}", flush=True)
    engine.unload()
    design_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    dz = sub.add_parser("design")
    dz.add_argument("--lang", default="es")
    dz.add_argument("--tries", type=int, default=6)
    dz.add_argument("--hosts", default="", help="comma list: male,female")
    dz.add_argument("--first-seed", type=int, default=100)
    rf = sub.add_parser("refs")
    rf.add_argument("--male", required=True)
    rf.add_argument("--female", required=True)
    rf.add_argument("--takes", type=int, default=4)
    rf.add_argument("--lively", action="store_true")
    a = sub.add_parser("audition")
    a.add_argument("--engine", default="maya_mlx")
    a.add_argument("--male", default="", help="comma list; default from the matrix file")
    a.add_argument("--female", default="")
    r = sub.add_parser("round")
    r.add_argument("round_id")
    r.add_argument("--only", default="")
    args = ap.parse_args()
    if args.mode == "design":
        design(args.lang, args.tries, [h for h in args.hosts.split(",") if h] or None, args.first_seed)
    elif args.mode == "refs":
        make_refs(args.male, args.female, args.takes, args.lively)
    elif args.mode == "audition":
        matrix = yaml.safe_load(MATRIX.read_text(encoding="utf-8"))
        cand = matrix["audition"][args.engine]
        male = [v for v in args.male.split(",") if v] or cand["M"]
        female = [v for v in args.female.split(",") if v] or cand["F"]
        audition(args.engine, {"M": male, "F": female})
    else:
        run_round(args.round_id, [x for x in args.only.split(",") if x] or None)


if __name__ == "__main__":
    main()
