"""Fair female voice test: every voice speaks the same reactions and the same explanations.

The first test (run_voice_test.py) gave the two hosts different lines, so it could not show
whether the female voices or their lines sounded wrong. Here Anirban, three Maya women and
Rumik's four women all speak the same four lines, with the script's words unchanged.

Maya gets plain text at its default settings, the version Parth chose for Anirban (M-4).
Rumik also gets a documented delivery description. Rumik is licensed for non-commercial use only.

  .venv-mlx/bin/python evals/run_female_voice_test.py

A stopped run resumes. Output:
  output/bakeoff/female_voice_test/        lines and report.json
  output/blind/female_voice_test/          listening page, female voice names hidden
  output/blind/female_voice_test_key.json  which label is which voice
"""
from __future__ import annotations

import html
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pydub import AudioSegment  # noqa: E402

from evals.run_voice_test import NAMES, SCRIPT, join_lines, loudness  # noqa: E402
from pipeline.backends.base import Voice, get_engine  # noqa: E402
from run_bakeoff import run_line  # noqa: E402

OUT = ROOT / "output/bakeoff/female_voice_test"
PAGE = ROOT / "output/blind/female_voice_test"
KEY = ROOT / "output/blind/female_voice_test_key.json"

VOICES = [("maya_mlx", v) for v in ("Anirban", "Jahnavi", "Charvi", "Tanushree")] + \
         [("rumik_mlx", v) for v in ("Ira", "Siya", "Aisha", "Zoya")]
REFERENCE = "Anirban"
SETS = {"reactions": [1, 37], "explanations": [4, 18]}  # turns of the adapted script
RUMIK_DELIVERY = {"reactions": "excited, Hindi accent, fast pace",
                  "explanations": "happy, Hindi accent, steady pace"}
TRIES = 2
RATINGS = ("uplifting", "human", "clear")
PROBLEMS = ("Nothing wrong", "Accent or pronunciation", "Newsreader tone", "Robotic sound",
            "Voice doesn't suit the host", "More than one (add a note)")


def generate(script: dict[int, str]) -> list[dict]:
    names = [n["devanagari"] for n in yaml.safe_load(NAMES.read_text(encoding="utf-8"))["names"]]
    results = []
    for engine_name in dict.fromkeys(e for e, _ in VOICES):
        engine = get_engine(engine_name)
        for voice in [v for e, v in VOICES if e == engine_name]:
            for kind, turns in SETS.items():
                gen = {"description": RUMIK_DELIVERY[kind]} if engine_name == "rumik_mlx" else None
                lines = []
                for turn in turns:
                    text = script[turn]
                    r = run_line(engine, Voice(builtin=voice), text, [n for n in names if n in text],
                                 OUT / f"{engine_name}_{voice}_{kind}" / f"line_{turn:02d}.wav",
                                 tries=TRIES, gen=gen)
                    lines.append({"turn": turn, "clip": r["clip"], "passed": r["passed"], "clarity": r["clarity"],
                                  "tries": r["tries"], "names_ok": r["names_ok"],
                                  "problems": r["audio"]["problems"], "transcript": r["transcript"]})
                    print(f"{engine_name} {voice} {kind} turn {turn}: clarity={r['clarity']:.2f} "
                          f"pass={r['passed']} tries={r['tries']}", flush=True)
                results.append({"engine": engine_name, "voice": voice, "kind": kind, "lines": lines})
        engine.unload()
    return results


def build_page(results: list[dict], script: dict[int, str]) -> None:
    (PAGE / "clips").mkdir(parents=True, exist_ok=True)
    for old in (PAGE / "clips").glob("*.wav"):
        old.unlink()
    measured = {}
    for r in results:
        raw = OUT / f"{r['engine']}_{r['voice']}_{r['kind']}" / "reel.wav"
        join_lines(r).export(raw, format="wav")
        measured[(r["voice"], r["kind"])] = (raw, *loudness(raw))
    # One shared loudness that keeps every peak under -1 dB. Only the volume changes.
    target = min(-16.0, min(level + (-1.0 - peak) for _, level, peak in measured.values()))

    women = [(e, v) for e, v in VOICES if v != REFERENCE]
    random.Random().shuffle(women)
    labels = {REFERENCE: "M", **{v: f"F{n}" for n, (_, v) in enumerate(women, 1)}}
    KEY.write_text(json.dumps({labels[v]: {"engine": e, "voice": v} for e, v in VOICES},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for (voice, kind), (raw, level, _) in measured.items():
        AudioSegment.from_wav(raw).apply_gain(target - level).export(
            PAGE / "clips" / f"{labels[voice]}-{kind}.wav", format="wav")
    (PAGE / "index.html").write_text(page_html(["M", *[labels[v] for _, v in women]], script), encoding="utf-8")
    print(f"Matched loudness: {target:.1f} LUFS\nOpen: {PAGE / 'index.html'}")


def page_html(labels: list[str], script: dict[int, str]) -> str:
    def select(key: str, title: str, options) -> str:
        items = "".join(f"<option>{html.escape(str(o))}</option>" for o in options)
        return f'<label>{title}<select data-k="{key}"><option value="">-</option>{items}</select></label>'

    def card(label: str) -> str:
        players = ""
        for kind in SETS:
            key = f"{label}-{kind}"
            players += f'<h3>{kind.capitalize()}</h3><audio controls preload="none" src="clips/{key}.wav"></audio>'
            if label != "M":
                players += ('<div class="dims">'
                            + "".join(select(f"{key}|{r}", r.capitalize(), range(1, 6)) for r in RATINGS)
                            + select(f"{key}|problem", "What sounds wrong?", PROBLEMS) + "</div>")
        if label == "M":
            return ('<section class="card"><h2>Current male voice (for comparison)</h2>'
                    f"<p>He speaks the same lines. There's nothing to rate here.</p>{players}</section>")
        return (f'<section class="card"><h2>{label}</h2>{players}<input type="text" data-k="{label}|note" '
                f'aria-label="Note for {label}" placeholder="Note (optional)"></section>')

    text = "".join(f'<h3>{kind.capitalize()}</h3><ul lang="hi">'
                   + "".join(f"<li>{html.escape(script[t])}</li>" for t in turns) + "</ul>"
                   for kind, turns in SETS.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Find the female voice</title><style>
:root {{ color-scheme: light dark; --bg:#faf9f7; --fg:#1d1d1f; --muted:#5f5f66; --card:#fff; --line:#dedbd5; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17171a; --fg:#ececee; --muted:#a5a5ad; --card:#202024; --line:#3a3a40; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0 auto; max-width:820px; padding:24px 16px 100px; background:var(--bg); color:var(--fg); font:16px/1.5 -apple-system, system-ui, sans-serif; }}
h1 {{ font-size:24px; margin:0 0 8px; }} h2 {{ font-size:19px; margin:0; }} h3 {{ font-size:15px; margin:14px 0 6px; }}
p, ul {{ color:var(--muted); }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin:16px 0; }}
audio {{ width:100%; }}
.dims {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:8px; margin:8px 0 14px; }}
label {{ color:var(--muted); font-size:14px; }}
select, input {{ width:100%; padding:7px; font:inherit; color:var(--fg); background:var(--bg); border:1px solid var(--line); border-radius:6px; }}
footer {{ position:fixed; inset:auto 0 0; padding:12px; text-align:center; background:var(--card); border-top:1px solid var(--line); }}
button {{ padding:9px 18px; font:inherit; border:0; border-radius:8px; background:#245fc7; color:#fff; cursor:pointer; }}
</style></head><body>
<h1>Find the female voice</h1>
<p>Every voice speaks the same four lines at the same volume, with no background sound. Female voice names are
hidden. For each clip, choose what sounds wrong. Rate the ones you like from 1 (bad) to 5 (excellent).</p>
{text}
{"".join(map(card, labels))}
<footer><button id="save">Save ratings</button></footer>
<script>
const STORE = "female-voice-test-{random.randrange(10**9)}";
let saved = {{}};
try {{ saved = JSON.parse(localStorage.getItem(STORE) || "{{}}"); }} catch (e) {{}}
document.querySelectorAll("[data-k]").forEach(el => {{
  el.value = saved[el.dataset.k] || "";
  el.addEventListener("input", () => {{
    saved[el.dataset.k] = el.value;
    try {{ localStorage.setItem(STORE, JSON.stringify(saved)); }} catch (e) {{}}
  }});
}});
document.querySelectorAll("audio").forEach(a => a.addEventListener("play", () =>
  document.querySelectorAll("audio").forEach(b => {{ if (b !== a) b.pause(); }})));
document.getElementById("save").onclick = () => {{
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(saved, null, 2)], {{type: "application/json"}}));
  link.download = "female_voice_test_ratings.json";
  link.click();
}};
</script></body></html>
"""


def main() -> None:
    turns = json.loads(SCRIPT.read_text(encoding="utf-8"))["turns"]
    script = {i: t["spoken"] for i, t in enumerate(turns, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    results = generate(script)
    (OUT / "report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_page(results, script)


if __name__ == "__main__":
    main()
