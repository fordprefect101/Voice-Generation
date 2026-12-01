"""Find a warmer female voice and a livelier male delivery, without making an episode.

Female: every Hindi-capable Maya voice, each spoken plainly and with an uplifting delivery.
Male:   Anirban stays; only his delivery changes.

Every version speaks the same three lines of the adapted Chokhi Dhani script. The words never
change; only punctuation, the [excited] tag and one sampling setting do. The first take that
passes listen-back is kept. If all three takes fail, run_line keeps the best listen-back score.
Failures are in report.json, not on the page: a warning there would sway the ratings, and the
check can be wrong (it can mark down English words it writes in Hindi letters). Review them by hand.

  .venv-mlx/bin/python evals/run_voice_test.py

Output:
  output/bakeoff/voice_test/<version>/line_XX.wav   single lines (a stopped run resumes)
  output/bakeoff/voice_test/report.json             check results
  output/blind/voice_test/index.html                listening page, voice names hidden
  output/blind/voice_test_key.json                  which label is which version
"""
from __future__ import annotations

import html
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pydub import AudioSegment  # noqa: E402

from evals.text_normalize import strip_tags  # noqa: E402
from pipeline.backends.base import Voice, get_engine  # noqa: E402
from pipeline.mix import trim_silence  # noqa: E402
from run_bakeoff import run_line  # noqa: E402

SCRIPT = ROOT / "places/chokhi-dhani/runs/2026-11-21-hing-adapt-v2/spoken.json"
NAMES = ROOT / "places/chokhi-dhani/names.yaml"
OUT = ROOT / "output/bakeoff/voice_test"
PAGE = ROOT / "output/blind/voice_test"
KEY = ROOT / "output/blind/voice_test_key.json"

FEMALE_VOICES = ["Vaidehi", "Ishwari", "Vrinda", "Nivedita", "Tanushree", "Ahana", "Malini", "Charvi", "Jahnavi"]
MALE_VOICE = "Anirban"
LINE_GAP_MS = 600

# Script turn -> the same words with livelier punctuation. The bool says whether [excited] fits;
# the explanation line (4) stays untagged, because not every line should be excited.
LIVELY = {
    4: ("बिल्कुल breathtaking! और हाँ, यही feel वो create करना चाहते हैं! चोखी ढाणी का literal मतलब होता है… "
        "‘Fine Hamlet’, या ‘Special Village’!", False),
    18: ("और घूमर dancers! अपने बेहद colourful घाघरों में घूमती हुई! इनकी energy सच में infectious है!", True),
    26: ("और देसी बैलगाड़ी की ride भी है! एक real village experience के लिए! थोड़ा bumpy है… पर बहुत मज़ा है!", True),
    1: ("Wow! ज़रा चारों तरफ देखो! लग रहा है जैसे time portal से निकलकर… सीधे राजस्थान के किसी रंगीन, "
        "busy village के बीच आ गए हैं!", True),
    19: ("और puppet shows! कठपुतली! मुझे बहुत पसंद है कि वो brightly dressed puppets से kings और queens के "
         "पुराने किस्से सुनाते हैं!", True),
    37: ("मैं तो already excited हूँ! मैंने इसके बारे में बहुत सुना है! Traditional style में serve करते हैं ना?", False),
}
FEMALE_TURNS, MALE_TURNS = [18, 4, 26], [1, 19, 37]


def words_only(text: str) -> str:
    return re.sub(r"[^\w\u0900-\u097F]+", " ", strip_tags(text)).strip()


def line_text(turn: int, style: str, script: dict[int, str]) -> str:
    """style: plain | punct (livelier punctuation) | excited (punctuation plus [excited] where it fits)"""
    if style == "plain":
        return script[turn]
    text, fits = LIVELY[turn]
    return f"[excited] {text}" if style == "excited" and fits else text


def versions() -> list[dict]:
    rows = [{"id": f"F_{v}_{style}", "group": v, "host": "F", "voice": v, "style": style, "gen": {}}
            for v in FEMALE_VOICES for style in ("plain", "excited")]
    for name, style, gen in [("plain", "plain", {}), ("punct", "punct", {}), ("excited", "excited", {}),
                             ("punct_freer", "punct", {"temperature": 1.05})]:
        rows.append({"id": f"M_{MALE_VOICE}_{name}", "group": MALE_VOICE, "host": "M", "voice": MALE_VOICE,
                     "style": style, "gen": gen})
    return rows


def generate(script: dict[int, str]) -> list[dict]:
    names = [n["devanagari"] for n in yaml.safe_load(NAMES.read_text(encoding="utf-8"))["names"]]
    engine = get_engine("maya_mlx")
    results = []
    for v in versions():
        lines = []
        for turn in FEMALE_TURNS if v["host"] == "F" else MALE_TURNS:
            text = line_text(turn, v["style"], script)
            r = run_line(engine, Voice(builtin=v["voice"]), text, [n for n in names if n in text],
                         OUT / v["id"] / f"line_{turn:02d}.wav", gen=v["gen"] or None)
            lines.append({"turn": turn, "text": text, "clip": r["clip"], "passed": r["passed"],
                          "clarity": r["clarity"], "tries": r["tries"], "problems": r["audio"]["problems"],
                          "names_ok": r["names_ok"], "transcript": r["transcript"]})
        results.append({**v, "lines": lines})
        print(f"{v['id']}: passed {sum(x['passed'] for x in lines)}/{len(lines)}, "
              f"clarity {[round(x['clarity'], 2) for x in lines]}", flush=True)
    engine.unload()
    return results


def join_lines(v: dict) -> AudioSegment:
    reel = AudioSegment.empty()
    for k, line in enumerate(v["lines"]):
        clip = trim_silence(AudioSegment.from_wav(line["clip"]))
        reel = reel + AudioSegment.silent(LINE_GAP_MS, frame_rate=clip.frame_rate) + clip if k else clip
    return reel


def loudness(path: Path) -> tuple[float, float]:
    """(perceived loudness in LUFS, highest peak in dB)"""
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    summary = log[log.rindex("Summary:"):]
    return (float(re.search(r"I:\s+(-?[\d.]+) LUFS", summary)[1]),
            float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary)[1]))


def build_page(results: list[dict], script: dict[int, str]) -> None:
    rng = random.Random()
    (PAGE / "clips").mkdir(parents=True, exist_ok=True)
    for old in (PAGE / "clips").glob("*.wav"):
        old.unlink()
    measured = []
    for v in results:
        raw = OUT / v["id"] / "reel.wav"
        join_lines(v).export(raw, format="wav")
        measured.append((v, raw, *loudness(raw)))
    # One shared loudness that keeps every peak under -1 dB. Only the volume changes.
    target = min(-16.0, min(level + (-1.0 - peak) for _, _, level, peak in measured))

    groups: dict[str, list] = {}
    for item in measured:
        groups.setdefault(item[0]["group"], []).append(item)
    female = [g for g in groups if g != MALE_VOICE]
    rng.shuffle(female)
    key, sections = {}, {"F": [], "M": []}
    for n, g in enumerate([*female, MALE_VOICE], 1):
        items = groups[g][:]
        rng.shuffle(items)
        host = items[0][0]["host"]
        title = f"Voice {n}" if host == "F" else "Current male voice"
        players = []
        for k, (v, raw, level, _) in enumerate(items, 1):
            label = f"{'F' + str(n) if host == 'F' else 'M'}-{k}"
            AudioSegment.from_wav(raw).apply_gain(target - level).export(PAGE / "clips" / f"{label}.wav", format="wav")
            key[label] = {x: v[x] for x in ("id", "voice", "style", "gen")}
            players.append({"label": label})
        sections[host].append({"title": title, "players": players})
    KEY.write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = {"F": [script[t] for t in FEMALE_TURNS], "M": [script[t] for t in MALE_TURNS]}
    (PAGE / "index.html").write_text(page_html(sections, lines), encoding="utf-8")
    print(f"Matched loudness: {target:.1f} LUFS\nOpen: {PAGE / 'index.html'}")


def page_html(sections: dict, lines: dict) -> str:
    def rating(label: str, dim: str) -> str:
        options = "".join(f"<option>{n}</option>" for n in range(1, 6))
        return (f'<label>{dim.capitalize()}<select data-k="{label}|{dim}"><option value="">-</option>'
                f"{options}</select></label>")

    def player(p: dict) -> str:
        return (f'<div class="clip"><h3>{p["label"]}</h3><audio controls preload="none" '
                f'src="clips/{p["label"]}.wav"></audio><div class="dims">'
                + "".join(rating(p["label"], d) for d in ("uplifting", "human", "clear"))
                + f'</div><input type="text" data-k="{p["label"]}|note" aria-label="Note for {p["label"]}" '
                  'placeholder="Note (optional), e.g. newsreader, warm, fake"></div>')

    def section(host: str, title: str) -> str:
        text = "".join(f"<li>{html.escape(t)}</li>" for t in lines[host])
        cards = "".join(f'<section class="card"><h2>{c["title"]}</h2>{"".join(map(player, c["players"]))}</section>'
                        for c in sections[host])
        return f'<h1>{title}</h1><ol lang="hi">{text}</ol>{cards}'

    body = (section("F", "1. Choose the new female voice") +
            section("M", "2. Choose how the male voice should sound"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Choose the podcast voices</title><style>
:root {{ color-scheme: light dark; --bg:#faf9f7; --fg:#1d1d1f; --muted:#5f5f66; --card:#fff; --line:#dedbd5; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17171a; --fg:#ececee; --muted:#a5a5ad; --card:#202024; --line:#3a3a40; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0 auto; max-width:820px; padding:24px 16px 100px; background:var(--bg); color:var(--fg); font:16px/1.5 -apple-system, system-ui, sans-serif; }}
h1 {{ font-size:24px; margin:32px 0 8px; }} h2 {{ font-size:19px; margin:0; }} h3 {{ font-size:15px; margin:0 0 6px; }}
p, ol {{ color:var(--muted); }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin:16px 0; }}
.clip {{ padding:14px 0; border-bottom:1px solid var(--line); }} .clip:last-child {{ border:0; padding-bottom:0; }}
audio {{ width:100%; }}
.dims {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; margin:8px 0; }}
label {{ color:var(--muted); font-size:14px; }}
select, input {{ width:100%; padding:7px; font:inherit; color:var(--fg); background:var(--bg); border:1px solid var(--line); border-radius:6px; }}
footer {{ position:fixed; inset:auto 0 0; padding:12px; text-align:center; background:var(--card); border-top:1px solid var(--line); }}
button {{ padding:9px 18px; font:inherit; border:0; border-radius:8px; background:#245fc7; color:#fff; cursor:pointer; }}
</style></head><body>
<p>There is no music or background, and every clip plays at the same volume. Each clip speaks the same three lines for
its host. Voice names are hidden. Rate only the clips you like, from 1 (bad) to 5 (excellent). Your current
female voice is one of the nine, so you can compare fairly.</p>
{body}
<footer><button id="save">Save ratings</button></footer>
<script>
const STORE = "voice-test-ratings-{random.randrange(10**9)}";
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
  link.download = "voice_test_ratings.json";
  link.click();
}};
</script></body></html>
"""


def main() -> None:
    turns = json.loads(SCRIPT.read_text(encoding="utf-8"))["turns"]
    script = {i: t["spoken"] for i, t in enumerate(turns, 1)}
    for turn, (text, _) in LIVELY.items():
        if words_only(text) != words_only(script[turn]):
            raise SystemExit(f"Turn {turn}: the livelier version changed the words")
        if turns[turn - 1]["host"] != ("F" if turn in FEMALE_TURNS else "M"):
            raise SystemExit(f"Turn {turn} belongs to the other host")
    OUT.mkdir(parents=True, exist_ok=True)
    results = generate(script)
    (OUT / "report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    build_page(results, script)


if __name__ == "__main__":
    main()
