"""One review page for a listening session (PLAN.md checkpoints H1, H3, H4, H5 together).

  .venv-mlx/bin/python evals/build_review_hub.py

Writes output/blind/review/index.html with:
  1. a link to the blind clip page (h1) and the script rating page (h4)
  2. full episodes under neutral labels, each rated 1-5 with an approve question
  3. Spanish voice candidates to pick one male and one female host

The key to the episode labels is written to output/blind/review_key.json.
The page's button downloads review_answers.json; put it in evals/ratings/.
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EPISODES = {
    "hing": ["2026-11-11-hing-maya", "2026-11-11-hing-fish"],
    "en": ["2026-11-11-en-fish-mac", "2026-11-11-en-maya-mac"],
}
LANG_NAME = {"hing": "Hinglish", "en": "English"}
# Extra audio that is not a run folder: the 45-second English sample made on the rented machine (Aug 2026).
EXTRA = {"en": [("rented-machine-sample", "episode.wav")]}


def build(seed: int = 5) -> Path:
    rng = random.Random(seed)
    out = ROOT / "output" / "blind" / "review"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    key, eps = {}, []
    for lang, runs in EPISODES.items():
        items = [(r, ROOT / "places" / "chokhi-dhani" / "runs" / r / "episode.mp3") for r in runs]
        items += [(name, ROOT / path) for name, path in EXTRA.get(lang, [])]
        rng.shuffle(items)
        for n, (run, mp3) in enumerate(items):
            if not mp3.exists():
                continue
            label = f"{LANG_NAME[lang]} episode {'XYZ'[n]}"
            fname = f"{lang}_{'XYZ'[n]}{mp3.suffix}"
            shutil.copy(mp3, out / "audio" / fname)
            key[label] = run
            eps.append({"label": label, "file": f"audio/{fname}", "lang": lang})
    voices = []
    design = ROOT / "voices" / "refs" / "es" / "candidates" / "design.json"
    if design.exists():
        for r in json.loads(design.read_text(encoding="utf-8")):
            if not r["passed"] or not r["pitch_ok_for_host"]:
                continue
            name = f"es_{r['host']}_{r['seed']}.wav"
            shutil.copy(ROOT / r["clip"], out / "audio" / name)
            voices.append({"host": r["host"], "id": f"{r['host']}-{r['seed']}", "file": f"audio/{name}"})
    (out.parent / "review_key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Listening session</title>
<style>
:root {{ --bg:#faf9f7; --fg:#1d1d1f; --muted:#6b6b70; --card:#fff; --line:#e4e2de; --accent:#2f6fde; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17171a; --fg:#ececee; --muted:#9a9aa2; --card:#202024; --line:#34343a; --accent:#7aa7ff; }} }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 -apple-system, system-ui, sans-serif; }}
main {{ max-width:820px; margin:0 auto; padding:24px 16px 120px; }} h1 {{ font-size:22px; }} h2 {{ font-size:18px; margin-top:32px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin:12px 0; }}
.muted {{ color:var(--muted); font-size:14px; }} audio {{ width:100%; margin:8px 0; }} a {{ color:var(--accent); }}
label {{ display:block; font-size:14px; color:var(--muted); margin-top:8px; }}
select, textarea {{ width:100%; font:inherit; padding:4px 6px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); }}
.bar {{ position:fixed; left:0; right:0; bottom:0; background:var(--card); border-top:1px solid var(--line); padding:12px; text-align:center; }}
button {{ font:inherit; padding:8px 16px; border-radius:8px; border:0; background:var(--accent); color:#fff; cursor:pointer; }}
</style></head><body><main>
<h1>Listening session</h1>
<p class="muted">Four parts, about an hour in total. Your answers are kept in this browser as you go. At the end press <b>Save answers</b> and put the downloaded file in <code>evals/ratings/</code>, together with the files the other two pages save.</p>

<h2>1. Short Hinglish clips (about 20 minutes)</h2>
<div class="card">Open <a href="../h1/index.html">the clip page</a>. Each block is one line spoken by different setups, in random order. Rate each clip, then press its own <b>Save ratings</b> button.</div>

<h2>2. Short scripts (about 30 minutes)</h2>
<div class="card">Open <a href="../h4_scripts/index.html">the script page</a>. Read 12 short pieces and rate them. Press its own <b>Save ratings</b> button.</div>

<h2>3. Full episodes (about 20 minutes)</h2>
<p class="muted">The same Chokhi Dhani episode made by different voice setups. You are not told which is which. One English item is only a 45-second sample.</p>
<div id="eps"></div>

<h2>4. Spanish host voices (5 minutes)</h2>
<p class="muted">Candidate voices invented by the voice model. Pick one for each host. They say the same short lines.</p>
<div id="voices"></div>
</main>
<div class="bar"><button id="save">Save answers</button></div>
<script>
const EPS = {json.dumps(eps)}; const VOICES = {json.dumps(voices)}; const KEY = "review-session";
let st = {{}}; try {{ st = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
function keep() {{ try {{ localStorage.setItem(KEY, JSON.stringify(st)); }} catch (e) {{}} }}
function sel(label, opts, path) {{
  const w = document.createElement("div"); const l = document.createElement("label"); l.textContent = label; w.appendChild(l);
  const s = document.createElement("select"); s.innerHTML = `<option value="">–</option>` + opts.map(o => `<option>${{o}}</option>`).join("");
  s.value = st[path] || ""; s.onchange = () => {{ st[path] = s.value; keep(); }}; w.appendChild(s); return w; }}
function note(label, path) {{
  const w = document.createElement("div"); const l = document.createElement("label"); l.textContent = label; w.appendChild(l);
  const t = document.createElement("textarea"); t.rows = 2; t.value = st[path] || ""; t.oninput = () => {{ st[path] = t.value; keep(); }}; w.appendChild(t); return w; }}
const E = document.getElementById("eps");
if (!EPS.length) E.textContent = "No episodes were generated yet.";
for (const e of EPS) {{
  const c = document.createElement("div"); c.className = "card";
  const h = document.createElement("b"); h.textContent = e.label; c.appendChild(h);
  const a = document.createElement("audio"); a.controls = true; a.preload = "none"; a.src = e.file; c.appendChild(a);
  c.appendChild(sel("Overall, how good is it to listen to? (1-5)", ["1","2","3","4","5"], e.label + "|overall"));
  c.appendChild(sel("Are the names said correctly?", ["all correct", "one or two wrong", "several wrong"], e.label + "|names"));
  c.appendChild(sel("Would you approve this voice setup for real episodes?", ["yes", "yes, with fixes", "no"], e.label + "|approve"));
  c.appendChild(note("What stood out, good or bad? (optional)", e.label + "|note"));
  E.appendChild(c);
}}
const V = document.getElementById("voices");
if (!VOICES.length) V.textContent = "No Spanish candidates passed the checks.";
for (const host of ["male", "female"]) {{
  const list = VOICES.filter(v => v.host === host); if (!list.length) continue;
  const c = document.createElement("div"); c.className = "card";
  const h = document.createElement("b"); h.textContent = host === "male" ? "Male host candidates" : "Female host candidates"; c.appendChild(h);
  for (const v of list) {{ const p = document.createElement("div"); p.innerHTML = `<span class="muted"></span>`; p.firstChild.textContent = v.id;
    const a = document.createElement("audio"); a.controls = true; a.preload = "none"; a.src = v.file; p.appendChild(a); c.appendChild(p); }}
  c.appendChild(sel("Your pick", list.map(v => v.id).concat(["none of these"]), "spanish|" + host));
  V.appendChild(c);
}}
document.getElementById("save").onclick = () => {{ const b = new Blob([JSON.stringify({{ page: "review", answers: st }}, null, 2)], {{ type: "application/json" }}); const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "review_answers.json"; a.click(); }};
</script></body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print("Open:", out / "index.html", f"({len(eps)} episodes, {len(voices)} Spanish candidates)")
    return out / "index.html"


if __name__ == "__main__":
    build()
