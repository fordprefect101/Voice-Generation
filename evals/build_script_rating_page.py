"""Build the page Parth uses to rate calibration scripts (PLAN.md step 6.2, H4).

  .venv-mlx/bin/python evals/build_script_rating_page.py

Reads evals/judge_calibration/scripts/*.json, writes output/blind/h4_scripts/index.html.
The page's "Save ratings" button downloads h4_ratings.json; put it in evals/judge_calibration/.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.script_judge import DIMENSIONS  # noqa: E402

HOST = {"M": "Host 1 (male)", "F": "Host 2 (female)"}


def build() -> Path:
    scripts = []
    for p in sorted((ROOT / "evals" / "judge_calibration" / "scripts").glob("s*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        scripts.append({"id": s["id"], "lang": s["lang"],
                        "turns": [[HOST[t["host"]], t["text"]] for t in s["turns"]]})
    out = ROOT / "output" / "blind" / "h4_scripts"
    out.mkdir(parents=True, exist_ok=True)
    dims = [[k, q] for k, q in DIMENSIONS.items()]
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Script ratings</title>
<style>
:root {{ --bg:#faf9f7; --fg:#1d1d1f; --muted:#6b6b70; --card:#fff; --line:#e4e2de; --accent:#2f6fde; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17171a; --fg:#ececee; --muted:#9a9aa2; --card:#202024; --line:#34343a; --accent:#7aa7ff; }} }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 -apple-system, system-ui, sans-serif; }}
main {{ max-width:860px; margin:0 auto; padding:24px 16px 120px; }} h1 {{ font-size:22px; margin:0 0 4px; }}
.intro {{ color:var(--muted); }} .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin:20px 0; }}
.turn {{ margin:0 0 8px; }} .who {{ color:var(--muted); font-size:13px; display:block; }}
.dims {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:8px; border-top:1px solid var(--line); padding-top:12px; margin-top:12px; }}
label {{ font-size:13px; color:var(--muted); display:block; }}
select, textarea {{ width:100%; font:inherit; padding:4px 6px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); }}
.bar {{ position:fixed; left:0; right:0; bottom:0; background:var(--card); border-top:1px solid var(--line); padding:12px 16px; display:flex; gap:12px; justify-content:center; align-items:center; }}
button {{ font:inherit; padding:8px 16px; border-radius:8px; border:0; background:var(--accent); color:#fff; cursor:pointer; }} #count {{ color:var(--muted); font-size:14px; }}
</style></head><body><main>
<h1>Rate 12 short scripts</h1>
<p class="intro">These are short pieces of episodes, some good and some deliberately weak. Read each one as if you would hear it once.
Rate 1 (bad) to 5 (excellent) on each question. Judge it as a listener; you do not need to check facts.
Press <b>Save ratings</b> at the end and put the downloaded file in <code>evals/judge_calibration/</code>.</p>
<div id="list"></div></main>
<div class="bar"><span id="count"></span><button id="save">Save ratings</button></div>
<script>
const DIMS = {json.dumps(dims)}; const S = {json.dumps(scripts, ensure_ascii=False)}; const KEY = "h4-scripts";
let st = {{}}; try {{ st = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(st)); }} catch (e) {{}} count(); }}
function count() {{ const d = S.filter(s => st[s.id] && DIMS.every(([k]) => st[s.id][k])).length; document.getElementById("count").textContent = d + " of " + S.length + " scripts rated"; }}
const list = document.getElementById("list");
S.forEach((s, n) => {{
  const r = st[s.id] || (st[s.id] = {{}});
  const c = document.createElement("section"); c.className = "card";
  const h = document.createElement("h2"); h.textContent = "Script " + (n + 1) + " of " + S.length; h.style.fontSize = "17px"; c.appendChild(h);
  for (const [who, text] of s.turns) {{ const p = document.createElement("p"); p.className = "turn"; const w = document.createElement("span"); w.className = "who"; w.textContent = who; p.appendChild(w); p.appendChild(document.createTextNode(text)); c.appendChild(p); }}
  const g = document.createElement("div"); g.className = "dims";
  for (const [k, q] of DIMS) {{ const w = document.createElement("div"); w.innerHTML = `<label></label><select><option value="">–</option>${{[1,2,3,4,5].map(x => `<option>${{x}}</option>`).join("")}}</select>`; w.querySelector("label").textContent = q; const sel = w.querySelector("select"); sel.value = r[k] || ""; sel.onchange = () => {{ r[k] = sel.value ? Number(sel.value) : undefined; save(); }}; g.appendChild(w); }}
  const nw = document.createElement("div"); nw.innerHTML = `<label>Note (optional): what would make it better?</label><textarea rows="2"></textarea>`; const ta = nw.querySelector("textarea"); ta.value = r.note || ""; ta.oninput = () => {{ r.note = ta.value; save(); }}; g.appendChild(nw);
  c.appendChild(g); list.appendChild(c);
}});
document.getElementById("save").onclick = () => {{ const b = new Blob([JSON.stringify({{ page: "h4", ratings: st }}, null, 2)], {{ type: "application/json" }}); const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "h4_ratings.json"; a.click(); }};
count();
</script></body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print("Open:", out / "index.html")
    return out / "index.html"


if __name__ == "__main__":
    build()
