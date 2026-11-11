"""Build a blind listening page from bake-off clips (PLAN.md Phase 2, H1).

Clips from several setups are copied under neutral random labels. For each
test line, the clips from different setups sit side by side in random order.
The key (label -> setup) is written OUTSIDE the page folder, so the listener
never needs to see it.

  .venv-mlx/bin/python evals/build_blind_page.py --name h1 \
      --setups output/bakeoff/A/A1 output/bakeoff/A/A4 ... \
      [--extra output/bakeoff/reference/gemini]   # yardstick clips, if any

Output:
  output/blind/h1/index.html        open by double-click
  output/blind/h1/clips/*.wav
  output/blind/h1_key.json          which label is which setup (do not open before rating)
  output/blind/h1_dropped.md        clips that failed listen-back and were left out

Ratings: the page has a "Save ratings" button that downloads h1_ratings.json.
Put that file in evals/ratings/.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import shutil
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

DIMENSIONS = [
    ("clarity", "Clarity: every word easy to understand"),
    ("names", "Names said correctly"),
    ("natural", "Natural: sounds like a person talking, not reading"),
    ("emotion", "Emotion fits the line"),
]


def _label(rng: random.Random, used: set[str]) -> str:
    while True:
        lab = rng.choice(string.ascii_uppercase) + str(rng.randint(10, 99))
        if lab not in used:
            used.add(lab)
            return lab


def collect(setup_dirs: list[Path], include_failed: bool, lines: set[int] | None = None) -> tuple[dict[int, list[dict]], list[dict]]:
    by_line: dict[int, list[dict]] = {}
    dropped: list[dict] = []
    for d in setup_dirs:
        rep = d / "report.json"
        if not rep.exists():
            print("no report in", d, file=sys.stderr)
            continue
        data = json.loads(rep.read_text(encoding="utf-8"))
        for row in data["rows"]:
            if lines and row["line_id"] not in lines:
                continue
            item = {"setup": f"{d.parent.name}/{d.name}", "clip": row["clip"], "line_id": row["line_id"],
                    "host": row["host"], "clarity": row["clarity"], "passed": row["passed"],
                    "transcript": row.get("transcript", "")}
            if row["passed"] or include_failed:
                by_line.setdefault(row["line_id"], []).append(item)
            else:
                dropped.append(item)
    return by_line, dropped


def build(name: str, setup_dirs: list[Path], *, include_failed: bool = False, seed: int = 7,
          lines_file: Path = ROOT / "evals" / "hinglish_lines.yaml", form: str = "mixed",
          title: str = "Blind listening", only_lines: set[int] | None = None) -> Path:
    rng = random.Random(seed)
    lines = {l["id"]: l for l in yaml.safe_load(lines_file.read_text(encoding="utf-8"))["lines"]}
    by_line, dropped = collect(setup_dirs, include_failed, only_lines)
    out = ROOT / "output" / "blind" / name
    if out.exists():
        shutil.rmtree(out)
    (out / "clips").mkdir(parents=True)
    used: set[str] = set()
    key: dict[str, dict] = {}
    groups = []
    for lid in sorted(by_line):
        items = by_line[lid][:]
        rng.shuffle(items)
        clips = []
        for it in items:
            lab = _label(rng, used)
            shutil.copy(it["clip"], out / "clips" / f"{lab}.wav")
            key[lab] = it
            clips.append(lab)
        groups.append({"line_id": lid, "host": lines[lid]["host"],
                       "text": lines[lid].get(form) or lines[lid]["mixed"],
                       "tests": lines[lid].get("tests", ""), "clips": clips})

    (out.parent / f"{name}_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [f"# Clips left out of {name} (failed listen-back after retries)", "",
          "Spot-check a few: if they sound fine, the tool is too strict.", "",
          "| Setup | Line | Clarity | Clip | What the tool heard |", "|---|---|---|---|---|"]
    for d in dropped:
        md.append(f"| {d['setup']} | {d['line_id']} | {d['clarity']:.2f} | {d['clip']} | {d['transcript'][:80]} |")
    (out.parent / f"{name}_dropped.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "index.html").write_text(_html(name, title, groups), encoding="utf-8")
    print(f"{sum(len(g['clips']) for g in groups)} clips on page, {len(dropped)} dropped")
    print("Open:", out / "index.html")
    return out / "index.html"


def _html(name: str, title: str, groups: list[dict]) -> str:
    dims_js = json.dumps(DIMENSIONS)
    data_js = json.dumps(groups, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#faf9f7; --fg:#1d1d1f; --muted:#6b6b70; --card:#fff; --line:#e4e2de; --accent:#2f6fde; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17171a; --fg:#ececee; --muted:#9a9aa2; --card:#202024; --line:#34343a; --accent:#7aa7ff; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:16px/1.5 -apple-system, system-ui, sans-serif; }}
main {{ max-width:880px; margin:0 auto; padding:24px 16px 120px; }}
h1 {{ font-size:22px; margin:0 0 4px; }}
.intro {{ color:var(--muted); margin:0 0 24px; }}
.group {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin:0 0 20px; }}
.line {{ font-size:18px; margin:0 0 4px; }}
.meta {{ color:var(--muted); font-size:13px; margin:0 0 12px; }}
.clip {{ border-top:1px solid var(--line); padding:12px 0; }}
.clip h3 {{ margin:0 0 6px; font-size:15px; }}
audio {{ width:100%; margin:0 0 8px; }}
.dims {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:8px; }}
label {{ font-size:13px; color:var(--muted); display:block; }}
select, input[type=text] {{ width:100%; font:inherit; padding:4px 6px; border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg); }}
.bar {{ position:fixed; left:0; right:0; bottom:0; background:var(--card); border-top:1px solid var(--line); padding:12px 16px; display:flex; gap:12px; align-items:center; justify-content:center; }}
button {{ font:inherit; padding:8px 16px; border-radius:8px; border:0; background:var(--accent); color:#fff; cursor:pointer; }}
#count {{ color:var(--muted); font-size:14px; }}
</style></head><body><main>
<h1>{html.escape(title)}</h1>
<p class="intro">Each block is one line of the script, spoken by different setups in random order. You are not told which setup is which.
Rate each clip from 1 (bad) to 5 (excellent). The note is optional. When done, press <b>Save ratings</b> and put the downloaded file in <code>evals/ratings/</code>.</p>
<div id="groups"></div>
</main>
<div class="bar"><span id="count"></span><button id="save">Save ratings</button></div>
<script>
const DIMS = {dims_js};
const GROUPS = {data_js};
const KEY = "blind-{name}";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ state = {{}}; }}
function persist() {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} count(); }}
function count() {{
  const total = GROUPS.reduce((n, g) => n + g.clips.length, 0);
  const done = Object.values(state).filter(r => DIMS.every(([d]) => r[d])).length;
  document.getElementById("count").textContent = done + " of " + total + " clips fully rated";
}}
const root = document.getElementById("groups");
for (const g of GROUPS) {{
  const box = document.createElement("section"); box.className = "group";
  box.innerHTML = `<p class="line"></p><p class="meta"></p>`;
  box.querySelector(".line").textContent = g.text;
  box.querySelector(".meta").textContent = "Line " + g.line_id + " · host " + g.host + " · tests: " + g.tests;
  for (const lab of g.clips) {{
    const r = state[lab] || (state[lab] = {{ line_id: g.line_id }});
    const c = document.createElement("div"); c.className = "clip";
    c.innerHTML = `<h3>Clip ${{lab}}</h3><audio controls preload="none" src="clips/${{lab}}.wav"></audio><div class="dims"></div>`;
    const dims = c.querySelector(".dims");
    for (const [d, text] of DIMS) {{
      const w = document.createElement("div");
      w.innerHTML = `<label></label><select><option value="">–</option>${{[1,2,3,4,5].map(n => `<option>${{n}}</option>`).join("")}}</select>`;
      w.querySelector("label").textContent = text;
      const s = w.querySelector("select"); s.value = r[d] || "";
      s.onchange = () => {{ r[d] = s.value ? Number(s.value) : undefined; persist(); }};
      dims.appendChild(w);
    }}
    const n = document.createElement("div");
    n.innerHTML = `<label>Note (optional)</label><input type="text">`;
    const inp = n.querySelector("input"); inp.value = r.note || "";
    inp.oninput = () => {{ r.note = inp.value; persist(); }};
    dims.appendChild(n);
    box.appendChild(c);
  }}
  root.appendChild(box);
}}
document.getElementById("save").onclick = () => {{
  const blob = new Blob([JSON.stringify({{ page: "{name}", ratings: state }}, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "{name}_ratings.json"; a.click();
}};
count();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--setups", nargs="+", type=Path, required=True)
    ap.add_argument("--include-failed", action="store_true")
    ap.add_argument("--title", default="Hinglish voices: blind listening")
    ap.add_argument("--lines-file", type=Path, default=ROOT / "evals" / "hinglish_lines.yaml")
    ap.add_argument("--only-lines", default="", help="comma list of line ids to include")
    args = ap.parse_args()
    only = {int(x) for x in args.only_lines.split(",") if x}
    build(args.name, args.setups, include_failed=args.include_failed, title=args.title,
          lines_file=args.lines_file, only_lines=only or None)


if __name__ == "__main__":
    main()
