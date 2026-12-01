"""Make several takes of each line so Parth can pick the best performance by ear.

Anirban and Jahnavi speak the script's exact words in Maya's plain style. Every take is kept:
scores and transcripts are there to review, and never remove or rank a take on their own.

  1. Make 4 takes of every line (a stopped run resumes):
       .venv-mlx/bin/python evals/run_take_test.py generate
  2. Make 6 versions of each small reaction ("हाँ", "अच्छा"...), then review them:
       .venv-mlx/bin/python evals/run_take_test.py reactions
  3. Review report.json, then build the page. --reactions names the version to use for each
     reaction (turn:seed); a reaction that is not named is left out. --exclude removes takes:
       .venv-mlx/bin/python evals/run_take_test.py page --reactions 9:2,14:0 --exclude 26:1
  4. Join the chosen takes, using the page's line numbers and take letters:
       .venv-mlx/bin/python evals/run_take_test.py join --picks 1A,2C,3B

Reactions (one or two words) go in the speaker's own pauses, never over their words. A pause that
is too short is made just long enough; a take with no real pause there gets no reaction. The takes
Parth picks from are always heard without them. Rebuilding the page keeps its labels and choices.

Output: output/bakeoff/take_test/ (takes, report.json, voice_sample*.wav)
        output/blind/take_test/ (listening page), output/blind/take_test_key.json
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from pydub import AudioSegment  # noqa: E402

from evals.run_voice_test import NAMES, SCRIPT, loudness  # noqa: E402
from pipeline.mix import trim_silence  # noqa: E402

OUT = ROOT / "output/bakeoff/take_test"
PAGE = ROOT / "output/blind/take_test"
KEY = ROOT / "output/blind/take_test_key.json"

VOICES = {"M": "Anirban", "F": "Jahnavi"}
# (script turn, host). The first seven are each host's own lines, in script order.
SAMPLE_LINES = [(9, "M"), (14, "F"), (23, "M"), (26, "F"), (40, "F"), (45, "M"), (48, "F")]
# Anirban's line, spoken by Jahnavi only to check "already" and "serve". Not in the sample.
CHECK_LINES = [(37, "F")]
LINES = SAMPLE_LINES + CHECK_LINES
TAKES = 4
GAP_MS = 450

# Script turn -> (what the listening host says, the speaker's words up to the pause it goes in).
# Each one follows the end of a sentence or phrase.
REACTIONS = {
    9: ("हाँ", "हवा में ही महसूस हो रहा है!"),
    14: ("हम्म", "Exactly! पूरा concept यही है कि तुम traditional village fair वाली atmosphere में डूब जाओ."),
    23: ("हाँ हाँ", "और traditions की बात चली है, तो camel ride जरूर try करनी है!"),
    26: ("अरे वाह", "और देसी बैलगाड़ी की ride भी है, एक real village experience के लिए."),
    48: ("अच्छा", "Servers warm smile के साथ insist करेंगे कि सब try करो. इसे मनुहार कहते हैं,"),
}
REACTION_TAKES = 6
REACTION_DB = -4     # a little quieter than the host who is talking
PEAK_DB = -1.0
SEARCH_MS = 250      # look for the pause this far around the word boundary
QUIET_DB = -25       # this far below the speaker's average level counts as silence
MIN_PAUSE_MS = 80    # anything shorter is not a real pause
MARGIN_MS = 120      # silence kept on each side of a reaction


def load_script() -> dict[int, dict]:
    turns = json.loads(SCRIPT.read_text(encoding="utf-8"))["turns"]
    script = dict(enumerate(turns, 1))
    for turn, host in SAMPLE_LINES:
        if script[turn]["host"] != host:
            raise SystemExit(f"Turn {turn} belongs to the other host")
    return script


def generate() -> None:
    from evals.delivery_metrics import speaker_embedding
    from evals.listen_back import score_clip
    from pipeline.backends.base import Voice, get_engine

    script = load_script()
    names = [n["devanagari"] for n in yaml.safe_load(NAMES.read_text(encoding="utf-8"))["names"]]
    engine = get_engine("maya_mlx")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for turn, host in LINES:
        text = script[turn]["spoken"]
        for seed in range(TAKES):
            wav = OUT / f"line_{turn:02d}_{host}_take{seed}.wav"
            saved = wav.with_suffix(".json")
            if wav.exists() and saved.exists():
                row = json.loads(saved.read_text(encoding="utf-8"))
            else:
                engine.write(engine.synthesize(text, Voice(builtin=VOICES[host]), lang="hi", seed=seed), wav)
                row = {"turn": turn, "host": host, "seed": seed,
                       **score_clip(wav, text, names=[n for n in names if n in text], language="hi")}
                saved.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            rows.append(row)
            print(f"turn {turn} {host} take {seed}: clarity={row['clarity']:.2f} names={row['names_ok']} "
                  f"problems={row['audio']['problems']}\n    {row['transcript']}", flush=True)
    engine.unload()

    # How far each take's voice is from that host's average voice (0 = the same).
    embeddings = [speaker_embedding(r["clip"]) for r in rows]
    embeddings = [e / np.linalg.norm(e) for e in embeddings]
    for host in VOICES:
        mean = np.mean([e for e, r in zip(embeddings, rows) if r["host"] == host], axis=0)
        mean /= np.linalg.norm(mean)
        for e, r in zip(embeddings, rows):
            if r["host"] == host:
                r["voice_distance"] = round(float(1 - np.dot(e, mean)), 3)
    (OUT / "report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"All {len(rows)} takes done. Review {OUT / 'report.json'}, then build the page.")


def listener(host: str) -> str:
    return "F" if host == "M" else "M"


def make_reactions() -> None:
    """Make every version and print what there is to review. Nothing is chosen here."""
    from evals.audio_checks import check_audio
    from evals.delivery_metrics import speaker_embedding
    from evals.transcribe import transcribe
    from pipeline.backends.base import Voice, get_engine

    hosts = dict(SAMPLE_LINES)
    rows = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
    average = {}
    for host in VOICES:
        e = [speaker_embedding(r["clip"]) for r in rows if r["host"] == host]
        mean = np.mean([x / np.linalg.norm(x) for x in e], axis=0)
        average[host] = mean / np.linalg.norm(mean)
    engine = get_engine("maya_mlx")
    for turn, (word, _) in REACTIONS.items():
        host = listener(hosts[turn])
        for seed in range(REACTION_TAKES):
            wav = OUT / "reactions" / f"turn_{turn:02d}_{host}_take{seed}.wav"
            if not wav.exists():
                engine.write(engine.synthesize(f"{word}।", Voice(builtin=VOICES[host]), lang="hi", seed=seed), wav)
            e = speaker_embedding(wav)
            near = {h: round(float(1 - np.dot(e / np.linalg.norm(e), a)), 2) for h, a in average.items()}
            print(f"{turn}:{seed} {VOICES[host]} {word!r} heard={transcribe(wav, prompt=False)!r} "
                  f"{len(trim_silence(AudioSegment.from_wav(wav)))} ms, own={near[host]} "
                  f"other={near[listener(host)]} problems={check_audio(wav)['problems']}", flush=True)
    engine.unload()


def find_pause(wav: Path, spoken_before: str) -> tuple[int, int] | None:
    """The real silence (start, end in ms) right after `spoken_before`, or None if there isn't one.
    Results are saved in pauses.json, so a stopped page build resumes quickly."""
    cache_file = OUT / "pauses.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    cache_key = f"{wav.name}|{spoken_before}|{SEARCH_MS}|{QUIET_DB}|{MIN_PAUSE_MS}"
    if cache_key in cache:
        print(f"  {wav.name}: saved pause {cache[cache_key]}", end="")
        return tuple(cache[cache_key]) if cache[cache_key] else None
    import mlx_whisper
    from rapidfuzz.distance import Levenshtein

    from evals.text_normalize import fold
    from evals.transcribe import DEFAULT_ASR

    out = mlx_whisper.transcribe(str(wav), path_or_hf_repo=DEFAULT_ASR, language="hi", temperature=0.0,
                                 condition_on_previous_text=False, word_timestamps=True, verbose=None)
    words = [w for seg in out["segments"] for w in seg["words"]]
    target = fold(spoken_before).replace(" ", "")
    best = min(range(1, len(words)), key=lambda k: Levenshtein.distance(
        target, fold(" ".join(w["word"] for w in words[:k])).replace(" ", "")))
    left, right = words[best - 1], words[best]
    audio = AudioSegment.from_wav(wav)
    step, limit = 10, audio.dBFS + QUIET_DB
    start = max(0, int(left["end"] * 1000) - SEARCH_MS)
    stop = min(len(audio), int(right["start"] * 1000) + SEARCH_MS)
    runs, begin = [], None
    for ms in range(start, stop + step, step):
        quiet = ms < stop and audio[ms:ms + step].dBFS < limit
        if quiet and begin is None:
            begin = ms
        elif not quiet and begin is not None:
            runs.append((begin, min(ms, stop)))
            begin = None
    pause = max(runs, key=lambda r: r[1] - r[0], default=None)
    print(f"  {wav.name}: between {left['word'].strip()!r} and {right['word'].strip()!r}, pause {pause}", end="")
    if pause and pause[1] - pause[0] < MIN_PAUSE_MS:
        pause = None
    cache[cache_key] = pause
    cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return pause


def add_in_pause(speaker: AudioSegment, reaction: AudioSegment, pause: tuple[int, int]) -> AudioSegment:
    """Put the reaction inside the pause, making the pause longer only if it doesn't fit."""
    start, end = pause
    extra = max(0, len(reaction) + 2 * MARGIN_MS - (end - start))
    middle = (start + end) // 2
    if extra:
        speaker = (speaker[:middle].fade_out(10) + AudioSegment.silent(extra, frame_rate=speaker.frame_rate)
                   + speaker[middle:].fade_in(10))
    at = start + (end - start + extra - len(reaction)) // 2
    under = speaker[at:at + len(reaction)]
    if max(under[ms:ms + 10].dBFS for ms in range(0, len(under) - 9, 10)) >= speaker.dBFS + QUIET_DB + 3:
        raise SystemExit("The speaker is still talking under this reaction")
    print(f" -> reaction at {at}-{at + len(reaction)} ms, pause made {extra} ms longer, nothing under it")
    return speaker.overlay(reaction, position=at)


def build_page(exclude: set[tuple[int, int]], reaction_takes: dict[int, int]) -> None:
    script = load_script()
    for turn, (_, before) in REACTIONS.items():
        if not script[turn]["spoken"].startswith(before.rstrip(",")):
            raise SystemExit(f"Turn {turn}: the words before its reaction are not in the script")
    if set(reaction_takes) - set(REACTIONS):
        raise SystemExit(f"No reaction is planned for turns {sorted(set(reaction_takes) - set(REACTIONS))}")
    rows = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
    unknown = exclude - {(r["turn"], r["seed"]) for r in rows}
    if unknown:
        raise SystemExit(f"No such takes: {sorted(unknown)}")
    (PAGE / "clips").mkdir(parents=True, exist_ok=True)
    (PAGE / "mixed").mkdir(exist_ok=True)
    for old in [*(PAGE / "clips").glob("*.wav"), *(PAGE / "mixed").glob("*.wav")]:
        old.unlink()

    kept = []
    for r in rows:
        if (r["turn"], r["seed"]) in exclude:
            continue
        clip = trim_silence(AudioSegment.from_wav(r["clip"]))
        raw = OUT / "trimmed" / Path(r["clip"]).name
        raw.parent.mkdir(exist_ok=True)
        clip.export(raw, format="wav")
        kept.append((r, clip, *loudness(raw)))
    # One shared loudness that keeps every peak under PEAK_DB. Only the volume changes.
    target = min(-16.0, min(level + (PEAK_DB - peak) for _, _, level, peak in kept))

    hosts = dict(SAMPLE_LINES)
    reactions = {}
    for turn, seed in reaction_takes.items():
        wav = OUT / "reactions" / f"turn_{turn:02d}_{listener(hosts[turn])}_take{seed}.wav"
        clip = trim_silence(AudioSegment.from_wav(wav))
        # Too short to measure in LUFS, so match its average level to the speaker's takes.
        speaker = np.mean([c.dBFS + target - level for r, c, level, _ in kept if r["turn"] == turn])
        gain = min(speaker + REACTION_DB - clip.dBFS, PEAK_DB + REACTION_DB - clip.max_dBFS)
        reactions[turn] = clip.apply_gain(gain).fade_in(10).fade_out(40)

    # Keep the labels and saved choices from an earlier page that has the same takes.
    old_key = json.loads(KEY.read_text(encoding="utf-8")) if KEY.exists() else {}
    old_labels = {(v["turn"], v["seed"]): label for label, v in old_key.items()}
    same_takes = set(old_labels) == {(k[0]["turn"], k[0]["seed"]) for k in kept}
    old_page = PAGE / "index.html"
    found = re.search(r"take-test-(\d+)", old_page.read_text(encoding="utf-8")) if old_page.exists() else None
    store = found[1] if same_takes and found else str(random.randrange(10**9))

    key, groups = {}, []
    for n, (turn, host) in enumerate(LINES, 1):
        takes = [k for k in kept if k[0]["turn"] == turn]
        random.shuffle(takes)
        if same_takes:
            takes.sort(key=lambda k: old_labels[(turn, k[0]["seed"])])
        labels = []
        for letter, (r, clip, level, _) in zip("ABCD", takes):
            label = f"{n}{letter}"
            solo = clip.apply_gain(target - level)
            solo.export(PAGE / "clips" / f"{label}.wav", format="wav")
            mixed = solo
            if (turn, host) in SAMPLE_LINES and turn in reactions:
                pause = find_pause(OUT / "trimmed" / Path(r["clip"]).name, REACTIONS[turn][1])
                if pause:
                    mixed = add_in_pause(solo, reactions[turn], pause)
                else:
                    print(" -> no real pause, so no reaction in this take")
            mixed.export(PAGE / "mixed" / f"{label}.wav", format="wav")
            key[label] = {"turn": turn, "host": host, "seed": r["seed"]}
            labels.append(label)
        groups.append({"n": n, "host": host, "text": script[turn]["spoken"], "labels": labels,
                       "check": (turn, host) in CHECK_LINES})
    KEY.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    (PAGE / "index.html").write_text(page_html(groups, store), encoding="utf-8")
    print(f"{len(key)} takes on the page, {len(exclude)} removed. Loudness: {target:.1f} LUFS\n"
          f"Open: {PAGE / 'index.html'}")


def join(picks: list[str]) -> None:
    """Join the picked takes in script order. The pronunciation check line is left out."""
    key = json.loads(KEY.read_text(encoding="utf-8"))
    missing = [p for p in picks if p not in key]
    if missing:
        raise SystemExit(f"Not on the page: {missing}")
    numbers = [int(p[:-1]) for p in picks]
    if len(set(numbers)) != len(numbers):
        raise SystemExit("Pick only one take per line")
    picks = [p for _, p in sorted(zip(numbers, picks)) if int(p[:-1]) <= len(SAMPLE_LINES)]
    if not picks:
        raise SystemExit("Pick at least one line for the sample")
    for folder, name in (("clips", "voice_sample.wav"), ("mixed", "voice_sample_with_reactions.wav")):
        sample = AudioSegment.empty()
        for k, label in enumerate(picks):
            clip = AudioSegment.from_wav(PAGE / folder / f"{label}.wav")
            sample = sample + AudioSegment.silent(GAP_MS, frame_rate=clip.frame_rate) + clip if k else clip
        sample.export(OUT / name, format="wav")
        print(f"Joined {', '.join(picks)} ({len(sample) / 1000:.0f} s): {OUT / name}")


def page_html(groups: list[dict], store: str) -> str:
    def card(g: dict) -> str:
        who = "Male" if g["host"] == "M" else "Female"
        note = ('<p>Pronunciation check only: listen for <b>already</b> and <b>serve</b>. '
                "This line is not part of the joined sample.</p>") if g["check"] else ""
        takes = "".join(
            f'<div class="take"><label><input type="radio" name="{g["n"]}" value="{x}"> {x}</label>'
            f'<audio controls preload="none" id="a{x}" src="clips/{x}.wav"></audio></div>' for x in g["labels"])
        return (f'<section class="card" data-check="{int(g["check"])}"><h2>Line {g["n"]}: {who}</h2>'
                f'<p lang="hi" class="line">{html.escape(g["text"])}</p>{note}{takes}'
                f'<label><input type="radio" name="{g["n"]}" value="none"> None of these</label></section>')

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pick the best takes</title><style>
:root {{ color-scheme: light dark; --bg:#faf9f7; --fg:#1d1d1f; --muted:#5f5f66; --card:#fff; --line:#dedbd5; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17171a; --fg:#ececee; --muted:#a5a5ad; --card:#202024; --line:#3a3a40; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0 auto; max-width:760px; padding:24px 16px 130px; background:var(--bg); color:var(--fg); font:16px/1.5 -apple-system, system-ui, sans-serif; }}
h1 {{ font-size:24px; margin:0 0 8px; }} h2 {{ font-size:18px; margin:0; }}
p {{ color:var(--muted); }} .line {{ color:var(--fg); font-size:18px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; margin:16px 0; }}
.take {{ display:grid; grid-template-columns:64px minmax(0, 1fr); gap:8px; align-items:center; margin:8px 0; }}
.take label {{ font-weight:600; }} audio {{ width:100%; }}
footer {{ position:fixed; inset:auto 0 0; padding:12px; text-align:center; background:var(--card); border-top:1px solid var(--line); }}
button {{ padding:9px 16px; margin:2px; font:inherit; border:0; border-radius:8px; background:#245fc7; color:#fff; cursor:pointer; }}
#picks {{ display:block; color:var(--muted); font-size:14px; margin-bottom:6px; overflow-wrap:anywhere; }}
</style></head><body>
<h1>Pick the best takes</h1>
<p>For each line, choose the take that sounds most uplifting and human while still being clear. If none is good
enough, choose "None of these". Takes are in random order, at the same volume and with no background sound.
Then play your choices together, with and without the small reactions. Reactions are never on the takes
you choose from. These lines come from different
parts of the script, so judge the voices, not the conversation.</p>
{"".join(map(card, groups))}
<footer><span id="picks" aria-live="polite">No choices yet</span>
<button id="mixed">Play together with reactions</button><button id="clips">Play together without</button>
<button id="stop">Stop</button></footer>
<audio id="joined"></audio>
<script>
const STORE = "take-test-{store}";
let saved = {{}}, run = 0;
try {{ saved = JSON.parse(localStorage.getItem(STORE) || "{{}}"); }} catch (e) {{}}
const players = [...document.querySelectorAll("audio")], joined = document.getElementById("joined");
const chosen = () => [...document.querySelectorAll("input:checked")];
function show() {{
  const text = chosen().map(i => i.value === "none" ? i.name + " none" : i.value).join(", ");
  document.getElementById("picks").textContent = text ? "Send me: " + text : "No choices yet";
}}
function stopAll() {{ run++; players.forEach(p => {{ p.pause(); p.onended = null; }}); }}
document.querySelectorAll("input[type=radio]").forEach(input => {{
  input.checked = saved[input.name] === input.value;
  input.addEventListener("change", () => {{
    saved[input.name] = input.value;
    try {{ localStorage.setItem(STORE, JSON.stringify(saved)); }} catch (e) {{}}
    show();
  }});
}});
players.forEach(p => p.addEventListener("play", () => players.forEach(q => {{ if (q !== p) q.pause(); }})));
document.getElementById("stop").onclick = stopAll;
["mixed", "clips"].forEach(folder => document.getElementById(folder).onclick = () => {{
  stopAll();
  const mine = run;
  const queue = chosen().filter(i => i.value !== "none" && i.closest("section").dataset.check === "0")
    .map(i => folder + "/" + i.value + ".wav");
  const next = () => {{
    if (mine !== run || !queue.length) return;
    joined.src = queue.shift();
    joined.onended = () => setTimeout(next, {GAP_MS});
    joined.play();
  }};
  next();
}});
show();
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate")
    sub.add_parser("reactions")
    page = sub.add_parser("page")
    page.add_argument("--exclude", default="", help="reviewed takes to remove, e.g. 26:1,9:3")
    page.add_argument("--reactions", default="", help="reviewed reaction to use per turn, e.g. 9:2,14:0")
    sub.add_parser("join").add_argument("--picks", required=True, help="e.g. 1A,2C,3B")
    args = ap.parse_args()
    if args.cmd == "generate":
        generate()
    elif args.cmd == "reactions":
        make_reactions()
    elif args.cmd == "page":
        pairs = lambda text: [(int(t), int(s)) for t, s in re.findall(r"(\d+):(\d+)", text)]
        build_page(set(pairs(args.exclude)), dict(pairs(args.reactions)))
    else:
        join([p.strip().upper() for p in args.picks.split(",") if p.strip()])


if __name__ == "__main__":
    main()
