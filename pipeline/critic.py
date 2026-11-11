"""Stage 3b: critique a draft as a listener, then rewrite only what was marked.

At most two rounds. Hard-check failures (evals/script_checks.py) are passed in
as must-fix items alongside the critic's own notes.
"""
from __future__ import annotations

import json

from evals.script_checks import check_script
from pipeline.llm import chat_json
from pipeline.writer import writer_system

CRITIC_SYSTEM = """You are a demanding listener of a two-host travel audio show.
Read the script turn by turn as if hearing it once. Mark every turn that is dull, generic,
unclear, lecture-like, or unnatural to say aloud, and every place the hosts stop sounding like
two real friends. Be specific: quote the words and say what would fix it.
Return JSON: {"marks": [{"turn": n, "quote": "...", "problem": "...", "fix": "..."}],
"overall": "one sentence"}"""

MAX_ROUNDS = 2


def critique(script: dict) -> dict:
    body = "\n".join(f"{i}. {t['host']}: {t['text']}" for i, t in enumerate(script["turns"], 1))
    return chat_json(CRITIC_SYSTEM, body, tag=f"critic-{script['lang']}", temperature=0.3)


def rewrite(script: dict, marks: list[dict], hard_problems: dict) -> dict:
    user = (f"Script:\n{json.dumps(script['turns'], ensure_ascii=False)}\n\n"
            f"Fix ONLY these marked problems, keep everything else word for word:\n"
            f"{json.dumps(marks, ensure_ascii=False)}\n\n"
            f"Must-fix hard check failures:\n{json.dumps(hard_problems, ensure_ascii=False)}")
    out = chat_json(writer_system(script["lang"]), user, tag=f"rewrite-{script['lang']}")
    return {**script, "turns": out["turns"]}


def improve(script: dict) -> tuple[dict, list[dict]]:
    history = []
    for _ in range(MAX_ROUNDS):
        hard = check_script(script)
        notes = critique(script)
        history.append({"hard": hard, "critique": notes})
        if hard["passed"] and not notes.get("marks"):
            break
        script = rewrite(script, notes.get("marks", []), hard["problems"])
    return script, history
