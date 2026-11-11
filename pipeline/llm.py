"""One place for every LLM call: research, writing, critique, judging.

Provider and model are settings, read from .env or the shell:
  LLM_PROVIDER   openai (default) | anthropic
  LLM_MODEL      model name; defaults below
  OPENAI_API_KEY / ANTHROPIC_API_KEY

Every call adds its token use to output/llm_spend.json, with an estimated
cost from PRICES (USD per million tokens; edit when prices change). The run
stops with an error when the estimate passes LLM_SPEND_LIMIT (default 5 USD).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPEND_FILE = ROOT / "output" / "llm_spend.json"

DEFAULT_MODELS = {"openai": "gpt-5.5", "anthropic": "claude-sonnet-5-5"}
# Rough USD per million tokens (input, output). Unknown models use the fallback.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.5, 10.0),
    # Prices for current models were not checked; this deliberately high guess keeps
    # the spend limit conservative. Replace with real prices when known.
    "fallback": (5.0, 25.0),
}


def _load_env() -> None:
    """Values in the project's .env win over the shell. (~/.zshrc exports an older
    OPENAI_API_KEY that OpenAI rejects; the project's own key must take precedence.)"""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(?:export\s+)?([A-Z_][A-Z0-9_]*)\s*=\s*(.*)\s*$", line)
        if m and m.group(2).strip():
            os.environ[m.group(1)] = m.group(2).strip().strip('"').strip("'")


def settings() -> tuple[str, str]:
    _load_env()
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()
    model = os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider, "")
    return provider, model


class LLMUnavailable(RuntimeError):
    """No working key. The calling stage should stop and say so."""


def _spend(model: str, tin: int, tout: int, tag: str) -> float:
    pin, pout = PRICES.get(model, PRICES["fallback"])
    cost = (tin * pin + tout * pout) / 1e6
    data = json.loads(SPEND_FILE.read_text(encoding="utf-8")) if SPEND_FILE.exists() else {"total_usd": 0.0, "calls": []}
    data["total_usd"] = round(data["total_usd"] + cost, 4)
    data["calls"].append({"model": model, "in": tin, "out": tout, "usd": round(cost, 4), "tag": tag})
    SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPEND_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data["total_usd"]


def spent() -> float:
    if not SPEND_FILE.exists():
        return 0.0
    return float(json.loads(SPEND_FILE.read_text(encoding="utf-8"))["total_usd"])


def _check_limit() -> None:
    limit = float(os.environ.get("LLM_SPEND_LIMIT", "5"))
    if spent() >= limit:
        raise LLMUnavailable(f"LLM spend estimate {spent():.2f} USD reached the limit {limit} USD")


def _extract_json(text: str) -> Any:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=0)
    return json.loads(text[start:])


def chat_json(system: str, user: str, *, tag: str = "", temperature: float = 0.7,
              model: str | None = None, max_tokens: int = 8000) -> Any:
    """Send one system + user message; return parsed JSON from the reply."""
    provider, default_model = settings()
    model = model or default_model
    _check_limit()
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMUnavailable("ANTHROPIC_API_KEY not set")
        import anthropic
        try:
            resp = anthropic.Anthropic(api_key=key).messages.create(
                model=model, max_tokens=max_tokens, temperature=temperature, system=system,
                messages=[{"role": "user", "content": user + "\n\nReturn only valid JSON."}])
        except anthropic.AuthenticationError as e:
            raise LLMUnavailable(f"Anthropic key rejected: {e.status_code}") from None
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        _spend(model, resp.usage.input_tokens, resp.usage.output_tokens, tag)
        return _extract_json(text)
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise LLMUnavailable("OPENAI_API_KEY not set")
    import openai
    try:
        resp = openai.OpenAI(api_key=key).chat.completions.create(
            model=model, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **({} if model.startswith(("gpt-5", "o")) else {"temperature": temperature}))
    except openai.AuthenticationError:
        raise LLMUnavailable("OpenAI key rejected (401). Add a working OPENAI_API_KEY to .env") from None
    u = resp.usage
    _spend(model, u.prompt_tokens, u.completion_tokens, tag)
    return _extract_json(resp.choices[0].message.content or "{}")


def available() -> tuple[bool, str]:
    """Cheap check whether the configured provider accepts the key."""
    provider, model = settings()
    try:
        if provider == "anthropic":
            import anthropic
            anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY")).models.list(limit=1)
        else:
            import openai
            openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY")).models.list()
        return True, f"{provider}:{model}"
    except Exception as e:  # noqa: BLE001
        return False, f"{provider}: {type(e).__name__}"
