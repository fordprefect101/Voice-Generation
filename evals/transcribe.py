"""Turn an audio clip into text with Whisper running on the Mac (MLX).

Run inside .venv-mlx. Models download on first use:
  mlx-community/whisper-large-v3-turbo  (1.6 GB, default)
  mlx-community/whisper-large-v3-mlx    (3.1 GB)
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

DEFAULT_ASR = os.environ.get("LISTEN_BACK_ASR", "mlx-community/whisper-large-v3-turbo")

# Plain prompts nudge Whisper toward the script the test expects without
# giving away the words. Hinglish: Devanagari with English kept in Latin.
_PROMPTS = {
    "hi": "ये एक podcast है, जिसमें दो दोस्त Hindi और English मिलाकर बात करते हैं।",
    "en": "Two friends talk about a place they are visiting.",
    "es": "Dos amigos conversan sobre un lugar que están visitando.",
}


@lru_cache(maxsize=4)
def _warm(model: str) -> str:
    return model


def transcribe(path: str | Path, *, language: str = "hi", model: str | None = None,
               prompt: bool = True) -> str:
    import mlx_whisper

    repo = _warm(model or DEFAULT_ASR)
    out = mlx_whisper.transcribe(
        str(path),
        path_or_hf_repo=repo,
        language=language,
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=_PROMPTS.get(language) if prompt else None,
        verbose=None,
    )
    return (out.get("text") or "").strip()
