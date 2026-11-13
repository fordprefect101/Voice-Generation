"""Rumik OSS-1 on the Mac, through mlx-audio. Held back per PLAN.md step 2.10.

Four built-in female voices (Ira, Aisha, Siya, Zoya), no voice copying.
Delivery is set by a description such as "excited, Hindi accent, fast pace".
Max about 35 s per clip. Non-commercial licence.
"""
from __future__ import annotations

import numpy as np

from pipeline.backends.base import Voice, VoiceEngine, collect_audio, seed_everything

DEFAULT_MODEL = "rumik-ai/rumik-oss-1"


class RumikMLX(VoiceEngine):
    name = "rumik_mlx"
    sample_rate = 24000

    def __init__(self, model: str | None = None):
        super().__init__(model or DEFAULT_MODEL)

    def load(self) -> None:
        if self._model is None:
            from mlx_audio.tts.utils import load
            self._model = load(self.model_id)

    def synthesize(self, text: str, voice: Voice, *, lang: str = "hi", seed: int = 0, **gen) -> np.ndarray:
        self.load()
        seed_everything(seed)
        description = gen.pop("description", None) or voice.description
        return collect_audio(self._model.generate(text, voice=voice.builtin, description=description, **gen))
