"""Fish Audio S2 Pro on the Mac, through mlx-audio.

Copies a voice from a reference clip plus its exact transcript. Inline
[tags] such as [emphasis], [excited], [short pause] are acting notes.
Run inside .venv-mlx. Non-commercial licence for the free weights.
"""
from __future__ import annotations

import numpy as np

from pipeline.backends.base import Voice, VoiceEngine, collect_audio, seed_everything

DEFAULT_MODEL = "mlx-community/fish-audio-s2-pro-8bit"


class FishMLX(VoiceEngine):
    name = "fish_mlx"
    sample_rate = 44100

    def __init__(self, model: str | None = None):
        super().__init__(model or DEFAULT_MODEL)
        self._ref_cache: dict[str, object] = {}

    def load(self) -> None:
        if self._model is None:
            from mlx_audio.tts.utils import load_model
            self._model = load_model(self.model_id)
            self.sample_rate = int(getattr(self._model, "sample_rate", 44100))

    def _ref(self, path: str):
        if path not in self._ref_cache:
            from mlx_audio.utils import load_audio
            self._ref_cache[path] = load_audio(path, sample_rate=self.sample_rate)
        return self._ref_cache[path]

    def synthesize(self, text: str, voice: Voice, *, lang: str = "hi", seed: int = 0, **gen) -> np.ndarray:
        """With a reference clip: copy that voice. Without one: Fish invents a voice
        (voice design; each seed gives a different voice)."""
        self.load()
        seed_everything(seed)
        gen.pop("description", None)
        kw = {"ref_audio": self._ref(voice.ref_audio), "ref_text": voice.ref_text} if voice.ref_audio else {}
        kw.update(gen)
        results = self._model.generate(text=text, verbose=False, **kw)
        return collect_audio(results)

    def unload(self) -> None:
        self._ref_cache.clear()
        super().unload()
