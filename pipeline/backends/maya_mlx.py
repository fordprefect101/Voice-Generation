"""Maya 2 Native on the Mac, through mlx-audio.

Built-in voices (20, see engine.voices) or a copied voice from a 3-10 s clip
plus its exact transcript. Language codes: hi, en, and 10 other Indian languages.
Run inside .venv-mlx.
"""
from __future__ import annotations

import numpy as np

from pipeline.backends.base import Voice, VoiceEngine, collect_audio, seed_everything

DEFAULT_MODEL = "aruntemme/maya2-native-mlx-8bit"


class MayaMLX(VoiceEngine):
    name = "maya_mlx"
    sample_rate = 24000

    def __init__(self, model: str | None = None):
        super().__init__(model or DEFAULT_MODEL)

    def load(self) -> None:
        if self._model is None:
            from mlx_audio.tts.utils import load
            self._model = load(self.model_id)
            self.sample_rate = int(getattr(self._model, "sample_rate", 24000))

    @property
    def voices(self) -> list[str]:
        self.load()
        v = getattr(self._model, "voices", [])
        return list(v.keys()) if isinstance(v, dict) else list(v)

    def synthesize(self, text: str, voice: Voice, *, lang: str = "hi", seed: int = 0, **gen) -> np.ndarray:
        self.load()
        seed_everything(seed)
        gen.pop("description", None)
        kw: dict = {"lang_code": lang, **gen}
        if voice.ref_audio:
            kw.update(ref_audio=voice.ref_audio, ref_text=voice.ref_text,
                      ref_lang=voice.ref_lang or lang)
        else:
            kw["voice"] = voice.builtin
        return collect_audio(self._model.generate(text, **kw))
