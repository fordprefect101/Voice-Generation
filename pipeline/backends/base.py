"""What every voice engine must accept and return.

An engine turns one line of text into one audio clip, in one host's voice.
The rest of the pipeline (bake-off, episode runner) only talks to this
interface, so engines can be swapped per language in config/languages/*.yaml.

A voice is either:
  - a built-in voice of the engine:     Voice(builtin="Ritvik")
  - a reference clip to copy:           Voice(ref_audio="voices/refs/x.wav", ref_text="...")
plus an optional delivery description for engines that take one (Rumik).
"""
from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class Voice:
    builtin: str | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    ref_lang: str | None = None
    description: str | None = None

    def label(self) -> str:
        if self.builtin:
            return self.builtin
        return Path(self.ref_audio or "ref").stem


class VoiceEngine(ABC):
    name: str = "engine"
    sample_rate: int = 24000

    def __init__(self, model: str | None = None):
        self.model_id = model
        self._model = None

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def synthesize(self, text: str, voice: Voice, *, lang: str = "hi", seed: int = 0, **gen) -> np.ndarray:
        """Return mono float32 audio at self.sample_rate. `gen` holds engine sampling
        settings (temperature, top_p, ...) and, for Rumik, a per-line `description`."""

    def unload(self) -> None:
        self._model = None
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def write(self, audio: np.ndarray, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), audio, self.sample_rate)
        return p


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import mlx.core as mx
        mx.random.seed(seed)
    except Exception:
        pass


def collect_audio(results) -> np.ndarray:
    """Join the segments an mlx-audio generate() call yields into one array."""
    parts = [np.asarray(r.audio, dtype=np.float32).reshape(-1) for r in results]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def get_engine(name: str, model: str | None = None) -> VoiceEngine:
    if name == "maya_mlx":
        from pipeline.backends.maya_mlx import MayaMLX
        return MayaMLX(model)
    if name == "fish_mlx":
        from pipeline.backends.fish_mlx import FishMLX
        return FishMLX(model)
    if name == "rumik_mlx":
        from pipeline.backends.rumik_mlx import RumikMLX
        return RumikMLX(model)
    raise ValueError(f"Unknown engine {name!r}")
