"""Basic audio health checks for one generated clip.

- silent:   almost no sound in the clip
- clipped:  too many samples at full scale (distortion)
- cut_off:  the clip ends while still loud, as if speech was chopped
- length:   seconds per spoken word far outside normal speech
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

# Starting values; adjust with data (record changes in PROGRESS.md).
SILENT_RMS = 0.005
CLIP_LEVEL = 0.995
CLIP_FRACTION = 0.001
TAIL_MS = 60
CUTOFF_RATIO = 0.6         # tail loudness / speech loudness above this = cut off
SEC_PER_WORD = (0.18, 0.9)


def load_mono(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


def _frame_rms(a: np.ndarray, sr: int, ms: int = 20) -> np.ndarray:
    hop = max(1, int(sr * ms / 1000))
    n = len(a) // hop
    if n == 0:
        return np.array([float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0])
    frames = a[: n * hop].reshape(n, hop)
    return np.sqrt((frames ** 2).mean(axis=1))


def check_audio(path: str | Path, words: int | None = None) -> dict:
    a, sr = load_mono(path)
    dur = len(a) / sr if sr else 0.0
    rms = float(np.sqrt(np.mean(a ** 2))) if len(a) else 0.0
    frames = _frame_rms(a, sr)
    voiced = frames[frames > max(SILENT_RMS, 0.1 * (frames.max() if len(frames) else 0))]
    speech_level = float(np.median(voiced)) if len(voiced) else 0.0
    tail = a[-int(sr * TAIL_MS / 1000):] if len(a) else a
    tail_rms = float(np.sqrt(np.mean(tail ** 2))) if len(tail) else 0.0
    clipped_frac = float(np.mean(np.abs(a) >= CLIP_LEVEL)) if len(a) else 0.0

    problems: list[str] = []
    if rms < SILENT_RMS:
        problems.append("silent")
    if clipped_frac > CLIP_FRACTION:
        problems.append("clipped")
    if speech_level > 0 and tail_rms / speech_level > CUTOFF_RATIO:
        problems.append("cut_off")
    spw = None
    if words:
        spw = dur / words
        if not (SEC_PER_WORD[0] <= spw <= SEC_PER_WORD[1]):
            problems.append("length")
    return {
        "duration_s": round(dur, 2),
        "rms": round(rms, 4),
        "clipped_fraction": round(clipped_frac, 5),
        "tail_ratio": round(tail_rms / speech_level, 3) if speech_level else None,
        "sec_per_word": round(spw, 3) if spw else None,
        "problems": problems,
        "ok": not problems,
    }
