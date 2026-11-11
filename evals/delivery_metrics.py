"""The measurable part of delivery (PLAN.md Phase 8).

Per clip:
  pitch_range_st   spread of voice pitch in semitones (10th-90th percentile); flat reading is low
  pitch_move_st    average pitch change between voiced frames; lively speech moves more
  words_per_min    speaking speed from the script's word count
  pause_share      share of the clip that is silence inside speech (not edges)
  loudness_range   spread of loudness in dB (10th-90th percentile of voiced frames)
  drift            1 - cosine similarity of the speaker identity to the reference clip
                   (0 = same voice; above about 0.35 the voice has wandered)

Machines cannot judge whether emotion "lands"; these numbers show whether tags
change anything at all, and flag flat or drifting clips for a human ear.

  .venv-mlx/bin/python evals/delivery_metrics.py clip.wav --words 22 [--ref voices/refs/x.wav]
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def _load(path: str | Path, sr: int = 16000) -> np.ndarray:
    import librosa
    a, _ = librosa.load(str(path), sr=sr, mono=True)
    return a


def pitch_stats(a: np.ndarray, sr: int = 16000) -> dict:
    import librosa
    f0, voiced, _ = librosa.pyin(a, fmin=65, fmax=450, sr=sr, frame_length=1024)
    f0 = f0[voiced & np.isfinite(f0)]
    if len(f0) < 10:
        return {"pitch_range_st": 0.0, "pitch_move_st": 0.0, "mean_f0": None}
    st = 12 * np.log2(f0 / np.median(f0))
    return {"pitch_range_st": round(float(np.percentile(st, 90) - np.percentile(st, 10)), 2),
            "pitch_move_st": round(float(np.mean(np.abs(np.diff(st)))), 3),
            "mean_f0": round(float(np.median(f0)), 1)}


def loudness_and_pauses(a: np.ndarray, sr: int = 16000) -> dict:
    hop = int(sr * 0.02)
    n = len(a) // hop
    if n < 5:
        return {"loudness_range_db": 0.0, "pause_share": 0.0}
    rms = np.sqrt((a[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    voiced = db > (db.max() - 35)
    idx = np.where(voiced)[0]
    inner = voiced[idx[0]: idx[-1] + 1] if len(idx) else voiced
    return {"loudness_range_db": round(float(np.percentile(db[voiced], 90) - np.percentile(db[voiced], 10)), 2),
            "pause_share": round(float(1 - inner.mean()), 3)}


@lru_cache(maxsize=1)
def _speaker_model():
    from mlx_audio.codec.models.ecapa_tdnn.speaker import EcapaSpeakerEmbeddingExtractor
    return EcapaSpeakerEmbeddingExtractor.from_pretrained()


def speaker_embedding(path: str | Path) -> np.ndarray:
    return np.asarray(_speaker_model().encode(_load(path, 16000), 16000))


def drift(path: str | Path, ref: str | Path) -> float:
    a, b = speaker_embedding(path), speaker_embedding(ref)
    return round(float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), 3)


def measure(path: str | Path, *, words: int | None = None, ref: str | Path | None = None) -> dict:
    a = _load(path)
    dur = len(a) / 16000
    out = {"duration_s": round(dur, 2), **pitch_stats(a), **loudness_and_pauses(a)}
    if words:
        out["words_per_min"] = round(words / dur * 60, 1) if dur else None
    if ref:
        out["drift"] = drift(path, ref)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--words", type=int)
    ap.add_argument("--ref")
    a = ap.parse_args()
    print(json.dumps(measure(a.clip, words=a.words, ref=a.ref), indent=2))


if __name__ == "__main__":
    main()
