"""Tiny PCM16 WAV helpers (stdlib only) so the core has no audio dependencies."""

from __future__ import annotations

import array
import wave
from pathlib import Path


def write_wav(path: Path, samples: "array.array[int] | bytes", sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(bytes(samples))


def write_float_wav(path: Path, floats, sample_rate: int) -> None:
    """Write a float array in [-1, 1] (numpy or list) as 16-bit PCM."""
    try:
        import numpy as np

        pcm = (np.clip(np.asarray(floats, dtype="float32"), -1.0, 1.0) * 32767).astype("<i2").tobytes()
    except ImportError:
        pcm = bytes(array.array("h", (int(max(-1.0, min(1.0, float(x))) * 32767) for x in floats)))
    write_wav(path, pcm, sample_rate)


def wav_info(path: Path) -> tuple[int, float]:
    """(sample_rate, duration_seconds)"""
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnframes() / w.getframerate()


def concat_wavs(paths: list[Path], out_path: Path, gaps_sec: list[float]) -> float:
    """Concatenate mono PCM16 WAVs with silence after each one. Returns total seconds."""
    rate = None
    out = bytearray()
    for p, gap in zip(paths, gaps_sec):
        with wave.open(str(p), "rb") as w:
            if rate is None:
                rate = w.getframerate()
            elif w.getframerate() != rate:
                raise ValueError(f"{p} has sample rate {w.getframerate()}, expected {rate}")
            out += w.readframes(w.getnframes())
        out += b"\x00\x00" * int(gap * rate)
    write_wav(out_path, bytes(out), rate or 24000)
    return len(out) / 2 / (rate or 24000)
