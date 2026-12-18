"""Audio helpers: resampling, loudness, file loading and a streaming buffer."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16_000  # YAMNet expects 16 kHz mono float32 in [-1, 1]
WINDOW_S = 0.975  # one YAMNet frame (0.96 s) plus STFT padding


def resample(x: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target:
        return x.astype(np.float32, copy=False)
    g = gcd(int(sr), int(target))
    return resample_poly(x, target // g, int(sr) // g).astype(np.float32)


def dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20.0 * np.log10(max(rms, 1e-9))


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    import soundfile as sf

    src = path if hasattr(path, "read") else str(path)
    data, sr = sf.read(src, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    return resample(mono, sr, target_sr)


def pad_to(x: np.ndarray, n: int) -> np.ndarray:
    return x if len(x) >= n else np.pad(x, (0, n - len(x)))


class StreamBuffer:
    """Collects PCM chunks from the browser and hands out 16 kHz windows."""

    def __init__(self, source_sr: int, window_s: float = WINDOW_S, keep_s: float = 3.0):
        if not 8000 <= source_sr <= 192_000:
            raise ValueError(f"unsupported sample rate {source_sr}")
        self.sr = int(source_sr)
        self.window = int(round(window_s * self.sr))
        self.keep = int(keep_s * self.sr)
        self.buf = np.zeros(0, np.float32)
        self.received = 0  # samples since start, at source rate

    def push_int16(self, payload: bytes) -> None:
        if len(payload) % 2:
            payload = payload[:-1]
        chunk = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
        self.push(chunk)

    def push(self, chunk: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, chunk.astype(np.float32)])[-self.keep:]
        self.received += len(chunk)

    @property
    def seconds(self) -> float:
        return self.received / self.sr

    def ready(self) -> bool:
        return len(self.buf) >= self.window

    def latest_window(self) -> np.ndarray:
        """Most recent window, resampled to 16 kHz."""
        return resample(self.buf[-self.window:], self.sr)
