import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.labels import load_yamnet_class_names  # noqa: E402

NAMES = load_yamnet_class_names()
SIREN_IDX = NAMES.index("Ambulance (siren)")
HORN_IDX = NAMES.index("Vehicle horn, car horn, honking")


class ToneBackbone:
    """Fake YAMNet: loud 'siren' when the signal is a 900 Hz-ish tone, 'horn' for 400 Hz."""

    def __call__(self, wav):
        frames = max(1, int((len(wav) / 16000 - 0.96) / 0.48) + 1)
        scores = np.zeros((frames, 521), np.float32)
        spec = np.abs(np.fft.rfft(wav))
        freq = np.fft.rfftfreq(len(wav), 1 / 16000)[spec.argmax()] if spec.max() > 1 else 0
        if 800 < freq < 1000:
            scores[:, SIREN_IDX] = 0.8
        elif 350 < freq < 450:
            scores[:, HORN_IDX] = 0.9
        emb = np.zeros((frames, 1024), np.float32)
        emb[:, 0] = freq / 1000
        return scores, emb


@pytest.fixture
def tone_backbone():
    return ToneBackbone()


def tone(freq, seconds, sr=16000, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
