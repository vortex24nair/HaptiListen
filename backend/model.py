"""Sound classifier: YAMNet (pretrained on AudioSet) + a small head you train.

Two modes:
* "trained": YAMNet embeddings -> your scikit-learn head (models/head.joblib).
  Made by training/train.py on your computer. More accurate on real streets.
* "zero-shot": no training needed. Uses YAMNet's own AudioSet scores for horn,
  siren and alarm classes. Works out of the box, so you can try the app first.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .labels import (ALL_CLASSES, BACKGROUND, CATEGORIES, load_yamnet_class_names,
                     yamnet_indices)

YAMNET_HANDLE = os.environ.get("HAPTI_YAMNET", "https://tfhub.dev/google/yamnet/1")
DEFAULT_HEAD = Path(os.environ.get("HAPTI_HEAD", Path(__file__).resolve().parent.parent / "models" / "head.joblib"))


class Backbone(Protocol):
    def __call__(self, wav16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores[frames, 521], embeddings[frames, 1024])."""


def use_certifi_certificates() -> None:
    """Give Python a trusted-certificate list for HTTPS downloads.

    Python from the python.org macOS installer ships without one, so the YAMNet
    download fails with CERTIFICATE_VERIFY_FAILED. certifi provides the
    standard list; this only fills the gap and never turns checking off.
    """
    if os.environ.get("SSL_CERT_FILE"):
        return  # you've set your own; leave it alone
    try:
        import certifi
    except ImportError:
        return
    os.environ["SSL_CERT_FILE"] = certifi.where()


class YamnetBackbone:
    """Loads YAMNet from TensorFlow Hub (downloads once, then cached)."""

    def __init__(self, handle: str = YAMNET_HANDLE):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        use_certifi_certificates()
        import tensorflow as tf  # noqa: F401  (imported here so tests don't need TF)
        import tensorflow_hub as hub

        self._model = hub.load(handle)

    def __call__(self, wav16k: np.ndarray):
        scores, embeddings, _ = self._model(np.asarray(wav16k, np.float32))
        return scores.numpy(), embeddings.numpy()


@dataclass
class Prediction:
    probs: dict[str, float]
    subtypes: dict[str, str]
    mode: str
    top: str = field(init=False)

    def __post_init__(self):
        self.top = max(self.probs, key=self.probs.get)

    def to_dict(self) -> dict:
        return {"probs": {k: round(v, 4) for k, v in self.probs.items()},
                "subtypes": self.subtypes, "mode": self.mode, "top": self.top}


class SoundClassifier:
    def __init__(self, backbone: Backbone, head_path: Path | None = DEFAULT_HEAD,
                 class_names: list[str] | None = None):
        self.backbone = backbone
        self.class_idx = yamnet_indices(class_names or load_yamnet_class_names())
        self.head = None
        self.head_meta: dict = {}
        if head_path and Path(head_path).exists():
            self.load_head(Path(head_path))

    # Only load head files you trained yourself: joblib files can run code.
    def load_head(self, path: Path) -> None:
        import joblib

        bundle = joblib.load(path)
        classes = list(bundle["classes"])
        if sorted(classes) != sorted(ALL_CLASSES):
            raise ValueError(f"head classes {classes} don't match {ALL_CLASSES}")
        self.head = bundle["pipeline"]
        self.head_classes = classes
        self.head_meta = bundle.get("meta", {})

    @property
    def mode(self) -> str:
        return "trained" if self.head is not None else "zero-shot"

    @property
    def recommended_thresholds(self) -> dict[str, float]:
        return dict(self.head_meta.get("thresholds", {}))

    def zero_shot(self, scores: np.ndarray) -> tuple[dict[str, float], dict[str, str]]:
        frame_max = scores.max(axis=0)  # strongest evidence across frames
        probs, subtypes = {}, {}
        for cat, idx_map in self.class_idx.items():
            idxs = list(idx_map)
            vals = frame_max[idxs]
            probs[cat] = float(vals.max())
            # Prefer a specific subtype (e.g. "Police siren") over the generic one.
            order = np.argsort(vals)[::-1]
            best = idxs[order[0]]
            generic = {"Siren", "Alarm", "Emergency vehicle"}
            for o in order:
                if idx_map[idxs[o]] not in generic and vals[o] >= 0.5 * vals[order[0]]:
                    best = idxs[o]
                    break
            subtypes[cat] = idx_map[best]
        probs[BACKGROUND] = float(max(0.0, 1.0 - max(probs[c] for c in CATEGORIES)))
        return probs, subtypes

    def predict(self, wav16k: np.ndarray) -> Prediction:
        scores, embeddings = self.backbone(wav16k)
        zs_probs, subtypes = self.zero_shot(scores)
        if self.head is None:
            return Prediction(zs_probs, subtypes, "zero-shot")
        emb = embeddings.mean(axis=0, keepdims=True)
        p = self.head.predict_proba(emb)[0]
        probs = {c: float(p[i]) for i, c in enumerate(self.head_classes)}
        return Prediction(probs, subtypes, "trained")


def load_default_classifier() -> SoundClassifier:
    return SoundClassifier(YamnetBackbone())