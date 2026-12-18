"""Turns a stream of per-window predictions into alerts.

Rules, each aimed at a known problem with sound-awareness apps:
* Votes: a category must clear its threshold in 2 of the last 3 windows (about
  1.5 s), which cuts one-off false alarms. A horn can be a single short honk,
  so one very confident window is enough for horns.
* Cooldown and repeat: one alert when a sound starts, then a reminder only every
  ``repeat_s`` while it continues. Deaf and hard-of-hearing participants asked for
  less constant buzzing (Goodman et al., CHI 2020).
* Filtering: users choose which categories alert them.
* Loudness and trend: sent with each alert ("getting louder" can mean the
  vehicle is getting closer). A louder sound repeats the pattern; the rhythm
  never changes, so it stays recognisable.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .haptics import TACTONS, alert_pattern
from .labels import CATEGORIES, DISPLAY_NAMES

BASE_THRESHOLDS = {
    "trained": {"horn": 0.55, "siren": 0.5, "alarm": 0.5},
    # YAMNet's raw AudioSet scores run lower than a trained head's probabilities.
    "zero-shot": {"horn": 0.25, "siren": 0.25, "alarm": 0.25},
}


@dataclass
class DetectorSettings:
    sensitivity: float = 0.5  # 0 = only very clear sounds, 1 = catch faint ones
    enabled: set[str] = field(default_factory=lambda: set(CATEGORIES))
    cooldown_s: float = 4.0
    repeat_s: float = 8.0
    votes_window: int = 3
    votes_needed: int = 2
    loud_dbfs: float = -20.0
    min_dbfs: float = -65.0  # ignore near-silence

    def update(self, d: dict) -> None:
        if "sensitivity" in d:
            self.sensitivity = float(np.clip(float(d["sensitivity"]), 0.0, 1.0))
        if "enabled" in d:
            self.enabled = {c for c in d["enabled"] if c in CATEGORIES}
        if "repeat_s" in d:
            self.repeat_s = float(np.clip(float(d["repeat_s"]), 3.0, 120.0))


@dataclass
class Alert:
    category: str
    label: str
    subtype: str
    confidence: float
    dbfs: float
    trend: str
    repeat: bool
    pattern: list[int]
    tacton: str
    t: float

    def to_dict(self) -> dict:
        return {"type": "alert", **self.__dict__, "confidence": round(self.confidence, 3),
                "dbfs": round(self.dbfs, 1)}


class Detector:
    def __init__(self, settings: DetectorSettings | None = None, mode: str = "zero-shot",
                 calibrated: dict[str, float] | None = None):
        self.settings = settings or DetectorSettings()
        self.mode = mode
        self.base = {**BASE_THRESHOLDS.get(mode, BASE_THRESHOLDS["trained"]), **(calibrated or {})}
        n = self.settings.votes_window
        self.history = {c: deque(maxlen=n) for c in CATEGORIES}
        self.levels: deque[float] = deque(maxlen=6)
        self.active: dict[str, bool] = {c: False for c in CATEGORIES}
        self.last_alert: dict[str, float] = {c: -1e9 for c in CATEGORIES}

    def threshold(self, cat: str) -> float:
        # sensitivity 0.5 -> base; 1.0 -> 0.6x base; 0.0 -> 1.4x base
        scale = 1.4 - 0.8 * self.settings.sensitivity
        return float(np.clip(self.base[cat] * scale, 0.05, 0.95))

    def trend(self) -> str:
        if len(self.levels) < 4:
            return "steady"
        lv = list(self.levels)
        delta = np.mean(lv[-2:]) - np.mean(lv[:2])
        return "louder" if delta > 4 else "quieter" if delta < -4 else "steady"

    def update(self, probs: dict[str, float], t: float, level_dbfs: float,
               subtypes: dict[str, str] | None = None) -> Alert | None:
        s = self.settings
        self.levels.append(level_dbfs)
        quiet = level_dbfs < s.min_dbfs
        candidates = []
        for cat in CATEGORIES:
            p = 0.0 if quiet else float(probs.get(cat, 0.0))
            self.history[cat].append(p)
            thr = self.threshold(cat)
            votes = sum(v >= thr for v in self.history[cat])
            strong = p >= min(0.95, thr + 0.25)
            hit = votes >= s.votes_needed or (cat == "horn" and strong)
            if votes == 0:
                self.active[cat] = False  # sound has stopped
            if hit and cat in s.enabled:
                candidates.append((p, cat))
        if not candidates:
            return None

        p, cat = max(candidates)
        since = t - self.last_alert[cat]
        repeat = self.active[cat]
        if since < s.cooldown_s or (repeat and since < s.repeat_s):
            return None
        self.active[cat] = True
        self.last_alert[cat] = t
        repeats = 2 if level_dbfs >= s.loud_dbfs else 1
        return Alert(
            category=cat, label=DISPLAY_NAMES[cat],
            subtype=(subtypes or {}).get(cat, DISPLAY_NAMES[cat]),
            confidence=p, dbfs=level_dbfs, trend=self.trend(), repeat=repeat,
            pattern=alert_pattern(cat, repeats), tacton=TACTONS[cat].name, t=round(t, 2),
        )
