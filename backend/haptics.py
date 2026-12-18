"""Haptic patterns ("tactons") for each alert category, and checks on them.

Why these three patterns
------------------------
The Web Vibration API can only turn the motor on and off: no strength, no
frequency. So every pattern here differs in *rhythm*: how many pulses, how long
each one is, and whether they are even or uneven. Rhythm is the parameter people
recognise best: Brown, Brewster & Purchase (2005) measured 93% recognition for
rhythm, against 80% for vibrotactile roughness. Swerdfeger et al. (2009) found
rhythm dominates how people group vibration patterns, and that purely rhythmic
icons were easier to learn.

Each pattern also borrows the rhythm of the real sound (the "metaphor" approach).
Chan et al. reported 95% recognition for metaphor-inspired icons:

* HORN  - "Staccato": six very short, fast pulses, like rapid honks. Short pulses
  with short gaps feel most urgent (Lewis, Eisert & Baldwin found pulses of 10-150 ms give
  the best urgency, and urgency falls as the gap between pulses grows). A horn
  means a vehicle is close, right now, so it gets the most urgent pattern.
* SIREN - "Wee-woo": long-short, long-short. An uneven rhythm that follows the
  two-tone wail of an emergency siren.
* ALARM - "Temporal-3": three equal 0.5 s pulses, then a 1.5 s pause before any
  repeat. This is the standard evacuation pattern (ANSI S3.41 / ISO 8201 / NFPA 72)
  that smoke and fire alarms use. The standard itself says the pattern can be
  carried over to tactile signals for people with impaired hearing, and bed
  shakers use it.

The three differ on every rhythm feature at once: pulse count (6 / 4 / 3), pulse
length (80 ms / 250-700 ms / 500 ms), evenness (even / uneven / even) and length
(0.8 s / 2.2 s / 2.5 s). ``distinctness_report()`` puts numbers on that. It is a
design check, not proof: the in-app "Learn" quiz measures how well real people
recognise the patterns (see ``score_quiz``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations

import numpy as np

from .labels import ALARM, CATEGORIES, HORN, SIREN

# Phone vibration motors need roughly 20-50 ms to spin up and down, so very short
# pulses or gaps blur together. Keep a safety margin.
MIN_PULSE_MS = 50
MIN_GAP_MS = 50
MAX_TOTAL_MS = 3000


@dataclass(frozen=True)
class Tacton:
    category: str
    name: str
    pattern: tuple[int, ...]  # Vibration API format: on, off, on, off, ... (ms)
    repeat_gap_ms: int  # pause before the pattern plays again
    feel: str  # what it feels like, for the Learn screen
    metaphor: str
    rationale: str
    sources: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pattern"] = list(self.pattern)
        d["sources"] = list(self.sources)
        d["features"] = features(self.pattern)
        return d


TACTONS: dict[str, Tacton] = {
    HORN: Tacton(
        category=HORN,
        name="Staccato",
        pattern=(80, 60, 80, 60, 80, 60, 80, 60, 80, 60, 80),
        repeat_gap_ms=400,
        feel="Six quick taps in under a second",
        metaphor="Rapid honk-honk-honk",
        rationale=(
            "Shortest pulses and gaps of the set, so it feels the most urgent. "
            "A horn means a vehicle is close right now."
        ),
        sources=("Lewis et al. 2014", "Haas 1992", "Brown et al. 2005"),
    ),
    SIREN: Tacton(
        category=SIREN,
        name="Wee-woo",
        pattern=(700, 100, 250, 100, 700, 100, 250),
        repeat_gap_ms=800,
        feel="Long, short, long, short",
        metaphor="The two-tone wail of an emergency siren",
        rationale=(
            "The only uneven rhythm in the set, so it can't be confused with the "
            "even pulses of the other two."
        ),
        sources=("Brown et al. 2005", "Swerdfeger et al. 2009", "Ternes & MacLean 2008"),
    ),
    ALARM: Tacton(
        category=ALARM,
        name="Temporal-3",
        pattern=(500, 500, 500, 500, 500),
        repeat_gap_ms=1500,
        feel="Three steady beats, then a pause",
        metaphor="The standard fire and smoke alarm pattern",
        rationale=(
            "Copies the ISO 8201 / NFPA 72 evacuation pattern (0.5 s on, 0.5 s off, "
            "three times, 1.5 s pause), the same rhythm bed shakers use."
        ),
        sources=("ISO 8201", "NFPA 72 / ANSI S3.41", "OSHA 29 CFR 1910.165"),
    ),
}

# Patterns phones already use, so our alerts must not feel like them.
# These are typical shapes, not exact vendor values.
REFERENCE_PATTERNS: dict[str, tuple[int, ...]] = {
    "single notification buzz": (300,),
    "double notification buzz": (200, 200, 200),
    "incoming call": (1000, 1000, 1000, 1000, 1000),
}


def pulses(pattern: tuple[int, ...] | list[int]) -> tuple[list[int], list[int]]:
    on = list(pattern[0::2])
    off = list(pattern[1::2])
    return on, off


def features(pattern) -> dict:
    on, off = pulses(pattern)
    on_arr = np.asarray(on, float)
    return {
        "pulses": len(on),
        "mean_pulse_ms": float(on_arr.mean()),
        "pulse_cv": float(on_arr.std() / on_arr.mean()) if len(on) > 1 else 0.0,
        "mean_gap_ms": float(np.mean(off)) if off else 0.0,
        "total_ms": int(sum(pattern)),
        "duty_cycle": float(on_arr.sum() / sum(pattern)),
    }


def _feature_vector(pattern) -> np.ndarray:
    f = features(pattern)
    return np.array([
        np.log2(f["pulses"]),
        np.log2(f["mean_pulse_ms"]),
        f["pulse_cv"] * 2.0,  # evenness: 0 = even, ~1 = very uneven
        np.log2(f["mean_gap_ms"] + 50),
        np.log2(f["total_ms"]),
    ])


def feature_distance(a, b) -> float:
    """Distance in a rhythm-feature space (log2 units, so 1.0 = a factor of 2)."""
    return float(np.linalg.norm(_feature_vector(a) - _feature_vector(b)))


def envelope(pattern, res_ms: int = 10, smooth_ms: int = 40) -> np.ndarray:
    """On/off timeline, smoothed to roughly the skin's temporal resolution."""
    t = np.zeros(int(sum(pattern) // res_ms) + 1)
    pos = 0
    for i, dur in enumerate(pattern):
        if i % 2 == 0:
            t[pos // res_ms:(pos + dur) // res_ms] = 1.0
        pos += dur
    k = max(1, smooth_ms // res_ms)
    return np.convolve(t, np.ones(k) / k, mode="same")


def envelope_similarity(a, b, res_ms: int = 10) -> float:
    """Best normalised cross-correlation of the two timelines (1 = identical)."""
    ea, eb = envelope(a, res_ms), envelope(b, res_ms)
    n = max(len(ea), len(eb))
    ea = np.pad(ea, (0, n - len(ea)))
    eb = np.pad(eb, (0, n - len(eb)))
    ea = ea - ea.mean()
    eb = eb - eb.mean()
    denom = np.linalg.norm(ea) * np.linalg.norm(eb)
    if denom == 0:
        return 1.0
    return float(np.max(np.correlate(ea, eb, mode="full")) / denom)


def validate_pattern(pattern) -> list[str]:
    problems = []
    on, off = pulses(pattern)
    if len(pattern) % 2 == 0:
        problems.append("pattern should end on a pulse (odd number of values)")
    if any(p < MIN_PULSE_MS for p in on):
        problems.append(f"pulse shorter than {MIN_PULSE_MS} ms may not be felt")
    if any(g < MIN_GAP_MS for g in off):
        problems.append(f"gap shorter than {MIN_GAP_MS} ms may blur pulses together")
    if sum(pattern) > MAX_TOTAL_MS:
        problems.append(f"longer than {MAX_TOTAL_MS} ms delays recognition")
    return problems


def distinctness_report() -> dict:
    """Pairwise distances between our tactons and against everyday phone buzzes."""
    pairs = []
    for a, b in combinations(CATEGORIES, 2):
        pa, pb = TACTONS[a].pattern, TACTONS[b].pattern
        pairs.append({
            "a": a, "b": b,
            "feature_distance": round(feature_distance(pa, pb), 3),
            "envelope_similarity": round(envelope_similarity(pa, pb), 3),
        })
    vs_reference = []
    for cat in CATEGORIES:
        for ref_name, ref in REFERENCE_PATTERNS.items():
            vs_reference.append({
                "a": cat, "b": ref_name,
                "feature_distance": round(feature_distance(TACTONS[cat].pattern, ref), 3),
                "envelope_similarity": round(envelope_similarity(TACTONS[cat].pattern, ref), 3),
            })
    return {
        "pairs": pairs,
        "vs_phone_patterns": vs_reference,
        "min_feature_distance": min(p["feature_distance"] for p in pairs),
        "max_envelope_similarity": max(p["envelope_similarity"] for p in pairs),
        "constraint_problems": {c: validate_pattern(TACTONS[c].pattern) for c in CATEGORIES},
    }


def alert_pattern(category: str, repeats: int = 1) -> list[int]:
    """Pattern for navigator.vibrate(), repeated with the tacton's own pause."""
    t = TACTONS[category]
    out: list[int] = []
    for i in range(max(1, repeats)):
        if i:
            out.append(t.repeat_gap_ms)
        out.extend(t.pattern)
    return out


# ---- Quiz scoring (the human validation step) ---------------------------------

RECOGNITION_TARGET = 0.90  # Brown et al. 2005 reached 93% for rhythm alone


def score_quiz(trials: list[dict]) -> dict:
    """Score a recognition quiz.

    Each trial is {"played": category, "answered": category, "rt_ms": int}.
    Returns accuracy, a confusion matrix and plain-language advice.
    """
    cats = list(CATEGORIES)
    idx = {c: i for i, c in enumerate(cats)}
    cm = np.zeros((len(cats), len(cats)), int)
    rts = []
    for t in trials:
        if t.get("played") in idx and t.get("answered") in idx:
            cm[idx[t["played"]], idx[t["answered"]]] += 1
            if isinstance(t.get("rt_ms"), (int, float)):
                rts.append(float(t["rt_ms"]))
    n = int(cm.sum())
    acc = float(np.trace(cm) / n) if n else 0.0
    per_cat = {
        c: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None) for c, i in idx.items()
    }
    worst = None
    off = cm.copy()
    np.fill_diagonal(off, 0)
    if off.sum():
        i, j = np.unravel_index(off.argmax(), off.shape)
        worst = {"played": cats[i], "answered": cats[j], "count": int(off[i, j])}

    if n < 9:
        advice = "Do at least 9 trials (3 per pattern) for a meaningful score."
    elif acc >= RECOGNITION_TARGET:
        advice = (f"{acc:.0%} correct. That meets the {RECOGNITION_TARGET:.0%} target, "
                  "so these patterns are distinct for you.")
    elif worst:
        advice = (f"{acc:.0%} correct. You most often felt {worst['played']} as "
                  f"{worst['answered']}. Practise those two in Learn, then test again.")
    else:
        advice = f"{acc:.0%} correct. Practise in Learn, then test again."

    return {
        "trials": n,
        "accuracy": round(acc, 3),
        "per_category": per_cat,
        "confusion": {"labels": cats, "matrix": cm.tolist()},
        "most_confused": worst,
        "median_rt_ms": float(np.median(rts)) if rts else None,
        "meets_target": n >= 9 and acc >= RECOGNITION_TARGET,
        "advice": advice,
    }
