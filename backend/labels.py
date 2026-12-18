"""Category definitions and how they map onto YAMNet / AudioSet classes.

Three alert categories, each with its own haptic pattern, plus a background
class for "everything else" (traffic, speech, music, beeps, dogs ...).
"""
from __future__ import annotations

import csv
from pathlib import Path

HORN = "horn"
SIREN = "siren"
ALARM = "alarm"
BACKGROUND = "background"

CATEGORIES: tuple[str, ...] = (HORN, SIREN, ALARM)
ALL_CLASSES: tuple[str, ...] = (*CATEGORIES, BACKGROUND)

DISPLAY_NAMES = {
    HORN: "Car horn",
    SIREN: "Siren",
    ALARM: "Alarm",
    BACKGROUND: "Other sound",
}

# AudioSet display names (as written in yamnet_class_map.csv) per category.
# Each entry also gives a human-readable subtype shown in the UI.
YAMNET_CLASSES: dict[str, dict[str, str]] = {
    HORN: {
        "Vehicle horn, car horn, honking": "Car horn",
        "Air horn, truck horn": "Truck or air horn",
    },
    SIREN: {
        "Police car (siren)": "Police siren",
        "Ambulance (siren)": "Ambulance siren",
        "Fire engine, fire truck (siren)": "Fire engine siren",
        "Emergency vehicle": "Emergency vehicle",
        "Civil defense siren": "Civil defense siren",
        "Siren": "Siren",
    },
    ALARM: {
        "Smoke detector, smoke alarm": "Smoke alarm",
        "Fire alarm": "Fire alarm",
        "Car alarm": "Car alarm",
        "Alarm clock": "Alarm clock",
        "Alarm": "Alarm",
    },
}

# AudioSet machine IDs for the same classes; used to label FSD50K clips.
AUDIOSET_MIDS: dict[str, set[str]] = {
    HORN: {"/m/0912c9", "/m/05x_td"},
    SIREN: {"/m/04qvtq", "/m/012n7d", "/m/012ndj", "/m/03j1ly", "/m/0dgbq", "/m/03kmc9"},
    ALARM: {"/m/01y3hg", "/m/0c3f7m", "/m/02mfyn", "/m/046dlr", "/m/07pp_mv"},
}

# Dataset class names -> our category. Anything not listed becomes background.
ESC50_MAP = {"car_horn": HORN, "siren": SIREN, "clock_alarm": ALARM}
URBANSOUND8K_MAP = {"car_horn": HORN, "siren": SIREN}
# Kaggle "Emergency Vehicle Siren Sounds" folder -> category
SIRENS_KAGGLE_MAP = {"ambulance": SIREN, "firetruck": SIREN, "traffic": BACKGROUND}

CLASS_MAP_PATH = Path(__file__).with_name("yamnet_class_map.csv")


def load_yamnet_class_names(path: Path = CLASS_MAP_PATH) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        return [row["display_name"] for row in csv.DictReader(f)]


def yamnet_indices(class_names: list[str]) -> dict[str, dict[int, str]]:
    """Return {category: {yamnet_index: subtype_label}}; fails loudly on typos."""
    lookup = {name: i for i, name in enumerate(class_names)}
    out: dict[str, dict[int, str]] = {}
    for cat, names in YAMNET_CLASSES.items():
        out[cat] = {}
        for name, subtype in names.items():
            if name not in lookup:
                raise KeyError(f"YAMNet class not found: {name!r}")
            out[cat][lookup[name]] = subtype
    return out
