"""Step 4 (optional): replay your own recordings through the full alert logic.

    python -m training.evaluate my_street_walk.wav
    python -m training.evaluate recordings/           # every audio file inside

Prints when an alert would have fired, which pattern, and how confident it was.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from backend.audio import TARGET_SR, dbfs, load_audio, pad_to
from backend.detector import Detector
from backend.model import load_default_classifier

EXT = {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--sensitivity", type=float, default=0.5)
    ap.add_argument("--verbose", action="store_true", help="print every window")
    args = ap.parse_args()

    files = []
    for p in args.paths:
        files += sorted(q for q in p.rglob("*") if q.suffix.lower() in EXT) if p.is_dir() else [p]
    clf = load_default_classifier()
    print(f"Classifier mode: {clf.mode}")
    win, hop = int(0.975 * TARGET_SR), int(0.5 * TARGET_SR)
    for f in files:
        wav = pad_to(load_audio(f), win)
        det = Detector(mode=clf.mode, calibrated=clf.recommended_thresholds)
        det.settings.sensitivity = args.sensitivity
        alerts = 0
        print(f"\n{f}  ({len(wav) / TARGET_SR:.1f} s)")
        for start in range(0, len(wav) - win + 1, hop):
            seg = wav[start:start + win]
            t = (start + win) / TARGET_SR
            pred = clf.predict(seg)
            if args.verbose:
                probs = "  ".join(f"{k} {v:.2f}" for k, v in pred.probs.items())
                print(f"  {t:6.1f}s  {dbfs(seg):6.1f} dBFS  {probs}")
            a = det.update(pred.probs, t, dbfs(seg), pred.subtypes)
            if a:
                alerts += 1
                print(f"  ALERT {t:6.1f}s  {a.label} ({a.subtype}), {a.confidence:.0%}, "
                      f"pattern {a.tacton}, {a.trend}")
        if not alerts:
            print("  no alerts")


if __name__ == "__main__":
    main()
