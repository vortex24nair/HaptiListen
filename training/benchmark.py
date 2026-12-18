"""Compare Haptilisten with the rule-based go-alert-detector on the same audio.

    python -m training.benchmark

Uses the datasets in their standard folders (datasets/goalert_github,
datasets/sirens_kaggle, datasets/hornbase_mendeley) and the compiled Go
baseline in benchmarks/go_alert_baseline/ if it's there. Both detectors are
scored the way the app is used:

* whole file: the go-alert-detector's own test (its rules were tuned on these
  exact files, so this flatters it)
* streaming: can it alert within 2, 4 or 8 seconds?
* noise: alert clips mixed with street, cafe, voices, rain or lawnmower noise
  at 10, 5 and 0 dB signal-to-noise ratio
* sirens_kaggle: 3-second ambulance, fire truck and traffic clips the rules
  were never tuned on
* hornbase_mendeley: 1-second in-car horn / no-horn clips from the test
  scenarios. Haptilisten only; the rules don't detect horns.

Fairness: for the first comparison, train Haptilisten without goalert_github
(prepare_datasets --only ...) so it's judged on audio it has never heard. If you
trained with everything, pass --manifest data/manifest.csv to score only
held-out clips.

"Alert" means siren, alarm or horn. Results go to models/benchmark.md and
models/benchmark.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.audio import TARGET_SR, dbfs, load_audio, pad_to, resample
from backend.labels import BACKGROUND, CATEGORIES
from training.extract_embeddings import mix_at_snr

LABELS_CSV = Path(__file__).with_name("goalert_github_labels.csv")
GO_BIN_DEFAULTS = (Path("benchmarks/go_alert_baseline/go_alert_baseline"),
                   Path("benchmarks/go_alert_baseline/go_alert_baseline.exe"))
NOISE_BEDS = ("road_traffic", "cafe_ambience", "talking", "rain", "lawnmower")
WINDOWS_S = (2, 4, 8)
SNRS_DB = (10, 5, 0)
MAX_CLIP_S = 30.0


def read_labels(root: Path, csv_path: Path = LABELS_CSV) -> list[dict]:
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] != "exclude"]
    for r in rows:
        r["path"] = str(root / "testdata" / "audio" / r["file"])
    return [r for r in rows if Path(r["path"]).exists()]


# ---------------- detectors ----------------

class GoBaseline:
    """Runs the compiled go_alert_baseline wrapper (48 kHz int16 in, 0/1 out)."""

    def __init__(self, binary: Path):
        self.binary = str(binary)

    def detect_many(self, clips16k: list[np.ndarray]) -> list[bool]:
        payload = []
        for c in clips16k:
            x48 = resample(c, TARGET_SR, 48_000)
            pcm = np.clip(x48 * 32768, -32768, 32767).astype("<i2")
            payload.append(struct.pack("<I", len(pcm)) + pcm.tobytes())
        out = subprocess.run([self.binary], input=b"".join(payload), capture_output=True, check=True)
        res = out.stdout.decode().split()
        if len(res) != len(clips16k):
            raise RuntimeError("go baseline returned the wrong number of results")
        return [r == "1" for r in res]

    def first_alert(self, wav: np.ndarray, window_s: float, step_s: float = 1.0) -> float | None:
        """Seconds into the stream when the first window fires, or None."""
        w, s = int(window_s * TARGET_SR), int(step_s * TARGET_SR)
        ends = list(range(min(w, len(wav)), len(wav) + 1, s)) or [len(wav)]
        windows = [wav[max(0, e - w):e] for e in ends]
        hits = self.detect_many(windows)
        for e, hit in zip(ends, hits):
            if hit:
                return e / TARGET_SR
        return None


class HaptilistenStream:
    """Replays audio through the app's own classifier and alert logic."""

    def __init__(self, classifier):
        self.clf = classifier

    def first_alert(self, wav: np.ndarray, window_s: float | None = None) -> tuple[float | None, str | None]:
        from backend.detector import Detector

        det = Detector(mode=self.clf.mode, calibrated=self.clf.recommended_thresholds)
        win, hop = int(0.975 * TARGET_SR), int(0.5 * TARGET_SR)
        wav = pad_to(wav, win)
        limit = len(wav) if window_s is None else int(window_s * TARGET_SR)
        for start in range(0, len(wav) - win + 1, hop):
            end = start + win
            if end > limit and window_s is not None:
                break
            seg = wav[start:end]
            pred = self.clf.predict(seg)
            a = det.update(pred.probs, end / TARGET_SR, dbfs(seg), pred.subtypes)
            if a:
                return end / TARGET_SR, a.category
        return None, None


# ---------------- scoring ----------------

@dataclass
class Score:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0
    latencies: list[float] = field(default_factory=list)
    right_category: int = 0

    def add(self, is_alert: bool, fired_at: float | None, category: str | None = None, label: str | None = None):
        fired = fired_at is not None
        if is_alert and fired:
            self.tp += 1
            self.latencies.append(fired_at)
            self.right_category += int(category == label)
        elif is_alert:
            self.fn += 1
        elif fired:
            self.fp += 1
        else:
            self.tn += 1

    def summary(self) -> dict:
        pos, neg = self.tp + self.fn, self.fp + self.tn
        return {
            "recall": round(self.tp / pos, 3) if pos else None,
            "false_alarm_rate": round(self.fp / neg, 3) if neg else None,
            "median_latency_s": round(float(np.median(self.latencies)), 1) if self.latencies else None,
            "category_accuracy": round(self.right_category / self.tp, 3) if self.tp else None,
            "tp": self.tp, "fn": self.fn, "fp": self.fp, "tn": self.tn,
        }


def load_clips(rows: list[dict]) -> list[np.ndarray]:
    return [load_audio(r["path"])[: int(MAX_CLIP_S * TARGET_SR)] for r in rows]


def noisy_versions(rows, clips, rng) -> list[tuple[int, int, np.ndarray]]:
    """(snr, row index, mixed audio) for every alert clip at every SNR."""
    beds = [c for r, c in zip(rows, clips) if Path(r["file"]).stem in NOISE_BEDS]
    if not beds:
        return []
    out = []
    for snr in SNRS_DB:
        for i, (r, c) in enumerate(zip(rows, clips)):
            if r["label"] != BACKGROUND:
                out.append((snr, i, mix_at_snr(c, beds[rng.integers(len(beds))], snr, rng)))
    return out


def run_benchmark(rows, clips, go: GoBaseline | None, hl: HaptilistenStream | None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    results: dict = {"files": len(rows), "conditions": {}}
    is_alert = [r["label"] != BACKGROUND for r in rows]

    def record(cond: str, name: str, score: Score):
        results["conditions"].setdefault(cond, {})[name] = score.summary()

    # 1. Whole file
    if go:
        s = Score()
        for alert, hit, c in zip(is_alert, go.detect_many(clips), clips):
            s.add(alert, len(c) / TARGET_SR if hit else None)
        record("whole file", "go-alert-detector (rules)", s)
    if hl:
        s = Score()
        for r, alert, c in zip(rows, is_alert, clips):
            t, cat = hl.first_alert(c)
            s.add(alert, t, cat, r["label"])
        record("whole file", "Haptilisten", s)

    # 2. Streaming: must alert within the first N seconds
    for w in WINDOWS_S:
        cond = f"alert within {w} s"
        if go:
            s = Score()
            for alert, c in zip(is_alert, clips):
                t = go.first_alert(c[: int(w * TARGET_SR)], window_s=w)
                s.add(alert, t)
            record(cond, "go-alert-detector (rules)", s)
        if hl:
            s = Score()
            for r, alert, c in zip(rows, is_alert, clips):
                t, cat = hl.first_alert(c, window_s=w)
                s.add(alert, t, cat, r["label"])
            record(cond, "Haptilisten", s)

    # 3. Noise: alert clips buried in everyday noise (8 s, the rules' best case)
    noisy = noisy_versions(rows, clips, rng)
    for snr in SNRS_DB:
        cond = f"noise at {snr} dB SNR, within 8 s"
        batch = [(i, x[: 8 * TARGET_SR]) for s_, i, x in noisy if s_ == snr]
        if go:
            s = Score()
            hits = go.detect_many([x for _, x in batch])
            for (i, x), hit in zip(batch, hits):
                s.add(True, 8.0 if hit else None)
            record(cond, "go-alert-detector (rules)", s)
        if hl:
            s = Score()
            for i, x in batch:
                t, cat = hl.first_alert(x)
                s.add(True, t, cat, rows[i]["label"])
            record(cond, "Haptilisten", s)
    return results


def score_clip_set(cond: str, rows: list[dict], clips: list[np.ndarray], go, hl, results: dict) -> None:
    """Score short clips one by one (e.g. the 3-second Siren-Sound-Dataset clips)."""
    is_alert = [r["label"] != BACKGROUND for r in rows]
    if go:
        s = Score()
        for alert, hit, c in zip(is_alert, go.detect_many(clips), clips):
            s.add(alert, len(c) / TARGET_SR if hit else None)
        results["conditions"].setdefault(cond, {})["go-alert-detector (rules)"] = s.summary()
    if hl:
        s = Score()
        for r, alert, c in zip(rows, is_alert, clips):
            t, cat = hl.first_alert(c)
            s.add(alert, t, cat, r["label"])
        results["conditions"].setdefault(cond, {})["Haptilisten"] = s.summary()


def markdown(res: dict) -> str:
    lines = ["# Haptilisten vs go-alert-detector\n",
             f"{res['files']} clips from goalert_github"
             + (f", plus {res['sirens_kaggle_files']} from sirens_kaggle" if res.get("sirens_kaggle_files") else "")
             + (f", plus {res['hornbase_files']} from hornbase_mendeley" if res.get("hornbase_files") else "")
             + ". Recall = alerts caught. "
             "False alarms = non-alert clips that set off an alert. Latency = seconds of audio "
             "heard before the first alert.\n",
             "| Condition | Detector | Recall | False alarms | Median latency | Right category |",
             "|---|---|---|---|---|---|"]
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    for cond, by in res["conditions"].items():
        for name, v in by.items():
            lat = "n/a" if v["median_latency_s"] is None else f"{v['median_latency_s']} s"
            cat = pct(v["category_accuracy"]) if name == "Haptilisten" else "n/a (yes/no only)"
            fa = "n/a" if v["false_alarm_rate"] is None else pct(v["false_alarm_rate"])
            lines.append(f"| {cond} | {name} | {pct(v['recall'])} | {fa} | {lat} | {cat} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from training.prepare_datasets import DATASETS_DIR, SOURCE_BY_NAME, load_source, locate

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goalert", "--go-alert", type=Path, dest="goalert",
                    help="go-alert-detector folder (default: datasets/goalert_github)")
    ap.add_argument("--sirens", "--siren-sound", type=Path, dest="sirens",
                    help="Kaggle siren folder (default: datasets/sirens_kaggle)")
    ap.add_argument("--hornbase", type=Path, help="HornBase folder (default: datasets/hornbase_mendeley)")
    ap.add_argument("--datasets", type=Path, default=DATASETS_DIR)
    ap.add_argument("--go-bin", type=Path, help="compiled Go baseline (default: benchmarks/go_alert_baseline/)")
    ap.add_argument("--no-model", action="store_true", help="only run the rule-based baseline")
    ap.add_argument("--labels", type=Path, default=LABELS_CSV)
    ap.add_argument("--manifest", type=Path,
                    help="if you trained WITH these datasets, pass data/manifest.csv to score only "
                         "clips the model didn't train on")
    ap.add_argument("--out", type=Path, default=Path("models"))
    args = ap.parse_args()

    go_root = locate(SOURCE_BY_NAME["goalert_github"], args.goalert, args.datasets)
    if go_root is None:
        raise SystemExit("go-alert-detector audio not found. Put it in datasets/goalert_github "
                         "(see datasets/goalert_github/SOURCE.md) or pass --goalert.")
    rows = read_labels(go_root, args.labels)
    trained: set[str] = set()
    if args.manifest:
        with open(args.manifest, newline="") as f:
            trained = {str(Path(r["path"]).resolve()) for r in csv.DictReader(f)
                       if r["split"] in ("train", "val")}
        rows = [r for r in rows if str(Path(r["path"]).resolve()) not in trained]
        print(f"goalert_github: scoring the {len(rows)} clips the model didn't train on")
    ss_rows = [r for r in load_source("sirens_kaggle", args.sirens, args.datasets)
               if str(Path(r["path"]).resolve()) not in trained]
    if ss_rows:
        print(f"sirens_kaggle: scoring {len(ss_rows)} clips")
    # HornBase: always its test scenarios, which training never uses
    hb_rows = [r for r in load_source("hornbase_mendeley", args.hornbase, args.datasets)
               if r["split"] == "test"]
    if hb_rows:
        print(f"hornbase_mendeley: scoring {len(hb_rows)} test clips")

    go_bin = args.go_bin or next((p for p in GO_BIN_DEFAULTS if p.exists()), None)
    go = GoBaseline(go_bin) if go_bin else None
    if go is None:
        print("Go baseline not built (see benchmarks/README.md): scoring Haptilisten only")
    hl = None
    if not args.no_model:
        from backend.model import load_default_classifier
        clf = load_default_classifier()
        print(f"Haptilisten model: {clf.mode}")
        hl = HaptilistenStream(clf)
    if not go and not hl:
        raise SystemExit("Nothing to compare: build the Go baseline and/or drop --no-model.")

    print(f"Loading {len(rows)} clips...")
    clips = load_clips(rows)
    t0 = time.time()
    res = run_benchmark(rows, clips, go, hl)
    if ss_rows:
        res["sirens_kaggle_files"] = len(ss_rows)
        score_clip_set("sirens_kaggle, 3 s clips (new to the rules)", ss_rows,
                       load_clips(ss_rows), go, hl, res)
    if hb_rows and hl:
        res["hornbase_files"] = len(hb_rows)
        # the rule-based detector doesn't look for horns, so only Haptilisten is scored
        score_clip_set("hornbase_mendeley car horns, 1 s clips (test scenarios)", hb_rows,
                       load_clips(hb_rows), None, hl, res)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(res, indent=2))
    md = markdown(res)
    (args.out / "benchmark.md").write_text(md)
    print("\n" + md + f"\n({time.time() - t0:.0f} s) Saved {args.out / 'benchmark.md'}")


if __name__ == "__main__":
    main()
