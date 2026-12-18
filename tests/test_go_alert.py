import csv
import sys

import numpy as np
import soundfile as sf

from backend.model import SoundClassifier
from training import benchmark, prepare_datasets

from .conftest import tone


def make_repo(tmp_path):
    audio = tmp_path / "go" / "testdata" / "audio"
    audio.mkdir(parents=True)
    rows = [("police_siren.wav", "siren", 900), ("smoke_alarm.wav", "alarm", 3000),
            ("cars_honking.wav", "horn", 400), ("piano.wav", "background", 100),
            ("road_traffic.wav", "background", 150), ("egg_timer.wav", "exclude", 2500)]
    for name, _, f in rows:
        sf.write(audio / name, tone(f, 3.0, sr=22050), 22050)
    labels = tmp_path / "labels.csv"
    with open(labels, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "repo_label", "label", "note"])
        for name, lab, _ in rows:
            w.writerow([name, "", lab, ""])
    return tmp_path / "go", labels


def test_real_label_file_is_complete():
    with open(benchmark.LABELS_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 225
    assert {r["label"] for r in rows} <= {"horn", "siren", "alarm", "background", "exclude"}
    by = {r["file"]: r["label"] for r in rows}
    assert by["cars_honking.wav"] == "horn"  # repo says no-alert; we disagree on purpose
    assert by["police_siren.wav"] == "siren" and by["smoke_alarm.wav"] == "alarm"


def test_go_alert_rows(tmp_path):
    root, labels = make_repo(tmp_path)
    rows = list(prepare_datasets.goalert_rows(root, labels_csv=labels))
    assert len(rows) == 5  # egg_timer excluded
    road = next(r for r in rows if "road_traffic" in r["path"])
    assert road["split"] == "test"  # noise beds never go into training
    assert {r["source"] for r in rows} == {"goalert_github"}


def test_prepare_with_go_alert(tmp_path, monkeypatch):
    root, _ = make_repo(tmp_path)
    out = tmp_path / "manifest.csv"
    monkeypatch.setattr(sys, "argv", ["prep", "--goalert", str(root), "--datasets", str(tmp_path / "none"), "--custom",
                                      str(tmp_path / "none"), "--out", str(out)])
    # the real label file lists 225 files; only our 6 exist, the rest are skipped as missing
    prepare_datasets.main()
    rows = list(csv.DictReader(open(out)))
    assert {r["label"] for r in rows} == {"siren", "alarm", "horn", "background"}


class FakeGo:
    """Fires on anything loud and tonal above 800 Hz, like a crude rule."""

    def detect_many(self, clips):
        out = []
        for c in clips:
            spec = np.abs(np.fft.rfft(c))
            f = np.fft.rfftfreq(len(c), 1 / 16000)[spec.argmax()]
            out.append(bool(f > 800 and len(c) >= 4 * 16000))
        return out

    def first_alert(self, wav, window_s, step_s=1.0):
        return float(window_s) if self.detect_many([wav[: int(window_s * 16000)]])[0] else None


def test_benchmark_runs_both_detectors(tmp_path, tone_backbone):
    root, labels = make_repo(tmp_path)
    rows = benchmark.read_labels(root, labels)
    clips = benchmark.load_clips(rows)
    hl = benchmark.HaptilistenStream(SoundClassifier(tone_backbone, head_path=None))
    res = benchmark.run_benchmark(rows, clips, FakeGo(), hl)
    c = res["conditions"]
    assert set(c["whole file"]) == {"go-alert-detector (rules)", "Haptilisten"}
    two = c["alert within 2 s"]
    assert two["go-alert-detector (rules)"]["recall"] == 0.0  # fake rule needs 4 s
    hl2 = two["Haptilisten"]
    assert hl2["tp"] == 2 and hl2["false_alarm_rate"] == 0.0  # siren + horn found by the fake model
    assert hl2["category_accuracy"] == 1.0
    assert any(k.startswith("noise at 0 dB") for k in c)
    md = benchmark.markdown(res)
    assert "| alert within 2 s | Haptilisten |" in md


def test_score_summary():
    s = benchmark.Score()
    s.add(True, 1.5, "siren", "siren")
    s.add(True, None)
    s.add(False, 2.0)
    s.add(False, None)
    out = s.summary()
    assert out["recall"] == 0.5 and out["false_alarm_rate"] == 0.5
    assert out["median_latency_s"] == 1.5 and out["category_accuracy"] == 1.0
