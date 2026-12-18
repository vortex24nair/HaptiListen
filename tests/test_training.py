import csv
import sys

import numpy as np
import soundfile as sf

from training import prepare_datasets, train
from training.extract_embeddings import augment, keep_frames, mix_at_snr

from .conftest import tone


def make_esc50(root):
    (root / "meta").mkdir(parents=True)
    (root / "audio").mkdir()
    rows = []
    cats = ["car_horn", "siren", "clock_alarm", "dog", "rain"]
    for fold in range(1, 6):
        for k, cat in enumerate(cats):
            name = f"{fold}-{k}-A-0.wav"
            sf.write(root / "audio" / name, tone(300 + 100 * k, 1.0), 16000)
            rows.append({"filename": name, "fold": fold, "target": k, "category": cat,
                         "esc10": "False", "src_file": f"{fold}{k}", "take": "A"})
    with open(root / "meta" / "esc50.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def test_prepare_esc50_and_custom(tmp_path, monkeypatch):
    esc = tmp_path / "ESC-50-master"
    make_esc50(esc)
    custom = tmp_path / "custom" / "alarm"
    custom.mkdir(parents=True)
    sf.write(custom / "my_smoke_alarm.wav", tone(3000, 2.0), 16000)
    out = tmp_path / "manifest.csv"
    monkeypatch.setattr(sys, "argv", ["prep", "--esc50", str(esc), "--datasets", str(tmp_path / "none"), "--custom", str(tmp_path / "custom"),
                                      "--out", str(out)])
    prepare_datasets.main()
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 26
    labels = {r["label"] for r in rows}
    assert labels == {"horn", "siren", "alarm", "background"}
    fold5 = [r for r in rows if r["source"] == "esc50" and r["path"].split("/")[-1].startswith("5-")]
    assert all(r["split"] == "test" for r in fold5)


def test_fsd50k_labels():
    assert prepare_datasets.fsd50k_label("/m/012n7d,/m/07yv9") == "siren"
    assert prepare_datasets.fsd50k_label("/m/0912c9,/m/012n7d") is None  # ambiguous
    assert prepare_datasets.fsd50k_label("/m/0bt9lr") == "background"


def test_background_cap_keeps_all_alerts():
    rows = [{"label": "siren", "source": "x"}] * 5 + [{"label": "background", "source": "x"}] * 50
    capped = prepare_datasets.cap_background(rows, 10)
    assert sum(r["label"] == "siren" for r in capped) == 5
    assert sum(r["label"] == "background" for r in capped) == 10


def test_augmentation_and_frame_filtering():
    rng = np.random.default_rng(0)
    sig = tone(900, 1.0)
    noise = rng.normal(0, 0.1, 8000).astype(np.float32)
    mixed = mix_at_snr(sig, noise, 0.0, rng)
    assert len(mixed) == len(sig)
    out = augment(sig, [noise], rng)
    assert out.dtype == np.float32 and np.abs(out).max() <= 1.0
    levels = np.array([-20, -22, -70, -21])
    assert list(keep_frames(levels, is_alert=True)) == [0, 1, 3]
    assert list(keep_frames(levels, is_alert=False)) == [0, 1, 2, 3]


def test_train_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X, y, split, group, clip = [], [], [], [], []
    centers = {"horn": 0, "siren": 1, "alarm": 2, "background": 3}
    cid = 0
    for s, n in (("train", 30), ("val", 10), ("test", 10)):
        for label, c in centers.items():
            for _ in range(n):
                for _ in range(2):
                    v = rng.normal(0, 1, 1024); v[c * 10:(c + 1) * 10] += 4
                    X.append(v); y.append(label); split.append(s); group.append(f"g{cid}"); clip.append(cid)
                cid += 1
    emb = tmp_path / "emb.npz"
    np.savez(emb, X=np.array(X, np.float16), y=np.array(y), split=np.array(split),
             group=np.array(group), clip=np.array(clip), aug=np.zeros(len(y), int))
    monkeypatch.setattr(sys, "argv", ["train", "--embeddings", str(emb), "--out", str(tmp_path / "models")])
    train.main()
    import joblib, json
    bundle = joblib.load(tmp_path / "models" / "head.joblib")
    assert sorted(bundle["classes"]) == ["alarm", "background", "horn", "siren"]
    metrics = json.loads((tmp_path / "models" / "metrics.json").read_text())
    assert metrics["test_clip"]["accuracy"] > 0.9
    assert set(metrics["thresholds"]) == {"horn", "siren", "alarm"}
    assert (tmp_path / "models" / "report.md").read_text().startswith("# Haptilisten")
