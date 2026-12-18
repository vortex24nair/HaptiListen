import numpy as np
import pytest

from backend.audio import StreamBuffer, dbfs, resample
from backend.labels import ALL_CLASSES, load_yamnet_class_names, yamnet_indices
from backend.model import SoundClassifier

from .conftest import tone


def test_yamnet_mapping_matches_class_file():
    idx = yamnet_indices(load_yamnet_class_names())
    assert set(idx) == {"horn", "siren", "alarm"}
    assert all(len(v) >= 2 for v in idx.values())


def test_resample_lengths():
    x = np.zeros(48000, np.float32)
    assert len(resample(x, 48000)) == 16000
    assert len(resample(np.zeros(44100), 44100)) == 16000


def test_stream_buffer_window():
    b = StreamBuffer(48000)
    pcm = (tone(900, 1.2, sr=48000) * 32767).astype("<i2").tobytes()
    b.push_int16(pcm)
    assert b.ready()
    w = b.latest_window()
    assert len(w) == 15600
    assert -15 < dbfs(w) < -10


def test_stream_buffer_rejects_odd_rates():
    with pytest.raises(ValueError):
        StreamBuffer(1000)


def test_zero_shot_picks_siren_and_subtype(tone_backbone):
    clf = SoundClassifier(tone_backbone, head_path=None)
    assert clf.mode == "zero-shot"
    p = clf.predict(tone(900, 1.0))
    assert p.top == "siren"
    assert p.subtypes["siren"] == "Ambulance siren"
    assert set(p.probs) == set(ALL_CLASSES)


def test_trained_head_round_trip(tmp_path, tone_backbone):
    import joblib
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    X = np.zeros((80, 1024)); y = []
    for i, (c, f) in enumerate([("horn", 0.4), ("siren", 0.9), ("alarm", 2.0), ("background", 0.1)] * 20):
        X[i, 0] = f + rng.normal(0, 0.02); y.append(c)
    head = LogisticRegression(max_iter=2000).fit(X, y)
    path = tmp_path / "head.joblib"
    joblib.dump({"pipeline": head, "classes": list(head.classes_), "meta": {"thresholds": {"siren": 0.6}}}, path)
    clf = SoundClassifier(tone_backbone, head_path=path)
    assert clf.mode == "trained"
    assert clf.recommended_thresholds == {"siren": 0.6}
    assert clf.predict(tone(900, 1.0)).top == "siren"
    assert clf.predict(tone(400, 1.0)).top == "horn"


def test_head_with_wrong_classes_is_rejected(tmp_path, tone_backbone):
    import joblib
    from sklearn.dummy import DummyClassifier

    path = tmp_path / "bad.joblib"
    joblib.dump({"pipeline": DummyClassifier(), "classes": ["a", "b"]}, path)
    with pytest.raises(ValueError):
        SoundClassifier(tone_backbone, head_path=path)
