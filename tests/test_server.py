import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import backend.server as server
from backend.model import SoundClassifier

from .conftest import tone


@pytest.fixture
def client(tone_backbone, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA", tmp_path)
    app = server.create_app(SoundClassifier(tone_backbone, head_path=None))
    return TestClient(app)


def test_status_and_patterns(client):
    s = client.get("/api/status").json()
    assert s["mode"] == "zero-shot" and len(s["categories"]) == 3
    p = client.get("/api/patterns").json()
    assert set(p["tactons"]) == {"horn", "siren", "alarm"}
    assert p["distinctness"]["min_feature_distance"] > 1.5


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Haptilisten" in r.text
    assert client.get("/app.js").status_code == 200


def test_quiz_is_scored_and_logged(client, tmp_path):
    trials = [{"played": c, "answered": c, "rt_ms": 900} for c in ["horn", "siren", "alarm"] * 3]
    r = client.post("/api/quiz", json={"trials": trials}).json()
    assert r["accuracy"] == 1.0 and r["meets_target"]
    assert (tmp_path / "quiz_results.jsonl").exists()


def test_sample_upload_saves_wav(client, tmp_path):
    pcm = (tone(900, 2.0, sr=48000) * 32767).astype("<i2").tobytes()
    r = client.post("/api/samples?label=siren&sample_rate=48000", content=pcm)
    assert r.status_code == 200, r.text
    files = list((tmp_path / "custom" / "siren").glob("*.wav"))
    assert len(files) == 1
    data, sr = sf.read(files[0])
    assert sr == 16000 and abs(len(data) / sr - 2.0) < 0.01


def test_sample_upload_rejects_bad_label(client):
    assert client.post("/api/samples?label=dog&sample_rate=48000", content=b"\0\0").status_code == 400


def test_classify_file(client):
    buf = io.BytesIO()
    sf.write(buf, np.concatenate([tone(100, 1.0), tone(900, 3.0)]), 16000, format="WAV")
    r = client.post("/api/classify", content=buf.getvalue()).json()
    assert r["alerts"] and r["alerts"][0]["category"] == "siren"
    assert r["windows"][0]["top"] == "background"


def test_websocket_stream_produces_siren_alert(client):
    sr = 48000
    audio = np.concatenate([tone(100, 1.0, sr=sr), tone(900, 3.0, sr=sr)])
    pcm = (audio * 32767).astype("<i2")
    chunk = sr // 10
    with client.websocket_connect("/ws/listen") as ws:
        ws.send_json({"type": "start", "sampleRate": sr, "settings": {"sensitivity": 0.5}})
        assert ws.receive_json()["type"] == "ready"
        msgs = []
        for i in range(0, len(pcm), chunk):
            ws.send_bytes(pcm[i:i + chunk].tobytes())
        # frames arrive every 0.5 s of audio: ~7 frames + 1 alert
        for _ in range(12):
            m = ws.receive_json()
            msgs.append(m)
            if m["type"] == "alert":
                break
    alerts = [m for m in msgs if m["type"] == "alert"]
    assert alerts, [m.get("top") for m in msgs]
    a = alerts[0]
    assert a["category"] == "siren" and a["subtype"] == "Ambulance siren"
    assert a["pattern"][:3] == [700, 100, 250]


def test_websocket_respects_disabled_category(client):
    sr = 16000
    pcm = (tone(900, 3.0, sr=sr) * 32767).astype("<i2")
    with client.websocket_connect("/ws/listen") as ws:
        ws.send_json({"type": "start", "sampleRate": sr, "settings": {"enabled": ["horn", "alarm"]}})
        ws.receive_json()
        for i in range(0, len(pcm), sr // 10):  # 100 ms chunks, like the browser
            ws.send_bytes(pcm[i:i + sr // 10].tobytes())
        msgs = [ws.receive_json() for _ in range(4)]
    assert all(m["type"] == "frame" for m in msgs)
