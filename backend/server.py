"""FastAPI server: serves the web app and does all classification + alert logic.

Run:  python -m backend.server            (http://localhost:8000)
      python -m backend.server --https    (for phones on your Wi-Fi)

Browser -> server:  WebSocket /ws/listen
    text   {"type": "start", "sampleRate": 48000, "settings": {...}}
    binary little-endian int16 mono PCM chunks
    text   {"type": "settings", ...}
Server -> browser:
    {"type": "frame", "probs": {...}, "dbfs": -42.1, "top": "background"}
    {"type": "alert", "category": "siren", "pattern": [...], ...}
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .audio import TARGET_SR, StreamBuffer, dbfs, load_audio, pad_to, resample
from .detector import Detector, DetectorSettings
from .haptics import TACTONS, distinctness_report, score_quiz
from .labels import ALL_CLASSES, CATEGORIES, DISPLAY_NAMES
from .model import SoundClassifier

log = logging.getLogger("haptilisten")
ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
DATA = Path(os.environ.get("HAPTI_DATA", ROOT / "data"))
HOP_S = 0.5  # run the model every half second
MAX_UPLOAD_S = 30


class DemoBackbone:
    """Stand-in when TensorFlow isn't installed: detects nothing, so you can
    explore the interface and the haptic patterns. Start with --demo."""

    def __call__(self, wav16k):
        frames = max(1, int((len(wav16k) / TARGET_SR - 0.96) / 0.48) + 1)
        return np.zeros((frames, 521), np.float32), np.zeros((frames, 1024), np.float32)


def create_app(classifier: SoundClassifier | None = None, demo: bool = False) -> FastAPI:
    app = FastAPI(title="Haptilisten", version=__version__)

    if classifier is None:
        if demo:
            classifier = SoundClassifier(DemoBackbone(), head_path=None)
        else:
            from .model import load_default_classifier
            classifier = load_default_classifier()
    app.state.classifier = classifier
    app.state.demo = demo

    @app.get("/api/status")
    def status():
        clf: SoundClassifier = app.state.classifier
        return {
            "version": __version__,
            "mode": "demo" if app.state.demo else clf.mode,
            "categories": [{"id": c, "name": DISPLAY_NAMES[c]} for c in CATEGORIES],
            "model": clf.head_meta.get("summary"),
        }

    @app.get("/api/patterns")
    def patterns():
        return {
            "tactons": {c: TACTONS[c].to_dict() for c in CATEGORIES},
            "distinctness": distinctness_report(),
        }

    @app.post("/api/quiz")
    async def quiz(request: Request):
        body = await request.json()
        trials = body.get("trials", [])
        if not isinstance(trials, list) or len(trials) > 500:
            raise HTTPException(400, "trials must be a list of up to 500 items")
        result = score_quiz(trials)
        DATA.mkdir(parents=True, exist_ok=True)
        with open(DATA / "quiz_results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), **result}) + "\n")
        return result

    @app.post("/api/samples")
    async def save_sample(request: Request, label: str, sample_rate: int):
        """Save a clip recorded in the app as training data (data/custom/<label>)."""
        if label not in ALL_CLASSES:
            raise HTTPException(400, f"label must be one of {ALL_CLASSES}")
        body = await request.body()
        if not body or len(body) > MAX_UPLOAD_S * sample_rate * 2:
            raise HTTPException(400, "clip must be between 0 and 30 seconds")
        try:
            buf = StreamBuffer(sample_rate)
        except ValueError as e:
            raise HTTPException(400, str(e))
        buf.push_int16(body)
        wav = resample(buf.buf, sample_rate)
        import soundfile as sf

        out_dir = DATA / "custom" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"app_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time()*1000)%1000:03d}.wav"
        sf.write(path, wav, TARGET_SR)
        count = len(list(out_dir.glob("*.wav")))
        return {"saved": path.name, "label": label, "seconds": round(len(wav) / TARGET_SR, 2),
                "count": count}

    @app.post("/api/classify")
    async def classify_file(request: Request):
        """Classify an uploaded audio file in 1-second windows (for debugging)."""
        body = await request.body()
        if len(body) > 20_000_000:
            raise HTTPException(413, "file too large")
        tmp = io.BytesIO(body)
        try:
            wav = await asyncio.to_thread(load_audio, tmp)
        except Exception as e:  # soundfile raises several types
            raise HTTPException(400, f"could not read audio: {e}")
        clf: SoundClassifier = app.state.classifier
        win, hop = int(0.975 * TARGET_SR), int(HOP_S * TARGET_SR)
        wav = pad_to(wav, win)
        det = Detector(mode=clf.mode, calibrated=clf.recommended_thresholds)
        windows, alerts = [], []
        for start in range(0, len(wav) - win + 1, hop):
            seg = wav[start:start + win]
            pred = await asyncio.to_thread(clf.predict, seg)
            level = dbfs(seg)
            t = (start + win) / TARGET_SR
            windows.append({"t": round(t, 2), "dbfs": round(level, 1), **pred.to_dict()})
            alert = det.update(pred.probs, t, level, pred.subtypes)
            if alert:
                alerts.append(alert.to_dict())
        return {"windows": windows, "alerts": alerts, "mode": clf.mode}

    @app.websocket("/ws/listen")
    async def listen(ws: WebSocket):
        await ws.accept()
        clf: SoundClassifier = app.state.classifier
        buf: StreamBuffer | None = None
        settings = DetectorSettings()
        det = Detector(settings, mode=clf.mode, calibrated=clf.recommended_thresholds)
        next_at = 0.0
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    data = json.loads(msg["text"])
                    if data.get("type") == "start":
                        buf = StreamBuffer(int(data["sampleRate"]))
                        settings.update(data.get("settings", {}))
                        next_at = buf.window / buf.sr
                        await ws.send_json({"type": "ready", "mode": clf.mode})
                    elif data.get("type") == "settings":
                        settings.update(data)
                    continue
                if buf is None or msg.get("bytes") is None:
                    continue
                buf.push_int16(msg["bytes"])
                if buf.seconds < next_at or not buf.ready():
                    continue
                next_at = buf.seconds + HOP_S
                window = buf.latest_window()
                level = dbfs(window)
                pred = await asyncio.to_thread(clf.predict, window)
                await ws.send_json({"type": "frame", "t": round(buf.seconds, 2),
                                    "dbfs": round(level, 1), **pred.to_dict()})
                alert = det.update(pred.probs, buf.seconds, level, pred.subtypes)
                if alert:
                    await ws.send_json(alert.to_dict())
        except WebSocketDisconnect:
            pass
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            await ws.close(code=1003, reason=str(e)[:100])

    @app.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")

    app.mount("/", StaticFiles(directory=FRONTEND), name="static")
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the Haptilisten server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--https", action="store_true",
                    help="serve HTTPS with a self-signed certificate (needed for phones)")
    ap.add_argument("--demo", action="store_true", help="run without TensorFlow (no detection)")
    args = ap.parse_args()

    import uvicorn

    logging.basicConfig(level=logging.INFO)
    app = create_app(demo=args.demo)
    ssl = {}
    if args.https:
        from .certs import ensure_cert
        cert, key = ensure_cert(ROOT / "certs")
        ssl = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    scheme = "https" if args.https else "http"
    print(f"\n  Haptilisten {__version__}  mode: {app.state.classifier.mode}"
          f"{' (demo)' if args.demo else ''}\n  Open {scheme}://localhost:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", **ssl)


if __name__ == "__main__":
    main()
