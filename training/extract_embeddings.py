"""Step 2: run every clip through YAMNet and save its embeddings.

Training clips for horn/siren/alarm are also mixed with random background clips
(street noise, voices, music) at 0-15 dB signal-to-noise ratio, sometimes made
quieter or muffled. Real streets are noisy and phones sit in pockets, so the
model needs to have heard that.

    python -m training.extract_embeddings --augment 3
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np

from backend.audio import TARGET_SR, load_audio, pad_to

FRAME = int(0.96 * TARGET_SR)  # YAMNet frame length
HOP = int(0.48 * TARGET_SR)  # YAMNet frame hop


def frame_levels(wav: np.ndarray, n_frames: int) -> np.ndarray:
    out = np.empty(n_frames)
    for i in range(n_frames):
        seg = wav[i * HOP:i * HOP + FRAME]
        out[i] = 10 * np.log10(np.mean(seg.astype(np.float64) ** 2) + 1e-12) if len(seg) else -120
    return out


def keep_frames(levels: np.ndarray, is_alert: bool, drop_db: float = 25.0, max_frames: int = 12) -> np.ndarray:
    """Alert clips often have silent gaps; drop frames far quieter than the peak
    so silence isn't labelled 'siren'. Also cap frames per clip."""
    idx = np.arange(len(levels))
    if is_alert and len(levels) > 1:
        idx = idx[levels >= levels.max() - drop_db]
    if len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).astype(int)]
    return idx


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    if len(noise) < len(signal):
        noise = np.tile(noise, int(np.ceil(len(signal) / max(1, len(noise)))))
    start = rng.integers(0, len(noise) - len(signal) + 1)
    noise = noise[start:start + len(signal)]
    ps, pn = np.mean(signal ** 2) + 1e-12, np.mean(noise ** 2) + 1e-12
    mixed = signal + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return mixed


def muffle(x: np.ndarray) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(4, 2000, btype="low", fs=TARGET_SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def augment(wav: np.ndarray, noise_pool: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    out = wav.copy()
    if noise_pool:
        out = mix_at_snr(out, noise_pool[rng.integers(len(noise_pool))], rng.uniform(0, 15), rng)
    if rng.random() < 0.3:
        out = muffle(out)  # phone in a pocket or bag
    out *= 10 ** (rng.uniform(-18, 0) / 20)  # quieter / further away
    peak = np.abs(out).max()
    return (out / peak * 0.99 if peak > 1 else out).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/embeddings.npz"))
    ap.add_argument("--augment", type=int, default=3, help="noisy copies per training alert clip")
    ap.add_argument("--noise-pool", type=int, default=300, help="background clips used for mixing")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from backend.model import YamnetBackbone

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(args.seed)
    print("Loading YAMNet (first run downloads about 15 MB)...")
    yamnet = YamnetBackbone()

    bg_train = [r for r in rows if r["label"] == "background" and r["split"] == "train"]
    random.Random(args.seed).shuffle(bg_train)
    noise_pool = []
    for r in bg_train[: args.noise_pool]:
        try:
            noise_pool.append(load_audio(r["path"]))
        except Exception:
            pass
    print(f"{len(rows)} clips, {len(noise_pool)} noise clips for augmentation")

    X, y, split, group, clip, aug = [], [], [], [], [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        try:
            wav = pad_to(load_audio(r["path"]), int(0.975 * TARGET_SR))
        except Exception as e:
            print(f"  skip {r['path']}: {e}")
            continue
        is_alert = r["label"] != "background"
        variants = [(wav, 0)]
        if is_alert and r["split"] == "train":
            variants += [(augment(wav, noise_pool, rng), k + 1) for k in range(args.augment)]
        for v, k in variants:
            _, emb = yamnet(v)
            levels = frame_levels(wav, len(emb))  # judge silence on the clean clip
            for j in keep_frames(levels, is_alert):
                X.append(emb[j].astype(np.float16))
                y.append(r["label"]); split.append(r["split"])
                group.append(r["group"]); clip.append(i); aug.append(k)
        if (i + 1) % 200 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"  {i + 1}/{len(rows)} clips  ({rate:.1f}/s, ~{(len(rows) - i - 1) / rate / 60:.0f} min left)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.stack(X), y=np.array(y), split=np.array(split),
                        group=np.array(group), clip=np.array(clip), aug=np.array(aug))
    print(f"Saved {len(X)} embedding frames to {args.out}")


if __name__ == "__main__":
    main()
