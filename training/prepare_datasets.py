r"""Step 1: build data/manifest.csv from the datasets you downloaded.

Put each dataset in datasets/<source name>/ (see datasets/SOURCES.md), then:

    python -m training.prepare_datasets

Every dataset found in its standard folder is used automatically. You can
also point at a folder yourself, e.g. --sirens D:/downloads/archive.

Each manifest row: path, label (horn/siren/alarm/background), source, group,
split. "source" is the folder name (e.g. hornbase_mendeley), so you can trace
any clip back to where it came from. Splits keep clips cut from the same
recording out of both training and test.

Your own recordings in data/custom/<label>/ are always included
(source "my_recordings").
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from backend.labels import (ALL_CLASSES, AUDIOSET_MIDS, BACKGROUND, CATEGORIES, ESC50_MAP,
                            SIRENS_KAGGLE_MAP, URBANSOUND8K_MAP)

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}
DATASETS_DIR = Path("datasets")
LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"


# ---------------- finding a dataset inside its folder ----------------

def find_root(folder: Path, looks_right: Callable[[Path], bool], depth: int = 2) -> Path | None:
    """Return folder, or a sub-folder up to `depth` levels down, that holds the
    dataset. Unzipping often adds a wrapper folder (archive/sounds/...), and
    this finds the data either way."""
    if not folder.is_dir():
        return None
    if looks_right(folder):
        return folder
    if depth == 0:
        return None
    for sub in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        hit = find_root(sub, looks_right, depth - 1)
        if hit:
            return hit
    return None


def is_lfs_placeholder(path: Path) -> bool:
    try:
        return path.stat().st_size < 1024 and path.read_bytes().startswith(LFS_PREFIX)
    except OSError:
        return False


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def stable_split(key: str) -> str:
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100
    return "test" if h < 15 else "val" if h < 30 else "train"


# ---------------- one loader per source ----------------

def esc50_rows(root: Path, source: str = "esc50_github") -> Iterator[dict]:
    """ESC-50: 2,000 five-second clips, 50 classes. Official folds: 1-3 train, 4 val, 5 test."""
    with open(root / "meta" / "esc50.csv", newline="") as f:
        for r in csv.DictReader(f):
            fold = int(r["fold"])
            yield {"path": str(root / "audio" / r["filename"]),
                   "label": ESC50_MAP.get(r["category"], BACKGROUND), "source": source,
                   "group": f"{source}:{r['src_file']}",
                   "split": "test" if fold == 5 else "val" if fold == 4 else "train"}


def urbansound8k_rows(root: Path, source: str = "urbansound8k_zenodo") -> Iterator[dict]:
    """UrbanSound8K: 8,732 street clips. Official folds: 1-7 train, 8 val, 9-10 test."""
    with open(root / "metadata" / "UrbanSound8K.csv", newline="") as f:
        for r in csv.DictReader(f):
            fold = int(r["fold"])
            yield {"path": str(root / "audio" / f"fold{fold}" / r["slice_file_name"]),
                   "label": URBANSOUND8K_MAP.get(r["class"], BACKGROUND), "source": source,
                   "group": f"{source}:{r['fsID']}",
                   "split": "test" if fold in (9, 10) else "val" if fold == 8 else "train"}


def fsd50k_label(mids: str) -> str | None:
    found = {cat for cat in CATEGORIES if AUDIOSET_MIDS[cat] & set(mids.split(","))}
    if len(found) > 1:
        return None  # e.g. siren + horn in one clip: ambiguous, skip
    return found.pop() if found else BACKGROUND


def fsd50k_rows(root: Path, source: str = "fsd50k_zenodo") -> Iterator[dict]:
    """FSD50K: labelled with AudioSet classes. dev = train/val, eval = test."""
    gt = root / "FSD50K.ground_truth"
    for csv_name, audio_dir in (("dev.csv", "FSD50K.dev_audio"), ("eval.csv", "FSD50K.eval_audio")):
        with open(gt / csv_name, newline="") as f:
            for r in csv.DictReader(f):
                label = fsd50k_label(r["mids"])
                if label is None:
                    continue
                split = "test" if csv_name == "eval.csv" else ("val" if r.get("split") == "val" else "train")
                yield {"path": str(root / audio_dir / f"{r['fname']}.wav"), "label": label,
                       "source": source, "group": f"{source}:{r['fname']}", "split": split}


GOALERT_LABELS = Path(__file__).with_name("goalert_github_labels.csv")
# Kept out of training: the benchmark uses these as noise to bury alerts in.
GOALERT_NOISE_BEDS = {"road_traffic", "cafe_ambience", "talking", "rain", "lawnmower"}


def goalert_rows(root: Path, source: str = "goalert_github",
                 labels_csv: Path = GOALERT_LABELS) -> Iterator[dict]:
    """go-alert-detector test audio (225 clips). The repo only labels alert / no
    alert; training/goalert_github_labels.csv maps each file to horn / siren /
    alarm / background ('exclude' leaves a file out). The audio isn't covered
    by the repo's MIT licence: use it for your own training only."""
    audio = root / "testdata" / "audio"
    with open(labels_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["label"] == "exclude":
                continue
            stem = Path(r["file"]).stem
            yield {"path": str(audio / r["file"]), "label": r["label"], "source": source,
                   "group": f"{source}:{stem}",
                   "split": "test" if stem in GOALERT_NOISE_BEDS else stable_split(f"go_alert:{stem}")}


def sirens_kaggle_rows(root: Path, source: str = "sirens_kaggle", quiet_dbfs: float = -45.0) -> Iterator[dict]:
    """Emergency Vehicle Siren Sounds (Kaggle; same files as the Siren-Sound-Dataset
    on GitHub): 200 ambulance, 200 fire truck, 200 traffic clips, 3 s each.

    Clips are consecutive slices of longer videos, so neighbours sound alike.
    Splitting by number range (first 70% train, next 15% val, last 15% test per
    folder) keeps slices of one video on one side. Exact duplicates and
    near-silent siren clips are dropped."""
    from backend.audio import dbfs, load_audio

    def number(p: Path) -> int:
        m = re.search(r"(\d+)", p.stem)
        return int(m.group(1)) if m else 0

    seen: set[str] = set()
    for folder, label in SIRENS_KAGGLE_MAP.items():
        files = sorted((root / folder).glob("*.wav"), key=number)
        if any(is_lfs_placeholder(f) for f in files[:5]):
            raise SystemExit(f"{root} holds Git LFS placeholders, not audio. Use the Kaggle "
                             "download (archive.zip), or run training/fetch_lfs_audio.py on it.")
        n = len(files)
        for i, f in enumerate(files):
            digest = _sha1(f)
            if digest in seen:
                continue  # exact duplicate
            seen.add(digest)
            if label != BACKGROUND and dbfs(load_audio(f)) < quiet_dbfs:
                continue  # near-silent clip labelled as a siren
            yield {"path": str(f), "label": label, "source": source,
                   "group": f"{source}:{folder}:{i // 10}",
                   "split": "train" if i < 0.70 * n else "val" if i < 0.85 * n else "test"}


HORNBASE_NAME = re.compile(r"^_?([CJ])_(\d+)_([ABS])_(L|S|V|N\d)_?\.wav$")


def hornbase_rows(root: Path, source: str = "hornbase_mendeley") -> Iterator[dict]:
    """HornBase (Mendeley Data, doi:10.17632/y5stjsnp8s.2, CC BY 4.0): 1,080
    one-second clips recorded by phones inside a car, half with car horns.

    File names: [_]<phone C|J>_<scenario 1-10>_<A|B|S>_<kind>[_].wav, kind =
    L (long honk), S (short honk), V (three short honks) or N1-N9 (no horn).
    "X", "X_" and "_X" are windows of one honk. Splitting by scenario (1-7
    train, 8 val, 9-10 test) keeps both phones and all windows of a honk
    together. Exact duplicate files are dropped."""
    seen: set[str] = set()
    for f in sorted(root.glob("*.wav")):
        m = HORNBASE_NAME.match(f.name)
        if not m:
            continue
        digest = _sha1(f)
        if digest in seen:
            continue
        seen.add(digest)
        scenario = int(m.group(2))
        yield {"path": str(f), "label": BACKGROUND if m.group(4).startswith("N") else "horn",
               "source": source, "group": f"{source}:scenario{scenario}",
               "split": "train" if scenario <= 7 else "val" if scenario == 8 else "test"}


def my_recordings_rows(root: Path, source: str = "my_recordings") -> Iterator[dict]:
    for label in ALL_CLASSES:
        folder = root / label
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in AUDIO_EXT:
                yield {"path": str(p), "label": label, "source": source,
                       "group": f"{source}:{p.name}", "split": stable_split(p.name)}


# ---------------- the source registry ----------------

@dataclass(frozen=True)
class Source:
    name: str  # folder name under datasets/ and the manifest "source" tag
    flag: str
    title: str
    url: str
    licence: str
    looks_right: Callable[[Path], bool]
    loader: Callable[[Path], Iterator[dict]]
    hard_negatives: bool = False  # keep all its background clips (don't subsample)


SOURCES: tuple[Source, ...] = (
    Source("esc50_github", "--esc50", "ESC-50", "https://github.com/karolpiczak/ESC-50",
           "CC BY-NC 3.0 (non-commercial)",
           lambda p: (p / "meta" / "esc50.csv").exists(), esc50_rows),
    Source("urbansound8k_zenodo", "--us8k", "UrbanSound8K",
           "https://urbansounddataset.weebly.com/urbansound8k.html", "CC BY-NC 3.0 (non-commercial)",
           lambda p: (p / "metadata" / "UrbanSound8K.csv").exists(), urbansound8k_rows),
    Source("fsd50k_zenodo", "--fsd50k", "FSD50K", "https://zenodo.org/records/4060432",
           "CC BY 4.0 (per-clip licences vary)",
           lambda p: (p / "FSD50K.ground_truth").is_dir(), fsd50k_rows),
    Source("goalert_github", "--goalert", "go-alert-detector test audio",
           "https://github.com/therealPaulPlay/go-alert-detector",
           "Code MIT; audio not licensed for redistribution",
           lambda p: (p / "testdata" / "audio").is_dir(), goalert_rows, hard_negatives=True),
    Source("sirens_kaggle", "--sirens", "Emergency Vehicle Siren Sounds",
           "https://www.kaggle.com/datasets/vishnu0399/emergency-vehicle-siren-sounds",
           "Free to download, modify and redistribute (author's statement)",
           lambda p: (p / "ambulance").is_dir() and (p / "traffic").is_dir(), sirens_kaggle_rows,
           hard_negatives=True),
    Source("hornbase_mendeley", "--hornbase", "HornBase - A Car Horns Dataset",
           "https://data.mendeley.com/datasets/y5stjsnp8s/2", "CC BY 4.0 (credit required)",
           lambda p: any(HORNBASE_NAME.match(f.name) for f in p.glob("*_1_*.wav")), hornbase_rows,
           hard_negatives=True),
)
SOURCE_BY_NAME = {s.name: s for s in SOURCES}


def locate(source: Source, given: Path | None, datasets_dir: Path = DATASETS_DIR) -> Path | None:
    """Folder passed on the command line, else datasets/<source name>/."""
    folder = given if given is not None else datasets_dir / source.name
    root = find_root(folder, source.looks_right)
    if root is None and given is not None:
        raise SystemExit(f"{source.flag} {given}: couldn't find {source.title} in that folder. "
                         f"See datasets/{source.name}/SOURCE.md for what it should contain.")
    return root


def load_source(name: str, given: Path | None = None, datasets_dir: Path = DATASETS_DIR) -> list[dict]:
    """Rows for one source (used by the benchmark too). Empty if not downloaded."""
    src = SOURCE_BY_NAME[name]
    root = locate(src, given, datasets_dir)
    return list(src.loader(root)) if root else []


def cap_background(rows: list[dict], max_bg: int, seed: int = 0) -> list[dict]:
    """Keep every alert clip, but sample general background so it doesn't swamp
    them. Your recordings and hard-negative sources are always kept."""
    rng = random.Random(seed)
    keep_sources = {"my_recordings"} | {s.name for s in SOURCES if s.hard_negatives}
    alerts = [r for r in rows if r["label"] != BACKGROUND]
    bg = [r for r in rows if r["label"] == BACKGROUND]
    if len(bg) <= max_bg:
        return rows
    kept = [r for r in bg if r["source"] in keep_sources]
    rest = [r for r in bg if r["source"] not in keep_sources]
    rng.shuffle(rest)
    return alerts + kept + rest[: max(0, max_bg - len(kept))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for s in SOURCES:
        ap.add_argument(s.flag, type=Path, dest=s.name,
                        help=f"{s.title} folder (default: datasets/{s.name})")
    # older flag names still work
    ap.add_argument("--go-alert", type=Path, dest="goalert_github", help=argparse.SUPPRESS)
    ap.add_argument("--siren-sound", type=Path, dest="sirens_kaggle", help=argparse.SUPPRESS)
    ap.add_argument("--datasets", type=Path, default=DATASETS_DIR, help="folder holding all datasets")
    ap.add_argument("--only", nargs="+", choices=[s.name for s in SOURCES],
                    help="use only these sources")
    ap.add_argument("--custom", type=Path, default=Path("data/custom"))
    ap.add_argument("--max-background", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=Path("data/manifest.csv"))
    args = ap.parse_args()

    rows: list[dict] = []
    used, not_found = [], []
    for s in SOURCES:
        if args.only and s.name not in args.only:
            continue
        root = locate(s, getattr(args, s.name), args.datasets)
        if root is None:
            not_found.append(s.name)
            continue
        got = list(s.loader(root))
        used.append((s.name, root, len(got)))
        rows += got
    rows += list(my_recordings_rows(args.custom))

    for name, root, n in used:
        print(f"  using {name:22} {n:>6} clips  ({root})")
    if not_found:
        print(f"  not found (skipped): {', '.join(not_found)}")
    if not rows:
        raise SystemExit("No audio found. Put datasets in datasets/<source name>/ "
                         "(see datasets/SOURCES.md) or add recordings to data/custom/<label>/.")

    placeholders = [r["path"] for r in rows if is_lfs_placeholder(Path(r["path"]))]
    if placeholders:
        raise SystemExit(f"{len(placeholders)} files are Git LFS placeholders, not audio "
                         f"(e.g. {placeholders[0]}). Run training/fetch_lfs_audio.py on that folder.")
    missing = [r["path"] for r in rows if not Path(r["path"]).exists()]
    if missing:
        print(f"warning: {len(missing)} files listed in metadata are missing, e.g. {missing[0]}")
        rows = [r for r in rows if Path(r["path"]).exists()]

    rows = cap_background(rows, args.max_background)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source", "group", "split"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {len(rows)} clips to {args.out}\n")
    counts = Counter((r["split"], r["label"]) for r in rows)
    print(f"{'':12}" + "".join(f"{s:>8}" for s in ("train", "val", "test")))
    for label in ALL_CLASSES:
        print(f"{label:12}" + "".join(f"{counts[(s, label)]:>8}" for s in ("train", "val", "test")))

    by_source = Counter((r["source"], r["label"]) for r in rows)
    sources = sorted({r["source"] for r in rows})
    print(f"\nClips per source:\n{'':22}" + "".join(f"{c:>12}" for c in ALL_CLASSES))
    for s in sources:
        print(f"{s:22}" + "".join(f"{by_source[(s, c)]:>12}" for c in ALL_CLASSES))
    for cat in CATEGORIES:
        if sum(counts[(s, cat)] for s in ("train", "val", "test")) < 100:
            print(f"\nTip: only a few '{cat}' clips. Record more in the app (Settings > Teach "
                  f"the model) or add FSD50K.")


if __name__ == "__main__":
    main()
