"""Replace Git LFS placeholder files with the real audio.

GitHub's "Download ZIP" often leaves Git LFS files out: each .wav is then a
~130-byte text file starting "version https://git-lfs.github.com/spec/v1"
instead of sound. This downloads the real files from GitHub's LFS host and
checks each one against the SHA-256 in its placeholder.

    python -m training.fetch_lfs_audio datasets/Siren-Sound-Dataset-main \
        --repo vishnu-u/Siren-Sound-Dataset

(Or clone with Git LFS installed instead: `git lfs install` then `git clone`.)
"""
from __future__ import annotations

import argparse
import hashlib
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}
POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def read_pointer(path: Path) -> tuple[str, int] | None:
    """Return (sha256, size) if the file is an LFS placeholder, else None."""
    if path.stat().st_size > 1024:
        return None
    data = path.read_bytes()
    if not data.startswith(POINTER_PREFIX):
        return None
    fields = dict(line.split(" ", 1) for line in data.decode().splitlines() if " " in line)
    return fields["oid"].removeprefix("sha256:"), int(fields["size"])


def fetch(path: Path, root: Path, repo: str, branch: str, oid: str, size: int, retries: int = 3) -> str:
    rel = urllib.parse.quote(path.relative_to(root).as_posix())
    url = f"https://media.githubusercontent.com/media/{repo}/{branch}/{rel}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            break
        except Exception as e:  # network hiccup: retry
            if attempt == retries - 1:
                return f"failed {path.name}: {e}"
            time.sleep(2 * (attempt + 1))
    if len(data) != size or hashlib.sha256(data).hexdigest() != oid:
        return f"checksum mismatch {path.name} (left as placeholder)"
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="the unzipped repo folder")
    ap.add_argument("--repo", required=True, help="owner/name on GitHub")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    todo = []
    for p in sorted(args.folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXT:
            ptr = read_pointer(p)
            if ptr:
                todo.append((p, *ptr))
    if not todo:
        print("No LFS placeholders found: the audio is already real.")
        return
    print(f"Downloading {len(todo)} files ({sum(t[2] for t in todo) / 1e6:.0f} MB)...")
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda t: fetch(t[0], args.folder, args.repo, args.branch, t[1], t[2]), todo))
    ok = results.count("ok")
    for r in results:
        if r != "ok":
            print("  " + r)
    print(f"Done: {ok}/{len(todo)} files downloaded and verified.")
    if ok < len(todo):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
