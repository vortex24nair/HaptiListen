import hashlib
import io

import numpy as np
import pytest
import soundfile as sf

from training import fetch_lfs_audio, prepare_datasets

from .conftest import tone


def make_dataset(tmp_path, n=20):
    root = tmp_path / "Siren-Sound-Dataset-main"
    k = 1
    for folder, f in (("ambulance", 900), ("firetruck", 700), ("traffic", 120)):
        (root / folder).mkdir(parents=True)
        for i in range(n):
            x = tone(f + i, 3.0, sr=44100)
            sf.write(root / folder / f"sound_{k}.wav", np.stack([x, x], 1), 44100)
            k += 1
    # an exact duplicate and a near-silent "siren"
    (root / "ambulance" / "sound_3.wav").write_bytes((root / "ambulance" / "sound_2.wav").read_bytes())
    sf.write(root / "ambulance" / "sound_5.wav", tone(900, 3.0, sr=44100, amp=0.001), 44100)
    return root


def test_siren_sound_rows_cleans_and_splits(tmp_path):
    root = make_dataset(tmp_path)
    rows = list(prepare_datasets.sirens_kaggle_rows(root))
    assert len(rows) == 58  # 60 minus one duplicate and one silent clip
    names = {r["path"].split("/")[-1] for r in rows}
    assert "sound_3.wav" not in names and "sound_5.wav" not in names
    labels = {r["label"] for r in rows}
    assert labels == {"siren", "background"}
    # split by number range: low numbers train, highest numbers test
    amb = [r for r in rows if "/ambulance/" in r["path"]]
    assert amb[0]["split"] == "train" and amb[-1]["split"] == "test"
    # sort order is numeric (sound_10 after sound_9), not alphabetical
    nums = [int(r["path"].split("_")[-1][:-4]) for r in amb]
    assert nums == sorted(nums)


def test_lfs_placeholders_are_caught(tmp_path):
    root = tmp_path / "ds"
    for folder in ("ambulance", "firetruck", "traffic"):
        (root / folder).mkdir(parents=True)
        (root / folder / "sound_1.wav").write_text(
            "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 10\n")
    with pytest.raises(SystemExit, match="fetch_lfs_audio"):
        list(prepare_datasets.sirens_kaggle_rows(root))


def test_fetch_lfs_audio_verifies_checksum(tmp_path, monkeypatch):
    real = io.BytesIO()
    sf.write(real, tone(900, 0.5), 16000, format="WAV")
    data = real.getvalue()
    oid = hashlib.sha256(data).hexdigest()
    f = tmp_path / "ambulance" / "sound_1.wav"
    f.parent.mkdir()
    f.write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(data)}\n")
    assert fetch_lfs_audio.read_pointer(f) == (oid, len(data))

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    urls = []
    monkeypatch.setattr(fetch_lfs_audio.urllib.request, "urlopen",
                        lambda url, timeout=60: urls.append(url) or Resp(data))
    assert fetch_lfs_audio.fetch(f, tmp_path, "o/r", "main", oid, len(data)) == "ok"
    assert urls == ["https://media.githubusercontent.com/media/o/r/main/ambulance/sound_1.wav"]
    assert f.read_bytes() == data and fetch_lfs_audio.read_pointer(f) is None

    # a corrupted download is rejected and the placeholder stays
    g = tmp_path / "ambulance" / "sound_2.wav"
    g.write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(data)}\n")
    monkeypatch.setattr(fetch_lfs_audio.urllib.request, "urlopen", lambda url, timeout=60: Resp(b"x" * len(data)))
    assert "mismatch" in fetch_lfs_audio.fetch(g, tmp_path, "o/r", "main", oid, len(data))
    assert fetch_lfs_audio.read_pointer(g) is not None


def make_hornbase(tmp_path):
    root = tmp_path / "Dataset"
    root.mkdir(parents=True)
    k = 0
    for phone in "CJ":
        for scen in range(1, 11):
            for name in ("A_L", "A_L_", "_A_L", "B_V", "A_N1", "S_N2"):
                lead = "_" if name.startswith("_") else ""
                core = name.lstrip("_")
                f = root / f"{lead}{phone}_{scen}_{core}.wav"
                k += 1
                sf.write(f, tone(400 + k, 1.0, sr=44100), 44100)
    # an exact duplicate under another code, and a stray file
    (root / "J_6_B_S_.wav").write_bytes((root / "J_6_A_L.wav").read_bytes())
    (root / "notes.wav").write_bytes((root / "J_6_A_L.wav").read_bytes())
    return root


def test_hornbase_rows(tmp_path):
    root = make_hornbase(tmp_path)
    rows = list(prepare_datasets.hornbase_rows(root))
    assert len(rows) == 120  # duplicate and unrecognised file dropped
    by_name = {r["path"].split("/")[-1]: r for r in rows}
    assert by_name["_C_1_A_L.wav"]["label"] == "horn"
    assert by_name["C_1_A_N1.wav"]["label"] == "background"
    # split by scenario, and both phones of one scenario share a split
    assert by_name["C_3_A_L.wav"]["split"] == by_name["J_3_A_L.wav"]["split"] == "train"
    assert by_name["C_8_B_V.wav"]["split"] == "val"
    assert {by_name[f"{p}_{s}_A_L.wav"]["split"] for p in "CJ" for s in (9, 10)} == {"test"}
    # locate() finds Dataset/ inside the folder you unzipped into
    found = prepare_datasets.locate(prepare_datasets.SOURCE_BY_NAME["hornbase_mendeley"], tmp_path)
    assert found == root and len(list(prepare_datasets.hornbase_rows(found))) == 120


def test_auto_finds_datasets_in_source_folders(tmp_path, monkeypatch):
    """Unzipped the way the README says: archive.zip -> datasets/sirens_kaggle/sounds/...,
    Dataset.zip -> datasets/hornbase_mendeley/Dataset/..."""
    import csv as _csv
    import sys as _sys
    ds = tmp_path / "datasets"
    make_dataset(ds / "sirens_kaggle" / "sounds_parent")  # extra wrapper level
    (ds / "sirens_kaggle" / "sounds_parent" / "Siren-Sound-Dataset-main").rename(
        ds / "sirens_kaggle" / "sounds_parent" / "sounds")
    make_hornbase(ds / "hornbase_mendeley")
    out = tmp_path / "manifest.csv"
    monkeypatch.setattr(_sys, "argv", ["prep", "--datasets", str(ds), "--custom", str(tmp_path / "none"),
                                       "--out", str(out)])
    prepare_datasets.main()
    rows = list(_csv.DictReader(open(out)))
    assert {r["source"] for r in rows} == {"sirens_kaggle", "hornbase_mendeley"}
    assert all(r["group"].startswith(r["source"] + ":") for r in rows)


def test_given_folder_that_is_wrong_says_so(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="SOURCE.md"):
        prepare_datasets.locate(prepare_datasets.SOURCE_BY_NAME["hornbase_mendeley"], tmp_path / "empty")
