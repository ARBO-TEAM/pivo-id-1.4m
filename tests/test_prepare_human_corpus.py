"""Unit tests for experiments/prepare_human_corpus.py."""

from __future__ import annotations

import json
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import prepare_human_corpus as phc  # noqa: E402


def _write_test_wav(path: Path, sample_rate: int = 16000, duration_s: float = 0.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / sample_rate
    pcm = (np.sin(2.0 * np.pi * 220.0 * t) * 12000.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


@dataclass
class _FakeAlignment:
    token_ids: list[int]
    durations: list[int]
    start_frame: int
    end_frame: int
    readback: str
    alarms: list[str]
    model_id: str = "fake-ctc"


def test_read_metadata_csv_resolves_relative_paths_and_defaults_voice_id() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        meta = root / "sub" / "metadata.csv"
        meta.parent.mkdir(parents=True)
        meta.write_text(
            "id,wav_path,text,split\n"
            "utt01,wavs/a.wav,Selamat pagi,train\n"
            "utt02,wavs/b.wav,Apa kabar,val\n",
            encoding="utf-8",
        )
        rows = phc.read_metadata(meta)
        assert len(rows) == 2
        assert rows[0].id == "utt01"
        assert rows[0].wav_path == (meta.parent / "wavs" / "a.wav").resolve()
        assert rows[0].voice_id == 0
        assert rows[0].split == "train"
        assert rows[1].id == "utt02"
        assert rows[1].voice_id == 0
        assert rows[1].split == "val"


def test_read_metadata_jsonl_parses_explicit_voice_id_and_paths() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        abs_wav = (root / "abs.wav").resolve()
        meta = root / "meta.jsonl"
        lines = [
            json.dumps({"id": "h1", "wav_path": "rel/one.wav", "text": "Halo dunia", "voice_id": 2, "split": "train"}),
            json.dumps({"id": "h2", "wav_path": str(abs_wav), "text": "Terima kasih", "split": "val"}),
        ]
        meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
        rows = phc.read_metadata(meta)
        assert [r.id for r in rows] == ["h1", "h2"]
        assert rows[0].wav_path == (root / "rel" / "one.wav").resolve()
        assert rows[0].voice_id == 2
        assert rows[1].wav_path == abs_wav
        assert rows[1].voice_id == 0


def test_read_metadata_rejects_missing_columns_invalid_splits_and_duplicates() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        missing_col = root / "missing.csv"
        missing_col.write_text("id,wav_path,text\nu1,a.wav,Halo\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required CSV columns"):
            phc.read_metadata(missing_col)

        bad_split = root / "bad_split.jsonl"
        bad_split.write_text(
            json.dumps({"id": "u1", "wav_path": "a.wav", "text": "Halo", "split": "test"}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="split"):
            phc.read_metadata(bad_split)

        dup_id = root / "dup.jsonl"
        dup_id.write_text(
            json.dumps({"id": "u1", "wav_path": "a.wav", "text": "Halo", "split": "train"}) + "\n"
            + json.dumps({"id": "u1", "wav_path": "b.wav", "text": "Pagi", "split": "val"}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="duplicate id"):
            phc.read_metadata(dup_id)

        bad_ext = root / "meta.txt"
        bad_ext.write_text("id,wav_path,text,split\n", encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported metadata extension"):
            phc.read_metadata(bad_ext)


def test_find_fargan_bin_fallback_and_explicit_override() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with pytest.raises(FileNotFoundError):
            phc.find_fargan_bin(None, root=root)

        linux_bin = root / "opus-build-fargan" / "fargan_demo"
        linux_bin.parent.mkdir(parents=True)
        linux_bin.write_bytes(b"elf")
        assert phc.find_fargan_bin(None, root=root) == linux_bin

        win_bin = root / "opus-build-fargan" / "build" / "fargan_demo.exe"
        win_bin.parent.mkdir(parents=True)
        win_bin.write_bytes(b"mz")
        assert phc.find_fargan_bin(None, root=root) == win_bin

        custom = root / "custom_fargan"
        custom.write_bytes(b"bin")
        assert phc.find_fargan_bin(custom, root=root) == custom

        with pytest.raises(FileNotFoundError):
            phc.find_fargan_bin(root / "does_not_exist", root=root)


def test_validate_features_array_accepts_valid_and_rejects_malformed() -> None:
    flat = np.arange(60, dtype=np.float32)
    reshaped = phc.validate_features_array(flat, label="flat")
    assert reshaped.shape == (3, 20)
    assert reshaped.dtype == np.float32

    mat = np.ones((10, 20), dtype=np.float64)
    checked = phc.validate_features_array(mat, label="mat")
    assert checked.shape == (10, 20)
    assert checked.dtype == np.float32

    with pytest.raises(ValueError, match="multiple of 20"):
        phc.validate_features_array(np.zeros(25, dtype=np.float32))

    with pytest.raises(ValueError, match="expected shape"):
        phc.validate_features_array(np.zeros((10, 19), dtype=np.float32))

    with pytest.raises(ValueError, match="expected shape"):
        phc.validate_features_array(np.zeros((0, 20), dtype=np.float32))

    bad_nan = np.zeros((4, 20), dtype=np.float32)
    bad_nan[2, 5] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        phc.validate_features_array(bad_nan)

    bad_inf = np.zeros((4, 20), dtype=np.float32)
    bad_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        phc.validate_features_array(bad_inf)


def test_process_row_resamples_clips_features_and_enforces_gates() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav_src = root / "src" / "studio_24k.wav"
        _write_test_wav(wav_src, sample_rate=24000, duration_s=0.6)
        out_dir = root / "out"
        (out_dir / "wav16").mkdir(parents=True)
        (out_dir / "feat").mkdir(parents=True)

        row = phc.MetadataRow(
            id="spk0_001",
            wav_path=wav_src,
            text="Selamat pagi",
            voice_id=1,
            split="train",
        )

        def fake_extract(wav16: Path, out_npy: Path, fargan_bin: Path) -> np.ndarray:
            feats = np.arange(60 * 20, dtype=np.float32).reshape(60, 20)
            np.save(out_npy, feats)
            return feats

        def fake_align(wav16: Path, text: str, **kwargs) -> _FakeAlignment:
            return _FakeAlignment(
                token_ids=[1, 10, 11, 12, 2],
                durations=[0, 10, 15, 10, 0],
                start_frame=5,
                end_frame=40,
                readback="selamatpagi",
                alarms=[],
            )

        rec, meta = phc.process_row(
            row,
            out_dir=out_dir,
            fargan_bin=root / "fargan_demo",
            aligner=(None, None),
            model_id="fake-ctc",
            min_frames=20,
            max_frames=2800,
            min_match=0.85,
            extract_fn=fake_extract,
            align_fn=fake_align,
        )

        assert rec["id"] == "spk0_001"
        assert rec["source"] == "human"
        assert rec["voice_id"] == 1
        assert rec["split"] == "train"
        assert rec["match_ratio"] == 1.0
        assert sum(rec["durations"]) == 35
        assert meta["features_frames"] == 35

        wav16_path = out_dir / "wav16" / "spk0_001.wav"
        assert wav16_path.is_file()
        with wave.open(str(wav16_path), "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1

        saved_feat = np.load(out_dir / rec["features_path"])
        assert saved_feat.shape == (35, 20)
        assert float(saved_feat[0, 0]) == float(5 * 20)

        # Low CTC match ratio must be rejected.
        def bad_match_align(wav16: Path, text: str, **kwargs) -> _FakeAlignment:
            return _FakeAlignment(
                token_ids=[1, 10, 2],
                durations=[0, 30, 0],
                start_frame=0,
                end_frame=30,
                readback="xyz",
                alarms=[],
            )

        with pytest.raises(ValueError, match="match_ratio"):
            phc.process_row(
                row,
                out_dir=out_dir,
                fargan_bin=root / "fargan_demo",
                aligner=(None, None),
                model_id="fake-ctc",
                min_match=0.85,
                extract_fn=fake_extract,
                align_fn=bad_match_align,
            )

        # Too few frames must be rejected.
        def short_align(wav16: Path, text: str, **kwargs) -> _FakeAlignment:
            return _FakeAlignment(
                token_ids=[1, 10, 2],
                durations=[0, 10, 0],
                start_frame=0,
                end_frame=10,
                readback="selamatpagi",
                alarms=[],
            )

        with pytest.raises(ValueError, match="min_frames"):
            phc.process_row(
                row,
                out_dir=out_dir,
                fargan_bin=root / "fargan_demo",
                aligner=(None, None),
                model_id="fake-ctc",
                min_frames=20,
                extract_fn=fake_extract,
                align_fn=short_align,
            )
