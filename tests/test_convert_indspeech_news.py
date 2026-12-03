"""Unit tests for experiments/convert_indspeech_news.py."""

from __future__ import annotations

import json
import sys
import tempfile
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import convert_indspeech_news as cin  # noqa: E402
import prepare_human_corpus as phc  # noqa: E402


def _make_wav_bytes(sample_rate: int = 16000, duration_s: float = 0.1) -> bytes:
    n = int(sample_rate * duration_s)
    pcm = np.zeros(n, dtype="<i2")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with wave.open(str(tmp_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm.tobytes())
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def _create_fake_indspeech_repo(
    repo_dir: Path,
    *,
    include_lists: bool = True,
) -> None:
    wav_bytes = _make_wav_bytes()
    speech_dir = repo_dir / "speech"
    speech_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(speech_dir / "SPK00_0000.zip", "w") as zf:
        zf.writestr("SPK00_F_0001.wav", wav_bytes)
        zf.writestr("SPK00_F_0002.wav", wav_bytes)

    with zipfile.ZipFile(speech_dir / "SPK00_0100.zip", "w") as zf:
        zf.writestr("nested/SPK00_F_0003.wav", wav_bytes)
        zf.writestr("nested/SPK00_F_0004.wav", wav_bytes)
        zf.writestr("nested/SPK00_F_0005.wav", wav_bytes)

    text_dir = repo_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    (text_dir / "orig_transcript").write_text(
        "\n".join(
            [
                "SPK00_F_0001\tSelamat pagi, warga Jakarta.",
                "SPK00_F_0002\tPemerintah mengumumkan kebijakan baru hari ini.",
                "SPK00_F_0003\tHarga beras di pasar mulai stabil.",
                "SPK00_F_0004\tKirim email ke user@example.com segera.",
                "SPK00_F_0005\tCuaca cerah diperkirakan berlangsung sampai sore.",
                "SPK00_F_9999\tTranskrip tanpa file audio.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (text_dir / "norm_transcript").write_text(
        "SPK00_F_0001\tSELAMAT PAGI WARGA JAKARTA\n",
        encoding="utf-8",
    )

    if include_lists:
        lst_dir = repo_dir / "lst"
        lst_dir.mkdir(parents=True, exist_ok=True)
        (lst_dir / "Orig_testset_MOS.lst").write_text("SPK00_F_0002\n", encoding="utf-8")
        (lst_dir / "Orig_testset_SUS.lst").write_text("SPK00_F_0005\n\n", encoding="utf-8")


def test_convert_unzips_parses_orig_transcript_splits_official_val_and_skips_unphonemizable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo_dir = root / "data_indsp_news_tts"
        out_jsonl = root / "indspeech_meta.jsonl"
        _create_fake_indspeech_repo(repo_dir, include_lists=True)

        summary = cin.convert_indspeech_news(
            repo_dir=repo_dir,
            out_jsonl=out_jsonl,
            voice_id=0,
            unzip=True,
            skip_unphonemizable=True,
        )

        assert summary.total_transcripts == 6
        assert summary.matched_wavs == 5
        assert summary.missing_wavs == 1
        assert summary.skipped_frontend == 1
        assert summary.train_count == 2
        assert summary.val_count == 2
        assert summary.used_official_val_list is True
        assert summary.skipped_reasons[0][0] == "SPK00_F_0004"

        rows = phc.read_metadata(out_jsonl)
        assert [r.id for r in rows] == ["SPK00_F_0001", "SPK00_F_0002", "SPK00_F_0003", "SPK00_F_0005"]
        by_id = {r.id: r for r in rows}
        assert by_id["SPK00_F_0001"].text == "Selamat pagi, warga Jakarta."
        assert by_id["SPK00_F_0001"].split == "train"
        assert by_id["SPK00_F_0002"].split == "val"
        assert by_id["SPK00_F_0003"].split == "train"
        assert by_id["SPK00_F_0005"].split == "val"
        for row in rows:
            assert row.voice_id == 0
            assert row.wav_path.is_file()

        extracted_second_run = cin.unzip_speech_archives(repo_dir / "speech", repo_dir / "speech_wav")
        assert extracted_second_run == 0


def test_convert_keep_all_preserves_unphonemizable_rows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo_dir = root / "data_indsp_news_tts"
        out_jsonl = root / "all_meta.jsonl"
        _create_fake_indspeech_repo(repo_dir, include_lists=True)

        summary = cin.convert_indspeech_news(
            repo_dir=repo_dir,
            out_jsonl=out_jsonl,
            voice_id=2,
            unzip=True,
            skip_unphonemizable=False,
        )

        assert summary.skipped_frontend == 0
        assert summary.train_count == 3
        assert summary.val_count == 2
        rows = phc.read_metadata(out_jsonl)
        assert len(rows) == 5
        assert any(r.id == "SPK00_F_0004" for r in rows)
        assert all(r.voice_id == 2 for r in rows)


def test_fallback_95_5_split_when_official_lists_absent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo_dir = root / "data_indsp_news_tts"
        wav_dir = repo_dir / "speech_wav"
        wav_dir.mkdir(parents=True)
        wav_bytes = _make_wav_bytes()

        lines: list[str] = []
        for idx in range(40):
            uid = f"SPK00_F_{idx:04d}"
            (wav_dir / f"{uid}.wav").write_bytes(wav_bytes)
            lines.append(f"{uid}\tKalimat berita nomor {idx + 1}.")
        (repo_dir / "text").mkdir(parents=True)
        (repo_dir / "text" / "orig_transcript").write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_a = root / "a.jsonl"
        out_b = root / "b.jsonl"
        sum_a = cin.convert_indspeech_news(repo_dir=repo_dir, out_jsonl=out_a)
        sum_b = cin.convert_indspeech_news(repo_dir=repo_dir, out_jsonl=out_b)

        assert sum_a.used_official_val_list is False
        assert sum_a.train_count == 38
        assert sum_a.val_count == 2
        assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")


def test_cli_main_prints_summary_and_writes_valid_jsonl(capsys: pytest.CaptureFixture[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo_dir = root / "data_indsp_news_tts"
        out_jsonl = root / "cli_meta.jsonl"
        _create_fake_indspeech_repo(repo_dir, include_lists=True)

        rc = cin.main(
            [
                "--repo-dir",
                str(repo_dir),
                "--out-jsonl",
                str(out_jsonl),
                "--voice-id",
                "0",
                "--unzip",
            ]
        )
        assert rc == 0
        captured = capsys.readouterr().out
        assert "SKIP SPK00_F_0004: FrontendError:" in captured
        assert "total_transcripts=6" in captured
        assert "matched_wavs=5" in captured
        assert "skipped_frontend=1" in captured
        assert "train=2" in captured
        assert "val=2" in captured

        raw_records = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(raw_records) == 4
        assert set(raw_records[0].keys()) == {"id", "wav_path", "text", "voice_id", "split"}
