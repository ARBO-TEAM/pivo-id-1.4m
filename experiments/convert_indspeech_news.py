"""Convert INDspeech_NEWS_TTS into metadata JSONL for experiments/prepare_human_corpus.py.

Dataset source: https://github.com/s-sakti/data_indsp_news_tts (CC BY-NC-SA 4.0,
non-commercial; cite Sakti et al. 2008/2010/2013).

Expected repository layout:
    <repo-dir>/
      speech/                   SPK00_0000.zip, SPK00_0100.zip, ...
      text/orig_transcript      tab-separated: <utt_id>\t<text> (natural casing)
      lst/Orig_testset_MOS.lst  optional official held-out val utterance IDs
      lst/Orig_testset_SUS.lst  optional official held-out val utterance IDs

NOTE: Always reads ``text/orig_transcript`` (never ``norm_transcript``, which is
ALL CAPS and would trigger acronym spelling in ``src_id/frontend.py``).

Usage:
  python -I experiments/convert_indspeech_news.py \
      --repo-dir /content/data_indsp_news_tts \
      --out-jsonl /content/indspeech_meta.jsonl \
      --voice-id 0 \
      --unzip
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_ID = ROOT / "src_id"
if str(SRC_ID) not in sys.path:
    sys.path.insert(0, str(SRC_ID))

import frontend  # noqa: E402

OFFICIAL_VAL_LISTS = (
    Path("lst") / "Orig_testset_MOS.lst",
    Path("lst") / "Orig_testset_SUS.lst",
)


@dataclass(frozen=True)
class ConversionSummary:
    total_transcripts: int
    matched_wavs: int
    missing_wavs: int
    skipped_frontend: int
    train_count: int
    val_count: int
    used_official_val_list: bool
    out_jsonl: Path
    skipped_reasons: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def _safe_extract_member(zf: zipfile.ZipFile, member: zipfile.ZipInfo, dest_dir: Path) -> bool:
    """Extract one zip file member into dest_dir if missing or size-mismatched."""
    if member.is_dir():
        return False
    dest_root = dest_dir.resolve()
    target = (dest_root / member.filename).resolve()
    if dest_root not in target.parents:
        raise ValueError(f"unsafe zip member path: {member.filename!r}")
    if target.is_file() and target.stat().st_size == member.file_size:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member, "r") as src, target.open("wb") as dst:
        dst.write(src.read())
    return True


def unzip_speech_archives(speech_dir: Path, wav_dir: Path) -> int:
    """Idempotently extract all speech/*.zip archives into wav_dir."""
    if not speech_dir.is_dir():
        raise FileNotFoundError(f"speech directory not found: {speech_dir}")
    zips = sorted(speech_dir.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"no .zip archives found in: {speech_dir}")
    wav_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for zpath in zips:
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.infolist():
                if _safe_extract_member(zf, member, wav_dir):
                    extracted += 1
    return extracted


def index_wavs(wav_dir: Path) -> dict[str, Path]:
    """Recursively index *.wav files by stem (supports flat and nested extraction)."""
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"wav directory not found: {wav_dir}")
    wav_map: dict[str, Path] = {}
    for wav_path in sorted(wav_dir.rglob("*.wav")):
        if wav_path.is_file():
            wav_map.setdefault(wav_path.stem, wav_path.resolve())
    return wav_map


def load_orig_transcripts(transcript_path: Path) -> list[tuple[str, str]]:
    """Parse tab-separated <utt_id>\\t<text> rows from text/orig_transcript."""
    if not transcript_path.is_file():
        raise FileNotFoundError(f"transcript file not found: {transcript_path}")
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    with transcript_path.open("r", encoding="utf-8-sig") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            if "\t" not in line:
                raise ValueError(f"{transcript_path}:{lineno}: expected tab-separated '<id>\\t<text>'")
            utt_id, text = line.split("\t", 1)
            utt_id = utt_id.strip()
            text = text.strip()
            if not utt_id or not text:
                raise ValueError(f"{transcript_path}:{lineno}: empty id or text")
            if utt_id in seen:
                raise ValueError(f"{transcript_path}:{lineno}: duplicate utterance id {utt_id!r}")
            seen.add(utt_id)
            rows.append((utt_id, text))
    return rows


def load_val_ids(repo_dir: Path) -> tuple[set[str], bool]:
    """Load official held-out val utterance IDs from lst/Orig_testset_{MOS,SUS}.lst."""
    val_ids: set[str] = set()
    found_any = False
    for rel_path in OFFICIAL_VAL_LISTS:
        lst_path = repo_dir / rel_path
        if not lst_path.is_file():
            continue
        found_any = True
        with lst_path.open("r", encoding="utf-8-sig") as fh:
            for raw in fh:
                uid = raw.strip()
                if uid:
                    val_ids.add(uid)
    return val_ids, found_any


def assign_splits(ids: list[str], official_val_ids: set[str], use_official: bool) -> dict[str, str]:
    """Assign train/val splits using official test lists or a deterministic 95/5 fallback."""
    if use_official:
        return {uid: ("val" if uid in official_val_ids else "train") for uid in ids}

    n = len(ids)
    if n <= 1:
        return {uid: "train" for uid in ids}
    if n < 20:
        val_set = {ids[-1]}
    else:
        val_set = {uid for idx, uid in enumerate(ids) if idx % 20 == 19}
    return {uid: ("val" if uid in val_set else "train") for uid in ids}


def convert_indspeech_news(
    *,
    repo_dir: Path,
    out_jsonl: Path,
    wav_dir: Path | None = None,
    voice_id: int = 0,
    unzip: bool = False,
    skip_unphonemizable: bool = True,
) -> ConversionSummary:
    """Convert INDspeech_NEWS_TTS repository contents into a prepare_human_corpus JSONL."""
    if voice_id < 0:
        raise ValueError(f"voice_id must be >= 0, got {voice_id}")

    repo_root = Path(repo_dir).resolve()
    resolved_wav_dir = Path(wav_dir).resolve() if wav_dir is not None else (repo_root / "speech_wav")

    if unzip:
        unzip_speech_archives(repo_root / "speech", resolved_wav_dir)

    transcripts = load_orig_transcripts(repo_root / "text" / "orig_transcript")
    wav_map = index_wavs(resolved_wav_dir)
    official_val_ids, found_official = load_val_ids(repo_root)

    matched: list[tuple[str, Path, str]] = []
    missing_wavs = 0
    for utt_id, text in transcripts:
        wav_path = wav_map.get(utt_id)
        if wav_path is None:
            missing_wavs += 1
            continue
        matched.append((utt_id, wav_path, text))

    kept: list[tuple[str, Path, str]] = []
    skipped_reasons: list[tuple[str, str]] = []
    for utt_id, wav_path, text in matched:
        if skip_unphonemizable:
            try:
                frontend.phonemize(text)
            except frontend.FrontendError as exc:
                skipped_reasons.append((utt_id, str(exc)))
                continue
        kept.append((utt_id, wav_path, text))

    if not kept:
        raise ValueError(
            f"no utterances kept (transcripts={len(transcripts)}, matched_wavs={len(matched)}, "
            f"skipped_frontend={len(skipped_reasons)})"
        )

    splits = assign_splits([uid for uid, _, _ in kept], official_val_ids, found_official)

    out_path = Path(out_jsonl).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_count = 0
    val_count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for utt_id, wav_path, text in kept:
            split = splits[utt_id]
            if split == "val":
                val_count += 1
            else:
                train_count += 1
            record: dict[str, Any] = {
                "id": utt_id,
                "wav_path": str(wav_path),
                "text": text,
                "voice_id": voice_id,
                "split": split,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return ConversionSummary(
        total_transcripts=len(transcripts),
        matched_wavs=len(matched),
        missing_wavs=missing_wavs,
        skipped_frontend=len(skipped_reasons),
        train_count=train_count,
        val_count=val_count,
        used_official_val_list=found_official,
        out_jsonl=out_path,
        skipped_reasons=tuple(skipped_reasons),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Convert INDspeech_NEWS_TTS (orig_transcript + speech/*.zip) to prepare_human_corpus JSONL."
    )
    ap.add_argument("--repo-dir", type=Path, required=True, help="Path to cloned data_indsp_news_tts repository")
    ap.add_argument(
        "--wav-dir",
        type=Path,
        default=None,
        help="Directory where speech/*.zip WAVs are extracted (default: <repo-dir>/speech_wav)",
    )
    ap.add_argument("--out-jsonl", type=Path, required=True, help="Output metadata JSONL path")
    ap.add_argument("--voice-id", type=int, default=0, help="Speaker voice_id to assign (default: 0)")
    ap.add_argument(
        "--unzip",
        action="store_true",
        help="Extract all speech/*.zip archives into --wav-dir if not already extracted",
    )
    ap.add_argument(
        "--skip-unphonemizable",
        dest="skip_unphonemizable",
        action="store_true",
        default=True,
        help="Skip rows rejected by src_id/frontend.py::phonemize (default: enabled)",
    )
    ap.add_argument(
        "--keep-all",
        dest="skip_unphonemizable",
        action="store_false",
        help="Disable frontend.phonemize filtering and keep all matched rows",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = convert_indspeech_news(
        repo_dir=args.repo_dir,
        out_jsonl=args.out_jsonl,
        wav_dir=args.wav_dir,
        voice_id=args.voice_id,
        unzip=args.unzip,
        skip_unphonemizable=args.skip_unphonemizable,
    )
    for utt_id, reason in summary.skipped_reasons:
        print(f"SKIP {utt_id}: FrontendError: {reason}", flush=True)
    split_mode = "official_lst" if summary.used_official_val_list else "fallback_95_5"
    print(
        f"INDspeech_NEWS_TTS summary: "
        f"total_transcripts={summary.total_transcripts} "
        f"matched_wavs={summary.matched_wavs} "
        f"missing_wavs={summary.missing_wavs} "
        f"skipped_frontend={summary.skipped_frontend} "
        f"train={summary.train_count} "
        f"val={summary.val_count} "
        f"split_mode={split_mode} "
        f"out_jsonl={summary.out_jsonl}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
