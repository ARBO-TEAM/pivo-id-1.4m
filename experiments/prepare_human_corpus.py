"""Prepare a human Indonesian speech corpus for PiVo-ID training.

Converts studio or arbitrary sample-rate mono PCM16 WAVs + CSV/JSONL metadata
into a PiVo-ID training directory:

    <out>/
      wav16/<id>.wav      16 kHz mono PCM16
      feat/<id>.npy       [frames, 20] float32 FARGAN features (clipped to alignment)
      manifest.jsonl      training manifest compatible with src_id/train.py
      build_meta.jsonl    per-row provenance compatible with experiments/merge_corpora.py
      skipped.json        dropped rows with reasons
      summary.json        kept/dropped/split/duration counts

Cross-platform (Linux Google Colab and Windows).

Usage:
  python -I experiments/prepare_human_corpus.py \
      --input data/human_id/metadata.csv \
      --out experiments/data/human_id_v1 \
      --aligner-dir indonesian-nlp/wav2vec2-indonesian-javanese-sundanese
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_ID = ROOT / "src_id"
if str(SRC_ID) not in sys.path:
    sys.path.insert(0, str(SRC_ID))

import ctc_align  # noqa: E402

FEATURE_DIM = 20
REQUIRED_FIELDS = ("id", "wav_path", "text", "split")
VALID_SPLITS = ("train", "val")


@dataclass(frozen=True)
class MetadataRow:
    id: str
    wav_path: Path
    text: str
    voice_id: int
    split: str


def _parse_voice_id(raw: Any, where: str) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 0
    if isinstance(raw, bool):
        raise ValueError(f"{where}: 'voice_id' must be an int >= 0, got {raw!r}")
    try:
        vid = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: 'voice_id' must be an int >= 0, got {raw!r}") from exc
    if vid < 0:
        raise ValueError(f"{where}: 'voice_id' must be >= 0, got {vid}")
    return vid


def _parse_record(raw: dict[str, Any], base_dir: Path, where: str) -> MetadataRow:
    for key in REQUIRED_FIELDS:
        if key not in raw or raw[key] is None:
            raise ValueError(f"{where}: missing required column/field {key!r}")
    rid = str(raw["id"]).strip()
    if not rid:
        raise ValueError(f"{where}: 'id' must be non-empty")
    text = str(raw["text"]).strip()
    if not text:
        raise ValueError(f"{where}: 'text' must be non-empty")
    split = str(raw["split"]).strip()
    if split not in VALID_SPLITS:
        raise ValueError(f"{where}: 'split' must be one of {VALID_SPLITS}, got {split!r}")
    wav_raw = str(raw["wav_path"]).strip()
    if not wav_raw:
        raise ValueError(f"{where}: 'wav_path' must be non-empty")
    wav_path = Path(wav_raw)
    if not wav_path.is_absolute():
        wav_path = (base_dir / wav_path).resolve()
    voice_id = _parse_voice_id(raw.get("voice_id"), where)
    return MetadataRow(id=rid, wav_path=wav_path, text=text, voice_id=voice_id, split=split)


def read_metadata(path: Path) -> list[MetadataRow]:
    """Read and validate CSV or JSONL metadata, resolving relative wav_path entries."""
    meta_path = Path(path).resolve()
    if not meta_path.is_file():
        raise FileNotFoundError(f"metadata file not found: {meta_path}")
    suffix = meta_path.suffix.lower()
    base_dir = meta_path.parent
    raw_rows: list[tuple[str, dict[str, Any]]] = []

    if suffix == ".csv":
        with meta_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ValueError(f"{meta_path}: empty CSV header")
            missing = [k for k in REQUIRED_FIELDS if k not in reader.fieldnames]
            if missing:
                raise ValueError(f"{meta_path}: missing required CSV columns {missing}")
            for lineno, row in enumerate(reader, start=2):
                if not any((v or "").strip() for v in row.values()):
                    continue
                raw_rows.append((f"{meta_path.name}:{lineno}", row))
    elif suffix == ".jsonl":
        with meta_path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{meta_path.name}:{lineno}: invalid JSON: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"{meta_path.name}:{lineno}: expected JSON object")
                raw_rows.append((f"{meta_path.name}:{lineno}", obj))
    else:
        raise ValueError(f"{meta_path}: unsupported metadata extension {suffix!r} (expected .csv or .jsonl)")

    if not raw_rows:
        raise ValueError(f"{meta_path}: metadata contains no rows")

    parsed: list[MetadataRow] = []
    seen_ids: set[str] = set()
    for where, raw in raw_rows:
        item = _parse_record(raw, base_dir, where)
        if item.id in seen_ids:
            raise ValueError(f"{where}: duplicate id {item.id!r}")
        seen_ids.add(item.id)
        parsed.append(item)
    return parsed


def find_fargan_bin(explicit: Path | None = None, root: Path = ROOT) -> Path:
    """Locate the fargan_demo binary across Windows and Linux build layouts."""
    if explicit is not None:
        candidate = Path(explicit)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"fargan binary not found: {candidate}")

    candidates = (
        root / "opus-build-fargan" / "build" / "fargan_demo.exe",
        root / "opus-build-fargan" / "fargan_demo.exe",
        root / "opus-build-fargan" / "fargan_demo",
        root / "opus-build-fargan" / "build" / "fargan_demo",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"fargan_demo binary not found; searched: {searched}")


def validate_features_array(feats: np.ndarray, label: str = "features") -> np.ndarray:
    """Validate FARGAN feature array is non-empty, finite, and shaped [frames, 20]."""
    arr = np.asarray(feats, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0 or arr.size % FEATURE_DIM != 0:
            raise ValueError(f"{label}: flat feature count {arr.size} must be a non-zero multiple of {FEATURE_DIM}")
        arr = arr.reshape(-1, FEATURE_DIM)
    elif arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] != FEATURE_DIM:
            raise ValueError(f"{label}: expected shape [frames, {FEATURE_DIM}] with frames > 0, got {tuple(arr.shape)}")
    else:
        raise ValueError(f"{label}: expected 1-D or 2-D array, got {arr.ndim}-D shape {tuple(arr.shape)}")

    if not np.isfinite(arr).all():
        raise ValueError(f"{label}: features contain NaN or Inf")
    return arr.astype(np.float32, copy=False)


def write_wav16(path: Path, pcm16: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ctc_align.SR)
        w.writeframes(np.asarray(pcm16, dtype="<i2").tobytes())


def extract_fargan_features(wav16: Path, out_npy: Path, fargan_bin: Path) -> np.ndarray:
    """Invoke fargan_demo -features on a 16 kHz mono WAV and save validated [frames, 20] .npy."""
    pcm, rate = ctc_align.read_wav_mono(wav16)
    if rate != ctc_align.SR:
        raise ValueError(f"{wav16}: expected 16000 Hz WAV, got {rate} Hz")
    pcm_path = out_npy.with_suffix(".pcm")
    raw_path = out_npy.with_suffix(".f32")
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    try:
        pcm_path.write_bytes(pcm.astype("<i2").tobytes())
        subprocess.run(
            [str(fargan_bin), "-features", str(pcm_path), str(raw_path)],
            check=True,
            capture_output=True,
        )
        raw_feats = np.fromfile(raw_path, dtype="<f4")
        feats = validate_features_array(raw_feats, label=str(wav16))
        np.save(out_npy, feats)
        return feats
    finally:
        if pcm_path.exists():
            pcm_path.unlink()
        if raw_path.exists():
            raw_path.unlink()


def compute_match_ratio(readback: str, text: str) -> float:
    """Letter-level CTC match ratio matching ctc_align.match_letters."""
    text_letters = "".join(c.lower() for c in text if c.isalpha())
    heard_letters = "".join(c.lower() for c in readback if c.isalnum())
    if not text_letters:
        return 0.0
    sm = difflib.SequenceMatcher(None, heard_letters, text_letters, autojunk=False)
    matched = sum(block.size for block in sm.get_matching_blocks())
    return matched / len(text_letters)


def load_aligner(aligner_dir: str) -> tuple[Any, Any]:
    """Load wav2vec2 CTC aligner from a local directory or a Hugging Face model ID."""
    local = Path(aligner_dir)
    if local.exists():
        return ctc_align.load_ctc(local)
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(aligner_dir)
    model = Wav2Vec2ForCTC.from_pretrained(aligner_dir)
    model.eval()
    return processor, model


def _normalized_text_for_match(text: str) -> str:
    try:
        from frontend import phonemize

        return phonemize(text).normalized_text
    except Exception:  # noqa: BLE001
        return text


def process_row(
    row: MetadataRow,
    *,
    out_dir: Path,
    fargan_bin: Path,
    aligner: tuple[Any, Any],
    model_id: str,
    min_frames: int = 20,
    max_frames: int = 2800,
    min_match: float = 0.85,
    extract_fn: Callable[[Path, Path, Path], np.ndarray] | None = None,
    align_fn: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Process one human audio row into wav16, clipped feat .npy, manifest record, and meta."""
    if not row.wav_path.is_file():
        raise FileNotFoundError(f"audio file not found: {row.wav_path}")

    pcm, rate = ctc_align.read_wav_mono(row.wav_path)
    pcm16 = ctc_align.resample_to_16k(pcm, rate)
    wav16 = out_dir / "wav16" / f"{row.id}.wav"
    write_wav16(wav16, pcm16)

    feat_path = out_dir / "feat" / f"{row.id}.npy"
    extractor = extract_fn or extract_fargan_features
    feats = validate_features_array(extractor(wav16, feat_path, fargan_bin), label=row.id)

    processor, ctc_model = aligner
    aligner_call = align_fn or ctc_align.align
    al = aligner_call(
        wav16,
        row.text,
        processor=processor,
        model=ctc_model,
        model_id=model_id,
        lang="id",
    )

    norm_text = _normalized_text_for_match(row.text)
    match_ratio = compute_match_ratio(al.readback, norm_text)
    if match_ratio < min_match:
        raise ValueError(f"match_ratio {match_ratio:.3f} < min_match {min_match:.3f}")

    n_frames = int(al.end_frame - al.start_frame)
    if n_frames < min_frames:
        raise ValueError(f"frames {n_frames} < min_frames {min_frames}")
    if n_frames > max_frames:
        raise ValueError(f"frames {n_frames} > max_frames {max_frames}")
    if al.start_frame < 0 or al.end_frame > feats.shape[0]:
        raise ValueError(
            f"alignment [{al.start_frame}:{al.end_frame}] out of bounds for {feats.shape[0]} feature frames"
        )

    clipped = feats[al.start_frame: al.end_frame].astype(np.float32, copy=False)
    if sum(al.durations) != clipped.shape[0]:
        raise ValueError(f"duration sum {sum(al.durations)} != clipped frames {clipped.shape[0]}")
    np.save(feat_path, clipped)

    record = {
        "id": row.id,
        "tokens": list(al.token_ids),
        "durations": list(al.durations),
        "features_path": f"feat/{row.id}.npy",
        "voice_id": row.voice_id,
        "split": row.split,
        "source": "human",
        "text": row.text,
        "match_ratio": round(match_ratio, 4),
    }
    meta = {
        "id": row.id,
        "split": row.split,
        "voice_id": row.voice_id,
        "source": "human",
        "source_wav": str(row.wav_path),
        "text": row.text,
        "features_frames": int(clipped.shape[0]),
        "durations_sum": int(sum(al.durations)),
        "match_ratio": round(match_ratio, 4),
        "alarms": list(al.alarms),
        "readback": al.readback,
        "model_id": al.model_id,
    }
    return record, meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Convert a human Indonesian speech dataset (CSV/JSONL + WAVs) into a PiVo-ID training corpus."
    )
    ap.add_argument("--input", type=Path, required=True, help="Path to CSV or JSONL metadata file")
    ap.add_argument("--out", type=Path, required=True, help="Output corpus directory")
    ap.add_argument("--overwrite", action="store_true", help="Allow writing into an existing output directory")
    ap.add_argument(
        "--aligner-dir",
        required=True,
        help="Hugging Face model ID or local directory for Indonesian wav2vec2 CTC aligner "
             "(e.g. indonesian-nlp/wav2vec2-indonesian-javanese-sundanese)",
    )
    ap.add_argument(
        "--fargan-bin",
        type=Path,
        default=None,
        help="Path to fargan_demo / fargan_demo.exe (auto-detected under opus-build-fargan/ if omitted)",
    )
    ap.add_argument("--min-frames", type=int, default=20, help="Minimum aligned 10 ms frames to keep a row")
    ap.add_argument("--max-frames", type=int, default=2800, help="Maximum aligned 10 ms frames to keep a row")
    ap.add_argument("--min-match", type=float, default=0.85, help="Minimum CTC letter match ratio to keep a row")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_frames <= 0 or args.min_frames > args.max_frames:
        raise SystemExit(f"invalid frame bounds: min={args.min_frames}, max={args.max_frames}")
    if not (0.0 <= args.min_match <= 1.0):
        raise SystemExit(f"invalid --min-match: {args.min_match} (must be in [0, 1])")

    rows = read_metadata(args.input)
    fargan_bin = find_fargan_bin(args.fargan_bin)

    out_dir = args.out.resolve()
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing output directory: {out_dir} (pass --overwrite to allow)")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wav16").mkdir(exist_ok=True)
    (out_dir / "feat").mkdir(exist_ok=True)

    aligner = load_aligner(args.aligner_dir)
    model_id = Path(args.aligner_dir).name if Path(args.aligner_dir).exists() else args.aligner_dir

    records: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for row in rows:
        try:
            rec, meta = process_row(
                row,
                out_dir=out_dir,
                fargan_bin=fargan_bin,
                aligner=aligner,
                model_id=model_id,
                min_frames=args.min_frames,
                max_frames=args.max_frames,
                min_match=args.min_match,
            )
        except Exception as exc:  # noqa: BLE001
            skipped.append({"id": row.id, "split": row.split, "reason": f"{type(exc).__name__}: {exc}"})
            print(f"SKIP {row.id}: {type(exc).__name__}: {exc}", flush=True)
            continue
        records.append(rec)
        meta_rows.append(meta)
        print(
            f"KEEP {row.id} [{row.split}]: frames={meta['features_frames']} match={rec['match_ratio']:.3f}",
            flush=True,
        )

    if not records:
        raise SystemExit(f"no rows kept (dropped {len(skipped)}); first skips: {skipped[:5]}")

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_dir / "build_meta.jsonl").open("w", encoding="utf-8") as fh:
        for m in meta_rows:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    (out_dir / "skipped.json").write_text(json.dumps(skipped, indent=2, ensure_ascii=False), encoding="utf-8")

    import train as train_mod  # noqa: E402

    train_mod.validate_rows(records, str(manifest_path))

    train_count = sum(r["split"] == "train" for r in records)
    val_count = sum(r["split"] == "val" for r in records)
    total_frames = sum(sum(r["durations"]) for r in records)
    total_seconds = round(total_frames / 100.0, 2)
    summary = {
        "kept": len(records),
        "dropped": len(skipped),
        "train": train_count,
        "val": val_count,
        "frames": total_frames,
        "seconds": total_seconds,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"DONE kept={summary['kept']} dropped={summary['dropped']} "
        f"train={train_count} val={val_count} seconds={total_seconds:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
