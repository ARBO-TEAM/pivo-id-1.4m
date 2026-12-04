"""Pack a PiVo-ID training corpus for fast Google Drive upload to Colab.

Includes only the files needed by src_id/train.py (JSONL manifests, .npy
feature/duration arrays, and JSON stats/metadata), explicitly excluding .wav
audio so the archive stays compact (~100-150 MB).

Usage:
    python experiments/colab/pack_corpus_for_colab.py \
        --corpus-dir experiments/data/libra_v14 \
        --out libra_v14_features.zip
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

INCLUDED_EXTENSIONS = frozenset({".jsonl", ".npy", ".json"})
EXCLUDED_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a"})


def _collect_files(corpus_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in EXCLUDED_EXTENSIONS:
            continue
        if ext in INCLUDED_EXTENSIONS:
            files.append(path)
    return files


def _verify_manifest_references(corpus_dir: Path, packed_relpaths: set[str]) -> int:
    manifest = corpus_dir / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"manifest.jsonl not found in {corpus_dir}")

    row_count = 0
    missing: list[str] = []
    with manifest.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row_count += 1
            feat_rel = row.get("features_path")
            if not isinstance(feat_rel, str) or not feat_rel:
                raise ValueError(f"{manifest}:{lineno}: missing 'features_path'")
            feat_path = (manifest.parent / feat_rel).resolve()
            try:
                rel_posix = feat_path.relative_to(corpus_dir.resolve()).as_posix()
            except ValueError as exc:
                raise ValueError(
                    f"{manifest}:{lineno}: features_path escapes corpus_dir: {feat_rel}"
                ) from exc
            if rel_posix not in packed_relpaths:
                missing.append(rel_posix)

    if missing:
        sample = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} feature file(s) referenced in manifest.jsonl are missing "
            f"(e.g. {sample})"
        )
    return row_count


def pack_corpus(corpus_dir: Path, out_zip: Path) -> dict[str, float | int]:
    corpus_dir = corpus_dir.resolve()
    out_zip = out_zip.resolve()
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {corpus_dir}")

    files = _collect_files(corpus_dir)
    if not files:
        raise ValueError(f"no packable files ({sorted(INCLUDED_EXTENSIONS)}) in {corpus_dir}")

    packed_relpaths = {p.relative_to(corpus_dir).as_posix() for p in files}
    row_count = _verify_manifest_references(corpus_dir, packed_relpaths)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(out_zip.name + ".tmp")

    uncompressed_bytes = 0
    ext_counts: Counter[str] = Counter()
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for path in files:
                rel = path.relative_to(corpus_dir).as_posix()
                uncompressed_bytes += path.stat().st_size
                ext_counts[path.suffix.lower()] += 1
                zf.write(path, arcname=rel)
        os.replace(tmp_zip, out_zip)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise

    zip_bytes = out_zip.stat().st_size
    uncompressed_mb = uncompressed_bytes / (1024 * 1024)
    zip_mb = zip_bytes / (1024 * 1024)
    ratio = (zip_bytes / uncompressed_bytes * 100.0) if uncompressed_bytes else 0.0

    breakdown = ", ".join(f"{ext}={cnt}" for ext, cnt in sorted(ext_counts.items()))
    print(f"Packed corpus: {corpus_dir} -> {out_zip}")
    print(f"Manifest rows: {row_count}")
    print(f"Files packed:  {len(files)} ({breakdown})")
    print(f"Uncompressed:  {uncompressed_mb:.2f} MB ({uncompressed_bytes:,} bytes)")
    print(f"Zip size:      {zip_mb:.2f} MB ({zip_bytes:,} bytes, {ratio:.1f}%)")

    return {
        "rows": row_count,
        "files": len(files),
        "uncompressed_bytes": uncompressed_bytes,
        "zip_bytes": zip_bytes,
        "uncompressed_mb": uncompressed_mb,
        "zip_mb": zip_mb,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="path to prepared corpus directory containing manifest.jsonl and feat/*.npy",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output .zip archive path",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        pack_corpus(args.corpus_dir, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
