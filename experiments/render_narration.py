"""Render narration WAVs from the exported ONNX folder (no PyTorch weights).

Same path the release verifier uses: text -> ONNX encoder/decoder -> FARGAN
vocoder -> 16 kHz PCM16 WAV.

    python -I experiments/render_narration.py --model experiments/models/pivo-id-1.4m \
        --lang id --voice-id 0 --text "Selamat pagi, apa kabar?" \
        --out docs/pivo-hyperframes/assets.new/pi-id.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src_id"))
sys.path.insert(0, str(ROOT / "experiments"))

from render_student import (  # noqa: E402
    clean_audio_16k,
    features_to_audio,
    master_voiceover_16k,
    split_sentences,
    stitch_audio_chunks,
    write_wav16,
)
from verify_onnx_release import onnx_features  # noqa: E402


def _phonemize_text(lang: str, text: str):
    if lang == "en":
        from pivo.text import phonemize as phon
        return phon(text, strict=False)
    from frontend import phonemize as phon
    return phon(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", choices=["id", "en"], default="id")
    ap.add_argument("--voice-id", type=int, default=0, choices=[0, 1])
    ap.add_argument("--speed", type=float, default=1.0)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--smooth", action="store_true", help="apply original feature smoothing and offline audio cleanup")
    modes.add_argument("--selective", action="store_true", help="apply selective feature smoothing without offline DSP")
    ap.add_argument("--deemphasis", type=float, default=0.85, help="deemphasis coefficient (default: 0.85)")
    ap.add_argument("--warmup-frames", type=int, default=None, help="vocoder warmup frames (default: 4 with --selective, else 0)")
    ap.add_argument("--cepstral-scale", "--sharpen-cepstra", dest="cepstral_scale", type=float, default=None,
                    help="cepstral variance scale (default: 1.15 with --selective, else 1.0)")
    ap.add_argument("--pause-ms", type=int, default=280,
                    help="silence pause between stitched chunks in ms (default: 280; 0 disables chunking)")
    ap.add_argument("--no-chunk", action="store_true", help="disable automatic sentence chunking")
    ap.add_argument("--max-words", type=int, default=16,
                    help="max words per clause before splitting at commas (default: 16)")
    ap.add_argument("--master", action="store_true",
                    help="apply broadcast voiceover DSP chain (80 Hz HPF, +2 dB @ 3 kHz EQ, soft limiter to 0.85 peak)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    if a.pause_ms < 0:
        raise SystemExit("--pause-ms must be >= 0")
    a.out.parent.mkdir(parents=True, exist_ok=True)

    warmup_frames = (4 if a.selective else 0) if a.warmup_frames is None else a.warmup_frames
    cepstral_scale = (1.15 if a.selective else 1.0) if a.cepstral_scale is None else a.cepstral_scale

    use_chunking = (not a.no_chunk) and a.pause_ms > 0
    chunks = split_sentences(a.text, max_words=a.max_words) if use_chunking else [a.text]
    if len(chunks) <= 1:
        pr = _phonemize_text(a.lang, a.text)
        feats = onnx_features(a.model, list(pr.token_ids), a.voice_id, a.speed)
        if not np.isfinite(feats).all():
            raise SystemExit("non-finite features")
        pcm = features_to_audio(a.model, feats, smooth=a.smooth, selective=a.selective,
                                deemphasis_coefficient=a.deemphasis, warmup_frames=warmup_frames,
                                cepstral_scale=cepstral_scale)
        if a.smooth:
            pcm = clean_audio_16k(pcm)
        total_frames = feats.shape[0]
    else:
        pcm_chunks: list[np.ndarray] = []
        total_frames = 0
        for chunk in chunks:
            pr = _phonemize_text(a.lang, chunk)
            feats = onnx_features(a.model, list(pr.token_ids), a.voice_id, a.speed)
            if not np.isfinite(feats).all():
                raise SystemExit("non-finite features")
            seg = features_to_audio(a.model, feats, smooth=a.smooth, selective=a.selective,
                                    deemphasis_coefficient=a.deemphasis, warmup_frames=warmup_frames,
                                    cepstral_scale=cepstral_scale)
            if a.smooth:
                seg = clean_audio_16k(seg)
            pcm_chunks.append(seg)
            total_frames += feats.shape[0]
        pcm = stitch_audio_chunks(pcm_chunks, pause_ms=a.pause_ms, fade_ms=5.0,
                                  normalize_peak=0.0 if a.master else 0.85)

    if a.master:
        pcm = master_voiceover_16k(pcm, target_peak=0.85)
    pcm = np.clip(pcm, -1, 1)
    write_wav16(a.out, pcm)
    print(f"{a.out} {len(pcm) / 16000:.2f}s frames={total_frames} chunks={len(chunks)} peak={np.abs(pcm).max():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
