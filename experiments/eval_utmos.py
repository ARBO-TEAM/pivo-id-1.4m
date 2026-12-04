"""Evaluate naturalness / acoustic clarity of rendered WAV folders using UTMOS22 Strong.

Uses ``tarepan/SpeechMOS:v1.2.0`` (``utmos22_strong``) via ``torch.hub``,
matching the UTMOS setup in ``libra-tts-exp``. Outputs per-file scores
and per-folder mean/std/min/max to stdout and an optional JSON report.
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch


def read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got sampwidth={sw}")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n_out = max(1, int(round(len(pcm) * 16000 / sr)))
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def score_folder(predictor: torch.nn.Module, device: str, folder: Path,
                 pattern: str = "*.wav") -> dict:
    wavs = sorted(folder.glob(pattern))
    if not wavs:
        raise FileNotFoundError(f"no {pattern} files in {folder}")
    per_file: list[dict] = []
    scores: list[float] = []
    for wav_path in wavs:
        audio = read_wav_16k(wav_path)
        if audio.size < 1600:
            continue
        with torch.no_grad():
            t = torch.from_numpy(audio).unsqueeze(0).to(device)
            score = float(predictor(t, 16000).item())
        scores.append(score)
        per_file.append({"file": wav_path.name, "utmos": round(score, 4)})
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "folder": str(folder),
        "count": len(scores),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "files": per_file,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path, help="folders containing WAV files to score")
    ap.add_argument("--pattern", default="*.wav")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    predictor = predictor.to(args.device).eval()

    results = []
    for folder in args.folders:
        res = score_folder(predictor, args.device, folder, pattern=args.pattern)
        results.append(res)
        print(f"=== {folder} (n={res['count']}) | mean={res['mean']:.4f} +/- {res['std']:.4f} "
              f"(min={res['min']:.4f}, max={res['max']:.4f}) ===")
        for item in res["files"]:
            print(f"  {item['file']:32s} {item['utmos']:.4f}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"saved {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
