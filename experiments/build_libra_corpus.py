"""Generate an Indonesian dual-voice teacher corpus using Libra-TTS ONNX.

Selects deduplicated Indonesian sentences from ``experiments/text/*.jsonl``,
validates them with ``src_id/frontend.py``, synthesizes 24 kHz PCM16 WAVs
in parallel using Libra-TTS, and writes ``libra_meta.jsonl`` ready for
``experiments/prepare_human_corpus.py``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src_id"))

import frontend  # noqa: E402


DEFAULT_MANIFESTS = (
    "experiments/text/extra_v11_id.jsonl",
    "experiments/text/extra_v10_id.jsonl",
    "experiments/text/extra_id_v6.jsonl",
    "experiments/text/extra_v9_id.jsonl",
    "experiments/text/extra_v8_id.jsonl",
    "experiments/text/domain_manifest.jsonl",
)


def write_wav_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.0:
        arr = arr * (0.9 / peak)
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def collect_sentences(manifest_paths: list[Path], limit: int) -> list[dict]:
    selected: list[dict] = []
    seen_norm: set[str] = set()
    for mpath in manifest_paths:
        if not mpath.exists():
            continue
        with mpath.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                raw_text = str(row.get("text", "")).strip()
                if not raw_text:
                    continue
                try:
                    pr = frontend.phonemize(raw_text)
                except frontend.FrontendError:
                    continue
                norm_key = pr.normalized_text.lower()
                if norm_key in seen_norm or len(pr.token_ids) < 6:
                    continue
                seen_norm.add(norm_key)
                split = row.get("split", "train")
                if split not in ("train", "val"):
                    split = "train"
                selected.append({
                    "base_id": f"{mpath.stem}_{row.get('id', len(selected))}",
                    "text": pr.normalized_text,
                    "split": split,
                })
                if limit > 0 and len(selected) >= limit:
                    return selected
    return selected


def _worker_main(model_dir: str | None, backend: str, threads: int, batch_size: int,
                 lang: str, style: str | None, wav_dir: str,
                 task_q: mp.Queue, res_q: mp.Queue) -> None:
    from libra_tts import LibraTTS

    kwargs_init: dict = {"model": model_dir, "backend": backend}
    if backend == "onnx":
        kwargs_init["threads"] = threads
    elif backend == "cuda":
        kwargs_init["batch_size"] = batch_size
    tts = LibraTTS(**kwargs_init)
    sr = int(tts.sample_rate)
    out_root = Path(wav_dir)
    while True:
        item = task_q.get()
        if item is None:
            return
        cid, text, voice_name, seed = item
        wav_path = out_root / f"{cid}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 44:
            res_q.put(("skip", cid, str(wav_path)))
            continue
        try:
            kwargs = {"voice": voice_name, "lang": lang, "seed": seed}
            if style:
                kwargs["style"] = style
            wav = tts.synthesize(text, **kwargs)
            write_wav_pcm16(wav_path, wav, sr)
            dur = float(len(wav)) / sr
            res_q.put(("ok", cid, f"{dur:.2f}s"))
        except Exception as exc:  # noqa: BLE001
            res_q.put(("err", cid, f"{type(exc).__name__}: {exc}"))


def parse_voice_specs(specs: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for s in specs:
        if ":" not in s:
            raise ValueError(f"voice spec must be NAME:ID, got {s!r}")
        name, vid = s.split(":", 1)
        out.append((name.strip(), int(vid)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--libra-dir", default=r"E:\test\tts-test\libra-tts-exp\models\libra_opt\hybrid_int4_bs64",
                    help="local Libra model dir or HF repo id (pass 'hf' with --backend cuda for default HF PyTorch weights)")
    ap.add_argument("--backend", choices=["onnx", "cuda", "auto"], default="onnx",
                    help="Libra-TTS inference backend (use 'cuda' for PyTorch GPU)")
    ap.add_argument("--batch-size", type=int, default=64, help="GPU batch size when --backend cuda")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "data" / "libra_raw")
    ap.add_argument("--manifests", nargs="+", type=Path,
                    default=[ROOT / p for p in DEFAULT_MANIFESTS])
    ap.add_argument("--voices", nargs="+", default=["nina:0", "omar:1"])
    ap.add_argument("--limit", type=int, default=500, help="unique Indonesian sentences (0 = all)")
    ap.add_argument("--style", default="", help="optional Libra style (e.g. warm)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2, help="ONNX threads per worker")
    ap.add_argument("--extra-site", default="", help="optional extra site-packages dir (e.g. libra-tts-exp venv)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.extra_site.strip():
        sys.path.append(args.extra_site.strip())

    voices = parse_voice_specs(args.voices)
    sentences = collect_sentences(args.manifests, args.limit)
    if not sentences:
        raise SystemExit("no valid Indonesian sentences found")

    out_dir = args.out.resolve()
    wav_dir = out_dir / "wav24"
    wav_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "libra_meta.jsonl"

    jobs: list[tuple[str, str, str, int]] = []
    meta_rows: list[dict] = []
    for idx, sent in enumerate(sentences):
        for voice_name, voice_id in voices:
            cid = f"{voice_name}_{idx:04d}_{sent['base_id']}"
            jobs.append((cid, sent["text"], voice_name, args.seed + idx + voice_id * 1000))
            meta_rows.append({
                "id": cid,
                "wav_path": str(wav_dir / f"{cid}.wav"),
                "text": sent["text"],
                "voice_id": voice_id,
                "split": sent["split"],
            })

    n_train = sum(1 for r in meta_rows if r["split"] == "train")
    n_val = sum(1 for r in meta_rows if r["split"] == "val")
    print(f"sentences={len(sentences)} voices={len(voices)} total_clips={len(jobs)} "
          f"train={n_train} val={n_val} jobs={args.jobs}")

    style = args.style.strip() or None
    model_arg = None if args.libra_dir.strip().lower() in ("", "hf", "auto") else args.libra_dir
    if args.backend == "cuda" and "hybrid_int4" in (model_arg or ""):
        model_arg = None
    workers_n = 1 if args.backend == "cuda" else args.jobs

    ok_ids: set[str] = set()
    err_count = 0
    if workers_n == 1:
        from libra_tts import LibraTTS

        kwargs_init: dict = {"model": model_arg, "backend": args.backend}
        if args.backend == "onnx":
            kwargs_init["threads"] = args.threads
        elif args.backend == "cuda":
            kwargs_init["batch_size"] = args.batch_size
        tts = LibraTTS(**kwargs_init)
        sr = int(tts.sample_rate)
        for done, (cid, text, voice_name, seed) in enumerate(jobs, 1):
            wav_path = wav_dir / f"{cid}.wav"
            if wav_path.exists() and wav_path.stat().st_size > 44:
                ok_ids.add(cid)
            else:
                try:
                    kwargs = {"voice": voice_name, "lang": "id", "seed": seed}
                    if style:
                        kwargs["style"] = style
                    wav = tts.synthesize(text, **kwargs)
                    write_wav_pcm16(wav_path, wav, sr)
                    ok_ids.add(cid)
                except Exception as exc:  # noqa: BLE001
                    err_count += 1
                    print(f"ERR {cid}: {type(exc).__name__}: {exc}", flush=True)
            if done % 50 == 0 or done == len(jobs):
                print(f"progress {done}/{len(jobs)} ok={len(ok_ids)} err={err_count}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        task_q: mp.Queue = ctx.Queue()
        res_q: mp.Queue = ctx.Queue()
        for j in jobs:
            task_q.put(j)
        for _ in range(workers_n):
            task_q.put(None)

        workers = [
            ctx.Process(
                target=_worker_main,
                args=(model_arg, args.backend, args.threads, args.batch_size, "id", style, str(wav_dir), task_q, res_q),
            )
            for _ in range(workers_n)
        ]
        for w in workers:
            w.start()

        for done in range(1, len(jobs) + 1):
            status, cid, info = res_q.get()
            if status in ("ok", "skip"):
                ok_ids.add(cid)
            else:
                err_count += 1
                print(f"ERR {cid}: {info}", flush=True)
            if done % 50 == 0 or done == len(jobs):
                print(f"progress {done}/{len(jobs)} ok={len(ok_ids)} err={err_count}", flush=True)

        for w in workers:
            w.join()

    kept_rows = [r for r in meta_rows if r["id"] in ok_ids]
    with meta_path.open("w", encoding="utf-8") as fh:
        for r in kept_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"DONE meta={meta_path} kept={len(kept_rows)} err={err_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
