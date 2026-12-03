#!/usr/bin/env bash
set -euo pipefail

# Idempotent Google Colab GPU runner for PiVo-ID v12 training, ONNX export,
# release verification, listening sample rendering, and Drive backup.

REPO_DIR="${REPO_DIR:-/content/pivo1-4m}"
DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/pivo-id-v12}"
DATA_MANIFEST="${DATA_MANIFEST:-$REPO_DIR/experiments/data/pilot_v11/manifest.jsonl}"
INIT_CKPT="${INIT_CKPT:-$REPO_DIR/experiments/runs/pilot_v11/best.pt}"
INIT_CKPT_KIND="${INIT_CKPT_KIND:-auto}" # auto | init | pivo
OUT_DIR="${OUT_DIR:-$DRIVE_DIR/runs/v12}"
PIVO_DIR="${PIVO_DIR:-$REPO_DIR/PiVo-1.4M}"
ALIGNER_DIR="${ALIGNER_DIR:-indonesian-nlp/wav2vec2-indonesian-javanese-sundanese}"
EXPORT_DIR="${EXPORT_DIR:-$REPO_DIR/experiments/models/pivo-id-v12}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

STEPS="${STEPS:-4000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LR="${LR:-2e-5}"
MIN_LR="${MIN_LR:-2e-6}"
WARMUP="${WARMUP:-150}"
DURATION_WEIGHT="${DURATION_WEIGHT:-0.3}"
DELTA_WEIGHT="${DELTA_WEIGHT:-0.5}"
CHANNEL_WEIGHTS="${CHANNEL_WEIGHTS:-fargan-clean}"
EVAL_EVERY="${EVAL_EVERY:-200}"
SAVE_EVERY="${SAVE_EVERY:-200}"
AMP="${AMP:-none}"

SAMPLES_DIR="${SAMPLES_DIR:-$OUT_DIR/samples}"
RELEASE_ZIP="${RELEASE_ZIP:-$DRIVE_DIR/pivo-id-v12-onnx.zip}"

if [[ ! -d "$REPO_DIR" ]]; then
  echo "error: REPO_DIR not found: $REPO_DIR" >&2
  exit 1
fi
if [[ ! -f "$DATA_MANIFEST" ]]; then
  echo "error: DATA_MANIFEST not found: $DATA_MANIFEST" >&2
  exit 1
fi

mkdir -p "$OUT_DIR" "$SAMPLES_DIR" "$DRIVE_DIR/samples"
cd "$REPO_DIR"

COMMON_TRAIN_ARGS=(
  --data "$DATA_MANIFEST"
  --out "$OUT_DIR"
  --steps "$STEPS"
  --batch-size "$BATCH_SIZE"
  --lr "$LR"
  --min-lr "$MIN_LR"
  --warmup "$WARMUP"
  --duration-weight "$DURATION_WEIGHT"
  --delta-weight "$DELTA_WEIGHT"
  --channel-weights "$CHANNEL_WEIGHTS"
  --eval-every "$EVAL_EVERY"
  --save-every "$SAVE_EVERY"
  --amp "$AMP"
)

if [[ -f "$OUT_DIR/last.pt" ]]; then
  echo "[v12] Resuming from existing checkpoint: $OUT_DIR/last.pt"
  "$PYTHON_BIN" -I src_id/train.py \
    --resume auto \
    "${COMMON_TRAIN_ARGS[@]}"
else
  if [[ ! -f "$INIT_CKPT" ]]; then
    echo "error: INIT_CKPT not found: $INIT_CKPT" >&2
    exit 1
  fi
  CKPT_FLAG="--init-ckpt"
  if [[ "$INIT_CKPT_KIND" == "pivo" ]]; then
    CKPT_FLAG="--pivo-ckpt"
  elif [[ "$INIT_CKPT_KIND" == "auto" && "$(basename "$INIT_CKPT")" == "acoustic.pt" ]]; then
    CKPT_FLAG="--pivo-ckpt"
  fi
  echo "[v12] Warm-starting from $INIT_CKPT ($CKPT_FLAG)"
  "$PYTHON_BIN" -I src_id/train.py \
    "$CKPT_FLAG" "$INIT_CKPT" \
    --reset-feature-stats \
    "${COMMON_TRAIN_ARGS[@]}"
fi

BEST_CKPT="$OUT_DIR/best.pt"
if [[ ! -f "$BEST_CKPT" ]]; then
  BEST_CKPT="$OUT_DIR/last.pt"
fi
echo "[v12] Exporting ONNX from: $BEST_CKPT -> $EXPORT_DIR"
rm -rf "$EXPORT_DIR"
"$PYTHON_BIN" -I experiments/export_onnx.py \
  --ckpt "$BEST_CKPT" \
  --pivo-dir "$PIVO_DIR" \
  --out "$EXPORT_DIR" \
  --name "PiVo-ID-1.4M-v12"

# verify_onnx_release.py loads the CTC aligner with local_files_only=True, so
# resolve a Hugging Face model ID to its cached local snapshot directory first.
RESOLVED_ALIGNER="$ALIGNER_DIR"
if [[ ! -d "$RESOLVED_ALIGNER" ]]; then
  echo "[v12] Caching CTC aligner locally: $ALIGNER_DIR"
  RESOLVED_ALIGNER="$("$PYTHON_BIN" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$ALIGNER_DIR'))")"
fi

VERIFY_WAV="$SAMPLES_DIR/verify_id_v12.wav"
rm -f "$VERIFY_WAV"
echo "[v12] Running ONNX release verification gate (Indonesian CTC readback)"
"$PYTHON_BIN" -I experiments/verify_onnx_release.py \
  --model "$EXPORT_DIR" \
  --lang id \
  --voice-id 0 \
  --aligner-dir "$RESOLVED_ALIGNER" \
  --text "Selamat pagi, apa kabar? Layanan administrasi kampus dibuka pada hari Senin." \
  --out "$VERIFY_WAV"

echo "[v12] Rendering listening samples (--selective --deemphasis 0.88 --warmup-frames 4)"
SAMPLE_PI="$SAMPLES_DIR/sample_v12_pi_id.wav"
SAMPLE_VO="$SAMPLES_DIR/sample_v12_vo_id.wav"
rm -f "$SAMPLE_PI" "$SAMPLE_VO"

"$PYTHON_BIN" -I experiments/render_narration.py \
  --model "$EXPORT_DIR" \
  --lang id \
  --voice-id 0 \
  --selective \
  --deemphasis 0.88 \
  --warmup-frames 4 \
  --text "Selamat pagi, saya Pi. Layanan administrasi kampus dibuka pada hari Senin pukul delapan pagi." \
  --out "$SAMPLE_PI"

"$PYTHON_BIN" -I experiments/render_narration.py \
  --model "$EXPORT_DIR" \
  --lang id \
  --voice-id 1 \
  --selective \
  --deemphasis 0.88 \
  --warmup-frames 4 \
  --text "Halo, saya Vo. Suara bahasa Indonesia ini dilatih di Google Colab dengan fitur FARGAN bersih." \
  --out "$SAMPLE_VO"

echo "[v12] Packaging ONNX release zip -> $RELEASE_ZIP"
rm -f "$RELEASE_ZIP"
"$PYTHON_BIN" - "$EXPORT_DIR" "$RELEASE_ZIP" <<'PY'
import sys
import zipfile
from pathlib import Path

src = Path(sys.argv[1]).resolve()
dst = Path(sys.argv[2]).resolve()
dst.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(src.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(src.parent))
print(f"wrote {dst} ({dst.stat().st_size / (1024 * 1024):.2f} MiB)")
PY

cp -f "$VERIFY_WAV" "$SAMPLE_PI" "$SAMPLE_VO" "$DRIVE_DIR/samples/"
echo "[v12] Done. Release zip: $RELEASE_ZIP | Samples: $DRIVE_DIR/samples/"
