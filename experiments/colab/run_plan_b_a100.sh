#!/usr/bin/env bash
set -euo pipefail

# Idempotent Google Colab A100/L4 runner for PiVo-ID Plan B
# (wide acoustic model: width=192, decoder_layers=4, ~3.75M total params,
# unchanged 3.1 MB FARGAN vocoder).

REPO_DIR="${REPO_DIR:-/content/pivo1-4m}"
CORPUS_DIR="${CORPUS_DIR:-/content/corpus}"
DRIVE_OUT="${DRIVE_OUT:-/content/drive/MyDrive/pivo-plan-b}"
PIVO_DIR="${PIVO_DIR:-$REPO_DIR/PiVo-1.4M}"
ALIGNER_DIR="${ALIGNER_DIR:-indonesian-nlp/wav2vec2-indonesian-javanese-sundanese}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

STEPS="${STEPS:-60000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
AMP="${AMP:-bf16}"
LR="${LR:-4e-4}"
MIN_LR="${MIN_LR:-4e-5}"
WARMUP="${WARMUP:-1000}"

WIDTH="${WIDTH:-192}"
DECODER_LAYERS="${DECODER_LAYERS:-4}"
CHANNEL_WEIGHTS="${CHANNEL_WEIGHTS:-fargan-clean}"
STD_WEIGHT="${STD_WEIGHT:-0.35}"
DELTA_WEIGHT="${DELTA_WEIGHT:-0.25}"
EVAL_EVERY="${EVAL_EVERY:-500}"
SAVE_EVERY="${SAVE_EVERY:-500}"
LOG_EVERY="${LOG_EVERY:-50}"
NUM_WORKERS="${NUM_WORKERS:-4}"

export TORCH_ALLOW_TF32="${TORCH_ALLOW_TF32:-1}"
export NVIDIA_TF32_OVERRIDE="${NVIDIA_TF32_OVERRIDE:-1}"

RUN_DIR="${RUN_DIR:-$DRIVE_OUT/run}"
EXPORT_DIR="${EXPORT_DIR:-$DRIVE_OUT/model}"
RELEASE_ZIP="${RELEASE_ZIP:-$DRIVE_OUT/pivo-id-plan-b-w192-d4-onnx.zip}"
MODEL_NAME="${MODEL_NAME:-PiVo-ID-PlanB-w192-d4}"

if [[ ! -d "$REPO_DIR" ]]; then
  echo "error: REPO_DIR not found: $REPO_DIR" >&2
  exit 1
fi

if [[ -f "$CORPUS_DIR" ]]; then
  DATA_MANIFEST="$CORPUS_DIR"
else
  DATA_MANIFEST="$CORPUS_DIR/manifest.jsonl"
fi

if [[ ! -f "$DATA_MANIFEST" ]]; then
  echo "error: manifest.jsonl not found: $DATA_MANIFEST" >&2
  exit 1
fi

mkdir -p "$DRIVE_OUT" "$RUN_DIR"
cd "$REPO_DIR"

COMMON_TRAIN_ARGS=(
  --data "$DATA_MANIFEST"
  --out "$RUN_DIR"
  --steps "$STEPS"
  --batch-size "$BATCH_SIZE"
  --amp "$AMP"
  --lr "$LR"
  --min-lr "$MIN_LR"
  --warmup "$WARMUP"
  --channel-weights "$CHANNEL_WEIGHTS"
  --std-weight "$STD_WEIGHT"
  --delta-weight "$DELTA_WEIGHT"
  --log-every "$LOG_EVERY"
  --eval-every "$EVAL_EVERY"
  --save-every "$SAVE_EVERY"
  --num-workers "$NUM_WORKERS"
)

if [[ -f "$RUN_DIR/last.pt" ]]; then
  echo "[plan-b] Resuming from existing checkpoint: $RUN_DIR/last.pt"
  "$PYTHON_BIN" -I src_id/train.py \
    --resume auto \
    "${COMMON_TRAIN_ARGS[@]}"
elif [[ -f "$RUN_DIR/latest.pt" ]]; then
  echo "[plan-b] Resuming from existing checkpoint: $RUN_DIR/latest.pt"
  "$PYTHON_BIN" -I src_id/train.py \
    --resume "$RUN_DIR/latest.pt" \
    "${COMMON_TRAIN_ARGS[@]}"
elif [[ -f "$RUN_DIR/best.pt" ]]; then
  echo "[plan-b] Resuming from existing checkpoint: $RUN_DIR/best.pt"
  "$PYTHON_BIN" -I src_id/train.py \
    --resume "$RUN_DIR/best.pt" \
    "${COMMON_TRAIN_ARGS[@]}"
else
  echo "[plan-b] Starting from scratch (width=$WIDTH, decoder_layers=$DECODER_LAYERS, steps=$STEPS)"
  "$PYTHON_BIN" -I src_id/train.py \
    --from-scratch \
    --width "$WIDTH" \
    --decoder-layers "$DECODER_LAYERS" \
    "${COMMON_TRAIN_ARGS[@]}"
fi

if [[ ! -f "$PIVO_DIR/onnx/vocoder_step.onnx" ]]; then
  echo "[plan-b] Fetching base empero-ai/PiVo-1.4M vocoder & frontend -> $PIVO_DIR"
  "$PYTHON_BIN" - "$PIVO_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(repo_id="empero-ai/PiVo-1.4M", local_dir=sys.argv[1])
PY
fi

BEST_CKPT="$RUN_DIR/best.pt"
if [[ ! -f "$BEST_CKPT" ]]; then
  if [[ -f "$RUN_DIR/last.pt" ]]; then
    BEST_CKPT="$RUN_DIR/last.pt"
  else
    BEST_CKPT="$RUN_DIR/latest.pt"
  fi
fi

echo "[plan-b] Exporting ONNX from $BEST_CKPT -> $EXPORT_DIR"
rm -rf "$EXPORT_DIR"
"$PYTHON_BIN" -I experiments/export_onnx.py \
  --ckpt "$BEST_CKPT" \
  --pivo-dir "$PIVO_DIR" \
  --out "$EXPORT_DIR" \
  --name "$MODEL_NAME"

# verify_onnx_release.py loads the CTC aligner with local_files_only=True.
RESOLVED_ALIGNER="$ALIGNER_DIR"
if [[ ! -d "$RESOLVED_ALIGNER" ]]; then
  echo "[plan-b] Caching CTC aligner locally: $ALIGNER_DIR"
  RESOLVED_ALIGNER="$("$PYTHON_BIN" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$ALIGNER_DIR'))")"
fi

VERIFY_WAV="$RUN_DIR/verify_plan_b_id.wav"
rm -f "$VERIFY_WAV"
echo "[plan-b] Running ONNX release verification gate (Indonesian CTC readback)"
"$PYTHON_BIN" -I experiments/verify_onnx_release.py \
  --model "$EXPORT_DIR" \
  --lang id \
  --voice-id 0 \
  --aligner-dir "$RESOLVED_ALIGNER" \
  --text "Selamat pagi, apa kabar? Layanan administrasi kampus dibuka pada hari Senin." \
  --out "$VERIFY_WAV"

echo "[plan-b] Packaging ONNX release zip -> $RELEASE_ZIP"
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

echo "[plan-b] Done. Model: $EXPORT_DIR | Release zip: $RELEASE_ZIP"
