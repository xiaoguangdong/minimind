#!/bin/sh
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
cd "$ROOT_DIR/trainer"

PYTHON_BIN="${PYTHON_BIN:-python3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

HIDDEN_SIZE="${HIDDEN_SIZE:-512}"
NUM_LAYERS="${NUM_LAYERS:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-340}"

PRETRAIN_BATCH_SIZE="${PRETRAIN_BATCH_SIZE:-32}"
PRETRAIN_ACCUM_STEPS="${PRETRAIN_ACCUM_STEPS:-8}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-1}"

SFT_BATCH_SIZE="${SFT_BATCH_SIZE:-16}"
SFT_ACCUM_STEPS="${SFT_ACCUM_STEPS:-1}"
SFT_EPOCHS="${SFT_EPOCHS:-2}"

NUM_WORKERS="${NUM_WORKERS:-8}"
DTYPE="${DTYPE:-bfloat16}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1000}"
LOG_INTERVAL="${LOG_INTERVAL:-100}"
USE_COMPILE="${USE_COMPILE:-0}"

require_file() {
  path="$1"
  if [ ! -s "$path" ]; then
    echo "missing required file: $path" >&2
    echo "run: bash scripts/download_zero_data.sh" >&2
    exit 1
  fi
}

PRETRAIN_DATA="${PRETRAIN_DATA:-$ROOT_DIR/dataset/pretrain_t2t_mini.jsonl}"
SFT_DATA="${SFT_DATA:-$ROOT_DIR/dataset/sft_t2t_mini.jsonl}"

require_file "$PRETRAIN_DATA"
require_file "$SFT_DATA"

"$PYTHON_BIN" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. Run this on a CUDA machine with a CUDA PyTorch build.")
print("cuda:", torch.cuda.get_device_name(0))
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
cap = torch.cuda.get_device_capability(0)
print("cuda capability:", cap)
if cap >= (12, 0):
    cuda_version = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
    if cuda_version < (12, 8):
        raise SystemExit("RTX 50-series/Blackwell needs a PyTorch wheel built with CUDA 12.8+.")
PY

run_train() {
  script="$1"
  shift

  if [ "$NPROC_PER_NODE" = "1" ]; then
    "$PYTHON_BIN" "$script" "$@"
  else
    torchrun --nproc_per_node "$NPROC_PER_NODE" "$script" "$@"
  fi
}

echo "== pretrain MiniMind2-Small =="
run_train train_pretrain.py \
  --epochs "$PRETRAIN_EPOCHS" \
  --batch_size "$PRETRAIN_BATCH_SIZE" \
  --accumulation_steps "$PRETRAIN_ACCUM_STEPS" \
  --hidden_size "$HIDDEN_SIZE" \
  --num_hidden_layers "$NUM_LAYERS" \
  --max_seq_len "$MAX_SEQ_LEN" \
  --num_workers "$NUM_WORKERS" \
  --dtype "$DTYPE" \
  --save_interval "$SAVE_INTERVAL" \
  --log_interval "$LOG_INTERVAL" \
  --use_compile "$USE_COMPILE" \
  --data_path "$PRETRAIN_DATA" \
  --from_weight none

echo "== full SFT MiniMind2-Small =="
run_train train_full_sft.py \
  --epochs "$SFT_EPOCHS" \
  --batch_size "$SFT_BATCH_SIZE" \
  --accumulation_steps "$SFT_ACCUM_STEPS" \
  --hidden_size "$HIDDEN_SIZE" \
  --num_hidden_layers "$NUM_LAYERS" \
  --max_seq_len "$MAX_SEQ_LEN" \
  --num_workers "$NUM_WORKERS" \
  --dtype "$DTYPE" \
  --save_interval "$SAVE_INTERVAL" \
  --log_interval "$LOG_INTERVAL" \
  --use_compile "$USE_COMPILE" \
  --data_path "$SFT_DATA" \
  --from_weight pretrain

echo "done. final weight should be under: $ROOT_DIR/out/full_sft_${HIDDEN_SIZE}.pth"
