#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-"$ROOT_DIR/dataset"}"
BASE_URL="${MINIMIND_DATA_BASE_URL:-https://www.modelscope.cn/api/v1/datasets/gongjy/minimind_dataset/repo?Source=SDK&Revision=master&View=False&FilePath=}"

FILES=(
  "pretrain_t2t_mini.jsonl"
  "sft_t2t_mini.jsonl"
)

mkdir -p "$DATA_DIR"

download_one() {
  local name="$1"
  local url="$BASE_URL$name"
  local dst="$DATA_DIR/$name"

  if [[ -s "$dst" ]]; then
    echo "exists: $dst"
    return 0
  fi

  echo "downloading: $url"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 5 --retry-delay 3 -C - -o "$dst" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -c -O "$dst" "$url"
  else
    echo "curl or wget is required" >&2
    exit 1
  fi

  test -s "$dst"
}

for file in "${FILES[@]}"; do
  download_one "$file"
done

echo "dataset ready:"
ls -lh "$DATA_DIR"/pretrain_t2t_mini.jsonl "$DATA_DIR"/sft_t2t_mini.jsonl
