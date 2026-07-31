# MiniMind Zero 4090 Training

This is the minimal from-scratch path for a 26M MiniMind2-Small chat model.

## 1. Environment

Use Python 3.10+ on a CUDA machine, then install dependencies from the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Verify CUDA:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
PY
```

## 2. Download Data

```bash
bash scripts/download_zero_data.sh
```

This downloads:

- `dataset/pretrain_t2t_mini.jsonl`
- `dataset/sft_t2t_mini.jsonl`

If Hugging Face is slow, mirror the files manually into `dataset/` from:

- `https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files`
- `https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main`

## 3. Train

Single 4090:

```bash
bash scripts/train_4090_zero.sh
```

Expected output:

- `out/pretrain_512.pth`
- `out/full_sft_512.pth`
- resumable checkpoints under `checkpoints/`

Resume manually if interrupted:

```bash
cd trainer
python train_pretrain.py --from_resume 1
python train_full_sft.py --from_resume 1
```

## Tuning

Override defaults with environment variables:

```bash
PRETRAIN_BATCH_SIZE=48 SFT_BATCH_SIZE=24 USE_COMPILE=1 bash scripts/train_4090_zero.sh
```

Use smaller batches if CUDA OOM occurs:

```bash
PRETRAIN_BATCH_SIZE=16 SFT_BATCH_SIZE=8 bash scripts/train_4090_zero.sh
```
