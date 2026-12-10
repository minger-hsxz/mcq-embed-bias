#!/usr/bin/env bash
set -euo pipefail
# Example: randomized-letter triplet pilot on GPU 0.
# Optional local checkpoints:
#   export LLAMA2_PATH=/path/to/Llama-2-7b-hf
#   export QWEN05_PATH=/path/to/Qwen2.5-0.5B-Instruct
#   export E5_PATH=/path/to/e5-base-v2
#   export BGE_PATH=/path/to/bge-base-en-v1.5

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/results_triplet_rand}"
mkdir -p "$OUT_DIR"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

python -u "$ROOT/pilot_60/run_triplet_bias.py" \
  --triplets "$ROOT/data/pilot_60/triplets.jsonl" \
  --out_dir "$OUT_DIR" \
  --batch_size 4 \
  --device cuda \
  --tau 0.70 \
  --seed 42 \
  --models "${MODELS:-qwen05,e5,bge}"
