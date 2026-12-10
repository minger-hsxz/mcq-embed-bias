#!/usr/bin/env bash
set -euo pipefail
# Lexical (TF-IDF) label-remap probe; no GPU required.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/tfidf_direct_balanced_dev}"
cd "$ROOT/experiments/label_remap"
python run.py \
  --out "$OUT_DIR" \
  --scope full \
  --per-category 30 \
  --style direct \
  --balanced-wording
