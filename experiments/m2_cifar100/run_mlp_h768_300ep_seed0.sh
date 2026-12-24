#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PYTHON:-python}"
MAIN=experiments/m2_cifar100/vendor/MiTA-DeiT/main.py
BASE="${RUNS_DIR:-experiments/m2_cifar100/runs}"
DATA_PATH="${CIFAR100_DATA:-$HOME/data/cifar100}"
OUT="$BASE/mlp_h768_300ep_seed0"
mkdir -p "$OUT"

echo "=== START original DeiT MLP h768 300ep $(date -Is) ==="
PYTHONPATH=src:experiments/m2_cifar100:experiments/m2_cifar100/vendor/MiTA-DeiT \
"$PY" -u "$MAIN" \
  --model deit_tiny_patch4_32 \
  --data-set CIFAR --data-path "$DATA_PATH" --input-size 32 \
  --epochs 300 --batch-size 64 --unscale-lr --lr 5e-4 --warmup-epochs 5 \
  --pool-size 3 --kv-topk 3 --num_workers 4 --device cuda --seed 0 \
  --ffn mlp \
  --test-eval-mode final \
  --output_dir "$OUT" \
  > "$OUT/train_stdout.log" 2>&1
echo "=== DONE original DeiT MLP h768 300ep $(date -Is) RC=0 ==="
