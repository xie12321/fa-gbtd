#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PYTHON:-python}"
MAIN=experiments/m2_cifar100/vendor/MiTA-DeiT/main.py
BASE="${RUNS_DIR:-experiments/m2_cifar100/runs}"
DATA_PATH="${CIFAR100_DATA:-$HOME/data/cifar100}"

run_gbtd () {
  local out="$BASE/gbtd_pre512_ctx192_n4_w256_b6_shared_diag_r17x17x17_300ep_seed0"
  mkdir -p "$out"
  echo "=== START gbtd_pre512_w256_B6_r17_300ep $(date -Is) ==="
  PYTHONPATH=src:experiments/m2_cifar100:experiments/m2_cifar100/vendor/MiTA-DeiT \
  "$PY" -u "$MAIN" \
    --model deit_tiny_patch4_32 \
    --data-set CIFAR --data-path "$DATA_PATH" --input-size 32 \
    --epochs 300 --batch-size 64 --unscale-lr --lr 5e-4 --warmup-epochs 5 \
    --pool-size 3 --kv-topk 3 --num_workers 4 --device cuda --seed 0 \
    --ffn gbtd --gbct-blocks 4 --gbct-act gelu \
    --gbct-mlp-layers 1 --gbct-mlp-width 256 \
    --gbtd-blocks 6 --gbtd-ranks 17 17 17 \
    --gbtd-shared-vpq --gbtd-core-init diag --gbtd-kernel \
    --gbtd-pre-dim 512 \
    --test-eval-mode final \
    --output_dir "$out" \
    > "$out/train_stdout.log" 2>&1
  echo "=== DONE gbtd_pre512_w256_B6_r17_300ep $(date -Is) RC=$? ==="
}

run_swiglu () {
  local out="$BASE/swiglu_h768_300ep_seed0"
  mkdir -p "$out"
  echo "=== START swiglu_h768_300ep $(date -Is) ==="
  PYTHONPATH=src:experiments/m2_cifar100:experiments/m2_cifar100/vendor/MiTA-DeiT \
  "$PY" -u "$MAIN" \
    --model deit_tiny_patch4_32 \
    --data-set CIFAR --data-path "$DATA_PATH" --input-size 32 \
    --epochs 300 --batch-size 64 --unscale-lr --lr 5e-4 --warmup-epochs 5 \
    --pool-size 3 --kv-topk 3 --num_workers 4 --device cuda --seed 0 \
    --ffn swiglu --swiglu-hidden 768 \
    --test-eval-mode final \
    --output_dir "$out" \
    > "$out/train_stdout.log" 2>&1
  echo "=== DONE swiglu_h768_300ep $(date -Is) RC=$? ==="
}

run_gbtd
run_swiglu
echo "PRE512_W256_B6_R17_VS_SWIGLU_H768_300EP_RC=0"
