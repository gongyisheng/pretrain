#!/bin/bash
# Compare SwiGLU and SiTU-GLU with and without squaring the gate activation.
# Usage: nohup bash experiments/situglu/run_coarse.sh > logs/situglu_coarse.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=()
for family in swiglu situglu; do
    for suffix in "" 2; do
        configs+=("experiments/situglu/qwen3_51m_${family}${suffix}.yaml")
    done
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "$config" "$@"
done
