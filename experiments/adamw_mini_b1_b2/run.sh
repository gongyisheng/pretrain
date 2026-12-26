#!/bin/bash
# Sweep AdamW-mini betas on Qwen3-51M with AdamW fallback betas fixed at (0.9, 0.99).
# Usage: nohup bash experiments/adamw_mini_b1_b2/run.sh > logs/adamw_mini_b1_b2.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for beta1 in 0.9 0.95 0.99; do
    for beta2 in 0.95 0.99 0.999; do
        config="qwen3_51m_adamw_mini_b1_${beta1}_b2_${beta2}"
        echo "=== ${config} ==="
        uv run python scripts/train.py --config "experiments/adamw_mini_b1_b2/${config}.yaml" "$@"
    done
done
