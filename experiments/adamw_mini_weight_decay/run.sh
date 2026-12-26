#!/bin/bash
# Sweep AdamW-mini weight decay on Qwen3-51M with AdamW fallback decay fixed at 0.05.
# Usage: nohup bash experiments/adamw_mini_weight_decay/run.sh > logs/adamw_mini_weight_decay.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for weight_decay in 0.02 0.05 0.1 0.2; do
    config="qwen3_51m_adamw_mini_wd_${weight_decay}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamw_mini_weight_decay/${config}.yaml" "$@"
done
