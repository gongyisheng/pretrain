#!/bin/bash
# Sweep Q/K and V second-moment grouping for AdamW-mini on Qwen3-51M.
# Usage: nohup bash experiments/adamw_mini_per_head/run.sh > logs/adamw_mini_per_head.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for setting in no_per_head qk_per_head qkv_per_head; do
    config="qwen3_51m_adamw_mini_${setting}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamw_mini_per_head/${config}.yaml" "$@"
done
