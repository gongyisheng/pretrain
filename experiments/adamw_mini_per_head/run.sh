#!/bin/bash
# Sweep Q/K and V second-moment grouping for AdamW-mini on Qwen3-51M.
# Usage: nohup bash experiments/adamw_mini_per_head/run.sh > logs/adamw_mini_per_head.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=()
for qk_pre_head in on off; do
    for v_pre_head in on off; do
        configs+=("qwen3_51m_adamw_mini_qk_pre_head_${qk_pre_head}_v_pre_head_${v_pre_head}")
    done
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/adamw_mini_per_head/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== AdamW-mini per-head sweep complete ==="
