#!/bin/bash
# Sweep Q/K and V second-moment grouping for AdamC-mini on Qwen3-51M.
# Usage: nohup bash experiments/adamc_mini_pre_head/run.sh > logs/adamc_mini_pre_head.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=()
for qk_pre_head in on off; do
    for v_pre_head in on off; do
        configs+=("qwen3_51m_adamc_mini_qk_pre_head_${qk_pre_head}_v_pre_head_${v_pre_head}")
    done
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/adamc_mini_pre_head/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== AdamC-mini per-head sweep complete ==="
