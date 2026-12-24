#!/bin/bash
# Run the AdamW baseline and sweep matrix-only AdamW-mini learning rates on Qwen3-51M.
# Usage: nohup bash experiments/adamw_mini/run_lr.sh > logs/adamw_mini_lr.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=(qwen3_51m_adamw)
for peak_lr in 2e-3 5e-3 1e-2 2e-2; do
    configs+=("qwen3_51m_adamw_mini_lr${peak_lr}")
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/adamw_mini/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== AdamW-mini sweep complete ==="
