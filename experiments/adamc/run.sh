#!/bin/bash
# Run the AdamW baseline and the Qwen3-51M AdamC learning-rate sweep.
# Usage: nohup bash experiments/adamc/run.sh > logs/adamc_51m.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=(qwen3_51m_adamw_lr1e-2)
for peak_lr in 2e-3 5e-3 1e-2 2e-2; do
    configs+=("qwen3_51m_adamc_lr${peak_lr}")
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/adamc/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== AdamC learning-rate sweep complete ==="
