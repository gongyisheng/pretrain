#!/bin/bash
# Compare AdamC and AdamC-mini across learning rates and parameter groups on Qwen3-51M.
# Usage: nohup bash experiments/adamc_mini/run.sh > logs/adamc_mini.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=(qwen3_51m_adamc)
for peak_lr in 2e-3 5e-3 1e-2 2e-2; do
    configs+=("qwen3_51m_adamc_mini_lr${peak_lr}")
done
configs+=(qwen3_51m_adamc_mini_lr1e-2_fallback_only)

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/adamc_mini/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== AdamC-mini sweep complete ==="
