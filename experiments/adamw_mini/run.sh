#!/bin/bash
# Sweep matrix-only AdamW-mini learning rates and compare parameter groups at 1e-2 on Qwen3-51M.
# Usage: nohup bash experiments/adamw_mini/run.sh > logs/adamw_mini.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=(qwen3_51m_adamw)
for peak_lr in 2e-3 5e-3 1e-2 2e-2; do
    configs+=("qwen3_51m_adamw_mini_lr${peak_lr}_matrix_only")
done
configs+=(qwen3_51m_adamw_mini_lr1e-2_fallback_only qwen3_51m_adamw_mini_lr1e-2_both)

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/adamw_mini/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== AdamW-mini sweep complete ==="
