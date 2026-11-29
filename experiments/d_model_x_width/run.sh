#!/bin/bash
# Run the d_model versus width sweep.
# Usage: nohup bash experiments/d_model_x_width/run.sh > logs/d_model_x_width.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

model_sizes=(114m_a101m_d256 126m_a101m_d512 152m_a101m_d1024)
lrs=(5e-3)
configs=()

for model_size in "${model_sizes[@]}"; do
    for lr in "${lrs[@]}"; do
        configs+=("qwen3_${model_size}_lr${lr}")
    done
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/d_model_x_width/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== d_model versus width sweep complete ==="
