#!/bin/bash
# Run the Qwen3-51M AdamW and AdamC learning-rate sweep.
# Usage: nohup bash experiments/adamc/run.sh > logs/adamc_51m.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

variants=(adamw adamc)
peak_lrs=(2e-3 5e-3 1e-2 2e-2)

for peak_lr in "${peak_lrs[@]}"; do
    for variant in "${variants[@]}"; do
        config="qwen3_51m_${variant}_lr${peak_lr}"
        echo "=== ${config} ==="
        echo "Started at: $(date)"
        uv run python scripts/train.py --config "experiments/adamc/${config}.yaml" "$@"
        echo "Finished at: $(date)"
        echo ""
    done
done

echo "=== AdamW and AdamC learning-rate sweep complete ==="
