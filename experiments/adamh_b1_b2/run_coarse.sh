#!/bin/bash
# Run the AdamH beta1/beta2 sweep.
# Usage: nohup bash experiments/adamh_b1_b2/run_coarse.sh > logs/adamh_b1_b2.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

beta1s=(0.9 0.95 0.99)
beta2s=(0.95 0.99 0.999)

for beta1 in "${beta1s[@]}"; do
    for beta2 in "${beta2s[@]}"; do
        config="qwen3_51m_adamh_b1_${beta1}_b2_${beta2}"
        echo "=== ${config} ==="
        echo "Started at: $(date)"
        uv run python scripts/train.py --config "experiments/adamh_b1_b2/${config}.yaml" "$@"
        echo "Finished at: $(date)"
        echo ""
    done
done

echo "=== AdamH beta1/beta2 sweep complete ==="
