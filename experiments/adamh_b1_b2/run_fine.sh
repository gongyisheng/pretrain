#!/bin/bash
# Sweep fallback AdamW betas with fixed AdamH matrix betas.
# Usage: nohup bash experiments/adamh_b1_b2/run_fine.sh > logs/adamh_b1_b2_fine.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

fallback_beta1s=(0.9 0.95 0.99)
fallback_beta2s=(0.95 0.99 0.999)

for fallback_beta1 in "${fallback_beta1s[@]}"; do
    for fallback_beta2 in "${fallback_beta2s[@]}"; do
        config="qwen3_51m_adamh_matrix_b1_0.95_b2_0.99_fallback_b1_${fallback_beta1}_b2_${fallback_beta2}"
        echo "=== ${config} ==="
        echo "Started at: $(date)"
        uv run python scripts/train.py --config "experiments/adamh_b1_b2/${config}.yaml" "$@"
        echo "Finished at: $(date)"
        echo ""
    done
done

echo "=== AdamH fallback beta1/beta2 sweep complete ==="
