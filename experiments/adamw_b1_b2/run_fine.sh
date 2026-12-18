#!/bin/bash
# Sweep AdamW fallback betas for two fixed matrix beta pairs.
# Usage: nohup bash experiments/adamw_b1_b2/run_fine.sh > logs/adamw_b1_b2_fine.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

matrix_beta_pairs=("0.9 0.99" "0.95 0.999")
fallback_beta1s=(0.9 0.95)
fallback_beta2s=(0.95 0.99 0.999)

for matrix_betas in "${matrix_beta_pairs[@]}"; do
    read -r matrix_beta1 matrix_beta2 <<< "$matrix_betas"
    for fallback_beta1 in "${fallback_beta1s[@]}"; do
        for fallback_beta2 in "${fallback_beta2s[@]}"; do
            config="qwen3_51m_adamw_matrix_b1_${matrix_beta1}_b2_${matrix_beta2}_fallback_b1_${fallback_beta1}_b2_${fallback_beta2}"
            echo "=== ${config} ==="
            echo "Started at: $(date)"
            uv run python scripts/train.py --config "experiments/adamw_b1_b2/${config}.yaml" "$@"
            echo "Finished at: $(date)"
            echo ""
        done
    done
done

echo "=== AdamW fallback beta1/beta2 sweep complete ==="
