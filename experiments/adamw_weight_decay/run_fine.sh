#!/bin/bash
# Run the fine AdamW matrix and fallback weight-decay sweep.
# Usage: nohup bash experiments/adamw_weight_decay/run_fine.sh > logs/adamw_weight_decay_fallback.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

matrix_weight_decays=(0.05 0.1)
fallback_weight_decays=(0.05 0.1 0.2)

for matrix_weight_decay in "${matrix_weight_decays[@]}"; do
    for fallback_weight_decay in "${fallback_weight_decays[@]}"; do
        config="qwen3_51m_adamw_matrix_wd_${matrix_weight_decay}_fallback_wd_${fallback_weight_decay}"
        echo "=== ${config} ==="
        echo "Started at: $(date)"
        uv run python scripts/train.py --config "experiments/adamw_weight_decay/${config}.yaml" "$@"
        echo "Finished at: $(date)"
        echo ""
    done
done

echo "=== Fine AdamW matrix and fallback weight-decay sweep complete ==="
