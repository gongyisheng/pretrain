#!/bin/bash
# Compare the three AdamW-mini parameter group assignments at a peak LR of 1e-2.
# Usage: nohup bash experiments/adamw_mini/run_optm_comb.sh > logs/adamw_mini_optm_comb.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for fallback in adamw adamw_mini; do
    for matrix in adamw adamw_mini; do
        if [[ "$matrix" == adamw && "$fallback" == adamw ]]; then
            continue
        fi
        config="qwen3_51m_adamw_mini_lr1e-2_matrix_${matrix}_fallback_${fallback}"
        echo "=== ${config} ==="
        uv run python scripts/train.py --config "experiments/adamw_mini/${config}.yaml" "$@"
    done
done

echo "=== AdamW-mini group comparison complete ==="
