#!/bin/bash
# Sweep SiTU-GLU gate and up beta pairs with products of 100, 64 and 32.
# Usage: nohup bash experiments/situglu/run_fine.sh > logs/situglu_fine.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for product in 100 64 32; do
    for gate_beta in 1 4 "$((product / 4))" "$product"; do
        up_beta=$((product / gate_beta))
        config="experiments/situglu/qwen3_51m_situglu_gate_beta_${gate_beta}_up_beta_${up_beta}.yaml"
        echo "=== ${config} ==="
        uv run python scripts/train.py --config "$config" "$@"
    done
done
