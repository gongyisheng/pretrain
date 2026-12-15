#!/bin/bash
# Sweep fallback AdamW epsilon with matrix epsilon fixed at 1e-8.
# Usage: nohup bash experiments/adamw_eps/run_fine.sh > logs/adamw_eps_fine.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for fallback_epsilon in 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_adamw_matrix_eps_1e-8_fallback_eps_${fallback_epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamw_eps/${config}.yaml" "$@"
done
