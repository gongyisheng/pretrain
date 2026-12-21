#!/bin/bash
# Sweep AdamW fallback epsilon with AdamC matrix epsilon fixed at 1e-8.
# Usage: nohup bash experiments/adamc_eps/run_fine.sh > logs/adamc_eps_fine.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for fallback_epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_adamc_matrix_eps_1e-8_fallback_eps_${fallback_epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamc_eps/${config}.yaml" "$@"
done
