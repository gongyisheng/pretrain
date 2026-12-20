#!/bin/bash
# Sweep a shared epsilon for AdamC matrices and AdamW fallback parameters.
# Usage: nohup bash experiments/adamc_eps/run_coarse.sh > logs/adamc_eps_coarse.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_adamc_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamc_eps/${config}.yaml" "$@"
done
