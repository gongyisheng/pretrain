#!/bin/bash
# Sweep a shared AdamW epsilon for matrix and fallback parameters.
# Usage: nohup bash experiments/adamw_eps/run_coarse.sh > logs/adamw_eps_coarse.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_adamw_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamw_eps/${config}.yaml" "$@"
done
