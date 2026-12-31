#!/bin/bash
# Sweep AdamW-mini epsilon on Qwen3-51M with AdamW fallback epsilon fixed at 1e-8.
# Usage: nohup bash experiments/adamw_mini_eps/run.sh > logs/adamw_mini_eps.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_adamw_mini_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamw_mini_eps/${config}.yaml" "$@"
done
