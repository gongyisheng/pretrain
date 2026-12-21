#!/bin/bash
# Sweep AdamW fallback epsilon with AdamH epsilon at 1e-8 and Hyperball epsilon at 1e-10.
# Usage: nohup bash experiments/adamh_eps/run_fallback_adam_eps.sh > logs/adamh_fallback_adam_eps.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_adamh_fallback_adam_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamh_eps/${config}.yaml" "$@"
done
