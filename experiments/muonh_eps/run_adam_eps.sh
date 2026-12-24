#!/bin/bash
# Sweep AdamW fallback epsilon in MuonH with Muon and Hyperball epsilons fixed at 1e-6.
# Usage: nohup bash experiments/muonh_eps/run_adam_eps.sh > logs/muonh_adam_eps.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_muonh_adam_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/muonh_eps/${config}.yaml" "$@"
done
