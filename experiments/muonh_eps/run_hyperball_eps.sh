#!/bin/bash
# Sweep Hyperball epsilon in MuonH with Muon epsilon fixed at 1e-8.
# Usage: nohup bash experiments/muonh_eps/run_hyperball_eps.sh > logs/muonh_hyperball_eps.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6; do
    config="qwen3_51m_muonh_hyperball_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/muonh_eps/${config}.yaml" "$@"
done
