#!/bin/bash
# Sweep Muon epsilon with AdamW epsilon fixed at 1e-8.
# Usage: nohup bash experiments/muon_eps/run_muon_eps.sh > logs/muon_eps.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_muon_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/muon_eps/${config}.yaml" "$@"
done
