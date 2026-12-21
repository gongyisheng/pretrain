#!/bin/bash
# Sweep MuonC matrix epsilon with AdamW fallback epsilon fixed at 1e-8.
# Usage: nohup bash experiments/muonc_eps/run_muon_eps.sh > logs/muonc_muon_eps.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6; do
    config="qwen3_51m_muonc_muon_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/muonc_eps/${config}.yaml" "$@"
done
