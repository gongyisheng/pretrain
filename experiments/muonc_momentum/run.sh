#!/bin/bash
# Run the MuonC momentum sweep.
# Usage: nohup bash experiments/muonc_momentum/run.sh > logs/muonc_momentum.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

muon_momenta=(0.8 0.9 0.95 0.99 0.999)

for muonc_momentum in "${muon_momenta[@]}"; do
    config="qwen3_51m_muonc_momentum_${muonc_momentum}"
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muonc_momentum/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== MuonC momentum sweep complete ==="
