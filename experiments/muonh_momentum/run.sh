#!/bin/bash
# Run the MuonH momentum sweep.
# Usage: nohup bash experiments/muonh_momentum/run.sh > logs/muonh_momentum.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

muon_momenta=(0.8 0.9 0.95 0.99 0.999)

for muonh_momentum in "${muon_momenta[@]}"; do
    config="qwen3_51m_muonh_momentum_${muonh_momentum}"
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muonh_momentum/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== MuonH momentum sweep complete ==="
