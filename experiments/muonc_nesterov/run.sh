#!/bin/bash
# Run the MuonC Nesterov comparison.
# Usage: nohup bash experiments/muonc_nesterov/run.sh > logs/muonc_nesterov.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

nesterov_states=(off on)

for nesterov_state in "${nesterov_states[@]}"; do
    config="qwen3_51m_muonc_nesterov_${nesterov_state}"
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muonc_nesterov/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== MuonC Nesterov comparison complete ==="
