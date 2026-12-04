#!/bin/bash
# Run the Muon Nesterov comparison.
# Usage: nohup bash experiments/muon_nesterov/run.sh > logs/muon_nesterov.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

nesterov_states=(off on)

for nesterov_state in "${nesterov_states[@]}"; do
    config="qwen3_51m_muon_nesterov_${nesterov_state}"
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muon_nesterov/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== Muon Nesterov comparison complete ==="
