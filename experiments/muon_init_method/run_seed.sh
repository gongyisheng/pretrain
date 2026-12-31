#!/bin/bash
# Sweep three seeds across the Muon initialization methods.
# Usage: nohup bash experiments/muon_init_method/run_seed.sh > logs/muon_init_method_seed.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for seed in 3569 3927 7361; do
    for method in fixed_std_0.02 kaiming lecun xavier; do
        stem="qwen3_51m_muon_seed_${seed}_${method}"
        uv run python scripts/train.py --config "experiments/muon_init_method/${stem}.yaml" "$@"
    done
done
