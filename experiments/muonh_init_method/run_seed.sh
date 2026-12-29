#!/bin/bash
# Sweep three seeds across the MuonH initialization methods.
# Usage: nohup bash experiments/muonh_init_method/run_seed.sh > logs/muonh_init_method_seed.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for seed in 9947 9058 1157; do
    for method in lecun xavier fixed_std_0.05 kaiming; do
        stem="qwen3_51m_muonh_seed_${seed}_${method}"
        uv run python scripts/train.py --config "experiments/muonh_init_method/${stem}.yaml" "$@"
    done
done
