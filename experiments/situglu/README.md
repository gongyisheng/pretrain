# SwiGLU and SiTU-GLU on Qwen3-51M

## Hypothesis

SiTU-GLU bounds both MLP branches, which may reduce activation outliers and improve validation loss. Squaring the gate amplifies large values, so the benefit may be larger for `situglu2` versus `swiglu2`.

The fine sweep tests whether tighter saturation on the gate or the up branch gives lower validation loss. It compares four pairs at each fixed value of `gate_beta × up_beta` (100, 64 and 32).

## Setup

| Sweep | Config | `activation_cls` | `gate_beta` | `up_beta` | Parameters |
|---|---|---|---:|---:|---:|
| Coarse | [qwen3_51m_swiglu.yaml](qwen3_51m_swiglu.yaml) | `swiglu` | — | — | 50.93M |
| Coarse | [qwen3_51m_swiglu2.yaml](qwen3_51m_swiglu2.yaml) | `swiglu2` | — | — | 50.93M |
| Coarse | [qwen3_51m_situglu.yaml](qwen3_51m_situglu.yaml) | `situglu` | 4 | 25 | 50.93M |
| Coarse | [qwen3_51m_situglu2.yaml](qwen3_51m_situglu2.yaml) | `situglu2` | 4 | 25 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_1_up_beta_100.yaml](qwen3_51m_situglu_gate_beta_1_up_beta_100.yaml) | `situglu` | 1 | 100 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_4_up_beta_25.yaml](qwen3_51m_situglu_gate_beta_4_up_beta_25.yaml) | `situglu` | 4 | 25 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_25_up_beta_4.yaml](qwen3_51m_situglu_gate_beta_25_up_beta_4.yaml) | `situglu` | 25 | 4 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_100_up_beta_1.yaml](qwen3_51m_situglu_gate_beta_100_up_beta_1.yaml) | `situglu` | 100 | 1 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_1_up_beta_64.yaml](qwen3_51m_situglu_gate_beta_1_up_beta_64.yaml) | `situglu` | 1 | 64 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_4_up_beta_16.yaml](qwen3_51m_situglu_gate_beta_4_up_beta_16.yaml) | `situglu` | 4 | 16 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_16_up_beta_4.yaml](qwen3_51m_situglu_gate_beta_16_up_beta_4.yaml) | `situglu` | 16 | 4 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_64_up_beta_1.yaml](qwen3_51m_situglu_gate_beta_64_up_beta_1.yaml) | `situglu` | 64 | 1 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_1_up_beta_32.yaml](qwen3_51m_situglu_gate_beta_1_up_beta_32.yaml) | `situglu` | 1 | 32 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_4_up_beta_8.yaml](qwen3_51m_situglu_gate_beta_4_up_beta_8.yaml) | `situglu` | 4 | 8 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_8_up_beta_4.yaml](qwen3_51m_situglu_gate_beta_8_up_beta_4.yaml) | `situglu` | 8 | 4 | 50.93M |
| Fine | [qwen3_51m_situglu_gate_beta_32_up_beta_1.yaml](qwen3_51m_situglu_gate_beta_32_up_beta_1.yaml) | `situglu` | 32 | 1 | 50.93M |

All runs use seed 42, 8 layers, model width 512 and MLP width 1536. Each layer uses GQA with 8 query heads, 4 KV heads, QK normalization and attention sinks.

Each run trains on OpenWebText in bf16 for 50,000 steps. A batch of 16 sequences of length 1024 with 16 gradient accumulation steps gives 262,144 tokens per step. Validation covers 100 batches every 100 steps. Checkpoints are saved every 5,000 steps.

MuonH updates hidden matrices with zero weight decay, Nesterov momentum `0.99` and both `muon_eps` and `hyperball_eps` set to `1e-6`. The AdamW fallback uses weight decay `0.05`, betas `(0.9, 0.99)` and epsilon `1e-8`. The learning rate warms up to `5e-3` over 1,500 steps, then follows a cosine decay to `1e-5`.

## Run

From the repository root, check `nvidia-smi`, replace `0` with a free GPU index and choose one sweep.

```bash
mkdir -p logs

# Coarse sweep (four activations)
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/situglu/run_coarse.sh > logs/situglu_coarse.log 2>&1 &

# Fine sweep (12 SiTU-GLU beta pairs)
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/situglu/run_fine.sh > logs/situglu_fine.log 2>&1 &
```

Each launcher runs its configs in table order and forwards CLI overrides to every run. Each run saves checkpoints under `checkpoints/situglu/<config_stem>/` and logs to the W&B project `pretrain-situglu`.

## Results

| Sweep | Activation | (`gate_beta`, `up_beta`) | Validation loss at 50k | Perplexity at 50k |
|---|---|---|---:|---:|
| Coarse | `swiglu` | — | — | — |
| Coarse | `swiglu2` | — | — | — |
| Coarse | `situglu` | (4, 25) | — | — |
| Coarse | `situglu2` | (4, 25) | — | — |
| Fine | `situglu` | (1, 100) | — | — |
| Fine | `situglu` | (4, 25) | — | — |
| Fine | `situglu` | (25, 4) | — | — |
| Fine | `situglu` | (100, 1) | — | — |
| Fine | `situglu` | (1, 64) | — | — |
| Fine | `situglu` | (4, 16) | — | — |
| Fine | `situglu` | (16, 4) | — | — |
| Fine | `situglu` | (64, 1) | — | — |
| Fine | `situglu` | (1, 32) | — | — |
| Fine | `situglu` | (4, 8) | — | — |
| Fine | `situglu` | (8, 4) | — | — |
| Fine | `situglu` | (32, 1) | — | — |

## Notes

- The `2` suffix squares the activated gate before multiplication by the up branch.
- The fine sweep repeats the coarse `(4, 25)` baseline with a separate checkpoint directory and W&B run name.
- Compare `situglu` with `swiglu` and `situglu2` with `swiglu2` at the same step. A lower validation loss favors that variant.
- The optimizer excludes one-dimensional parameters, including attention sinks and normalization weights, from weight decay.
