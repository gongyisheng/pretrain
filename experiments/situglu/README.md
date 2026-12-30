# SwiGLU and SiTU-GLU on Qwen3-51M

## Hypothesis

SiTU-GLU bounds both MLP branches, which may reduce activation outliers and improve validation loss. Squaring the gate amplifies large values, so the benefit may be larger for `situglu2` versus `swiglu2`.

## Setup

| Config | `activation_cls` | Gate exponent | `gate_beta` | `up_beta` | Parameters |
|---|---|---:|---:|---:|---:|
| [qwen3_51m_swiglu.yaml](qwen3_51m_swiglu.yaml) | `swiglu` | 1 | — | — | 50.93M |
| [qwen3_51m_swiglu2.yaml](qwen3_51m_swiglu2.yaml) | `swiglu2` | 2 | — | — | 50.93M |
| [qwen3_51m_situglu.yaml](qwen3_51m_situglu.yaml) | `situglu` | 1 | 4 | 25 | 50.93M |
| [qwen3_51m_situglu2.yaml](qwen3_51m_situglu2.yaml) | `situglu2` | 2 | 4 | 25 | 50.93M |

All four runs use seed 42, 8 layers, model width 512 and MLP width 1536. Each layer uses GQA with 8 query heads, 4 KV heads, QK normalization and attention sinks.

Each run trains on OpenWebText in bf16 for 50,000 steps. A batch of 16 sequences of length 1024 with 16 gradient accumulation steps gives 262,144 tokens per step. Validation covers 100 batches every 100 steps. Checkpoints are saved every 5,000 steps.

MuonH updates hidden matrices with zero weight decay, Nesterov momentum `0.99` and both `muon_eps` and `hyperball_eps` set to `1e-6`. The AdamW fallback uses weight decay `0.05`, betas `(0.9, 0.99)` and epsilon `1e-8`. The learning rate warms up to `5e-3` over 1,500 steps, then follows a cosine decay to `1e-5`.

## Run

From the repository root, check `nvidia-smi` and select a free GPU. This example uses GPU 0.

```bash
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/situglu/run.sh > logs/situglu.log 2>&1 &
```

The launcher runs the configs in table order and forwards CLI overrides to all four. Each run saves checkpoints under `checkpoints/situglu/<config_stem>/` and logs to the W&B project `pretrain-situglu`.

## Results

| Activation | Validation loss at 50k | Perplexity at 50k |
|---|---:|---:|
| `swiglu` | — | — |
| `swiglu2` | — | — |
| `situglu` | — | — |
| `situglu2` | — | — |

## Notes

- The `2` suffix squares the activated gate before multiplication by the up branch.
- Compare `situglu` with `swiglu` and `situglu2` with `swiglu2` at the same step. A lower validation loss favors that variant.
- The optimizer excludes one-dimensional parameters, including attention sinks and normalization weights, from weight decay.
