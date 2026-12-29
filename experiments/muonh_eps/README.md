# MuonH epsilon sweeps

## Hypothesis

MuonH validation loss may be more sensitive to epsilon during Newton–Schulz normalization than during Hyperball direction normalization and projection. The AdamW fallback sweep tests whether lowering `adam_eps` below `1e-8` improves validation loss.

## Setup

Each sweep varies one epsilon (ε). The Muon and Hyperball sweeps test `1e-3` and `1e-6`. The AdamW fallback sweep tests `1e-3`, `1e-6`, `1e-8`, `1e-10`, `1e-12`, and `1e-15`.

| Sweep | Config pattern | `muon_eps` | `hyperball_eps` | `adam_eps` | Approx. parameters |
|---|---|---:|---:|---:|---:|
| Muon | `qwen3_51m_muonh_muon_eps_<ε>.yaml` | ε | `1e-10` | `1e-8` | 50.93M |
| Hyperball | `qwen3_51m_muonh_hyperball_eps_<ε>.yaml` | `1e-8` | ε | `1e-8` | 50.93M |
| AdamW fallback | `qwen3_51m_muonh_adam_eps_<ε>.yaml` | `1e-6` | `1e-6` | ε | 50.93M |

All runs use AdamW fallback betas `(0.9, 0.99)` and weight decay `0.05`. MuonH uses Nesterov momentum `0.99` and zero weight decay.

Each run trains Qwen3 51M on OpenWebText for 50,000 steps with seed 42, bf16, sequence length 1024, batch size 16 and 16 gradient accumulation steps. The learning rate warms up to `5e-3` over 1,500 steps, then follows a cosine decay to `1e-5`.

## Run

From the repository root, use `nvidia-smi` to select a free GPU. The examples use GPU 0.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_eps/run_muon_eps.sh
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_eps/run_hyperball_eps.sh
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_eps/run_adam_eps.sh
```

Each launcher runs its configs in the order listed above and forwards CLI overrides. All ten runs have distinct checkpoint directories under `checkpoints/muonh_eps/` and run names in the W&B project `pretrain-muonh-eps`.

## Results

| Swept ε | Muon loss | Muon BPB | Hyperball loss | Hyperball BPB | AdamW loss | AdamW BPB |
|---:|---:|---:|---:|---:|---:|---:|
| `1e-3` | — | — | — | — | — | — |
| `1e-6` | — | — | — | — | — | — |
| `1e-8` | N/A | N/A | N/A | N/A | — | — |
| `1e-10` | N/A | N/A | N/A | N/A | — | — |
| `1e-12` | N/A | N/A | N/A | N/A | — | — |
| `1e-15` | N/A | N/A | N/A | N/A | — | — |

## Notes

Compare validation loss and bits per byte (BPB) at equal token counts. Use the [MuonH baseline with AdamW β₂ = 0.99](../muonh_b1_b2/qwen3_51m_muonh_b1_0.9_b2_0.99.yaml) for the Muon and Hyperball sweeps and the [AdamW `1e-8` run](qwen3_51m_muonh_adam_eps_1e-8.yaml) for the AdamW sweep.

Each metric below reports the fraction of positive values below the corresponding epsilon.

- `optim/muon_eps_bound_ratio` measures update matrix norms before Newton–Schulz iteration.
- `optim/hyperball_direction_eps_bound_ratio` measures direction norms before normalization.
- `optim/hyperball_projection_eps_bound_ratio` measures updated weight norms before projection.
- `optim/adam_eps_bound_ratio` measures bias-corrected gradient RMS values in the AdamW fallback before adding epsilon.
