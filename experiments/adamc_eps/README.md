# AdamC epsilon sweeps

## Hypothesis

On Qwen3 51M, a large ε may slow learning by shrinking updates. The coarse sweep varies ε for AdamC and AdamW together. The fine sweep tests how AdamW fallback ε affects validation loss with AdamC matrix ε fixed at `1e-8`.

## Setup

The two sweeps use the same ε values as the [AdamW coarse sweep](../adamw_eps/README.md).

| Sweep | Config | AdamC matrix ε | AdamW fallback ε | Approx. parameters |
|---|---|---:|---:|---:|
| Coarse | `qwen3_51m_adamc_eps_1e-3.yaml` | `1e-3` | `1e-3` | 50.93M |
| Coarse | `qwen3_51m_adamc_eps_1e-6.yaml` | `1e-6` | `1e-6` | 50.93M |
| Coarse | `qwen3_51m_adamc_eps_1e-8.yaml` | `1e-8` | `1e-8` | 50.93M |
| Coarse | `qwen3_51m_adamc_eps_1e-10.yaml` | `1e-10` | `1e-10` | 50.93M |
| Coarse | `qwen3_51m_adamc_eps_1e-12.yaml` | `1e-12` | `1e-12` | 50.93M |
| Coarse | `qwen3_51m_adamc_eps_1e-15.yaml` | `1e-15` | `1e-15` | 50.93M |
| Fine | `qwen3_51m_adamc_matrix_eps_1e-8_fallback_eps_1e-3.yaml` | `1e-8` | `1e-3` | 50.93M |
| Fine | `qwen3_51m_adamc_matrix_eps_1e-8_fallback_eps_1e-6.yaml` | `1e-8` | `1e-6` | 50.93M |
| Fine | `qwen3_51m_adamc_matrix_eps_1e-8_fallback_eps_1e-8.yaml` | `1e-8` | `1e-8` | 50.93M |
| Fine | `qwen3_51m_adamc_matrix_eps_1e-8_fallback_eps_1e-10.yaml` | `1e-8` | `1e-10` | 50.93M |
| Fine | `qwen3_51m_adamc_matrix_eps_1e-8_fallback_eps_1e-12.yaml` | `1e-8` | `1e-12` | 50.93M |
| Fine | `qwen3_51m_adamc_matrix_eps_1e-8_fallback_eps_1e-15.yaml` | `1e-8` | `1e-15` | 50.93M |

Both `1e-8` controls match the [AdamC Kaiming baseline](../adamc_init_method/qwen3_51m_adamc_kaiming.yaml). AdamC uses corrected weight decay of `0.1` on hidden matrices with Kaiming normal initialization. AdamW applies weight decay of `0.05` to the tied embedding and LM head, initialized with a normal distribution of standard deviation `0.02`. Normalization weights and attention sinks use AdamW without decay. Both optimizers use betas `(0.9, 0.99)`.

All runs train on OpenWebText with seed 42, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and follows a cosine schedule to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves checkpoints every 5,000 steps.

## Run

From the repository root, use `nvidia-smi` to select a free GPU. The examples use GPU 0.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_eps/run_coarse.sh
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_eps/run_fine.sh
```

Each launcher runs its configs in table order and forwards CLI overrides to every run. Each config has a separate directory under `checkpoints/adamc_eps/` and a unique run name in the W&B project `pretrain-adamc-eps`.

## Results

| Sweep | Matrix ε | Fallback ε | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---:|---:|---|
| Coarse | `1e-3` | `1e-3` | — | — | Pending |
| Coarse | `1e-6` | `1e-6` | — | — | Pending |
| Coarse | `1e-8` | `1e-8` | — | — | Pending |
| Coarse | `1e-10` | `1e-10` | — | — | Pending |
| Coarse | `1e-12` | `1e-12` | — | — | Pending |
| Coarse | `1e-15` | `1e-15` | — | — | Pending |
| Fine | `1e-8` | `1e-3` | — | — | Pending |
| Fine | `1e-8` | `1e-6` | — | — | Pending |
| Fine | `1e-8` | `1e-8` | — | — | Pending |
| Fine | `1e-8` | `1e-10` | — | — | Pending |
| Fine | `1e-8` | `1e-12` | — | — | Pending |
| Fine | `1e-8` | `1e-15` | — | — | Pending |

## Notes

Compare validation loss (`val/loss`) and bits per byte (`val/bpb`) against each sweep’s `1e-8` control at equal token counts. Track `optim/adam_eps_bound_ratio` for the fraction of positive, bias-corrected gradient RMS values below their group’s ε.
