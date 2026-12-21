# AdamH epsilon sweeps

## Hypothesis

Validation loss may be more sensitive to Adam epsilon in the AdamW fallback than in AdamH, which normalizes each matrix update. Hyperball epsilon may have little effect unless a direction or projection norm falls below it.

## Setup

The AdamH matrix and AdamW fallback sweeps each vary `adam_eps` over `1e-3`, `1e-6`, `1e-8`, `1e-10`, `1e-12`, and `1e-15`. The Hyperball sweep tests `1e-3` and `1e-6`. In the table, ε is the swept value.

| Sweep | Config pattern | AdamH `adam_eps` | AdamW `adam_eps` | AdamH `hyperball_eps` | Approx. parameters |
|---|---|---:|---:|---:|---:|
| AdamH matrices | `qwen3_51m_adamh_matrix_adam_eps_<ε>.yaml` | ε | `1e-8` | `1e-10` | 50.93M |
| AdamW fallback | `qwen3_51m_adamh_fallback_adam_eps_<ε>.yaml` | `1e-8` | ε | `1e-10` | 50.93M |
| Hyperball | `qwen3_51m_adamh_hyperball_eps_<ε>.yaml` | `1e-8` | `1e-8` | ε | 50.93M |

All runs use AdamH betas `(0.95, 0.99)` and AdamW fallback betas `(0.9, 0.999)`. The two Adam `1e-8` controls match the [corresponding beta sweep run](../adamh_b1_b2/qwen3_51m_adamh_matrix_b1_0.95_b2_0.99_fallback_b1_0.9_b2_0.999.yaml). AdamH preserves each hidden matrix's initial Frobenius norm and applies no weight decay. AdamW applies weight decay `0.05` to the tied embedding and LM head weight and zero decay to normalization weights and attention sinks.

Each run trains Qwen3 51M on OpenWebText for 50,000 steps with seed 42, normal initialization (standard deviation `0.02`), bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and follows a cosine schedule down to `1e-5`. Training evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

Select a free GPU with `nvidia-smi` and run from the repository root. The examples use GPU 0.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamh_eps/run_matrix_adam_eps.sh
CUDA_VISIBLE_DEVICES=0 bash experiments/adamh_eps/run_fallback_adam_eps.sh
CUDA_VISIBLE_DEVICES=0 bash experiments/adamh_eps/run_hyperball_eps.sh
```

Each launcher runs its configs in the order listed above and forwards CLI overrides. All 14 runs have distinct checkpoint directories under `checkpoints/adamh_eps/` and run names in the W&B project `pretrain-adamh-eps`.

## Results

| Swept ε | AdamH loss | AdamH BPB | AdamW loss | AdamW BPB | Hyperball loss | Hyperball BPB |
|---:|---:|---:|---:|---:|---:|---:|
| `1e-3` | — | — | — | — | — | — |
| `1e-6` | — | — | — | — | — | — |
| `1e-8` | — | — | — | — | N/A | N/A |
| `1e-10` | — | — | — | — | N/A | N/A |
| `1e-12` | — | — | — | — | N/A | N/A |
| `1e-15` | — | — | — | — | N/A | N/A |

## Notes

Compare validation loss and bits per byte (BPB) at equal token counts. Use each Adam sweep's `1e-8` run as its control. Either control provides the `hyperball_eps: 1e-10` baseline for the Hyperball sweep.

- `optim/adam_eps_bound_ratio` reports the fraction of positive, bias-corrected gradient RMS values below their group's Adam epsilon. It combines AdamH and AdamW. Use the per-parameter metrics under this key to distinguish them.
- `optim/hyperball_direction_eps_bound_ratio` reports the fraction of positive direction norms below Hyperball epsilon before normalization.
- `optim/hyperball_projection_eps_bound_ratio` reports the fraction of positive updated matrix norms below Hyperball epsilon before projection.
