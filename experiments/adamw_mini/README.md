# AdamW-mini Learning Rates and Parameter Groups

## Hypothesis

Sharing second moments may reduce optimizer memory while matching AdamW's validation loss. At a fixed peak LR of `1e-2`, we compare AdamW-mini on hidden matrices, fallback parameters, or both against the AdamW baseline.

## Setup

| Config | Matrix optimizer | Fallback optimizer | Peak LR | Approx. parameters |
|---|---|---|---:|---:|
| `qwen3_51m_adamw` | AdamW | AdamW | `1e-2` | 50.93M |
| `qwen3_51m_adamw_mini_lr2e-3` | AdamW-mini | AdamW | `2e-3` | 50.93M |
| `qwen3_51m_adamw_mini_lr5e-3` | AdamW-mini | AdamW | `5e-3` | 50.93M |
| `qwen3_51m_adamw_mini_lr1e-2` | AdamW-mini | AdamW | `1e-2` | 50.93M |
| `qwen3_51m_adamw_mini_lr2e-2` | AdamW-mini | AdamW | `2e-2` | 50.93M |
| `qwen3_51m_adamw_mini_lr1e-2_matrix_adamw_mini_fallback_adamw` | AdamW-mini | AdamW | `1e-2` | 50.93M |
| `qwen3_51m_adamw_mini_lr1e-2_matrix_adamw_fallback_adamw_mini` | AdamW | AdamW-mini | `1e-2` | 50.93M |
| `qwen3_51m_adamw_mini_lr1e-2_matrix_adamw_mini_fallback_adamw_mini` | AdamW-mini | AdamW-mini | `1e-2` | 50.93M |

- `run_lr.sh` runs the AdamW baseline and sweeps four peak learning rates with AdamW-mini on matrices and AdamW on fallback parameters.
- `run_optm_comb.sh` runs the three `qwen3_51m_adamw_mini_lr1e-2_matrix_<optimizer>_fallback_<optimizer>` configurations at `1e-2`. The AdamW baseline runs only in `run_lr.sh`.

Both groups share the learning rate schedule in each run. The two launchers repeat the matrix-only setting at `1e-2` with separate checkpoint directories and W&B run names.

The matrix group contains hidden attention and MLP weights. The fallback group includes the tied embedding and output head, normalization weights, and attention sinks. Both groups use weight decay `0.05` on eligible parameters.

When AdamW-mini handles matrices, it shares one second moment per query and key head (`qk_per_head: true`) and one per value projection row (`v_per_head: false`). The baseline and fallback-only run use standard AdamW second moments for matrices.

All runs use Qwen3 51M with Kaiming normal initialization for hidden weights, tied embeddings, and seed 42. Training uses OpenWebText with custom 50K BPE, a 1% validation split, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps.

Both groups use betas `(0.9, 0.99)` and epsilon `1e-8`. Training runs for 50,000 steps with 1,500 warmup steps and cosine decay to `1e-5`. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, check GPU usage, set `gpu` to a free device index, and run either launcher independently.

```bash
nvidia-smi
gpu=0
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/adamw_mini/run_lr.sh
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/adamw_mini/run_optm_comb.sh
```

Both launchers follow the table order and forward CLI overrides to each run. They save checkpoints under `checkpoints/adamw_mini/<config>/` and log to the `pretrain-adamw-mini` W&B project.

## Results

Moment storage counts `exp_avg` and `exp_avg_sq` after one CPU step with synthetic gradients on all model parameters. Compared with AdamW, AdamW-mini reduced moment storage by 24.7% on matrices alone and 49.9% on both groups. Full training results are pending.

| Config | Moment storage (MiB) | Final validation loss | Final validation BPB |
|---|---:|---:|---:|
| `qwen3_51m_adamw` | 388.6 | — | — |
| `qwen3_51m_adamw_mini_lr2e-3` | 292.7 | — | — |
| `qwen3_51m_adamw_mini_lr5e-3` | 292.7 | — | — |
| `qwen3_51m_adamw_mini_lr1e-2` | 292.7 | — | — |
| `qwen3_51m_adamw_mini_lr2e-2` | 292.7 | — | — |
| `qwen3_51m_adamw_mini_lr1e-2_matrix_adamw_mini_fallback_adamw` | 292.7 | — | — |
| `qwen3_51m_adamw_mini_lr1e-2_matrix_adamw_fallback_adamw_mini` | 290.5 | — | — |
| `qwen3_51m_adamw_mini_lr1e-2_matrix_adamw_mini_fallback_adamw_mini` | 194.6 | — | — |

## Notes

- Compare `val/loss`, `val/bpb`, and `perf/gpu_mem_allocated_gb` at equal steps for the three optimizer combinations and the AdamW baseline.
- Use the four matrix-only sweep runs to select the peak learning rate.
