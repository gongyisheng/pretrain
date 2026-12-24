# AdamC-mini Learning-Rate Sweep

## Hypothesis

Sharing second moments on hidden matrices may reduce optimizer memory while matching AdamC's validation loss. The AdamC baseline and all four AdamC-mini learning rates use AdamW for fallback parameters.

## Setup

| Config | Matrix optimizer | Fallback optimizer | Peak LR | Approx. parameters |
|---|---|---|---:|---:|
| `qwen3_51m_adamc` | AdamC | AdamW | `1e-2` | 50.93M |
| `qwen3_51m_adamc_mini_lr2e-3` | AdamC-mini | AdamW | `2e-3` | 50.93M |
| `qwen3_51m_adamc_mini_lr5e-3` | AdamC-mini | AdamW | `5e-3` | 50.93M |
| `qwen3_51m_adamc_mini_lr1e-2` | AdamC-mini | AdamW | `1e-2` | 50.93M |
| `qwen3_51m_adamc_mini_lr2e-2` | AdamC-mini | AdamW | `2e-2` | 50.93M |
| `qwen3_51m_adamc_mini_lr1e-2_fallback_only` | AdamC | AdamW-mini | `1e-2` | 50.93M |

The matrix group contains hidden attention and MLP weights. AdamC and AdamC-mini apply corrected weight decay of `0.1` to these matrices. The fallback group includes the tied embedding and output head, normalization weights, and attention sinks. Eligible fallback weights use decay `0.05`. Only the separate `fallback_only` run uses AdamW-mini, with AdamC on matrices.

When AdamC-mini handles matrices, it shares one second moment per query and key head (`qk_per_head: true`) and one per value projection row (`v_per_head: false`). The baseline and fallback-only run use standard AdamC second moments for matrices.

All six runs use Qwen3 51M with Kaiming normal initialization for hidden weights, tied embeddings, and seed 42. Training uses OpenWebText with custom 50K BPE, a 1% validation split, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps.

Both groups use betas `(0.9, 0.99)` and epsilon `1e-8`. Training runs for 50,000 steps with 1,500 warmup steps and cosine decay to `1e-5`. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, check GPU usage and set `gpu` to a free device index.

```bash
nvidia-smi
gpu=0
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/adamc_mini/run.sh
```

The launcher follows the table order and forwards CLI overrides to all six runs. It saves checkpoints under `checkpoints/adamc_mini/<config>/` and logs to the `pretrain-adamc-mini` W&B project.

The standalone `qwen3_51m_adamc_mini_lr1e-2_matrix_only.yaml` matches the `1e-2` sweep config apart from its checkpoint path and W&B run name. The launcher runs this setting once.

## Results

Moment storage counts `exp_avg` and `exp_avg_sq` after one CPU step with synthetic gradients on all model parameters. Switching the matrix optimizer from AdamC to AdamC-mini reduced this storage by 24.7%. Full training results are pending.

| Config | Moment storage (MiB) | Final validation loss | Final validation BPB |
|---|---:|---:|---:|
| `qwen3_51m_adamc` | 388.6 | — | — |
| `qwen3_51m_adamc_mini_lr2e-3` | 292.7 | — | — |
| `qwen3_51m_adamc_mini_lr5e-3` | 292.7 | — | — |
| `qwen3_51m_adamc_mini_lr1e-2` | 292.7 | — | — |
| `qwen3_51m_adamc_mini_lr2e-2` | 292.7 | — | — |
| `qwen3_51m_adamc_mini_lr1e-2_fallback_only` | 290.5 | — | — |

## Notes

- Compare `val/loss`, `val/bpb`, and `perf/gpu_mem_allocated_gb` at equal steps for AdamC and AdamC-mini at `1e-2`.
- Compare `fallback_only` with the AdamC baseline to isolate the effect of switching the fallback optimizer to AdamW-mini.
- Use all four AdamC-mini runs to select the peak learning rate.
