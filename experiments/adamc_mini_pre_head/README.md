# AdamC-mini Per-Head Sweep

## Hypothesis

Sharing a second moment across an attention head may affect validation loss differently for query and key projections than for value projections. This sweep varies the two settings independently at a peak learning rate of `1e-2`.

## Setup

| Config | `qk_pre_head` | `v_pre_head` | Approx. parameters |
|---|---|---|---:|
| `qwen3_51m_adamc_mini_qk_pre_head_on_v_pre_head_on` | on | on | 50.93M |
| `qwen3_51m_adamc_mini_qk_pre_head_on_v_pre_head_off` | on | off | 50.93M |
| `qwen3_51m_adamc_mini_qk_pre_head_off_v_pre_head_on` | off | on | 50.93M |
| `qwen3_51m_adamc_mini_qk_pre_head_off_v_pre_head_off` | off | off | 50.93M |

Each setting selects one second moment per head when on and one per output row when off. Qwen3 51M has eight layers, each with eight query heads, four key heads, and four value heads. Each head spans 64 rows.

All four runs use AdamC-mini for hidden matrices with corrected weight decay `0.1` and AdamW for fallback parameters with weight decay `0.05` on eligible weights. Both groups use betas `(0.9, 0.99)` and epsilon `1e-8`. Hidden weights use Kaiming normal initialization. The tied embedding uses a normal distribution with standard deviation `0.02`. The on/off combination matches the original AdamC-mini run at `1e-2`.

Training uses OpenWebText with custom 50K BPE, a 1% validation split, seed 42, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps. The 50,000-step schedule uses 1,500 warmup steps and cosine decay to `1e-5`. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, check GPU usage and set `gpu` to a free device index.

```bash
nvidia-smi
gpu=0
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/adamc_mini_pre_head/run.sh
```

The launcher follows the table order and forwards CLI overrides to all four runs. Checkpoints go under `checkpoints/adamc_mini_pre_head/<config>/`. The W&B project is `pretrain-adamc-mini-pre-head`.

## Results

The counts below cover the Q, K, and V second moments across all eight layers. Full training results are pending.

| Q/K | V | Second moments | Final validation loss | Final validation BPB |
|---|---|---:|---:|---:|
| on | on | 128 | — | — |
| on | off | 2,144 | — | — |
| off | on | 6,176 | — | — |
| off | off | 8,192 | — | — |

## Notes

Compare `val/loss` and `val/bpb` at equal steps. Hold V fixed to measure the effect of sharing Q/K moments, then hold Q/K fixed to measure the effect of sharing V moments.
