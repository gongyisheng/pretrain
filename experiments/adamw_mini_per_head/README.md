# AdamW-mini Per-Head Sweep

## Hypothesis

Sharing one second moment per query and key head may reduce optimizer memory without hurting validation loss. Extending the same grouping to value heads may save more memory. All three runs use a peak learning rate of `1e-2`.

## Setup

| Config | `qk_per_head` | `v_per_head` | Approx. parameters |
|---|---|---|---:|
| `qwen3_51m_adamw_mini_no_per_head` | false | false | 50.93M |
| `qwen3_51m_adamw_mini_qk_per_head` | true | false | 50.93M |
| `qwen3_51m_adamw_mini_qkv_per_head` | true | true | 50.93M |

Each projection stores one second moment per head when its flag is true and one per output row otherwise. Qwen3 51M has eight layers, each with eight query heads, four key heads, and four value heads. Each head spans 64 rows.

AdamW-mini updates hidden attention and MLP matrices. AdamW handles fallback parameters, including the tied embedding and output weight. Both optimizers use weight decay `0.05` on eligible weights, betas `(0.9, 0.99)`, and epsilon `1e-8`. All three runs initialize linear and embedding weights from a normal distribution with fixed standard deviation `0.02`.

Training uses OpenWebText with custom 50K BPE, a 1% validation split, seed 42, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps. The 50,000-step schedule uses 1,500 warmup steps and cosine decay to `1e-5`. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, check GPU usage and set `gpu` to a free device index.

```bash
nvidia-smi
gpu=0
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/adamw_mini_per_head/run.sh
```

The launcher follows the table order and forwards CLI overrides to all three runs. Checkpoints go under `checkpoints/adamw_mini_per_head/<config>/`. The W&B project is `pretrain-adamw-mini-per-head`.

## Results

The counts below cover the Q, K, and V second moments across all eight layers. Full training results are pending.

| Per-head projections | Second moments | Final validation loss | Final validation BPB |
|---|---:|---:|---:|
| None | 8,192 | — | — |
| Q/K | 2,144 | — | — |
| Q/K/V | 128 | — | — |

## Notes

Compare `val/loss` and `val/bpb` at equal steps. The first two runs isolate the effect of grouping Q/K by head. The last two isolate the additional effect of grouping V by head.
