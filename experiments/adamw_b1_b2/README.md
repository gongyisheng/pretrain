# AdamW β₁/β₂ Sweep

## Hypothesis

AdamW's first- and second-moment decay rates affect optimization speed and stability. The best pair for this Qwen3 51M training regime may differ from the baseline `(0.9, 0.95)`.

## Setup

| Config | β₁ | β₂ | Approx. parameters |
|---|---:|---:|---:|
| `qwen3_51m_adamw_b1_0.9_b2_0.95` | 0.9 | 0.95 | 50.93M |
| `qwen3_51m_adamw_b1_0.9_b2_0.99` | 0.9 | 0.99 | 50.93M |
| `qwen3_51m_adamw_b1_0.9_b2_0.999` | 0.9 | 0.999 | 50.93M |
| `qwen3_51m_adamw_b1_0.95_b2_0.95` | 0.95 | 0.95 | 50.93M |
| `qwen3_51m_adamw_b1_0.95_b2_0.99` | 0.95 | 0.99 | 50.93M |
| `qwen3_51m_adamw_b1_0.95_b2_0.999` | 0.95 | 0.999 | 50.93M |
| `qwen3_51m_adamw_b1_0.99_b2_0.95` | 0.99 | 0.95 | 50.93M |
| `qwen3_51m_adamw_b1_0.99_b2_0.99` | 0.99 | 0.99 | 50.93M |
| `qwen3_51m_adamw_b1_0.99_b2_0.999` | 0.99 | 0.999 | 50.93M |

All runs use dense Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer and a 1% validation split. Each full run trains for 50,000 steps (13.1072B tokens) in bf16 with a sequence length of 1,024 and an effective batch size of 256 (batch size 16 × 16 accumulation steps).

The learning rate warms up to `1e-2` over 1,500 steps, then follows a cosine decay to `1e-5`. Both AdamW groups use weight decay `0.05`. Training clips gradients at 1.0, evaluates on 100 batches every 100 steps, and saves a checkpoint every 5,000 steps.

## Run

The coarse sweep runs all nine pairs sequentially and forwards CLI arguments to each run. It saves checkpoints under `checkpoints/adamw_b1_b2/` and logs to the `pretrain-adamw-b1-b2` W&B project.

Check GPU usage and replace `0` with the index of a free device.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_b1_b2/run_coarse.sh
```

To screen each pair for 10,000 steps while keeping the 50,000-step cosine schedule, pass an early-stop override.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_b1_b2/run_coarse.sh --training.early_stop=10000
```

To train one pair from scratch, pass its YAML file directly to the trainer.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/adamw_b1_b2/qwen3_51m_adamw_b1_0.9_b2_0.95.yaml
```

## Results

| β₁ | β₂ | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---:|---|
| 0.9 | 0.95 | — | — | Pending |
| 0.9 | 0.99 | — | — | Pending |
| 0.9 | 0.999 | — | — | Pending |
| 0.95 | 0.95 | — | — | Pending |
| 0.95 | 0.99 | — | — | Pending |
| 0.95 | 0.999 | — | — | Pending |
| 0.99 | 0.95 | — | — | Pending |
| 0.99 | 0.99 | — | — | Pending |
| 0.99 | 0.999 | — | — | Pending |

## Notes

- Compare validation loss and BPB at equal token counts.
- A screening run stops at 10k optimizer steps but retains the original 50k-step scheduler, so its learning-rate trajectory matches the prefix of a full run.
- Train selected finalists from scratch to 50k steps for the final comparison.
