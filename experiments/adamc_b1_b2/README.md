# AdamC β₁/β₂ Sweep

## Hypothesis

AdamC's first- and second-moment decay rates affect optimization speed and stability. The best pair for this Qwen3 51M training regime may differ from the `(0.9, 0.99)` control.

## Setup

| Config | β₁ | β₂ | Approx. parameters |
|---|---:|---:|---:|
| `qwen3_51m_adamc_b1_0.9_b2_0.95` | 0.9 | 0.95 | 50.93M |
| `qwen3_51m_adamc_b1_0.9_b2_0.99` | 0.9 | 0.99 | 50.93M |
| `qwen3_51m_adamc_b1_0.9_b2_0.999` | 0.9 | 0.999 | 50.93M |
| `qwen3_51m_adamc_b1_0.95_b2_0.95` | 0.95 | 0.95 | 50.93M |
| `qwen3_51m_adamc_b1_0.95_b2_0.99` | 0.95 | 0.99 | 50.93M |
| `qwen3_51m_adamc_b1_0.95_b2_0.999` | 0.95 | 0.999 | 50.93M |

All runs use fixed normal initialization with standard deviation 0.02. The dense Qwen3 51M setup uses OpenWebText with the custom 50K BPE tokenizer and a 1% validation split, seed 42, sequence length 1024, batch size 16 with 16 accumulation steps, bf16, and gradient clipping at 1.0. The 50,000-step cosine schedule uses peak learning rate `1e-2`, minimum `1e-5`, and 1,500 warmup steps. Evaluation runs every 100 steps for 100 batches. Checkpoints are saved every 5,000 steps.

AdamC applies corrected weight decay of 0.1 to hidden matrices. The tied embedding and LM head use AdamW with weight decay 0.05. Both optimizers use the listed β₁ and β₂ pair with epsilon `1e-8`.

## Run

Set `CUDA_VISIBLE_DEVICES` to a free GPU index reported by `nvidia-smi`.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_b1_b2/run.sh
```

The runner executes all six pairs sequentially and forwards CLI arguments to every run. Checkpoints go under `checkpoints/adamc_b1_b2/`, and W&B runs use the `pretrain-adamc-b1-b2` project.

## Results

| β₁ | β₂ | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---:|---|
| 0.9 | 0.95 | — | — | Pending |
| 0.9 | 0.99 | — | — | Pending |
| 0.9 | 0.999 | — | — | Pending |
| 0.95 | 0.95 | — | — | Pending |
| 0.95 | 0.99 | — | — | Pending |
| 0.95 | 0.999 | — | — | Pending |

## Notes

Compare validation loss and bits per byte (BPB) against the `(0.9, 0.99)` control at equal token counts.
