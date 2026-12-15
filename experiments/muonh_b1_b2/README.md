# MuonH β₁/β₂ Sweep for the AdamW Fallback

## Hypothesis

Changing the AdamW fallback betas may lower validation loss relative to the `(0.9, 0.99)` control.

## Setup

| Config | AdamW β₁ | AdamW β₂ | Approx. parameters |
|---|---:|---:|---:|
| `qwen3_51m_muonh_b1_0.9_b2_0.95` | 0.9 | 0.95 | 50.93M |
| `qwen3_51m_muonh_b1_0.9_b2_0.99` | 0.9 | 0.99 | 50.93M |
| `qwen3_51m_muonh_b1_0.9_b2_0.999` | 0.9 | 0.999 | 50.93M |
| `qwen3_51m_muonh_b1_0.95_b2_0.95` | 0.95 | 0.95 | 50.93M |
| `qwen3_51m_muonh_b1_0.95_b2_0.99` | 0.95 | 0.99 | 50.93M |
| `qwen3_51m_muonh_b1_0.95_b2_0.999` | 0.95 | 0.999 | 50.93M |
| `qwen3_51m_muonh_b1_0.99_b2_0.95` | 0.99 | 0.95 | 50.93M |
| `qwen3_51m_muonh_b1_0.99_b2_0.99` | 0.99 | 0.99 | 50.93M |
| `qwen3_51m_muonh_b1_0.99_b2_0.999` | 0.99 | 0.999 | 50.93M |

The control matches the [MuonH run with Nesterov enabled](../muonh_nesterov/qwen3_51m_muonh_nesterov_on.yaml). MuonH updates the hidden matrices with momentum `0.99` and zero weight decay. AdamW applies weight decay `0.05` to the weight shared by the embedding and LM head, and zero decay to normalization parameters and attention sinks.

All runs train Qwen3 51M on OpenWebText with seed 42, sequence length 1024, batch size 16 and 16 gradient accumulation steps. The learning rate warms up to `5e-3` over 1,500 steps and decays to `1e-5` on a cosine schedule ending at step 50,000. Each run evaluates 100 batches every 100 steps and saves checkpoints every 5,000 steps.

## Run

From the repository root, choose a free GPU using `nvidia-smi`. The example uses GPU 0.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_b1_b2/run.sh
```

The launcher runs all nine pairs sequentially and forwards CLI overrides to each run. Each config has its own directory under `checkpoints/muonh_b1_b2/` and a distinct run name in the W&B project `pretrain-muonh-b1-b2`.

## Results

| AdamW β₁ | AdamW β₂ | Final validation loss | Final validation BPB | Status |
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

Compare validation loss and bits per byte (BPB) at equal token counts. To isolate the effect of each beta, hold the other beta fixed.
