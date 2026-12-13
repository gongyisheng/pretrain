# AdamW epsilon sweep

## Hypothesis

On Qwen3 51M, validation loss may change little below the default `1e-8`, while `1e-3` may damp updates enough to slow learning. The six values follow [Table 2 of In Search of Adam’s Secret Sauce](https://papers.nips.cc/paper_files/paper/2025/file/5bd9aa206d782e4e1f7ab5d177a10828-Paper-Conference.pdf#page=7).

## Setup

| Config | AdamW ε | Approx. parameters |
|---|---:|---:|
| `qwen3_51m_adamw_eps_1e-3.yaml` | `1e-3` | 50.93M |
| `qwen3_51m_adamw_eps_1e-6.yaml` | `1e-6` | 50.93M |
| `qwen3_51m_adamw_eps_1e-8.yaml` | `1e-8` | 50.93M |
| `qwen3_51m_adamw_eps_1e-10.yaml` | `1e-10` | 50.93M |
| `qwen3_51m_adamw_eps_1e-12.yaml` | `1e-12` | 50.93M |
| `qwen3_51m_adamw_eps_1e-15.yaml` | `1e-15` | 50.93M |

Both AdamW optimizers use the same `adam_eps`, betas `(0.9, 0.99)`, and weight decay `0.05` on eligible weights. Hidden matrices use Kaiming normal initialization. The tied embedding and LM head use a normal distribution with standard deviation `0.02`.

All runs train on OpenWebText with seed 42, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and follows cosine decay to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves checkpoints every 5,000 steps.

## Run

Choose a free GPU from `nvidia-smi`. The example uses GPU 0.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_eps/run.sh
```

The launcher runs the six configs in table order and forwards CLI overrides to each run. Each config has a separate directory under `checkpoints/adamw_eps/` and a unique run name in the W&B project `pretrain-adamw-eps`.

## Results

| AdamW ε | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---|
| `1e-3` | — | — | Pending |
| `1e-6` | — | — | Pending |
| `1e-8` | — | — | Pending |
| `1e-10` | — | — | Pending |
| `1e-12` | — | — | Pending |
| `1e-15` | — | — | Pending |

## Notes

Compare `val/loss` and bits per byte (`val/bpb`) against the `1e-8` control at equal token counts. Track `optim/adam_eps_bound_ratio` to see what fraction of positive, bias-corrected gradient RMS values fall below ε.
