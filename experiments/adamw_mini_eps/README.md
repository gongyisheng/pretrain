# AdamW-mini Epsilon Sweep

## Hypothesis

An epsilon of `1e-3` may slow learning by shrinking updates to hidden matrices. Below `1e-8`, validation loss may change little if the gradient RMS usually exceeds epsilon.

## Setup

| Config | AdamW-mini ε | AdamW fallback ε | Approx. parameters |
|---|---:|---:|---:|
| `qwen3_51m_adamw_mini_eps_1e-3.yaml` | `1e-3` | `1e-8` | 50.93M |
| `qwen3_51m_adamw_mini_eps_1e-6.yaml` | `1e-6` | `1e-8` | 50.93M |
| `qwen3_51m_adamw_mini_eps_1e-8.yaml` | `1e-8` | `1e-8` | 50.93M |
| `qwen3_51m_adamw_mini_eps_1e-10.yaml` | `1e-10` | `1e-8` | 50.93M |
| `qwen3_51m_adamw_mini_eps_1e-12.yaml` | `1e-12` | `1e-8` | 50.93M |
| `qwen3_51m_adamw_mini_eps_1e-15.yaml` | `1e-15` | `1e-8` | 50.93M |

AdamW-mini updates hidden attention and MLP matrices with betas `(0.99, 0.999)` and weight decay `0.1`. It shares second moments per query and key head and per output row for other matrices. AdamW uses betas `(0.9, 0.99)` and applies weight decay `0.05` to the tied embedding and output weight. Normalization weights and attention sinks use AdamW without decay.

Each run trains Qwen3 51M on OpenWebText with custom 50K BPE, a 1% validation split, seed 42, and bf16. Linear and embedding weights use normal initialization with standard deviation `0.02`. Training uses 1,024-token sequences, batch size 16, and 16 gradient accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and follows cosine decay to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves checkpoints every 5,000 steps.

## Run

From the repository root, check GPU usage and replace `0` with a free device index.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_mini_eps/run.sh
```

The launcher runs the configs in table order and forwards CLI overrides to each run. Checkpoints go under `checkpoints/adamw_mini_eps/<config>/` and W&B logs go to `pretrain-adamw-mini-eps`.

## Results

| AdamW-mini ε | Final validation loss | Final validation BPB |
|---:|---:|---:|
| `1e-3` | — | — |
| `1e-6` | — | — |
| `1e-8` | — | — |
| `1e-10` | — | — |
| `1e-12` | — | — |
| `1e-15` | — | — |

## Notes

Compare `val/loss` and `val/bpb` at equal token counts against the `1e-8` control.

Use `optm/adam_eps_bound_ratio/<parameter>` to compare the fraction of positive, bias-corrected gradient RMS values below ε for each hidden matrix.
