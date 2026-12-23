# Muon and AdamW epsilon sweeps

## Hypothesis

On Qwen3 51M, increasing epsilon may affect AdamW updates to the shared embedding more than Muon updates to hidden matrices.

## Setup

| Swept ε | Muon sweep config | Fallback AdamW sweep config | Approx. parameters |
|---:|---|---|---:|
| `1e-3` | `qwen3_51m_muon_eps_1e-3.yaml` | `qwen3_51m_muon_eps_1e-6_adam_eps_1e-3.yaml` | 50.93M |
| `1e-6` | `qwen3_51m_muon_eps_1e-6.yaml` | `qwen3_51m_muon_eps_1e-6_adam_eps_1e-6.yaml` | 50.93M |
| `1e-8` | — | `qwen3_51m_muon_eps_1e-6_adam_eps_1e-8.yaml` | 50.93M |
| `1e-10` | — | `qwen3_51m_muon_eps_1e-6_adam_eps_1e-10.yaml` | 50.93M |
| `1e-12` | — | `qwen3_51m_muon_eps_1e-6_adam_eps_1e-12.yaml` | 50.93M |
| `1e-15` | — | `qwen3_51m_muon_eps_1e-6_adam_eps_1e-15.yaml` | 50.93M |

Both sweeps include the same baseline settings (`muon_eps: 1e-6`, `adam_eps: 1e-8`), so each can run independently.

MuonW (`muonw`) updates the hidden matrices with weight decay `0.1`, momentum `0.99`, Nesterov enabled, and `match_rms_adamw` learning-rate scaling. AdamW updates the remaining parameters with betas `(0.9, 0.99)` and weight decay `0.05` on eligible weights.

Both sweeps initialize the hidden matrices and the weight shared by the embedding and LM head from a normal distribution with mean zero and fixed standard deviation `0.01`.

The training schedule matches the [AdamW epsilon sweep](../adamw_eps/README.md). Each run uses OpenWebText, seed 42, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and decays to `1e-5` on a cosine schedule ending at step 50,000. Each run evaluates 100 batches every 100 steps and saves checkpoints every 5,000 steps.

## Run

Select a free GPU with `nvidia-smi`. The examples use GPU 0. Run the scripts from the repository root.

First, sweep `muon_eps` over `1e-3` and `1e-6` with `adam_eps` fixed at `1e-8`.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muon_eps/run_muon_eps.sh
```

Then sweep the fallback `adam_eps` with `muon_eps` fixed at `1e-6`.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muon_eps/run_adam_eps.sh
```

The Muon launcher runs two configs and the AdamW launcher runs six. Both follow table order and forward CLI overrides. All eight runs have distinct checkpoint directories under `checkpoints/muon_eps/` and names in the W&B project `pretrain-muon-eps`.

## Results

### Muon epsilon sweep

| Muon ε | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---|
| `1e-3` | — | — | Pending |
| `1e-6` | — | — | Pending |

### Fallback AdamW epsilon sweep

| Fallback AdamW ε | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---|
| `1e-3` | — | — | Pending |
| `1e-6` | — | — | Pending |
| `1e-8` | — | — | Pending |
| `1e-10` | — | — | Pending |
| `1e-12` | — | — | Pending |
| `1e-15` | — | — | Pending |

## Notes

Compare `val/loss` and `val/bpb` against each sweep’s baseline at equal token counts.

- `optim/muon_eps_bound_ratio` measures the fraction of nonzero update matrices whose Frobenius norm falls below Muon ε before Newton–Schulz normalization.
- `optim/adam_eps_bound_ratio` measures the fraction of fallback parameter elements whose bias-corrected gradient RMS is positive and below AdamW ε, excluding zero RMS values.
