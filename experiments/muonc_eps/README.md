# MuonC epsilon sweeps

## Hypothesis

Increasing epsilon may affect validation loss more in the AdamW fallback than in MuonC because AdamW applies epsilon to each element's gradient RMS, while MuonC clamps update matrix norms. The AdamW sweep also tests whether lowering epsilon below `1e-8` improves validation loss.

## Setup

| Swept ε | MuonC sweep config | Fallback AdamW sweep config | Approx. parameters |
|---:|---|---|---:|
| `1e-3` | `qwen3_51m_muonc_muon_eps_1e-3.yaml` | `qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-3.yaml` | 50.93M |
| `1e-6` | `qwen3_51m_muonc_muon_eps_1e-6.yaml` | `qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-6.yaml` | 50.93M |
| `1e-8` | — | `qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-8.yaml` | 50.93M |
| `1e-10` | — | `qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-10.yaml` | 50.93M |
| `1e-12` | — | `qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-12.yaml` | 50.93M |
| `1e-15` | — | `qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-15.yaml` | 50.93M |

Both sweeps include the same baseline settings (`muon_eps: 1e-6`, `adam_eps: 1e-8`) with separate checkpoint directories and W&B run names.

MuonC uses Nesterov momentum `0.99`, `match_rms_adamw`, and corrected weight decay `0.2`. The AdamW fallback uses betas `(0.9, 0.99)` and weight decay `0.05`.

Each run trains Qwen3 51M on OpenWebText for 50,000 steps with LeCun normal initialization for hidden matrices, seed 42, bf16, sequence length 1024, batch size 16, and 16 gradient accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and follows cosine decay to `1e-5`. Each run evaluates 100 batches every 100 steps and checkpoints every 5,000 steps.

## Run

Select a free GPU with `nvidia-smi` and run from the repository root. The examples use GPU 0.

Sweep `muon_eps` over `1e-3` and `1e-6` with `adam_eps` fixed at `1e-8`.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc_eps/run_muon_eps.sh
```

Sweep the six fallback `adam_eps` values with `muon_eps` fixed at `1e-6`.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc_eps/run_adam_eps.sh
```

Both launchers follow table order and forward CLI overrides. Each of the eight configs has its own directory under `checkpoints/muonc_eps/` and run name in the W&B project `pretrain-muonc-eps`.

## Results

| Swept ε | MuonC sweep loss | MuonC sweep BPB | AdamW sweep loss | AdamW sweep BPB |
|---:|---:|---:|---:|---:|
| `1e-3` | — | — | — | — |
| `1e-6` | — | — | — | — |
| `1e-8` | N/A | N/A | — | — |
| `1e-10` | N/A | N/A | — | — |
| `1e-12` | N/A | N/A | — | — |
| `1e-15` | N/A | N/A | — | — |

## Notes

Compare validation loss and bits per byte (BPB) against each sweep’s baseline at equal token counts.

- `optim/muon_eps_bound_ratio` reports the fraction of nonzero update matrices whose Frobenius norm falls below Muon epsilon before Newton–Schulz normalization.
- `optim/adam_eps_bound_ratio` reports the fraction of positive bias-corrected gradient RMS values below AdamW epsilon.
