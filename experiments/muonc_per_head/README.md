# MuonC Per-Head Sweep

## Hypothesis

Orthogonalizing query and key updates separately for each head may lower validation loss with MuonC. The third run tests whether splitting the value projection helps further.

## Setup

| Config | `qk_per_head` | `v_per_head` | Q/K/V matrices per layer | Approx. parameters |
|---|---|---|---:|---:|
| `qwen3_51m_muonc_no_per_head` | false | false | 3 | 50.93M |
| `qwen3_51m_muonc_qk_per_head` | true | false | 13 | 50.93M |
| `qwen3_51m_muonc_qkv_per_head` | true | true | 16 | 50.93M |

Each of the eight Qwen3 layers has eight query heads, four key heads and four value heads. MuonC orthogonalizes each enabled head as a separate 64 × 512 matrix. It processes each unsplit projection as a single matrix.

The runs use the [MuonC epsilon sweep baseline](../muonc_eps/qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-8.yaml). MuonC uses Nesterov momentum `0.99`, corrected weight decay `0.2`, `match_rms_adamw` and `muon_eps: 1e-6`. The AdamW fallback uses betas `(0.9, 0.99)`, weight decay `0.05` and epsilon `1e-8`.

Training uses OpenWebText, LeCun normal initialization for hidden weights, seed 42, bf16, sequence length 1024, batch size 16 and 16 accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and follows cosine decay to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, select a free GPU. This example uses GPU 0.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc_per_head/run.sh
```

The launcher runs the configs in table order and forwards CLI overrides to each run. Checkpoints go under `checkpoints/muonc_per_head/<config>/`. The W&B project is `pretrain-muonc-per-head`.

## Results

| Per-head projections | Final validation loss | Final validation BPB |
|---|---:|---:|
| None | Pending | Pending |
| Q/K | Pending | Pending |
| Q/K/V | Pending | Pending |

## Notes

Compare `val/loss` and `val/bpb` at equal steps. The first two runs isolate Q/K splitting. The last two isolate V splitting.
