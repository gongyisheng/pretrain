# Muon Per-Head Sweep

## Hypothesis

Orthogonalizing query and key updates per head may improve validation loss and bits per byte (BPB). Adding value heads tests whether that effect extends to the value projection.

## Setup

| Config | `qk_per_head` | `v_per_head` | Approx. parameters |
|---|---|---|---:|
| `qwen3_51m_muon_no_per_head` | false | false | 50.93M |
| `qwen3_51m_muon_qk_per_head` | true | false | 50.93M |
| `qwen3_51m_muon_qkv_per_head` | true | true | 50.93M |

Each of the eight layers has eight query heads, four key heads, and four value heads. MuonW orthogonalizes each enabled projection in separate 64-row blocks, one per head. It treats each disabled projection and the attention output projection as a whole matrix. Q/K only is the default.

All runs use Qwen3 51M on OpenWebText, sequence length 1024, batch size 16, 16 gradient accumulation steps, bf16, and seed 42. MuonW uses Nesterov momentum 0.99, weight decay 0.1, `match_rms_adamw`, and epsilon `1e-6`. The AdamW fallback uses weight decay 0.05. Training runs for 50,000 steps with 1,500 warmup steps and cosine decay from `1e-2` to `1e-5`. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

Check GPU usage and set `gpu` to a free device index.

```bash
nvidia-smi
gpu=0
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/muon_per_head/run.sh
```

The launcher follows the table order and forwards all CLI arguments. Checkpoints go under `checkpoints/muon_per_head/<config>/`. The W&B project is `pretrain-muon-per-head`.

## Results

| Per-head projections | Final validation loss | Final validation BPB |
|---|---:|---:|
| None | Pending | Pending |
| Q/K | Pending | Pending |
| Q/K/V | Pending | Pending |

## Notes

Compare at equal token counts. The first two runs isolate Q/K splitting. The last two isolate V splitting with Q/K already split.
