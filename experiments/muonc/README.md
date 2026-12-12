# MuonC Learning-Rate Sweep

## Hypothesis

MuonC scales hidden-matrix weight decay by the ratio of the current learning rate to its peak. This may improve validation loss over MuonW at the same peak learning rate. Four MuonC runs test how the choice of peak learning rate affects that result.

## Setup

| Config | Hidden-matrix optimizer | Peak LR | Steps | Approx. parameters |
|---|---|---:|---:|---:|
| `qwen3_51m_muonw` | MuonW | `1e-2` | 50,000 | 50.93M |
| `qwen3_51m_muonc_lr2e-3` | MuonC | `2e-3` | 50,000 | 50.93M |
| `qwen3_51m_muonc_lr5e-3` | MuonC | `5e-3` | 50,000 | 50.93M |
| `qwen3_51m_muonc_lr1e-2` | MuonC | `1e-2` | 50,000 | 50.93M |
| `qwen3_51m_muonc_lr2e-2` | MuonC | `2e-2` | 50,000 | 50.93M |

All runs use Qwen3 51M with attention sinks and QK normalization on OpenWebText with the custom 50K BPE tokenizer and a 1% validation split. Sequence length 1024, batch size 16, and 16 gradient accumulation steps give 262,144 tokens per update and 13.1072B tokens per run.

The peak LR applies to both optimizer groups. Hidden matrices use momentum 0.99, Nesterov updates, and `match_rms_adamw`. The remaining parameters use AdamW with betas `(0.9, 0.99)`. Both groups use weight decay 0.1 on eligible parameters. The schedule warms up for 1,500 steps and follows cosine decay to `1e-5`, matching the [Muon learning-rate sweep](../muon/README.md).

## Run

Choose a free GPU (GPU 0 in this example).

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc/run.sh
```

The runner trains the MuonW baseline first, then the four MuonC configurations in table order. It forwards extra arguments to every run. Each configuration has its own checkpoint directory under `checkpoints/muonc/` and its own run name in the `pretrain-muonc` W&B project.

## Results

| Optimizer | Peak LR | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---:|---|
| MuonW | `1e-2` | — | — | Pending |
| MuonC | `2e-3` | — | — | Pending |
| MuonC | `5e-3` | — | — | Pending |
| MuonC | `1e-2` | — | — | Pending |
| MuonC | `2e-2` | — | — | Pending |

## Notes

Compare MuonC with MuonW at `1e-2` to isolate the effect of corrected decay. Compare validation loss and BPB across the four MuonC runs at 50,000 steps to assess sensitivity to peak LR.
