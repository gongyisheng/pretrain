# MuonC Nesterov Comparison

## Hypothesis

MuonC with Nesterov momentum may achieve lower validation loss and bits per byte (BPB) than MuonC with ordinary momentum.

## Setup

| Config | Nesterov | Projection LR multiplier | Approx. parameters |
|---|---|---:|---:|
| [qwen3_51m_muonc_nesterov_off.yaml](qwen3_51m_muonc_nesterov_off.yaml) | Off | `0.9808627142701484` | 50.93M |
| [qwen3_51m_muonc_nesterov_on.yaml](qwen3_51m_muonc_nesterov_on.yaml) | On | `1` | 50.93M |

The parameter count is 50,931,264, computed with `TransformerLM.compute_parameters`. Both runs use dense Qwen3 51M, OpenWebText, the custom 50K BPE tokenizer, a 1% validation split, and seed 42.

The `composite` optimizer assigns attention and MLP projection weights to MuonC. Both runs use momentum `0.99`, `muon_eps` of `1e-6`, and the `match_rms_adamw` learning-rate adjustment. MuonC scales its weight decay coefficient of `0.2` by each parameter group's `lr / max_lr`.

With Nesterov off, the multiplier lowers the scheduled learning rate for weights matching `_proj\.weight$` by about 1.91% throughout training. The AdamW learning rate stays the same in both runs.

AdamW handles the remaining parameters with betas `(0.9, 0.99)` and `adam_eps` of `1e-8`. It applies weight decay `0.05` to the shared embedding and LM head weight and zero decay to normalization weights and attention sinks.

Each run trains for 50,000 steps (13.1072B tokens) with sequence length 1,024, batch size 16, 16 gradient accumulation steps, bf16, and gradient clipping at 1.0. The base learning rate warms up to `1e-2` over 1,500 steps and follows cosine decay to `1e-5`. Runs evaluate 100 batches every 100 steps and save checkpoints every 5,000 steps.

## Run

The [launcher](run.sh) runs Off then On and forwards CLI arguments to both. Checkpoints go under `checkpoints/muonc_nesterov/<config stem>/`. W&B uses project `pretrain-muonc-nesterov` and run names `qwen3-51m-muonc-nesterov-{off,on}`.

From the repository root, choose a free GPU with `nvidia-smi`. The examples use GPU 0.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc_nesterov/run.sh
```

To screen both settings for 10,000 steps, keep the 50,000-step schedule and stop early.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc_nesterov/run.sh --training.early_stop=10000
```

To run only the Nesterov variant, pass its config directly.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/muonc_nesterov/qwen3_51m_muonc_nesterov_on.yaml
```

## Results

Earlier W&B runs use the same names with different optimizer settings. The table covers only the configurations above.

| Nesterov | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---|
| Off | — | — | Pending |
| On | — | — | Pending |

## Notes

- Compare both runs at equal token counts.
- Repeat the comparison with additional matched seeds to assess reproducibility.
