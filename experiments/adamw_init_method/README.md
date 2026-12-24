# AdamW Initialization Sweep

## Hypothesis

The initial weight scale may affect validation loss for Qwen3 51M trained with AdamW on OpenWebText. The control uses a fixed standard deviation of 0.02.

## Setup

All configurations use normal initialization. The [original sweep](run.sh) compares nine configurations at seed 42 in the order shown below.

| Config | Method | `init_std` | Approx. parameters |
|---|---|---:|---:|
| [qwen3_51m_adamw_fixed_std_0.001.yaml](qwen3_51m_adamw_fixed_std_0.001.yaml) | Fixed | 0.001 | 50.93M |
| [qwen3_51m_adamw_fixed_std_0.002.yaml](qwen3_51m_adamw_fixed_std_0.002.yaml) | Fixed | 0.002 | 50.93M |
| [qwen3_51m_adamw_fixed_std_0.005.yaml](qwen3_51m_adamw_fixed_std_0.005.yaml) | Fixed | 0.005 | 50.93M |
| [qwen3_51m_adamw_fixed_std_0.01.yaml](qwen3_51m_adamw_fixed_std_0.01.yaml) | Fixed | 0.01 | 50.93M |
| [qwen3_51m_adamw_fixed_std_0.02.yaml](qwen3_51m_adamw_fixed_std_0.02.yaml) | Fixed (control) | 0.02 | 50.93M |
| [qwen3_51m_adamw_fixed_std_0.05.yaml](qwen3_51m_adamw_fixed_std_0.05.yaml) | Fixed | 0.05 | 50.93M |
| [qwen3_51m_adamw_lecun.yaml](qwen3_51m_adamw_lecun.yaml) | LeCun | 0.02 | 50.93M |
| [qwen3_51m_adamw_xavier.yaml](qwen3_51m_adamw_xavier.yaml) | Xavier | 0.02 | 50.93M |
| [qwen3_51m_adamw_kaiming.yaml](qwen3_51m_adamw_kaiming.yaml) | Kaiming | 0.02 | 50.93M |

The token embedding and LM head share a weight matrix initialized with standard deviation `init_std`. Fixed initialization uses the same standard deviation for attention and MLP projections. LeCun, Xavier, and Kaiming [derive each projection’s standard deviation from its dimensions](../../src/model/transformer.py).

Both the matrix and fallback optimizers use AdamW with betas `(0.9, 0.99)`, epsilon `1e-8`, and weight decay `0.05` on eligible weights. The learning rate warms up to `1e-2` over 1,500 steps, then follows cosine decay to `1e-5` at step 50,000.

Each run uses the custom 50K BPE tokenizer, a 1% validation split, sequence length 1,024, bf16, and gradient clipping at 1.0. Each optimizer step accumulates 16 batches of 16 sequences (262,144 tokens). Runs evaluate 100 batches every 100 steps and save checkpoints every 5,000 steps.

### Seed sweep

The [seed sweep](run_seed.sh) checks whether fixed 0.02 retains its validation loss advantage over Kaiming and Xavier. It repeats the three best configurations from step 50,000 with the same three randomly selected seeds. All other training settings stay fixed.

| Seed | Kaiming | Xavier | Fixed 0.02 |
|---:|---|---|---|
| 3569 | [Kaiming](qwen3_51m_adamw_seed_3569_kaiming.yaml) | [Xavier](qwen3_51m_adamw_seed_3569_xavier.yaml) | [Fixed 0.02](qwen3_51m_adamw_seed_3569_fixed_std_0.02.yaml) |
| 3927 | [Kaiming](qwen3_51m_adamw_seed_3927_kaiming.yaml) | [Xavier](qwen3_51m_adamw_seed_3927_xavier.yaml) | [Fixed 0.02](qwen3_51m_adamw_seed_3927_fixed_std_0.02.yaml) |
| 7361 | [Kaiming](qwen3_51m_adamw_seed_7361_kaiming.yaml) | [Xavier](qwen3_51m_adamw_seed_7361_xavier.yaml) | [Fixed 0.02](qwen3_51m_adamw_seed_7361_fixed_std_0.02.yaml) |

## Run

From the repository root, use `nvidia-smi` to choose a free GPU. The examples use GPU 0.

Run the original sweep at seed 42.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_init_method/run.sh
```

Run the nine additional configurations sequentially. The launcher runs Kaiming, Xavier, and fixed 0.02 for each seed before moving to the next.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_init_method/run_seed.sh
```

Run the control alone with its YAML file.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/adamw_init_method/qwen3_51m_adamw_fixed_std_0.02.yaml
```

Both launchers forward CLI overrides to every run. Passing `--training.early_stop=10000` stops each run at step 10,000 while keeping the 50,000-step schedule.

Each configuration uses its filename stem as its W&B run name and saves checkpoints under `checkpoints/adamw_init_method/<config-stem>/`. To keep checkpoints from multiple runs of one configuration, give each run a separate `--training.checkpoint_dir`.

## Results

The table shows unsmoothed `val/loss` for seed 42 from W&B project `pretrain-adamw-init-method` at matched optimizer steps.

| Initialization | W&B run ID | Loss at 10,000 | Loss at 50,000 |
|---|---|---:|---:|
| Fixed 0.001 | `t139yxvd` | 3.531537 | 3.179491 |
| Fixed 0.002 | `qf59gjbl` | 3.532810 | 3.182367 |
| Fixed 0.005 | `3t2nw7qy` | 3.526413 | 3.177980 |
| Fixed 0.01 | `c9w8h7l5` | 3.525056 | 3.180135 |
| Fixed 0.02 (control) | `vm7pozny` | **3.514543** | **3.173465** |
| Fixed 0.05 | `cww16tpr` | 3.515578 | 3.177170 |
| LeCun | `jqty4o21` | 3.517830 | 3.176680 |
| Xavier | `oowaqh9h` | 3.515010 | 3.175450 |
| Kaiming | `v5djg7aj` | 3.514938 | 3.175624 |

## Notes

Fixed 0.02 had the lowest validation loss at all 200 evaluations from step 30,100 through 50,000. Its final loss was 0.00199 below Xavier and 0.00216 below Kaiming. Each configuration ran once with seed 42, so the sweep cannot establish whether the advantage persists across seeds.
