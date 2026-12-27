# Full-model FP32 SFT across the CCE precision fix

Both [503e0af](https://github.com/diplomatK/AReno/commit/503e0afb18a58924ba5dbc5990056af4ae367c66)
(A) and [35b20f3](https://github.com/diplomatK/AReno/commit/35b20f31207a627170a88f9b364219823134ac23)
(B) used CCE. On the same RTX 4090, FP32 peak memory stayed constant
and both alternating orders gave slightly lower throughput with B.
These short runs are consistent with a small cost. They cannot establish
its exact size or predict throughput on longer workloads.

## Independent training runs

The public Qwen3-0.6B Trainer ran four pairs per precision, in AB, BA,
AB, BA order. Each process trained a fresh rank-4 LoRA adapter for 12
updates and saved a checkpoint. We measured steps 3–12. Throughput is
the median of four per-process rates. Memory is the maximum PyTorch
peak over those measured steps, including resident tensors.

| Model | A input tokens/s | B input tokens/s | Change | Peak allocated MiB A → B | Peak reserved MiB A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1128.01 | 1099.21 | −2.55% | 4173.461 → 4173.461 | 4232 → 4232 |
| BF16 control | 1007.81 | 1020.64 | +1.27% | 2677.625 → 2677.625 | 2700 → 2700 |

FP32 paired changes were +13.87%, −6.54%, −5.83% and −1.72%.
BF16 changes were −0.27%, −0.51%, +7.83% and −2.65%.
The largest absolute difference in paired step losses was 3.875e-7
or less for FP32 and 8.562e-4 or less for BF16. Final adapter tensors
differed by at most 1.039e-4 and 1.374e-3 respectively in absolute value.
Training trajectories were not bitwise identical. See the
[step data](steps.csv) and [checkpoint and sampling checks](steps-checks.csv).

## Alternating full-model FP32 updates

Two additional runs alternated the CCE implementations in one worker
on successive optimizer steps following the order shown. Each ran 84
updates. Discarding the first four of each leaves 80 measured steps
per version overall. The shared trajectory reduces timing drift.
Independent runs above provide the memory and paired-loss comparison.

| Order | A input tokens/s | B input tokens/s | Change |
| --- | ---: | ---: | ---: |
| ABBA | 1122.23 | 1114.83 | −0.66% |
| BAAB | 1077.65 | 1068.42 | −0.86% |
| Pooled | 1099.49 | 1091.13 | −0.76% |

The median four-step block change was −0.13%. B was faster in 19 of
40 blocks. See the [alternating steps](alternate.csv) and
[checks](alternate-checks.csv).

## Scope and checks

- The same BF16 source weights were loaded with `torch_dtype` set to
  `float32` for the FP32 runs. Casting cannot recover lost storage precision.
  All 754,155,520 registered parameter elements were FP32 in that setting.
  The BF16 control had 754,089,984 BF16 and 65,536 FP32 elements.
  Only LoRA parameters were trained. TF32 was disabled.
- The dataset contains 24 synthetic pretokenized examples. Batch size 2,
  context 256, 64 masked prompt tokens per sequence, seed 71, native
  attention, learning rate 1e-4, 33% allocator cap. Throughput divides
  input tokens by total Trainer `policy_train_wall_time_s` over each window,
  covering forward, loss, backward and optimizer update. Startup, loading,
  and checkpoint serialization are excluded.
- All 360 updates had 512 input and 384 target tokens, one CCE call,
  no dense fallback, the expected hidden-state and output-weight dtypes,
  and finite loss and gradient norm. All 392 adapter tensors in each of
  18 saved checkpoints were finite. This checks training stability.
  The PR reports the separate materialized-reference precision tests.
- The server remained shared. We checked the selected GPU before each
  launch and sampled compute processes about once a second. Of 555
  samples, 315 contained the worker and the remainder were empty.
  No other compute PID was observed. Sampling may miss brief activity.

## Reproduction

Use the [original environment](../README.md), PyTorch 2.9.0+cu128 and
Triton 3.5.0. Set `BEFORE` and `AFTER` to absolute paths to both checkouts
with the CUDA extension built. Set `MODEL` to the local ModelScope Qwen3-0.6B
snapshot at revision `09b42cad3d112e832108974449ccb5e8e0f5b5d1`.
The model.safetensors SHA-256 is
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
Run from this directory with host PIDs visible and choose one idle GPU.

```bash
# Recompute published figures from the CSVs with Python alone.
python summarize.py

# Reproduce training in a new directory.
CUDA_VISIBLE_DEVICES=0 OUT="$PWD/new-results" bash run.sh
```

[run.sh](run.sh) combines the two launches in a portable script.
[full.py](full.py) contains the worker instrumentation and imports
[alternate.py](alternate.py) for alternating runs only.
[verify.py](verify.py) checks the raw outputs and exports tables without
host paths or process identifiers.
