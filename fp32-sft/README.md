# Qwen3-0.6B LoRA training after the FP32 CCE fix

This compares [503e0af](https://github.com/diplomatK/AReno/commit/503e0afb18a58924ba5dbc5990056af4ae367c66)
with [35b20f3](https://github.com/diplomatK/AReno/commit/35b20f31207a627170a88f9b364219823134ac23).
Both versions use CCE. The earlier dense comparison is a separate experiment.

## Independent processes

The public SFT Trainer ran four pairs per precision on one shared RTX 4090.
Each process loaded Qwen3-0.6B, executed 12 updates and saved a rank-4 LoRA
checkpoint. The order alternated between pairs. Each row below reports
the median across four runs of one version. Throughput uses total tokens
divided by total Trainer time for steps 3–12 in each run.

| CCE inputs | Version | Input tokens/s | Target tokens/s | Median step (s) | Peak allocated / reserved (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | before | 919.24 | 689.43 | 0.5561 | 2676.625 / 2706 |
| BF16 | after | 923.68 | 692.76 | 0.5530 | 2676.625 / 2706 |
| FP32 | before | 824.10 | 618.08 | 0.6181 | 3231.426 / 3244 |
| FP32 | after | 868.15 | 651.11 | 0.5758 | 3231.428 / 3244 |

The backbone was BF16 throughout. The FP32 intervention casts the hidden
states immediately before scoring. AReno then casts the head weight to
match. Both conversions are inside the timed update. The hook checks the
actual CCE input and weight dtypes. These measurements do not cover
an all-FP32 model or full-parameter fine-tuning.

Allocated peaks increased by 2048 bytes for the FP32 head and were
unchanged for BF16. Reserved peaks were unchanged. Timings varied widely.
Individual paired throughput changes ranged from −2.28% to +13.61% for
FP32 and −22.24% to +10.64% for BF16. An unrelated compute process was
present throughout the samples. The independent runs cannot establish a
speedup. All 16 checkpoints contained finite adapter tensors. Maximum
absolute differences in paired step losses were 0.000813 for FP32 and
0.000722 for BF16. Training trajectories were not bitwise identical.

## Alternating updates

To reduce the effect of changes in background load, the second experiment
loads both implementations in one Trainer worker. A denotes the earlier
operator and B the fix. Two 84-step runs per precision follow ABBA and
BAAB respectively. Discarding the first four updates of each run gives
80 measured updates per version per precision. These are successive
optimizer steps on a shared trajectory. Only the independent runs above
are used to compare memory, as the alternating versions share an allocator.

| CCE inputs | A tokens/s | B tokens/s | Pooled change | Median four-step block change | Blocks faster with B |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 910.57 | 906.47 | −0.45% | +0.54% | 24/40 |
| FP32 | 851.70 | 842.24 | −1.11% | −0.27% | 19/40 |

Pooling counts each input token and each timed second once. Both FP32
orders showed a small loss (−1.26% and −0.96%). The independent processes
showed the opposite direction for their median rates. Treat the alternating
result as a possible small cost of the fix. These shared-device observations
cannot isolate a one-percent effect from background variation.

## Method and reproduction

Use the [previous environment](../README.md) with PyTorch 2.9.0+cu128,
Triton 3.5.0 and a built CUDA extension in each checkout. Set MODEL to
the local ModelScope Qwen3-0.6B snapshot at revision
`09b42cad3d112e832108974449ccb5e8e0f5b5d1`. Set BEFORE and AFTER to the
two checkout roots above. Use absolute paths and a GPU with sufficient
free memory. Run from this directory.

```bash
export CUDA_VISIBLE_DEVICES=0
OUT="$PWD/independent-results" bash run.sh
OUT="$PWD/alternating-results" bash run.sh alternate
python summarize.py
```

The [portable launcher](run.sh) uses the previous 24-example dataset
generator, seed 71, batch 2, context 256, 512 input and 384 supervised
tokens per update, native attention and learning rate 1e-4. It omits
host-specific scheduling and process monitoring. The allocator limit
was 14.5% of device memory. A preliminary run hit that limit on a head
weight cast. All reported runs used expandable segments on both arms
and excluded that incomplete attempt.

The [measurement hook](shared-launch.py) synchronizes CUDA before and
after each worker update. Throughput uses the Trainer's
`policy_train_wall_time_s` including forward, loss, backward and optimizer
update. Model loading, data preparation and checkpoint serialization
are outside this interval. Memory is the maximum PyTorch allocated and
reserved memory across the measured updates of each process, including
resident tensors. It excludes other processes and non-PyTorch allocations.

[summarize.py](summarize.py) recomputes the published results from
[independent steps](steps.csv) and [alternating steps](alternate.csv).
[summary.csv](summary.csv) contains the independent run aggregates.
