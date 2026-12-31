# Public science SFT and FP32 replay

[AReno #707](https://github.com/inclusionAI/AReno/pull/707) · [tested revision](https://github.com/diplomatK/AReno/commit/6a07dbffd7eed4694323d5c2cc587d5353167c9a)

## Data and timing

[AM-Thinking-v1-Distilled science.jsonl](https://huggingface.co/datasets/a-m-team/AM-Thinking-v1-Distilled/blob/186b575b5cc2113f8ba81d4f4ac9ae2494633829/science.jsonl) is sampled at 1501-line intervals from offset zero. [prepare.py](prepare.py) takes the last 64 question and first 192 answer tokens. [Manifest](inputs.json) records source digest, line IDs and row hashes. All 28 answer windows are unique. Each timed run uses the first 24. Four further windows are reserved for continuation. The older 24-row stress fixture had only three distinct answer windows and is excluded here.

Qwen3-0.6B ModelScope revision 09b42cad3d112e832108974449ccb5e8e0f5b5d1, one RTX 4090 per run, Python 3.10.18, PyTorch 2.9.0+cu128, Triton 3.5.0, seed 71, native attention, rank-4 LoRA, LR 1e-4. FP32 loads the same weights in float32. The worker verified all 754,155,520 parameter elements were FP32. Framework TF32 overrides were disabled. Triton retains the existing tf32x3 projection.

Each fresh Trainer process ran a full epoch over the slice with 12 updates and an adapter save. Batch 2, context 256, 384 supervised tokens per step. Throughput is 5120 input tokens divided by summed policy_train_wall_time_s over steps 3–12, covering forward, loss, backward and update. Loading, saving and two warmups are excluded from timing. Peaks include all 12 train calls. [Steps](steps.csv) include loss, gradients and matching batch digests. [One-second process samples](audit.json) saw no other compute worker on that GPU. Other cards could be busy. This short run does not establish convergence.

| FP32 path | Input tokens/s by run | Median | Allocated / reserved MiB |
|---|---|---:|---:|
| Dense on 6a07dbf | 896.74, 887.90, 989.60 | 896.74 | 5139.51 / 5690 |
| af12820 before replay | 962.19, 924.53, 940.06 | 940.06 | 4173.46 / 4232 |
| 24f01fb one warp | 846.65, 836.15, 821.90 | 836.15 | 4173.46 / 4232 |
| 6a07dbf four warps | 909.03, 947.43, 944.25 | 944.25 | 4173.46 / 4232 |

Median throughput improved 12.93% vs the PR parent and 5.30% vs dense. Dense won run 3. Allocated and reserved peaks fell 18.80% and 25.62% vs dense. FP32 per-step absolute loss difference vs dense was below 2e-6. The +0.45% vs af12820 is within observed variability. That version failed 37 gradient checks.

BF16 control (two runs each): dense 833.33/926.11 vs CCE 916.27/1049.83 tokens/s. Allocated peaks 3149.63 vs 2677.63 MiB. This code change only affects FP32.

## Replay cost and correctness

Four warps share the projection while retaining the explicit reduction order. In a separate [untimed probe](triggers.csv), 2231/6120 shifted log denominators fell below 0.125, affecting all 192 blocks. With all rows forced through replay (512 × 1024 × 151936), reported spills fell from 1258 to 92 and median kernel time from 57.491 to 8.436 ms. [Sweep](tune.log) columns are kernel, BM, BV, BK, warps, stages, registers, spills and milliseconds. One unsupported backward tile exceeded shared memory and was excluded.

[Alternating controls](paired.csv) switched between A = af12820 and B = 6a07dbf within a shared training trajectory. Each order ran 84 steps, discarded four and measured 40 per arm. ABBA gave 929.30/928.71 tokens/s (−0.06%), BAAB gave 977.66/953.56 (−2.47%). Small residual costs remain possible.

- 44 CCE tests passed. [372 edge rows](edges.csv) match 24f01fb byte for byte. FP32 and BF16 each passed 126 wide and 60 shift checks. All [10 independent cases](matrix.json) and both uneven TP ranks passed. CPU selection passed 1551 tests with 34 skips. See [closed-form caveats](../fp32-dec28).
- Frozen head, 4096 tokens, hidden 1024. Extra allocated memory fell from 1536.02 to 16.06 MiB at [32768](head-32768.json) and 3072.02 to 16.06 MiB at [65536](head-65536.json). The isolated head stayed slower (46.11 vs 20.69 ms and 84.16 vs 36.24 ms).
- Fresh process with --lora-adapter-path after step 12. Before updating, all 392 tensors exactly matched the saved file. After two updates on four further examples all changed and remained finite. Optimizer, step counter, sampler and schedule restart. This validates adapter continuation only.
- [Native TensorBoard metrics](native-metrics.json) come from a separate three-step BF16 GRPO smoke test with the [original prompts and reward](../raw/pr-validation/run_native_logp.sh) pointed to the new checkout. SFT does not emit this rollout metric. No RL quality claim.

## Reproduction

Build each CUDA checkout with `pip install -e . --no-deps --no-build-isolation` in a compatible environment. Set absolute paths PRE, OLD, NEW to af12820, 24f01fb, 6a07dbf, MODEL to the pinned snapshot, SCIENCE to the JSONL and OUT to a fresh directory. Set DEVICE to an idle physical GPU index. Run `bash reproduce.sh`. This syntax-checked wrapper stages the [original commands](run.sh), [instrumentation](measure.py) and [controls](mixed.sh) sequentially. The measured controls ran on a second 4090.

Run `python summary.py` and `python audit.py` here without CUDA. With the new checkout on PYTHONPATH, run pytest on tests/test_cce.py and tests/test_cce_cpu.py, then `python ../bf16-dec27/edge.py`, `python ../raw/pr-validation/ref001/compare.py --out matrix.json` and `python tune.py`. Run scripts/benchmark_cce.py with `--tokens 4096 --hidden 1024 --dtype float32 --vocab 32768` and repeat with 65536.
