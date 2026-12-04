# AReno #588 · CCE backward fix validation

The tested source tree is published as [`503e0af`](https://github.com/diplomatK/AReno/commit/503e0afb18a58924ba5dbc5990056af4ae367c66). The server logs record the pre-squash commit `476b6393efabe0bbb6a26c119cc3b2fc7d49c712` and the applied [patch](raw/candidate-fixes.patch), SHA-256 `cb7de2da4fa489c6f31312e566e11212b1082c8d80b040288706272979331254`. The local and server copies of all three patched files had identical SHA-256 digests. The scope follows [AReno Issue #588](https://github.com/inclusionAI/AReno/issues/588).

## Numerical regression

CCE now subtracts the predicted probability from the target indicator in FP32 before multiplying by the upstream gradient and rounding for the matmuls. With BF16 logits `[20, 0]`, target index 0, and FP32 upstream gradient 1.003, the old CCE hidden gradient was 0.06005859. The fixed CUDA kernel produces the same hidden and vocabulary weight gradients as the dense path for this case. The four added CUDA regressions cover BF16 and FP16 at logit gaps of 7 and 20. [Direct comparison](raw/saturated-gradient.log) · [Core test log](raw/cce-core.log)

| Precision | Cases | Maximum loss absolute error | Maximum logp absolute error | Hidden gradient max relative L2 | Head gradient max relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 7 | 0 | 3.815e-6 | 2.373e-6 | 1.175e-6 |
| BF16 | 3 | 0 | 1.526e-5 | 8.949e-5 | 6.421e-5 |

All ten cases met the issue tolerances against independent materialized logits. The core CPU/CUDA suite passed 27 tests. A separate repository CPU run passed 1,549 tests and 12 subtests, with 34 skips. [Numerical records](raw/strict-parity.json) · [Full CPU log](raw/repository-cpu.log)

## CUDA memory and throughput

Measurements ran on Ubuntu 20.04.6, RTX 4090, driver 550.144.03, Python 3.10, PyTorch 2.9.0+cu128, CUDA Toolkit 12.8.93 and Triton 3.5.0. The GPU was shared. Synthetic T=4096, H=1024 results are medians across three independent invocations with seed 0, two warmup iterations and ten measured iterations per path.

| Configuration | Dense allocated / reserved (MiB) | CCE allocated / reserved (MiB) | Dense / CCE (ms) |
| --- | ---: | ---: | ---: |
| BF16 head, V=32,768 | 1,768.30 / 2,194 | 288.06 / 340 | 22.25 / 50.47 |
| BF16 head, V=65,536 | 3,496.30 / 4,370 | 544.06 / 658 | 47.54 / 99.88 |
| FP32 synthetic optimizer step, V=65,536 | 3,888.31 / 4,646 | 1,312.06 / 1,318 | 48.06 / 184.91 |

The allocator trace detected no CCE allocation the size of a full BF16 logits matrix in either vocabulary case. The largest individual CCE allocations were 128 MiB and 256 MiB, respectively. [Allocation audit](raw/allocator-audit.json) · [Example synthetic run](raw/synthetic/S1-head-4096-1024-65536-bf16-r1/run.log)

The public SFT Trainer used Qwen/Qwen3-0.6B from ModelScope revision `09b42cad3d112e832108974449ccb5e8e0f5b5d1` with seed 71, BF16, batch 2, context 256, rank-4 LoRA, learning rate 1e-4 and 24 fixed pretokenized samples. Both paths completed 12 updates. The first two steps were warmup and the next ten contributed to the reported measurements.

| Path | Allocated / reserved (MiB) | Median training step (s) | Input tokens/s | Supervised tokens/s |
| --- | ---: | ---: | ---: |
| Dense | 3,149.63 / 3,464 | 0.6239 | 831.81 | 623.86 |
| CCE | 2,677.63 / 2,700 | 0.5450 | 950.41 | 712.80 |

CCE reduced allocated peak memory by 15.0% and reserved peak memory by 22.1% in this run. The timing represents this shared-GPU measurement pair. A fresh Trainer process reloaded the CCE LoRA checkpoint, ran an update and saved a new checkpoint with 392 changed adapter tensors. The restart initialized a new optimizer and data iterator. [SFT measurements](raw/pr-model-sft-EMHAaU/full-trainer-summary.json) · [Reload log](raw/pr-model-sft-EMHAaU/resume/trainer.log)

The separate public GRPO run logged AReno's native `train/logp_abs_diff_mean`. Dense emitted 0.00114822, 0.00173283 and 0.00136503. CCE emitted 0.00114918, 0.00173283 and 0.00132990. The mean normalized reward was 0, 1 and 1 for each path. [Native metrics](raw/pr-native-logp-hpSLsN/native-metrics.json)

## Reproduction

Use a Linux checkout of `503e0afb18a58924ba5dbc5990056af4ae367c66` at `src/`. This commit already includes the gradient fix and the CPU fixture changes. Build the AReno CUDA extension with the Torch and Triton versions listed above. The ModelScope revision must supply the model configuration, tokenizer and `model.safetensors`, SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.

The [original validation runner](raw/run-gradient-validation.sh) records the test, numerical comparison, allocation audit and benchmark commands. Start after its patch application step when using the published commit. Copy `raw/pr-validation/` and `raw/bench-tools/` alongside `src/` under their existing directory names. Put the pinned model under `models/Qwen3-0.6B-ms-09b42cad3d112e832108974449ccb5e8e0f5b5d1/`. Adapt the Python environment, CUDA Toolkit and GPU selection to the local machine. The public Trainer scripts include the complete SFT and GRPO CLI invocations. [SFT script](raw/pr-validation/run_sft_pair.sh) · [GRPO script](raw/pr-validation/run_native_logp.sh)

The public review bundle contains the text logs, test reports, configurations and scripts. Host identifiers in those logs are masked. The local evidence archive retains the original source logs and TensorBoard events.
