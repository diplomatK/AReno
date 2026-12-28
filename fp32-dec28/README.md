# Wide FP32 target-gradient agreement

[AReno #707](https://github.com/inclusionAI/AReno/pull/707) · [previous measurements](../bf16-dec27) · [candidate](https://github.com/diplomatK/AReno/commit/24f01fb05469fcccd4f14c555635ef65762aa878)

This comparison uses the same RTX 4090, PyTorch 2.9.0+cu128 and Triton 3.5.0
with TF32 disabled. A is af12820 and B is 24f01fb. Both use tiled CCE.
The acceptance reference is an explicit projection followed by FP32
log-softmax. The [wide grid](../bf16-dec27/edge.py) covers 3 vocabularies
(32768, 65536, 151936), 3 target columns (0, 8192, last) and margins 12–25.

## What changed

When the largest class has probability near one, a single unit of rounding
in the shifted sum can dominate the target gradient. For aligned wide
single-rank FP32 heads, B checks the shifted log denominator in each block
of 32 rows. If any value is below 0.125 it streams those projection tiles
again. Only rows below the threshold receive the recomputed sum. The lane
assignment and high-bit-first additions track the wide-row reduction in
[PyTorch 2.9](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/cuda/SoftMax.cu).
No probabilities are discarded. Scratch for group sums is bounded by
1024 × 32 FP32 values (128 KiB).

This policy applies for vocabulary sizes divisible by four and at least
16384. It can increase computation on confident predictions. TP, odd widths,
BF16, FP16 and the disabled-CCE path keep their previous behavior.
Different CUDA implementations or reduction orders may give different results.

## Results

Both gradient relative L2 errors must be ≤1e−4 for FP32 and ≤0.02 for
BF16. The [before](../bf16-dec27/candidate.csv) and [after](candidate.csv)
tables use the same 372 trials.

| Grid | A | B | B max dX relative L2 | B max dW relative L2 | B max absolute logp error |
|---|---:|---:|---:|---:|---:|
| FP32 wide | 89/126 | 126/126 | 6.229e−6 | 6.229e−6 | 4.650e−6 |
| BF16 wide | 126/126 | 126/126 | 0.01914 | 0.01974 | 6.948e−6 |
| FP32 shifts | 60/60 | 60/60 | 1.872e−6 | 5.236e−8 | 0 |
| BF16 shifts | 60/60 | 60/60 | 0 | 0 | 0 |

**Analytic trade-off.** The [closed-form control](analytic.csv) shows that
in 28 of the 37 previous discrepancies, B is farther from the analytic dW
than A. Across all 126 FP32 wide trials the mean relative dW error vs
closed form moved from 1.026% to 0.995%. The maximum stayed at 21.41% on
a near-zero gradient. Passing the materialized checks gives no such bound
against real arithmetic.

After rebuilding the extension, 44 CCE tests passed, including mixed rows
and a non-multiple-of-4096 vocabulary. Both ranks passed the uneven TP
control and all 10 [reference matrix](matrix.json) cases passed.

### Frozen FP32 head on B

4096 tokens, hidden 1024. Two warmups and three timed iterations with a
copy to CPU on the last measurement. Extra allocated memory excludes
resident inputs. This compares CCE with a dense projection on B.

| Vocabulary | Dense peak MiB | CCE peak MiB | Dense ms | CCE ms |
|---|---:|---:|---:|---:|
| [32768](head-32768.json) | 1536.02 | 16.06 | 20.67 | 47.65 |
| [65536](head-65536.json) | 3072.02 | 16.06 | 36.61 | 85.88 |

Both head-only tests used less memory and took more time with CCE.

### Full FP32 Trainer across the fix

[Step data](steps.csv) and [audit](steps-checks.csv) cover two pairs
in AB then BA order. Each fresh Qwen3-0.6B rank-4 LoRA SFT process ran 12
updates with native attention, TP=1, 512 inputs and 384 supervised tokens
per step, and saved an adapter. Steps 3–12 were measured. No other compute
PID appeared in the GPU samples. All 392 tensors per checkpoint were finite.
The maximum paired loss discrepancy was 5.97e−7 and the maximum absolute
adapter element difference was 2.74e−5. This checks saves only.

| Version | Median of two rates, input tokens/s | Median step, ms | Peak allocated / reserved MiB |
|---|---:|---:|---:|
| A | 1002.08 | 508.61 | 4173.46 / 4232 |
| B | 908.08 | 555.37 | 4173.46 / 4232 |

Both pairs slowed down (−4.31%, −14.16%). The median rate changed by
**−9.38%** with unchanged peak allocation. The cost is material in this
sample, though two short pairs cannot predict longer runs. Both arms use
CCE. This comparison isolates the FP32 change, separate from the earlier
dense-vs-CCE Trainer comparisons.

## Reproduction

Run `python check.py` and `python summarize.py` here with standard Python.
For CUDA, build each checkout, export BEFORE and AFTER as absolute paths,
and set MODEL to the [same pinned Qwen3-0.6B snapshot](../fp32-dedicated/README.md#reproduction).
Select idle GPUs and use a fresh OUT directory.

```bash
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export PYTHONPATH="$AFTER"
python ../bf16-dec27/edge.py > new-candidate.csv
python ../bf16-dec27/analytic.py > new-analytic.csv
python -m pytest -q "$AFTER/tests/test_cce.py" "$AFTER/tests/test_cce_cpu.py"
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 ../bf16-dec27/tp_check.py
python ../raw/pr-validation/ref001/compare.py --out new-matrix.json
for v in 32768 65536; do
    python "$AFTER/scripts/benchmark_cce.py" --tokens 4096 --hidden 1024 --vocab "$v" --dtype float32
done
OUT="$PWD/new-results" bash run.sh
```
