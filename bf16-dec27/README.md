# BF16 target gradients in tiled CCE

[AReno #707](https://github.com/inclusionAI/AReno/pull/707) · [reported case](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8100493679) · [collaborator's margin study](https://github.com/cai-56/AReno/blob/7b565112f28459d306e8883d25f8a1245b03f8fa/packed/crosscheck.md)

A is [35b20f3](https://github.com/diplomatK/AReno/commit/35b20f31207a627170a88f9b364219823134ac23).
B is [af12820](https://github.com/diplomatK/AReno/commit/af1282000cdbc6a33cc029a0cfba1abaa5806845).
Both use CCE. B keeps the BF16 head rounding but carries the normalization as
a separate FP32 row maximum and shifted log denominator. This avoids adding
a tiny log denominator to a large common offset before computing the target residual.
No FP16 or FP32 algorithm change. Hardware was RTX 4090, PyTorch 2.9.0+cu128,
Triton 3.5.0, TF32 disabled. The native extension was rebuilt for B.

## Controlled gradients

[edge.py](edge.py) compares against a materialized projection in the input dtype
followed by FP32 log-softmax. Each row passes if **both** dX and dW relative
L2 errors are at most 0.02 for BF16 or 0.0001 for FP32. The norms use FP64
with no denominator floor. Log-probability error is reported separately.

| Input | 129 classes, A → B | Wide, A → B |
|---|---:|---:|
| BF16 | 20/60 → 60/60 | 96/126 → 126/126 |
| FP32 | 60/60 → 60/60 | 89/126 → 89/126 |

- 129 classes, target 0 or 128, margin 12, common shifts 0 and ±32,
  10 calls each. For target 128 and +32, A had 64.94% dX and 17.16% dW
  BF16 error. On B all 60 BF16 calls matched the reference exactly for
  the selected log-probability and both gradients.
- Wide uses 64 hidden features, vocabularies 32768, 65536 and 151936,
  targets 0, 8192 and last, gaps 12 through 25, upstream gradient −1/64.
  The FP32 wide grid still has **37** discrepancies against the materialized
  FP32 reference. This comparison measures agreement with one reduction
  order and cannot establish agreement with exact arithmetic. BF16 passes
  apply only to these shapes and tolerances.
- The two-rank [TP check](tp_check.py) uses uneven 128+1 shards and
  exercises each target owner at all three shifts in FP32 and BF16.
  dX is reduced across ranks and dW is compared on each shard.

### Closed-form check

[analytic.py](analytic.py) reruns the wide grid on B. With one active logit
of value g, the nontarget weight derivative in column zero is
exp(−g) / (64 × (1 + (V−1) exp(−g))). The target derivative is −(V−1)
times that value, and the nonzero input derivative is g times the target
derivative. [The results](analytic.csv) reproduce all 252 direct comparisons.
On 28 of the 37 FP32 exceptions the tiled gradients are closer to the
closed form for both dX and dW. Even when the implementations agree, both
can lose relative precision. At V=32768, target 0 and gap 25, both differ
from the closed form by about 21.41% in relative L2 on gradients near zero.
Thus 126/126 BF16 does **not** imply a 2% bound against real arithmetic.
The largest BF16 discrepancies against the dense implementation in the
wide grid were 1.914% for dX and 1.974% for dW.

## Regression and memory checks

- The CPU-only test run passed 4/4. The combined CUDA and CPU CCE suite
  passed 40/40. Both ranks completed the TP check.
- The [independent materialized comparison](../raw/pr-validation/ref001/compare.py)
  passed 10/10, including softcap and full weight gradients. [candidate.json](candidate.json)
  includes numerical fields only. The largest BF16 relative L2 error in
  this matrix was 8.93e-5 for dX and 6.33e-5 for dW.
- The frozen-head microbenchmark uses 4096 tokens, 1024 hidden features,
  BF16, two warmups, and three measured forward/backward iterations. It
  measures extra allocated memory above the resident tensors. The last
  iteration includes a copy of results to the CPU.

| Vocabulary | Dense MiB | CCE MiB | Dense ms | CCE ms |
|---|---:|---:|---:|---:|
| [32768](head-32768.json) | 1536.02 | 24.06 | 12.27 | 16.26 |
| [65536](head-65536.json) | 3072.02 | 24.06 | 25.77 | 27.73 |

The tiled head used less peak memory and took longer in both of these
short measurements. This compares two paths on B. It does not estimate
the cost of the BF16 fix during training.

## BF16 Trainer

A and B trained Qwen3-0.6B with rank-4 LoRA, one GPU, TP=1, native attention,
two packed inputs per update, 512 input tokens and 384 supervised tokens.
Throughput divides input tokens by the sum of Trainer policy step wall times.
Sampling once per second found only the expected compute worker on the selected
GPU during active samples. Other GPUs on the same host could be busy.

[Independent processes](steps.csv) ran four pairs in AB, BA, AB, BA order.
Each process started fresh and trained 12 updates. Steps 3–12 gave median
throughputs of 1042.06 → 1071.79 input tokens/s (+2.85%). Individual changes
were +10.09%, −5.42%, +5.30%, +11.75%. Maximum PyTorch peak allocated
memory was 2677.63 MiB on both, reserved 2700 MiB on both, including resident
tensors. [Checks](steps-checks.csv) show maximum absolute paired step loss
difference 0.001278 and maximum elementwise adapter difference 0.001124.
Independent training trajectories varied even within each arm. These are
descriptive measurements, not a deterministic gradient comparison.

[Alternating updates](alternate.csv) ran 84 steps in each order using
one training trajectory per order. We skipped the first four steps in each
process. A and B each contributed 80 timed steps across the two processes.

| Order | A input tokens/s | B input tokens/s | Change |
|---|---:|---:|---:|
| ABBA | 974.99 | 985.88 | +1.12% |
| BAAB | 1071.73 | 1065.19 | −0.61% |
| Pooled | 1021.07 | 1024.00 | +0.29% |

B was faster in 18 of 40 four-step blocks. The median block change was
−0.22%. The two orders disagree on direction, so these short runs show
no consistent throughput change. Across both experiments, all 264 updates
used CCE, had finite losses and gradient norms, and all 10 checkpoint
saves yielded 392 finite adapter tensors each. Alternating runs measure
time only. The checkpoints were inspected, not resumed.

## Reproduce

Recompute the tables locally with Python alone using `python summarize_edges.py`,
`python summarize_analytic.py` and `python summarize.py`. For CUDA, build the extension in each checkout,
set BEFORE and AFTER to their absolute paths, and use the same BF16 Qwen3-0.6B
[model revision and checksum](../fp32-dedicated/README.md#reproduction)
as the previous measurements. The input dataset SHA-256 is checked by
[run.sh](run.sh). It reuses [full.py](../fp32-dedicated/full.py) and
[alternate.py](../fp32-dedicated/alternate.py). The kernel file is identical
in A and B, so alternating runs only switch the Python wrapper.

```bash
# From this folder, with idle GPUs selected and the model path exported as MODEL.
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export CUDA_VISIBLE_DEVICES=0
PYTHONPATH="$BEFORE" python edge.py > new-before.csv
export PYTHONPATH="$AFTER"
python edge.py > new-candidate.csv
python analytic.py > new-analytic.csv
python -m pytest -q "$AFTER/tests/test_cce.py" "$AFTER/tests/test_cce_cpu.py"
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 tp_check.py
python ../raw/pr-validation/ref001/compare.py --out new-reference.json
for v in 32768 65536; do
    python "$AFTER/scripts/benchmark_cce.py" --tokens 4096 --hidden 1024 --vocab "$v" --dtype bfloat16
done
OUT="$PWD/new-results" bash run.sh
```
