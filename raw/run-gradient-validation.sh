#!/usr/bin/env bash
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")" && pwd -P)
workspace=$(mktemp -d "$base/pr-gradient-fix-XXXXXX")
printf 'workspace %s\n' "$workspace"
exec > >(tee -a "$workspace/validation.log") 2>&1

source_commit=476b6393efabe0bbb6a26c119cc3b2fc7d49c712
printf '%s\n' "$source_commit" > "$workspace/base-commit.txt"
cp "$base/candidate-fixes.patch" "$workspace/"
cd "$workspace"
sha256sum candidate-fixes.patch > candidate-fixes.sha256
mkdir src
cp -a "$base/src/." src/
(cd src && git apply --check ../candidate-fixes.patch && git apply ../candidate-fixes.patch)
sha256sum src/areno/accel/kernels/cce.py src/tests/test_cce.py src/tests/test_moe_sequence_parallel_cpu.py > patched-files.sha256
cp -a "$base/pr-validation" .
for path in toolchain models inputs test-deps trainer-deps triton-cache cuda-cache; do
    ln -s "$base/$path" "$path"
done
mkdir bench-tools
tar -xzf "$base/perf-tools-20261203.tar.gz" -C bench-tools

gpu=
for index in 2 3; do
    snapshot=$(nvidia-smi -i "$index" --query-gpu=uuid,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
    if awk -F, 'BEGIN { good=0 } $2>=18000 && $3<=5 && $4<76 {good=1} END {exit !good}' <<< "$snapshot"; then
        gpu=${snapshot%%,*}
        break
    fi
done
test -n "$gpu" || { echo 'Insufficient GPU headroom'; exit 23; }
printf 'Testing on GPU %s\n' "$index"
nvidia-smi -i "$index" --query-gpu=index,name,driver_version,memory.total,memory.free,utilization.gpu --format=csv > gpu-before.csv

env_root="$HOME/anaconda3/envs/feddpa"
py="$env_root/bin/python"
cuda="$workspace/toolchain/cuda-12.8.1"
export LD_LIBRARY_PATH="$env_root/lib:$cuda/lib:$cuda/lib64"
export PYTHONPATH="$workspace/test-deps:$workspace/trainer-deps:$workspace/src"
export TRITON_CACHE_DIR="$workspace/triton-cache" CUDA_CACHE_PATH="$workspace/cuda-cache"
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
(
    cd src
    timeout 150s "$py" -m pytest -q -p no:cacheprovider tests/test_cce_cpu.py tests/test_cce.py \
        --junitxml "$workspace/cce-core.xml" > "$workspace/cce-core.log" 2>&1 \
        || { tail -45 "$workspace/cce-core.log"; exit 1; }
)
tail -4 cce-core.log
timeout 90s "$py" pr-validation/ref001/compare.py --out strict-parity.json > strict-parity.log 2>&1 \
    || { tail -23 strict-parity.log; exit 1; }
tail -3 strict-parity.log
timeout 85s "$py" pr-validation/ref001/audit_logits.py allocator-audit.json > allocator-audit.log 2>&1 \
    || { tail -14 allocator-audit.log; exit 1; }
tail -2 allocator-audit.log

mkdir synthetic
for spec in 's1 S1-head|4096|1024|32768|bf16' 's1 S1-head|4096|1024|65536|bf16' 's2 S2-step|4096|1024|65536|fp32'; do
    read -r suite key <<< "$spec"
    for repeat in 1 2 3; do
        out="$workspace/synthetic/${key//|/-}-r$repeat"
        mkdir "$out"
        timeout 65s "$py" -c 'import runpy, sys, torch; torch.cuda.set_per_process_memory_fraction(0.28); runpy.run_path(sys.argv.pop(1), run_name="__main__")' \
            bench-tools/perf001/bench.py --suite "$suite" --only-key "$key" --commit "$source_commit" \
            --force --results-jsonl "$out/checkpoint.jsonl" --out "$out/result.json" > "$out/run.log" 2>&1 \
            || { tail -20 "$out/run.log"; exit 1; }
        test -s "$out/result.json"
    done
done
echo 'All nine synthetic runs completed'

bash pr-validation/run_sft_pair.sh > public-sft.log 2>&1 || { tail -45 public-sft.log; exit 1; }
sft_dir=$(find "$workspace" -maxdepth 1 -type d -name 'pr-model-sft-*' -print -quit)
CUDA_VISIBLE_DEVICES= "$py" pr-validation/verify_sft_pair.py "$sft_dir" > public-sft-check.log 2>&1 \
    || { tail -20 public-sft-check.log; exit 1; }
cat public-sft-check.log

bash pr-validation/run_native_logp.sh "$index" > public-grpo.log 2>&1 || { tail -45 public-grpo.log; exit 1; }
find . -maxdepth 2 -name native-metrics.json | sort
printf 'GPU validation complete\n'
