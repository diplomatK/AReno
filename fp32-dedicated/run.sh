#!/usr/bin/env bash
# Use one GPU with no other compute workers. MODEL must be an absolute path.
set -euo pipefail
: "${MODEL:?Path to the pinned Qwen3-0.6B snapshot}"
: "${BEFORE:?Source root for 503e0af with the CUDA extension built}"
: "${AFTER:?Source root for 35b20f3 with the CUDA extension built}"
: "${OUT:?Fresh absolute output path}"
: "${CUDA_VISIBLE_DEVICES:?Choose one GPU by physical index or UUID}"
root=$(cd "$(dirname "$0")" && pwd -P)
tools="$root/../raw/pr-validation"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset SEQUENCE PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
gpu="$CUDA_VISIBLE_DEVICES"
idle() {
    local jobs
    jobs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ -z "$jobs" ]] || return 1
    nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits |
        awk -F, 'NF!=3 || $1+0<16000 || $2+0>5 || $3+0>=74 {exit 1} END {if (NR!=1) exit 1}'
}
idle
mkdir "$OUT"
python "$tools/prepare_rows.py" "$MODEL" "$OUT/dataset.jsonl"
echo "531b6272c3732482779fb04c0ed7c0f1a8be6ec5368c817bca306b2e0081eb62  $OUT/dataset.jsonl" | sha256sum -c
python - "$MODEL" "$OUT/fp32" <<'PY'
import json, sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
cfg = json.loads((src / "config.json").read_text())
assert cfg["torch_dtype"] == "bfloat16"
cfg["torch_dtype"] = "float32"
dst.mkdir()
(dst / "config.json").write_text(json.dumps(cfg, indent=2))
for item in src.iterdir():
    if item.is_file() and item.name != "config.json":
        (dst / item.name).symlink_to(item.resolve())
PY

run() {
    local prec=$1 pair=$2 arm=$3 epochs=$4 steps=$5
    local src="$BEFORE" model="$OUT/fp32" dir="$OUT/$prec-$pair-$arm"
    if [[ $arm == after ]]; then src="$AFTER"; fi
    export CHECK_DTYPE=torch.float32
    if [[ $prec == bf16 ]]; then
        model="$MODEL"
        export CHECK_DTYPE=torch.bfloat16
    fi
    idle
    mkdir "$dir"
    (
        cd "$dir"
        export ARENO_PR_WORKER_LOG="$dir/worker.jsonl"
        export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
        python -u "$root/full.py" train \
            --algo sft --backend cuda --model-hub hf --ckpt "$model" \
            --dataset-path "$OUT/dataset.jsonl" --dataset-loader-fn "$tools/dataset_loader.py" \
            --world-size 1 --tp-size 1 --no-sequence-parallel --attn-backend native --cce \
            --epochs "$epochs" --max-steps "$steps" --batch-size 2 --mini-bs 2 --gradient-accumulation-steps 1 \
            --max-prompt-tokens 64 --max-new-tokens 192 --max-context-len 256 \
            --lora-rank 4 --lr 0.0001 --save-interval "$steps" --save-path "$dir/checkpoints" \
            --metrics-log-dir "$dir/metrics" >trainer.log 2>&1
    ) &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        echo "$(date +%s) $(nvidia-smi -i "$gpu" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | xargs)" >> "$dir/samples"
        sleep 1
    done
    wait "$pid"
    sleep 3
}

for pair in 1 2 3 4; do
    order="before after"
    if (( pair % 2 == 0 )); then order="after before"; fi
    for prec in fp32 bf16; do
        for arm in $order; do run "$prec" "$pair" "$arm" 1 12; done
    done
done
CUDA_VISIBLE_DEVICES="" python "$root/verify.py" "$OUT"
export OLD_MODULE_ROOT="$OUT/old"
mkdir "$OLD_MODULE_ROOT"
cp "$BEFORE/areno/accel/kernels/cce.py" "$OLD_MODULE_ROOT/old_kernels.py"
sed 's/from areno.accel.kernels.cce import/from old_kernels import/g' \
    "$BEFORE/areno/accel/cce.py" > "$OLD_MODULE_ROOT/old_cce.py"
for pair in ABBA BAAB; do
    export SEQUENCE=$pair
    run fp32 "$pair" after 7 84
done
CUDA_VISIBLE_DEVICES="" python "$root/verify.py" "$OUT" alternate
python "$root/summarize.py" "$OUT"
