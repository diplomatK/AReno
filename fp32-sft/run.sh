#!/usr/bin/env bash
# Run in a configured AReno environment. Use a fresh absolute output path.
set -euo pipefail
: "${MODEL:?Path to the pinned Qwen3-0.6B snapshot}"
: "${BEFORE:?Source root for 503e0af with the CUDA extension built}"
: "${AFTER:?Source root for 35b20f3 with the CUDA extension built}"
: "${OUT:?Fresh absolute output path}"
: "${CUDA_VISIBLE_DEVICES:?Choose one GPU}"
here=$(cd "$(dirname "$0")" && pwd -P)
tools="$here/../raw/pr-validation"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir "$OUT"
python "$tools/prepare_rows.py" "$MODEL" "$OUT/dataset.jsonl"
echo "531b6272c3732482779fb04c0ed7c0f1a8be6ec5368c817bca306b2e0081eb62  $OUT/dataset.jsonl" | sha256sum -c
export SFT_TIMING_MODE=${1:-independent}
steps=12
epochs=1
pairs=(1 2 3 4)
if [[ $SFT_TIMING_MODE == alternate ]]; then
    export OLD_MODULE_ROOT="$OUT/old"
    mkdir "$OLD_MODULE_ROOT"
    cp "$BEFORE/areno/accel/kernels/cce.py" "$OLD_MODULE_ROOT/old_kernels.py"
    sed 's/from areno.accel.kernels.cce import/from old_kernels import/g' \
        "$BEFORE/areno/accel/cce.py" > "$OLD_MODULE_ROOT/old_cce.py"
    steps=84
    epochs=7
    pairs=(1 2)
fi
for pair in "${pairs[@]}"; do
    order="before after"
    if (( pair % 2 == 0 )); then order="after before"; fi
    if [[ $SFT_TIMING_MODE == alternate ]]; then
        export SEQUENCE=ABBA
        if [[ $pair == 2 ]]; then export SEQUENCE=BAAB; fi
        order=after
    fi
    for prec in fp32 bf16; do
        export CHECK_DTYPE=torch.float32
        if [[ $prec == bf16 ]]; then export CHECK_DTYPE=torch.bfloat16; fi
        for arm in $order; do
            src=$BEFORE
            if [[ $arm == after ]]; then src=$AFTER; fi
            dir="$OUT/$prec-$pair-$arm"
            mkdir "$dir"
            (
                cd "$dir"
                export ARENO_PR_WORKER_LOG="$dir/worker.jsonl"
                export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
                python -u "$here/shared-launch.py" train \
                    --algo sft --backend cuda --model-hub hf --ckpt "$MODEL" \
                    --dataset-path "$OUT/dataset.jsonl" --dataset-loader-fn "$tools/dataset_loader.py" \
                    --world-size 1 --tp-size 1 --no-sequence-parallel --attn-backend native --cce \
                    --epochs "$epochs" --max-steps "$steps" --batch-size 2 --mini-bs 2 --gradient-accumulation-steps 1 \
                    --max-prompt-tokens 64 --max-new-tokens 192 --max-context-len 256 \
                    --lora-rank 4 --lr 0.0001 --save-interval "$steps" --save-path "$dir/checkpoints" \
                    --metrics-log-dir "$dir/metrics" > trainer.log 2>&1
            )
            sleep 6
        done
    done
done
