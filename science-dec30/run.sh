#!/bin/bash
set -euo pipefail
umask 077
root=$(pwd -P)
source candidate-env.sh
export HF_HUB_DISABLE_TELEMETRY=1 HF_DATASETS_CACHE="$base/dataset-cache"
export CUDA_VISIBLE_DEVICES="${DEVICE:-2}"
exec 8>runner.lock; flock -n 8
grep -qx BUILT study30/build.log
for arm in "$@"; do
    flag=--cce; tree=real30; steps=12; data=train; extra=()
    unset VERIFY_RELOAD
    export CHECK_DTYPE=torch.float32
    model="$base/perf-dec26/fp32"
    case "$arm" in
        bf*) export CHECK_DTYPE=torch.bfloat16; model=$(echo "$base"/models/Qwen3-0.6B-ms-*);;
    esac
    case "$arm" in
        *dense*) flag=--no-cce;;
        old*) tree=replay;;
        pre*) tree=candidate;;
        resume*) steps=2; data=continuation
            export VERIFY_RELOAD="$root/study30/new1/checkpoints/step_000012"
            extra=(--lora-adapter-path "$VERIFY_RELOAD");;
        new*|bfnew*) ;;
        *) exit 42;;
    esac
    out="$root/study30/$arm"
    idle "$CUDA_VISIBLE_DEVICES" || exit 23
    mkdir "$out"
    export ARENO_PR_WORKER_LOG="$out/worker.jsonl" PYTHONPATH="$base/trainer-deps:$root/$tree"
    echo START "$arm" "$(date -Is)"
    (
        cd "$out"
        timeout --kill-after=10s 300s "$py" -u "$root/study30/measure.py" train \
            --algo sft --backend cuda --model-hub hf --ckpt "$model" \
            --dataset-path "$root/study30/$data.jsonl" --dataset-loader-fn "$root/dataset_loader.py" \
            --world-size 1 --tp-size 1 --no-sequence-parallel --attn-backend native "$flag" \
            --epochs 1 --max-steps "$steps" --batch-size 2 --mini-bs 2 --gradient-accumulation-steps 1 \
            --max-prompt-tokens 64 --max-new-tokens 192 --max-context-len 256 \
            --lora-rank 4 --lr 0.0001 --save-interval "$steps" --save-path "$out/checkpoints" \
            --metrics-log-dir "$out/metrics" "${extra[@]}" > trainer.log 2>&1
    ) &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        echo "$(date +%s) $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | xargs)" >> "$out/samples"
        sleep 1
    done
    wait "$pid" || { tail -18 "$out/trainer.log"; exit 2; }
    test "$(wc -l <"$out/worker.jsonl")" -eq "$steps"
    grep -q stage=save_checkpoint_end "$out/trainer.log"
    echo DONE "$arm" "$(date -Is)"
    sleep 5
done
echo COMPLETE
