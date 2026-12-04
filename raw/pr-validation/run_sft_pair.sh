set -euo pipefail
umask 077
workspace=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
scripts="$workspace/pr-validation"
env_root="$HOME/anaconda3/envs/feddpa"
py="$env_root/bin/python"
revision=09b42cad3d112e832108974449ccb5e8e0f5b5d1
model="$workspace/models/Qwen3-0.6B-ms-$revision"
for check in {1..40}; do
  if [ -s "$model/model.safetensors" ]; then break; fi
  sleep 5
done
test "$(wc -c < "$model/model.safetensors")" -eq 1503300328
export PYTHONPATH="$workspace/trainer-deps:$workspace/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_DATASETS_CACHE="$workspace/dataset-cache"
export TRITON_CACHE_DIR="$workspace/triton-cache" CUDA_CACHE_PATH="$workspace/cuda-cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cuda="$workspace/toolchain/cuda-12.8.1"
export LD_LIBRARY_PATH="$env_root/lib:$cuda/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
check_card() {
  local index=$1 free util temp mode
  read -r free util temp mode < <(nvidia-smi -i "$index" --query-gpu=memory.free,utilization.gpu,temperature.gpu,compute_mode --format=csv,noheader,nounits | tr -d ',')
  [ "$free" -ge 13500 ] && [ "$util" -le 5 ] && [ "$temp" -lt 77 ] && [ "$mode" = Default ]
}
idx=
for index in 2 3; do if check_card "$index"; then idx=$index; break; fi; done
if [ -z "$idx" ]; then echo 'Insufficient GPU headroom for the model benchmark'; exit 23; fi
gpu=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
root=$(mktemp -d "$workspace/pr-model-sft-XXXXXX")
printf 'SFT evidence: %s\nGPU index: %s\n' "$root" "$idx"
data="$root/dataset.jsonl"
CUDA_VISIBLE_DEVICES="" "$py" -B "$scripts/prepare_rows.py" "$model" "$data"
sha256sum "$data" > "$root/dataset.sha256"
nvidia-smi -i "$idx" --query-gpu=name,driver_version,memory.total,memory.free --format=csv > "$root/gpu.csv"
export CUDA_VISIBLE_DEVICES="$gpu"
for path in dense cce resume; do
  if ! check_card "$idx"; then sleep 5; check_card "$idx" || { echo "GPU headroom changed before $path"; exit 24; }; fi
  out="$root/$path"; mkdir "$out"; cd "$out"
  export ARENO_PR_WORKER_LOG="$out/worker.jsonl"
  steps=12; flag=--cce; extra=()
  if [ "$path" = dense ]; then flag=--no-cce; fi
  if [ "$path" = resume ]; then steps=1; extra=(--lora-adapter-path "$root/cce/checkpoints/step_000012"); fi
  printf 'SFT %s started %s\n' "$path" "$(date -Is)"
  code=0
  timeout --signal=TERM --kill-after=10s 220s "$py" -u "$scripts/launch_measured.py" train \
    --algo sft --backend cuda --model-hub hf --ckpt "$model" \
    --dataset-path "$data" --dataset-loader-fn "$scripts/dataset_loader.py" \
    --world-size 1 --tp-size 1 --no-sequence-parallel --attn-backend native "$flag" \
    --epochs 1 --max-steps "$steps" --batch-size 2 --mini-bs 2 --gradient-accumulation-steps 1 \
    --max-prompt-tokens 64 --max-new-tokens 192 --max-context-len 256 \
    --lora-rank 4 --lr 0.0001 --save-interval "$steps" --save-path "$out/checkpoints" \
    --metrics-log-dir "$out/metrics" "${extra[@]}" > "$out/trainer.log" 2>&1 || code=$?
  tail -n 11 "$out/trainer.log"
  if [ "$code" -ne 0 ]; then exit "$code"; fi
done
