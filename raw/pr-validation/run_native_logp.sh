set -euo pipefail
umask 077
workspace=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
scripts="$workspace/pr-validation"
py="$HOME/anaconda3/envs/feddpa/bin/python"
revision=09b42cad3d112e832108974449ccb5e8e0f5b5d1
model="$workspace/models/Qwen3-0.6B-ms-$revision"
idx=${1:-2}
check_card() {
  local free util temp mode
  read -r free util temp mode < <(nvidia-smi -i "$idx" --query-gpu=memory.free,utilization.gpu,temperature.gpu,compute_mode --format=csv,noheader,nounits | tr -d ',')
  [ "$free" -ge 13000 ] && [ "$util" -le 5 ] && [ "$temp" -lt 76 ] && [ "$mode" = Default ]
}
check_card || { echo 'Insufficient GPU headroom for rollout'; exit 23; }
root=$(mktemp -d "$workspace/pr-native-logp-XXXXXX")
printf 'Native logp evidence: %s\n' "$root"
cat > "$root/rl-prompts.jsonl" <<'ROWS'
{"prompt":"What is two plus two? Reply with only the digit."}
{"prompt":"Write the number seven in English. Keep your answer to one word."}
{"prompt":"Which digit comes after 3? Reply with only that digit."}
ROWS
gpu=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$workspace/trainer-deps:$workspace/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_DATASETS_CACHE="$workspace/dataset-cache"
export TRITON_CACHE_DIR="$workspace/triton-cache" CUDA_CACHE_PATH="$workspace/cuda-cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cuda="$workspace/toolchain/cuda-12.8.1"
export LD_LIBRARY_PATH="$HOME/anaconda3/envs/feddpa/lib:$cuda/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for path in dense cce; do
  if ! check_card; then sleep 5; check_card || { echo "GPU load changed before $path"; exit 24; }; fi
  out="$root/$path"; mkdir "$out"; cd "$out"
  export ARENO_PR_WORKER_LOG="$out/worker.jsonl"
  flag=--cce; if [ "$path" = dense ]; then flag=--no-cce; fi
  printf 'GRPO %s started %s\n' "$path" "$(date -Is)"
  code=0
  timeout --signal=TERM --kill-after=10s 155s "$py" -u "$scripts/launch_measured.py" train \
      --algo grpo --backend cuda --model-hub hf --ckpt "$model" \
      --dataset-path "$root/rl-prompts.jsonl" --reward-fn-path "$scripts/reward.py" \
      --world-size 1 --tp-size 1 --no-sequence-parallel --attn-backend native "$flag" \
      --epochs 1 --max-steps 3 --batch-size 1 --mini-bs 2 --gradient-accumulation-steps 1 \
      --n-samples 2 --max-running-prompts 2 --max-prompt-tokens 96 --max-new-tokens 12 --max-context-len 128 \
      --lora-rank 4 --lr 0.0001 --eager-decode --disable-thinking \
      --save-interval 3 --save-path "$out/checkpoints" --metrics-log-dir "$out/metrics" >"$out/trainer.log" 2>&1 || code=$?
  tail -n 12 "$out/trainer.log"
  if [ "$code" -ne 0 ]; then exit "$code"; fi
done
CUDA_VISIBLE_DEVICES="" "$py" -B - "$root" <<'PY'
from pathlib import Path
import json
import math
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path(sys.argv[1])
report = {}
for name in ("dense", "cce"):
    events = EventAccumulator(str(root / name / "metrics")); events.Reload()
    tags = events.Tags()["scalars"]
    values = {}
    for tag in ("train/logp_abs_diff_mean", "rollout/rewards_mean"):
        assert tag in tags, tags
        values[tag] = [{"step": row.step, "value": row.value} for row in events.Scalars(tag)]
        assert len(values[tag]) == 3 and all(math.isfinite(row["value"]) for row in values[tag])
    report[name] = values
(root / "native-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PY
