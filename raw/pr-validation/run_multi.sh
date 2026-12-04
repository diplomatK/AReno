set -euo pipefail
umask 077
workspace=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
scripts="$workspace/pr-validation"
py="$HOME/anaconda3/envs/feddpa/bin/python"
model="$workspace/inputs/model"
data="$workspace/inputs/samples.jsonl"
root=$(mktemp -d "$workspace/pr-multigpu-XXXXXX")
printf 'Multi-GPU evidence: %s\n' "$root"
check_two_cards() {
  local idx free util temp mode
  for idx in 2 3; do
    read -r free util temp mode < <(nvidia-smi -i "$idx" --query-gpu=memory.free,utilization.gpu,temperature.gpu,compute_mode --format=csv,noheader,nounits | tr -d ',')
    [ "$free" -ge 13500 ] && [ "$util" -le 5 ] && [ "$temp" -lt 75 ] && [ "$mode" = Default ] || return 1
  done
}
check_two_cards || { echo 'Insufficient headroom on GPU 2 or 3'; exit 23; }
gpu2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
gpu3=$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu2,$gpu3"
export PYTHONPATH="$workspace/trainer-deps:$workspace/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_DATASETS_CACHE="$workspace/dataset-cache"
export TRITON_CACHE_DIR="$workspace/triton-cache" CUDA_CACHE_PATH="$workspace/cuda-cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cuda="$workspace/toolchain/cuda-12.8.1"
export LD_LIBRARY_PATH="$HOME/anaconda3/envs/feddpa/lib:$cuda/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for layout in tp2_sp dp2; do
 for path in dense cce; do
  if ! check_two_cards; then sleep 5; check_two_cards || { echo "GPU load changed before $layout/$path"; exit 24; }; fi
  out="$root/$layout-$path"; mkdir "$out"; cd "$out"
  export ARENO_PR_WORKER_LOG="$out/worker.jsonl"
  flag=--cce; if [ "$path" = dense ]; then flag=--no-cce; fi
  tp=2; sequence=--sequence-parallel; if [ "$layout" = dp2 ]; then tp=1; sequence=--no-sequence-parallel; fi
  printf 'Multi %s %s start %s\n' "$layout" "$path" "$(date -Is)"
  code=0
  timeout --signal=TERM --kill-after=8s 95s "$py" -u "$scripts/launch_measured.py" train \
      --algo sft --backend cuda --model-hub hf --ckpt "$model" \
      --dataset-path "$data" --dataset-loader-fn "$workspace/src/examples/sft/alpaca/dataset_loader.py" \
      --world-size 2 --tp-size "$tp" "$sequence" --attn-backend native "$flag" \
      --epochs 1 --max-steps 1 --batch-size 2 --mini-bs 2 --gradient-accumulation-steps 1 \
      --max-prompt-tokens 32 --max-new-tokens 12 --max-context-len 64 \
      --lora-rank 4 --lr 0.0001 --save-interval 1 --save-path "$out/checkpoints" \
      --metrics-log-dir "$out/metrics" >"$out/trainer.log" 2>&1 || code=$?
  if [ "$code" -ne 0 ]; then tail -n 32 "$out/trainer.log"; exit "$code"; fi
  grep -E 'train_stats=|save_checkpoint_end|max_steps_reached' "$out/trainer.log"
 done
done
CUDA_VISIBLE_DEVICES="" "$py" -B - "$root" <<'PY'
from pathlib import Path
import ast
import json
import math
import sys

root = Path(sys.argv[1])
summary = {}
for layout in ("tp2_sp", "dp2"):
    entry = {}
    for path in ("dense", "cce"):
        run = root / f"{layout}-{path}"
        log = (run / "trainer.log").read_text(encoding="utf-8")
        stats = [ast.literal_eval(line.split("train_stats=", 1)[1]) for line in log.splitlines() if "train_stats=" in line]
        assert len(stats) == 1 and math.isfinite(stats[0]["loss"])
        assert stats[0]["adapter_version"] == 1 and "step=1 stage=max_steps_reached" in log
        assert bool(stats[0]["sequence_parallel"]) == (layout == "tp2_sp")
        assert (run / "checkpoints" / "step_000001" / "adapter_model.safetensors").stat().st_size > 0
        traces = [json.loads(line) for line in (run / "worker.jsonl").read_text().splitlines()]
        assert {row["rank"] for row in traces} == {0, 1}
        assert all(row[f"{path}_calls"] > 0 for row in traces)
        entry[path] = {"loss": stats[0]["loss"], "sequence_parallel_active": bool(stats[0]["sequence_parallel"]),
                       "ranks": traces}
    difference = abs(entry["dense"]["loss"] - entry["cce"]["loss"])
    assert difference <= 1e-2, (layout, difference)
    entry["loss_absolute_difference"] = difference
    summary[layout] = entry
(root / "multi-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
for name, entry in summary.items():
    print(name, "passed, loss absolute difference", entry["loss_absolute_difference"])
PY
