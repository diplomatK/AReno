#!/bin/bash
# Paths must be absolute. Use an environment with all AReno and Trainer dependencies.
set -euo pipefail
: "${OUT:?new experiment directory}" "${MODEL:?Qwen snapshot}" "${SCIENCE:?science.jsonl}"
: "${PRE:?af12820}" "${OLD:?24f01fb}" "${NEW:?6a07dbf}" "${DEVICE:?physical GPU index}"
here=$(cd "$(dirname "$0")" && pwd -P)
export DEVICE
unset SEQUENCE VERIFY_RELOAD
mkdir "$OUT"; cd "$OUT"
mkdir -p study30 models perf-dec26
ln -s "$PRE" candidate
ln -s "$OLD" replay
ln -s "$NEW" real30
ln -s "$MODEL" models/Qwen3-0.6B-ms-pinned
cp "$here"/{run.sh,measure.py,trigger.py,mixed.sh,prepare.py,verify.py} study30/
cp "$here"/../raw/pr-validation/dataset_loader.py .
cp "$here"/../fp32-dedicated/alternate.py .
cat > candidate-env.sh <<'EOF'
py=$(command -v python)
base="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
idle() {
    local jobs
    jobs=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ -z "$jobs" ]] || return 1
    nvidia-smi -i "$1" --query-gpu=memory.free,temperature.gpu,utilization.gpu --format=csv,noheader,nounits |
        awk -F, 'NF!=3 || $1+0<16000 || $2+0>72 || $3+0>5 {exit 1} END {if (NR!=1) exit 1}'
}
EOF
source candidate-env.sh
for tree in candidate replay real30; do
    test -f "$tree/areno/accel/cce.py"
    compgen -G "$tree/areno/accel/_areno_accel*.so" >/dev/null
done
echo BUILT >study30/build.log
python - "$MODEL" <<'PY'
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path("perf-dec26/fp32")
cfg = json.loads((src/"config.json").read_text())
assert cfg["torch_dtype"] == "bfloat16"
cfg["torch_dtype"] = "float32"
dst.mkdir()
(dst/"config.json").write_text(json.dumps(cfg, indent=2))
for item in src.iterdir():
    if item.is_file() and item.name != "config.json":
        (dst/item.name).symlink_to(item.resolve())
PY
python study30/prepare.py "$MODEL" "$SCIENCE" study30
cmp "$here/inputs.json" study30/inputs.json
arms=(new1 resume1 dense1 old1 pre1 pre2 old2 dense2 new2 bfnew1 bfdense1 pre3 new3 old3 dense3 bfdense2 bfnew2)
bash study30/run.sh "${arms[@]}"
python study30/verify.py study30 "${arms[@]}"
sed "s/^export DEVICE=3$/export DEVICE=$DEVICE/" study30/mixed.sh | bash
python study30/verify.py study30 paired
