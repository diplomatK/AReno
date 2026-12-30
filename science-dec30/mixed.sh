#!/bin/bash
set -euo pipefail
root=$(pwd -P)
export DEVICE=3
mkdir -p study30/probe study30/paired
ln -s "$root/study30/trigger.py" study30/probe/alternate.py
ln -s "$root/alternate.py" study30/paired/alternate.py
ln -s "$root/candidate/areno/accel/cce.py" study30/paired/old_cce.py
export OLD_MODULE_ROOT="$root/study30/paired"
for seq in probe ABBA BAAB; do
    export SEQUENCE="$seq"
    path=paired; epochs=7; steps=84
    if [[ "$seq" == probe ]]; then path=probe; epochs=1; steps=12; fi
    sed -e 's/runner.lock/study30\/mixed.lock/' -e "s/--epochs 1/--epochs $epochs/" \
        -e "s/steps=12/steps=$steps/" -e "s|PYTHONPATH=\"|PYTHONPATH=\"$root/study30/$path:|" \
        study30/run.sh | bash -s -- "new$seq"
done
