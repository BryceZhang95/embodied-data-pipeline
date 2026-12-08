#!/usr/bin/env bash
# Resume the same pinned job on 175 after a reboot or SSH disconnection.
set -euo pipefail
cd /opt/interndata-a1
mountpoint -q /localfolder
ledger=/mnt/sfs/public/datasets/interndata-a1/control
if test -f "$ledger/closeout.json" && python3 -c 'import sys,json; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$ledger/closeout.json"; then
  exit 0
fi
sha256sum --quiet -c "$ledger/runtime-scripts.sha256"
start() {
  local name=$1
  shift
  if ! systemctl is-active --quiet "interndata-a1-$name"; then
    systemd-run --collect --unit="interndata-a1-$name" -p Restart=on-failure -p RestartSec=20 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=OMP_NUM_THREADS=1 "$@"
  fi
}
system=/usr/bin/python3
worker=/opt/yam-postprocess-v012/venv/bin/python
start download "$system" -u "$PWD/download.py"
start unpack "$system" -u "$PWD/unpack.py"
start process "$worker" -u "$PWD/process.py"
start process-extra env INTERN_QUEUE_ORDER=reverse "$worker" -u "$PWD/process.py"
start progress "$system" "$PWD/status.py"
start metadata "$worker" "$PWD/metadata.py"
start closeout "$system" "$PWD/closeout.py"
