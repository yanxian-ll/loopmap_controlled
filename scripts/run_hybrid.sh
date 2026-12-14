#!/usr/bin/env bash
# Full runs only. Use python -m loopmap_controlled trial for in-memory trials.
set -euo pipefail
out=${1:?Specify a new output directory for a full run}
if [[ $# != 1 ]]; then echo "Use: scripts/run_hybrid.sh OUTPUT_DIR" >&2; exit 2; fi
mkdir -p "$(dirname "$out")"
if [[ ${RESUME:-0} == 1 ]]; then
  test -d "$out/dual-bias"
else
  mkdir "$out"
fi
stage() {
  local name=$1 layers=$2 steps=$3
  shift 3
  local path="$out/dual-bias/$name"
  mkdir -p "$out/dual-bias"
  echo "$(date -Is) dual-bias $name"
  if [[ -f "$path/DONE" ]]; then return 0; fi
  if [[ -f "$path/summary.json" ]]; then
    grep -Eq '"step": *'"$steps," "$path/summary.json" || return 1
  elif [[ -f "$path/resume.pt" ]]; then
    python -u -m loopmap_controlled resume "$path" >>"$path.log" 2>&1
  else
    if [[ -d "$path" ]]; then mv "$path" "$path.interrupted.$(date +%s)"; fi
    python -u -m loopmap_controlled train --out "$path" --layers "$layers" \
    --width 256 --heads 8 --seed 42 --batch 64 --micro-batch "${MB:-16}" \
    --sampling uniform --warm-steps 0 --objective matrix --probe 500 --steps "$steps" \
    --save-steps $(seq 5000 5000 "$steps") "$@" >"$path.log" 2>&1
  fi
  if [[ -d "$path/test" ]]; then mv "$path/test" "$path/test.interrupted.$(date +%s)"; fi
  python -m loopmap_controlled evaluate "$path/model.pt" --out "$path/test" --radii 32 64 \
    --batch 16 --sets 5 --samples 512 --loops 32 >"$path.eval.log" 2>&1
  if [[ $name == single_* ]]; then
    python -m loopmap_controlled matching "$path/model.pt" --samples 512 >"$path/paired.log"
  fi
  touch "$path/DONE"
}
single() {
  stage "single_L$1" "$1" 100000 --lr 0.0005
}
loop() {
  MB=${LOOP_MB:-4} stage loop_L4 4 45000 --lr 0.001 --pretrained "$out/dual-bias/single_L4/model.pt"
}

if [[ -z ${GPUS:-} ]]; then
  for depth in 2 4 8 16; do single "$depth"; done
  loop
else
  IFS=, read -r gpu0 gpu1 <<< "$GPUS"
  if [[ ! $GPUS =~ ^[0-9]+,[0-9]+$ || $gpu0 == "$gpu1" ]]; then
    echo "GPUS must specify two distinct GPU indices, e.g. GPUS=0,1" >&2
    exit 2
  fi
  (export CUDA_VISIBLE_DEVICES="$gpu0"; single 4; loop) &
  first=$!
  (export CUDA_VISIBLE_DEVICES="$gpu1"; single 2; single 8; single 16) &
  second=$!
  status=0
  wait "$first" || status=$?
  wait "$second" || status=$?
  exit "$status"
fi
