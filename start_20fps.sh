#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run_dir="runs_206/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"
printf 'Logs: %s\n' "$run_dir"
python3 -u light_strip_patrol_30fps.py --camera 0 --drive-buzzer \
  --exposure 70 --fps-target 20 --headless --scan-stride 1 --stats --oil-every 1 \
  --diag-log "$run_dir/diag.jsonl" "$@" 2>&1 | tee "$run_dir/run.log"
