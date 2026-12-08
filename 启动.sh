#!/usr/bin/env bash
# 一键启动：2026-11-27（30kg）版
# 用法： bash 启动.sh            正常跑（语音播报，逐帧录制可选）
#        bash 启动.sh --record   同时逐帧录制
#        bash 启动.sh --no-drive 只识别不动舵机
set -uo pipefail
cd "$(dirname "$0")"

REC=0
NODRIVE=0
ARGS=()
for a in "$@"; do
  case "$a" in
    --record) REC=1 ;;
    --no-drive) NODRIVE=1 ;;
    *) ARGS+=("$a") ;;
  esac
done

TS=$(date +%Y%m%d_%H%M%S)
RUN="$HOME/runs_30kg/$TS"
mkdir -p "$RUN"
LOG="$RUN/run.log"

CMD=(python3 -u light_strip_patrol_30fps.py
     --camera 0 --drive-buzzer --exposure 70 --fps-target 30
     --headless --scan-stride 1 --stats --oil-every 1
     --diag-log "$RUN/diag.jsonl")
[ "$NODRIVE" -eq 0 ] && CMD+=(--drive --servo)
[ "$REC" -eq 1 ] && CMD+=(--record "$RUN/frames" --record-every 1)
[ ${#ARGS[@]} -gt 0 ] && CMD+=("${ARGS[@]}")

echo "启动: 11.27（30kg）版"
echo "日志: $RUN"
"${CMD[@]}" > "$LOG" 2>&1 &
PID=$!
tail -n +1 -f "$LOG" &
TAILPID=$!
trap 'kill -INT "$PID" 2>/dev/null' INT TERM

wait "$PID"; RC=$?
kill "$TAILPID" 2>/dev/null; wait "$TAILPID" 2>/dev/null

echo
echo "================================"
echo "退出码: $RC"
echo "日志: $RUN"
if [ "$REC" -eq 1 ]; then
  N=$(ls "$RUN"/frames/*.bin 2>/dev/null | wc -l)
  echo "录制帧数: $N"
  [ "$N" -gt 0 ] && ( cd "$RUN" && zip -qr frames.zip frames ) && ls -lh "$RUN/frames.zip" 2>/dev/null
fi
echo "播放器日志: $RUN/run.log"
echo "================================"
