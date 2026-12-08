#!/usr/bin/env bash
# 跑车 + 逐帧录制 + 自动打包
#   bash run.sh --drive --servo                          # 只跑，不录
#   bash run.sh --drive --servo --record                 # 跑 + 逐帧录（全存）
#   REC_EVERY=2 bash run.sh --drive --servo --record     # 每 2 帧存 1 张
# Ctrl+C 停止：会把 SIGINT 转给 python，收尾后自动打包
set -uo pipefail
cd "$(dirname "$0")"

TS=$(date +%Y%m%d_%H%M%S)
RUN="$HOME/runs_206proc/$TS"
mkdir -p "$RUN"
LOG="$RUN/run.log"

RECORD=""
ARGS=()
for a in "$@"; do
  if [ "$a" = "--record" ]; then
    RECORD="$RUN/frames"
  else
    ARGS+=("$a")
  fi
done

echo "日志目录: $RUN"
if [ -n "$RECORD" ]; then
  echo "录制目录: $RECORD   每 ${REC_EVERY:-1} 帧一张"
fi

CMD=(python3 -u light_strip_patrol_30fps.py
     --camera 0 --drive-buzzer --exposure 70 --fps-target 30
     --headless --scan-stride 1 --stats --oil-every 1
     --diag-log "$RUN/diag.jsonl")
if [ -n "$RECORD" ]; then
  CMD+=(--record "$RECORD" --record-every "${REC_EVERY:-1}")
fi
if [ ${#ARGS[@]} -gt 0 ]; then
  CMD+=("${ARGS[@]}")
fi

AUTO_ZIP=0 "${CMD[@]}" > "$LOG" 2>&1 &
PID=$!
tail -n +1 -f "$LOG" &
TAILPID=$!

trap 'kill -INT "$PID" 2>/dev/null' INT TERM

wait "$PID"
RC=$?
kill "$TAILPID" 2>/dev/null
wait "$TAILPID" 2>/dev/null

echo
echo "================================"
echo "退出码: $RC"
echo "本次日志: $RUN"
if [ -n "$RECORD" ]; then
  N=$(ls "$RECORD"/*.bin 2>/dev/null | wc -l)
  echo "录制帧数: $N"
  if [ "$N" -gt 0 ]; then
    echo "正在打包…"
    ( cd "$RUN" && zip -qr frames.zip frames )
    ls -lh "$RUN/frames.zip" 2>/dev/null
  fi
  echo "取回（在你电脑上执行）:"
  echo "  PI_TARGET=user@raspberry-pi"
  echo "  scp \"\$PI_TARGET:$RUN/frames.zip\" ."
  echo "转成图片（在树莓派上）:"
  echo "  python3 convert_raw.py $RECORD --fmt jpg"
else
  echo "（本次没开录制；加 --record 即可逐帧保存）"
fi
echo "================================"
