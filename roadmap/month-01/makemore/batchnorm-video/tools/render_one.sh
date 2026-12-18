#!/usr/bin/env bash
# Render one chapter at final quality into its own media dir.
#   tools/render_one.sh ch05            (FPS=60 default; FPS=30 to halve the frame count)
# Log: media/logs/chNN_<fps>.log ; output: media/chNN/videos/<file>/1080p<fps>/<Class>.mp4
set -euo pipefail
VD="$(cd "$(dirname "$0")/.." && pwd)"
cd "$VD"
ch="$1"; fps="${FPS:-60}"
file=$(ls chapters/${ch}_*.py | head -1)
cls=$(grep -oE '^class (Ch[0-9]{2}[A-Za-z0-9]*)\(' "$file" | head -1 | sed -E 's/^class ([A-Za-z0-9]+)\(/\1/')
mkdir -p media/logs
start=$(date +%s)
echo "[$(date +%T)] start $ch $cls fps=$fps" >> media/logs/render_queue.log
uv run --quiet manim render -qh -r 1920,1080 --fps "$fps" --progress_bar none \
    --media_dir "media/$ch" "$file" "$cls" > "media/logs/${ch}_${fps}.log" 2>&1
rc=$?
echo "[$(date +%T)] done  $ch rc=$rc $(( $(date +%s) - start ))s" >> media/logs/render_queue.log
exit $rc
