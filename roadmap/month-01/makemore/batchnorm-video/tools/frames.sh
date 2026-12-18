#!/usr/bin/env bash
# Extract inspection frames from a rendered video (then LOOK at them with the Read tool).
#   tools/frames.sh <video.mp4> <out_dir> [every_seconds=2] [exact_times...]
# Writes <out_dir>/t0004.0.png ... (one every N s), at_<t>.png for each exact time,
# and contact.png (4-column contact sheet of the periodic frames).
set -euo pipefail
vid="$1"; out="$2"; every="${3:-2}"
if [ $# -ge 3 ]; then shift 3; else shift $#; fi
mkdir -p "$out"
dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$vid")
for t in $(awk -v d="$dur" -v e="$every" 'BEGIN { for (t = 0; t < d; t += e) printf "%.3f\n", t }'); do
  ffmpeg -v error -y -ss "$t" -i "$vid" -frames:v 1 "$out/t$(printf '%06.1f' "$t").png"
done
for ts in "$@"; do
  ffmpeg -v error -y -ss "$ts" -i "$vid" -frames:v 1 "$out/at_${ts}.png"
done
n=$(ls "$out"/t*.png | wc -l | tr -d ' ')
ffmpeg -v error -y -pattern_type glob -i "$out/t*.png" \
  -vf "scale=480:-1,tile=4x$(( (n + 3) / 4 )):padding=4:color=black" -frames:v 1 "$out/contact.png" || true
echo "duration ${dur}s, $n frames -> $out"
