#!/usr/bin/env bash
# Progress of final renders: seconds of video written (sum of partial movie files) per chapter.
#   tools/render_progress.sh [fps=60] [ch09 ch06 ...]
VD="$(cd "$(dirname "$0")/.." && pwd)"; cd "$VD"
fps="${1:-60}"; shift || true
chs="${*:-$(ls -d media/ch[0-9][0-9] | xargs -n1 basename)}"
for ch in $chs; do
  d=$(ls -d media/$ch/videos/*/1080p$fps/partial_movie_files/* 2>/dev/null | head -1)
  [ -z "$d" ] && continue
  tot=0
  for f in "$d"/*.mp4; do
    s=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f" 2>/dev/null)
    tot=$(awk -v a="$tot" -v b="${s:-0}" 'BEGIN{print a+b}')
  done
  final=$(ls media/$ch/videos/*/1080p$fps/*.mp4 2>/dev/null | head -1)
  printf '%s %6.1fs rendered  files=%s %s\n' "$ch" "$tot" "$(ls "$d" | wc -l | tr -d ' ')" "${final:+DONE}"
done
