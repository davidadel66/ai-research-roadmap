#!/usr/bin/env bash
# End-to-end rebuild of "Batch Normalization, explained" (Manim CE + Kokoro-82M).
#
#   ./build.sh                       # every stage: env precompute narrate render assemble
#   ./build.sh render assemble       # only some stages (in this order)
#   CHAPTERS="ch05 ch09" ./build.sh narrate render assemble
#
# Every stage is cached: it skips work whose outputs are already up to date.
#   env        Homebrew deps present? uv sync (VD/.venv from VD/uv.lock). Never touches the repo-root env.
#   precompute real numbers from David's model -> precomputed/*.json (skipped when all files exist)
#   narrate    per-chapter Kokoro drivers -> audio/chNN/*.wav + manifest.json
#              (skipped for a chapter whose audio exists and was made with tts.py's DEFAULT_VOICE)
#   render     Manim, 1920x1080 at $FPS, $JOBS chapters in parallel -> media/chNN/...
#              (a chapter re-renders when its scene, common.py, storyboard, audio manifest or
#               precomputed data is newer than its mp4)
#   assemble   tools/assemble.py: captions, chapters, two-pass loudnorm, one-pass encode, verify
#              -> media/final/batchnorm-explained.{mp4,srt}
#
# Env vars:
#   FPS=60      final frame rate (30 also works; all chapters use the same)
#   JOBS=3      parallel Manim renders
#   CHAPTERS    space-separated subset for narrate/render (assemble always uses all 14)
#   FORCE=1     redo cached work in the selected stages (re-synthesise, re-render, re-train)
#   WHISPER=1   assemble: also check caption sync against a whisper-cli transcript
set -euo pipefail
VD="$(cd "$(dirname "$0")" && pwd)"
cd "$VD"
export PATH="/opt/homebrew/bin:$PATH"
FPS="${FPS:-60}"; JOBS="${JOBS:-3}"; FORCE="${FORCE:-0}"; WHISPER="${WHISPER:-0}"
STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=(env precompute narrate render assemble)
ALL_CH=$(ls chapters/ch[0-9][0-9]_*.py | sed -E 's#chapters/(ch[0-9]{2})_.*#\1#' | sort -u)
CHS="${CHAPTERS:-$ALL_CH}"
UV="uv run --quiet"
say() { printf '\n== %s\n' "$*"; }
newer() { # newer <target> <sources...>: true if target missing or any source is newer
  local t="$1"; shift
  [ -e "$t" ] || return 0
  for s in "$@"; do [ -e "$s" ] && [ "$s" -nt "$t" ] && return 0; done
  return 1
}

stage_env() {
  say "env"
  local missing=()
  for f in cairo pango pkgconf espeak-ng ffmpeg whisper-cpp; do
    brew list --versions "$f" >/dev/null 2>&1 || missing+=("$f")
  done
  if [ ${#missing[@]} -gt 0 ]; then
    echo "missing Homebrew packages: ${missing[*]}"
    echo "install (no sudo):  brew install ${missing[*]}"
    exit 1
  fi
  command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/"; exit 1; }
  uv sync --frozen --quiet
  local wm="$HOME/.local/share/whisper-models/ggml-large-v3-turbo-q5_0.bin"
  [ -f "$wm" ] || echo "note: whisper model missing ($wm); only narration QA and WHISPER=1 need it"
  # Kokoro weights: first synthesis downloads hexgrad/Kokoro-82M into ~/.cache/huggingface
  echo "env ok: $($UV python -c 'import manim, kokoro, torch; print("manim", manim.__version__, "| kokoro", kokoro.__version__, "| torch", torch.__version__)')"
}

stage_precompute() {
  say "precompute"
  local want=(tanh_saturation_table init_stats depth_drift update_ratio full_training bn_mechanics
              bias_cancel norm_axes jitter running_stats)
  local need=0
  for f in "${want[@]}"; do [ -f "precomputed/$f.json" ] || need=1; done
  if [ "$need" = 1 ] || [ "$FORCE" = 1 ]; then
    # seeded, single-threaded CPU; ~4 min (+ ~70 s for the two 200k-step trainings if not cached)
    $UV python precompute/make_stats.py $([ "$FORCE" = 1 ] && echo --force)
  else
    echo "precomputed/*.json present (FORCE=1 to recompute)"
  fi
  if [ ! -f precomputed/ch11_extra.json ] || [ "$FORCE" = 1 ]; then
    $UV python precompute/ch11_extra.py
  fi
}

# chapter -> its narration driver (chapter-local scripts: overrides, padding, loudness, whisper QA)
driver() {
  case "$1" in
    ch01) echo "tools/narrate_ch01.py synth" ;;
    ch02) echo "tools/ch02_narration.py" ;;
    ch03) echo "tools/ch03_narration.py build" ;;
    ch04) echo "audio/ch04/qa_ch04.py build" ;;
    ch05) echo "audio/ch05/narrate_ch05.py" ;;
    ch06) echo "tools/ch06_audio.py build" ;;
    ch07) echo "tools/ch07_narration.py" ;;
    ch08) echo "audio/ch08/make_ch08_audio.py all" ;;
    ch09) echo "tools/ch09_narration.py build" ;;
    ch10) echo "audio/ch10/build_ch10.py" ;;
    ch11) echo "audio/ch11/build_ch11.py" ;;
    ch12) echo "audio/ch12/build_ch12.py all" ;;
    ch13) echo "audio/ch13/build_ch13.py build" ;;
    ch14) echo "audio/ch14/build_ch14.py build" ;;
    *)    echo "" ;;
  esac
}
force_flag() { case "$1" in ch02|ch05|ch07|ch08|ch09|ch12|ch14) echo "--force" ;; esac; }

stage_narrate() {
  say "narrate"
  # Kokoro weights already cached -> no network calls (first run on a new machine downloads them)
  [ -d "$HOME/.cache/huggingface/hub/models--hexgrad--Kokoro-82M" ] && export HF_HUB_OFFLINE=1
  local voice; voice=$($UV python -c 'import tts; print(tts.DEFAULT_VOICE)')
  for ch in $CHS; do
    local man="audio/$ch/manifest.json" ok=1
    if [ -f "$man" ]; then
      for w in $(jq -r '.[].file' "$man"); do [ -f "audio/$ch/$w" ] || ok=0; done
      [ "$(jq -r '.[0].voice' "$man")" = "$voice" ] || ok=0
    else
      ok=0
    fi
    if [ "$ok" = 1 ] && [ "$FORCE" != 1 ]; then
      echo "$ch: audio up to date ($voice)"; continue
    fi
    local d; d=$(driver "$ch")
    if [ -n "$d" ] && [ -f "${d%% *}" ]; then
      echo "$ch: $d"
      # shellcheck disable=SC2046
      $UV python $d $([ "$FORCE" = 1 ] && force_flag "$ch")
    else
      echo "$ch: no chapter driver found, using tts.py"
      $UV python tts.py chapter "$ch" $([ "$FORCE" = 1 ] && echo --force)
    fi
  done
}

stage_render() {
  say "render ${FPS} fps, ${JOBS} in parallel"
  local todo=()
  for ch in $CHS; do
    local py; py=$(ls chapters/${ch}_*.py)
    local cls; cls=$(grep -oE "^class (Ch[0-9]{2}[A-Za-z0-9]*)\(" "$py" | head -1 | sed -E 's/^class ([A-Za-z0-9]+)\(/\1/')
    local mp4="media/$ch/videos/$(basename "$py" .py)/1080p$FPS/$cls.mp4"
    if [ "$FORCE" = 1 ] || newer "$mp4" "$py" common.py script/storyboard.json "audio/$ch/manifest.json" \
        "audio/$ch/extras.json" precomputed/*.json; then
      todo+=("$ch")
    else
      echo "$ch: $mp4 up to date"
    fi
  done
  [ ${#todo[@]} -eq 0 ] && return 0
  mkdir -p media/logs
  echo "rendering: ${todo[*]}  (logs: media/logs/chNN_$FPS.log)"
  printf '%s\n' "${todo[@]}" | FPS="$FPS" xargs -P "$JOBS" -I{} tools/render_one.sh {}
  tail -n "${#todo[@]}" media/logs/render_queue.log
}

stage_assemble() {
  say "assemble"
  $UV python tools/assemble.py --fps "$FPS" $([ "$WHISPER" = 1 ] && echo --whisper)
}

for s in "${STAGES[@]}"; do
  case "$s" in
    env|precompute|narrate|render|assemble) "stage_$s" ;;
    *) echo "unknown stage '$s' (env precompute narrate render assemble)"; exit 2 ;;
  esac
done
say "done: media/final/batchnorm-explained.mp4"
