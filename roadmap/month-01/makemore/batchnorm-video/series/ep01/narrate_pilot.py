#!/usr/bin/env python
"""Synthesise Episode 1 pilot narration (series/ep01/pilot-script.json) via Kokoro-82M.

Handles inline `[pause Xs]` markers by synthesising each spoken chunk separately and
stitching exact silent gaps between them, preserving accurate per-word timestamps for
Manim's `NarratedScene` (`b.at(...)` / `b.wait_until(...)`).

Usage (from batchnorm-video/):
    uv run python series/ep01/narrate_pilot.py [--voice af_heart] [--speed 0.84] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

VD = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VD))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import tts  # noqa: E402

CHAPTER = "ep01_pilot"
SCRIPT_PATH = VD / "series" / "ep01" / "pilot-script.json"
OUT_DIR = tts.AUDIO_DIR / CHAPTER
PAUSE_RE = re.compile(r"\[pause (\d+(?:\.\d+)?)s\]")

DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 0.76          # ~130 wpm spoken rate for af_heart (calm, conversational)
LEAD_S = 0.12
TAIL_S = 0.18
TARGET_LUFS = -20.0


def measure_lufs(wav: Path) -> float:
    cmd = [
        tts.FFMPEG, "-hide_banner", "-nostats", "-i", str(wav),
        "-af", "loudnorm=I=-20:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    stderr = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr, re.S)
    if not m:
        return TARGET_LUFS
    return float(json.loads(m.group(0))["input_i"])


def level_audio(audio: np.ndarray, target_lufs: float = TARGET_LUFS) -> np.ndarray:
    """Adjust integrated loudness to target_lufs with a -1.5 dBFS soft peak ceiling."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        sf.write(str(tmp), audio, tts.SAMPLE_RATE, subtype="PCM_16")
        cur = measure_lufs(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    if not np.isfinite(cur) or abs(cur - target_lufs) < 0.25:
        return audio
    gain = 10 ** ((target_lufs - cur) / 20.0)
    out = audio * gain
    ceil = 10 ** (tts.PEAK_CEILING_DBFS / 20.0)
    peak = float(np.abs(out).max())
    if peak > ceil:
        # gentle tanh soft-clip above 0.9*ceil to preserve loudness without harsh clipping
        knee = 0.9 * ceil
        mag = np.abs(out)
        over = mag > knee
        out = np.where(over, np.sign(out) * (knee + (ceil - knee) * np.tanh((mag - knee) / (ceil - knee))), out)
    return out.astype(np.float32)


def synth_say_with_pauses(say: str, out_wav: Path, voice: str, speed: float, lex: dict) -> dict:
    """Synthesise `say` containing `[pause Xs]` markers. Returns manifest entry fields."""
    pipe = tts.get_pipeline()
    vpath = tts._voice_path(voice)

    parts = PAUSE_RE.split(say)
    # parts alternates: [text0, pause0, text1, pause1, ...]
    pieces: list[np.ndarray] = [np.zeros(int(round(LEAD_S * tts.SAMPLE_RATE)), dtype=np.float32)]
    words: list[dict] = []
    spoken_chunks: list[str] = []
    speech_dur_s = 0.0
    pause_dur_s = 0.0
    cursor = LEAD_S

    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # pause duration in seconds
            p_sec = float(part)
            n_samp = int(round(p_sec * tts.SAMPLE_RATE))
            pieces.append(np.zeros(n_samp, dtype=np.float32))
            cursor += n_samp / tts.SAMPLE_RATE
            pause_dur_s += p_sec
            continue

        chunk = part.strip()
        if not chunk:
            continue
        spoken = tts.apply_lexicon(chunk, lex)
        spoken_chunks.append(spoken)

        chunk_audio_parts: list[np.ndarray] = []
        chunk_words: list[dict] = []
        chunk_offset = 0.0
        gap = np.zeros(int(round(tts.CHUNK_GAP * tts.SAMPLE_RATE)), dtype=np.float32)

        for res in pipe(spoken, voice=vpath, speed=speed, split_pattern=r"\n+"):
            if res.audio is None:
                continue
            a = res.audio.detach().cpu().numpy().astype(np.float32)
            if chunk_audio_parts:
                chunk_audio_parts.append(gap)
                chunk_offset += len(gap) / tts.SAMPLE_RATE
            for t in res.tokens or []:
                if t.start_ts is None or not re.search(r"\w", t.text):
                    continue
                chunk_words.append({
                    "w": t.text,
                    "t0": chunk_offset + float(t.start_ts),
                    "t1": chunk_offset + float(t.end_ts or t.start_ts),
                })
            chunk_audio_parts.append(a)
            chunk_offset += len(a) / tts.SAMPLE_RATE

        if not chunk_audio_parts:
            continue
        raw = np.concatenate(chunk_audio_parts)
        s, e = tts._trim_bounds(raw)
        pad = int(0.04 * tts.SAMPLE_RATE)
        s = max(0, s - pad)
        e = min(len(raw), e + pad)
        trimmed = tts._normalise(raw[s:e])
        ramp = min(int(0.005 * tts.SAMPLE_RATE), len(trimmed) // 4)
        if ramp > 1:
            fade = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            trimmed = trimmed.copy()
            trimmed[:ramp] *= fade
            trimmed[-ramp:] *= fade[::-1]
        trim_shift = s / tts.SAMPLE_RATE
        for w in chunk_words:
            t0 = max(0.0, w["t0"] - trim_shift)
            t1 = max(t0, w["t1"] - trim_shift)
            words.append({"w": w["w"], "t0": round(cursor + t0, 3), "t1": round(cursor + t1, 3)})
        pieces.append(trimmed)
        seg_dur = len(trimmed) / tts.SAMPLE_RATE
        cursor += seg_dur
        speech_dur_s += seg_dur

    # Add small tail only if the script did NOT already end on an explicit pause
    ends_with_pause = bool(PAUSE_RE.search(say.strip()[-15:])) and say.strip().endswith("]")
    if not ends_with_pause:
        pieces.append(np.zeros(int(round(TAIL_S * tts.SAMPLE_RATE)), dtype=np.float32))
        cursor += TAIL_S

    full = np.concatenate(pieces)
    full = level_audio(full, TARGET_LUFS)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), full, tts.SAMPLE_RATE, subtype="PCM_16")

    plain_text = PAUSE_RE.sub(" ", say)
    plain_text = " ".join(plain_text.split())
    n_words = len(re.findall(r"[A-Za-z0-9']+(?:-[A-Za-z0-9']+)*", plain_text))
    real_speech_wpm = (n_words / speech_dur_s * 60.0) if speech_dur_s > 0 else 0.0

    return {
        "file": out_wav.name,
        "seconds": round(len(full) / tts.SAMPLE_RATE, 3),
        "speech_seconds": round(speech_dur_s, 3),
        "pause_seconds": round(pause_dur_s, 3),
        "n_words": n_words,
        "speech_wpm": round(real_speech_wpm, 1),
        "text": plain_text,
        "say": say,
        "spoken_text": " [pause] ".join(spoken_chunks),
        "voice": voice,
        "speed": speed,
        "words": words,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    beats = json.loads(SCRIPT_PATH.read_text())
    lex = tts.load_lexicon()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man_path = OUT_DIR / "manifest.json"
    old = {}
    if man_path.exists():
        try:
            old = {e["beat"]: e for e in json.loads(man_path.read_text())}
        except Exception:
            old = {}

    manifest = []
    tot_s = tot_speech = tot_words = 0.0
    for b in beats:
        bid = b["id"]
        say = b["say"]
        key = hashlib.sha1(json.dumps([say, args.voice, args.speed, LEAD_S, TAIL_S, TARGET_LUFS]).encode()).hexdigest()[:16]
        wav = OUT_DIR / f"{bid}.wav"
        prev = old.get(bid)
        if not args.force and prev and prev.get("key") == key and wav.exists():
            entry = prev
            print(f"  {bid}: cached ({entry['seconds']:.2f}s, speech {entry.get('speech_wpm', 0):.0f} wpm)")
        else:
            info = synth_say_with_pauses(say, wav, args.voice, args.speed, lex)
            entry = {"beat": bid, "key": key, **info}
            print(f"  {bid}: {entry['seconds']:.2f}s (speech {entry['speech_seconds']:.1f}s @ {entry['speech_wpm']:.0f} wpm, pauses {entry['pause_seconds']:.1f}s)")
        manifest.append(entry)
        tot_s += entry["seconds"]
        tot_speech += entry.get("speech_seconds", entry["seconds"])
        tot_words += entry.get("n_words", 0)

    man_path.write_text(json.dumps(manifest, indent=1))
    avg_wpm = tot_words / (tot_s / 60.0) if tot_s else 0.0
    speech_wpm = tot_words / (tot_speech / 60.0) if tot_speech else 0.0
    print(f"\n{CHAPTER}: {len(manifest)} beats, total {tot_s:.1f}s ({int(tot_s//60)}:{int(round(tot_s%60)):02d}), "
          f"avg {avg_wpm:.1f} wpm, speech-only {speech_wpm:.1f} wpm -> {man_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
