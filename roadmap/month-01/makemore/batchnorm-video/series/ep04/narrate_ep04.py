#!/usr/bin/env python
"""Synthesise Episode 4 narration (series/ep04/ep04_script.json) via Kokoro-82M.

Usage (from batchnorm-video/):
    uv run python series/ep04/narrate_ep04.py [--voice af_heart] [--speed 0.85] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

VD = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VD))
sys.path.insert(0, str(VD / "series" / "ep01"))

import tts  # noqa: E402
from narrate_pilot import LEAD_S, TAIL_S, TARGET_LUFS, synth_say_with_pauses  # noqa: E402

CHAPTER = "ep04_full"
SCRIPT_PATH = VD / "series" / "ep04" / "ep04_script.json"
OUT_DIR = tts.AUDIO_DIR / CHAPTER
DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 0.90


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    beats = json.loads(SCRIPT_PATH.read_text())
    lex = tts.load_lexicon()
    lex.setdefault("Shibani", {"say": "Shih-bah-nee"})
    lex.setdefault("Geoffrey", {"say": "Jef-ree"})
    lex.setdefault("nn", {"say": "n n", "case": True})
    lex.setdefault("GPT", {"say": "G P T", "case": True})
    lex.setdefault("MIT", {"say": "M I T", "case": True})
    lex.setdefault("fan-in", {"say": "fan in"})
    lex.setdefault("var", {"say": "var"})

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
            print(f"  {bid}: cached ({entry['seconds']:.2f}s)")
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
