#!/usr/bin/env python
"""Chapter 7 narration: synthesise + QA (chapter-local; tts.py / lexicon.json untouched).

Run from VD:
    uv run python tools/ch07_narration.py            # synth (cached) + QA -> audio/ch07/qa.json
    uv run python tools/ch07_narration.py --force    # re-synthesise every beat
    uv run python tools/ch07_narration.py --qa-only

Overrides: audio/ch07/overrides.json maps a beat id to {"spoken": "...", "reason": "..."}.
The spoken text replaces the storyboard narration for synthesis only (the lexicon is
still applied on top). Manifest `text` stays the storyboard narration, and the word
timestamps are re-labelled with the storyboard words so Beat.at("...") keeps working.

Audio: tts.synthesize with lead = tail = 0.15 s of silence (task QA spec).
The manifest `key` is the one tts.py computes from the storyboard text, so a later
`tts.py chapter ch07` treats these QA'd files as cached instead of overwriting them.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

VD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VD))
import tts  # noqa: E402

CH = "ch07"
OUT = tts.AUDIO_DIR / CH
OVERRIDES = OUT / "overrides.json"
LEAD = TAIL = 0.15
TARGET_LUFS = -20.0      # what tts.py's -20 dBFS RMS normaliser gives unless its peak ceiling bites
LUFS_TOL = 1.0

# ------------------------------------------------------------------ normalisation
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " \
        "fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + num_words(n % 100))
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            rest = n % div
            return num_words(n // div) + " " + name + ("" if rest == 0 else " " + num_words(rest))
    return str(n)


def norm_words(s: str) -> list[str]:
    s = s.lower().replace("’", "'")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)                       # 1,000 -> 1000
    s = re.sub(r"\d+", lambda m: " " + num_words(int(m.group())) + " ", s)
    s = s.replace("-", " ").replace("'", "")                     # neuron's == neurons
    words = re.findall(r"[a-z0-9]+", s)
    out, i = [], 0
    while i < len(words):                                         # "a thousand" == "one thousand"
        if words[i] == "a" and i + 1 < len(words) and words[i + 1] in ("hundred", "thousand", "million"):
            out.append("one"); i += 1; continue
        out.append(words[i]); i += 1
    s = " ".join(out)
    s = re.sub(r"\bbatchnorm\b", "batch norm", s)
    s = tts.apply_lexicon(s, engine="plain").lower()              # beta == bayta, tanh == tanch, ...
    return re.findall(r"[a-z0-9]+", s)


def wer_detail(ref: str, hyp: str) -> tuple[float, list[str]]:
    r, h = norm_words(ref), norm_words(hyp)
    sm = difflib.SequenceMatcher(a=r, b=h, autojunk=False)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    diffs = [f"{op}: {' '.join(r[a0:a1])!r} -> {' '.join(h[b0:b1])!r}"
             for op, a0, a1, b0, b1 in sm.get_opcodes() if op != "equal"]
    return d[len(r), len(h)] / max(1, len(r)), diffs


# ------------------------------------------------------------------ whisper (with word times)
def whisper_words(wav: Path, prompt: str | None = None) -> tuple[str, list[dict]]:
    with tempfile.TemporaryDirectory() as td:
        w16 = Path(td) / "a16.wav"
        tts.to_16k_mono(wav, w16)
        base = Path(td) / "out"
        cmd = [tts.WHISPER_BIN, "-m", str(tts.WHISPER_MODEL), "-f", str(w16), "-np", "-l", "en",
               "-t", "6", "-ml", "1", "-sow", "-oj", "-of", str(base)]
        if prompt:
            cmd += ["--prompt", prompt]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads((base.with_suffix(".json")).read_text())
    segs = [{"w": s["text"].strip(), "t0": s["offsets"]["from"] / 1000, "t1": s["offsets"]["to"] / 1000}
            for s in data.get("transcription", []) if s["text"].strip()]
    return " ".join(s["w"] for s in segs), segs


# ------------------------------------------------------------------ audio checks
_VOWELS = set("aeiouAEIOUWYɑɐæəɚɛɜɪʊʌɔᵊɒ")  # misaki: one char per syllable nucleus (A I O W Y = diphthongs)


def syllables(spoken: str) -> int:
    ps, _ = tts.get_pipeline().g2p(spoken)
    return sum(ch in _VOWELS for ch in ps)


def speech_bounds(a: np.ndarray, sr: int) -> tuple[np.ndarray, int, int]:
    win = int(0.01 * sr)
    frames = a[: (len(a) // win) * win].reshape(-1, win)
    db = 20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-9)
    loud = np.where(db > -45)[0]
    return db, int(loud[0]), int(loud[-1])


def audio_checks(wav: Path, text: str, spoken: str, whisper_end: float) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    n = len(a)
    db, f_on, f_off = speech_bounds(a, sr)
    s_on, s_off = f_on * 0.01, (f_off + 1) * 0.01
    # internal silences: runs of 10 ms frames below -45 dBFS inside the speech span
    run = best = 0
    for q in db[f_on:f_off + 1] < -45:
        run = run + 1 if q else 0
        best = max(best, run)
    peak = float(np.abs(a).max())
    speech = s_off - s_on
    syl = syllables(spoken)
    # clicks: 5 ms frames that are quiet overall (RMS < -40 dBFS) but hold a loud sample
    # (> -20 dBFS). (A big sample-to-sample jump alone is normal in /s/ and /ch/.)
    w5 = int(0.005 * sr)
    f5 = a[: (n // w5) * w5].reshape(-1, w5)
    r5 = 20 * np.log10(np.sqrt((f5**2).mean(axis=1)) + 1e-9)
    p5 = 20 * np.log10(np.abs(f5).max(axis=1) + 1e-9)
    clicks = int(((r5 < -40) & (p5 > -20)).sum())
    li, tp = lufs(wav)
    return {
        "seconds": round(n / sr, 3), "speech_s": round(speech, 3), "lufs": li,
        "lead_s": round(s_on, 3), "tail_s": round(n / sr - s_off, 3),
        "longest_internal_silence_s": round(best * 0.01, 2),
        "peak_dbfs": round(20 * float(np.log10(peak + 1e-12)), 2),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
        "rms_dbfs": round(20 * float(np.log10(np.sqrt((a**2).mean()) + 1e-12)), 2),
        "wpm": round(len(norm_words(text)) / speech * 60, 1),
        "syllables": syl, "syl_per_s": round(syl / speech, 2),
        "audio_after_whisper_end_s": round(s_off - whisper_end, 3),
        "clicks_in_quiet": clicks,
    }


def lufs(wav: Path) -> tuple[float, float]:
    """Integrated loudness (LUFS) and true peak (dBFS) via ffmpeg ebur128."""
    err = subprocess.run([tts.FFMPEG, "-hide_banner", "-nostats", "-i", str(wav), "-af",
                          "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    summ = err[err.rfind("Summary:"):]
    i = float(re.search(r"I:\s+(-?[\d.]+) LUFS", summ).group(1))
    pk = float(re.search(r"Peak:\s+(-?[\d.inf]+) dBFS", summ).group(1))
    return i, pk


def loudness_match(wav: Path) -> float | None:
    """tts.py caps the peak at -1.5 dBFS, so a beat with one hot transient ends up quieter
    than the rest. Raise it to TARGET_LUFS and let a 3 ms look-ahead limiter (delay
    compensated, so timestamps don't move) hold the same -1.5 dBFS ceiling."""
    i, _ = lufs(wav)
    gain = TARGET_LUFS - i
    if abs(gain) <= LUFS_TOL:
        return None
    lim = 10 ** (tts.PEAK_CEILING_DBFS / 20)
    tmp = wav.with_suffix(".tmp.wav")
    subprocess.run([tts.FFMPEG, "-y", "-loglevel", "error", "-i", str(wav), "-af",
                    f"volume={gain:.2f}dB,alimiter=limit={lim:.4f}:attack=3:release=40:level=0:latency=1",
                    "-ar", str(tts.SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(tmp)], check=True)
    tmp.replace(wav)
    return round(gain, 2)


def clamp_words(words: list[dict], wav: Path) -> list[dict]:
    """Kokoro gives the last word the trimmed trailing pause too; clamp to the speech end."""
    a, sr = sf.read(str(wav), dtype="float32")
    _, _, f_off = speech_bounds(a, sr)
    end = round((f_off + 1) * 0.01, 3)
    out = []
    for w in words:
        t1 = min(float(w["t1"]), end)
        out.append({"w": w["w"], "t0": round(min(float(w["t0"]), t1), 3), "t1": round(t1, 3)})
    return out


# ------------------------------------------------------------------ word relabelling
def relabel_words(words: list[dict], text: str) -> list[dict]:
    """Map timestamps of the (respelled) spoken tokens back onto the storyboard words."""
    orig = text.split()
    on = [tts.apply_lexicon(re.sub(r"[^\w'-]", "", w), engine="plain").lower() for w in orig]
    sp = [re.sub(r"[^\w'-]", "", w["w"]).lower() for w in words]
    if on == sp:
        return words
    sm = difflib.SequenceMatcher(a=on, b=sp, autojunk=False)
    out = []
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if b1 == b0:
            continue
        seg = words[b0:b1]
        t0, t1 = seg[0]["t0"], seg[-1]["t1"]
        if op == "equal" or (a1 - a0) == (b1 - b0):
            for k, w in enumerate(seg):
                out.append({"w": re.sub(r"^\W+|\W+$", "", orig[a0 + k]) if a1 > a0 else w["w"],
                            "t0": w["t0"], "t1": w["t1"]})
        elif a1 > a0:  # spread the original words evenly across the spoken span
            k = a1 - a0
            for i in range(k):
                out.append({"w": re.sub(r"^\W+|\W+$", "", orig[a0 + i]),
                            "t0": round(t0 + (t1 - t0) * i / k, 3),
                            "t1": round(t0 + (t1 - t0) * (i + 1) / k, 3)})
    return out


# ------------------------------------------------------------------ main
def load_overrides() -> dict:
    if not OVERRIDES.exists():
        return {}
    d = json.loads(OVERRIDES.read_text())
    return {k: v for k, v in d.items() if not k.startswith("_")}


def synth(force: bool, only: set[str] | None = None) -> list[dict]:
    lex = tts.load_lexicon()
    voice, speed = tts.DEFAULT_VOICE, tts.voice_speed(tts.DEFAULT_VOICE, tts.DEFAULT_SPEED)
    ovr = load_overrides()
    man_path = OUT / "manifest.json"
    old = {}
    if man_path.exists():
        old = {e["beat"]: e for e in json.loads(man_path.read_text())}
    manifest = []
    for b in tts.chapter_beats(CH):
        text = b["text"]
        spoken_src = ovr.get(b["beat"], {}).get("spoken", text)
        key = tts._cache_key(text, voice, speed, tts.apply_lexicon(text, lex))  # tts.py-compatible
        wav = OUT / f"{b['beat']}.wav"
        prev = old.get(b["beat"])
        redo = force or (only is not None and b["beat"] in only)
        if (not redo and prev and prev.get("key") == key
                and wav.exists() and prev.get("spoken_text") == tts.apply_lexicon(spoken_src, lex)):
            manifest.append(prev)
            print(f"  {CH}/{b['beat']}: cached ({prev['seconds']:.2f}s)")
            continue
        r = tts.synthesize(spoken_src, wav, voice=voice, speed=speed, lexicon=lex, lead=LEAD, tail=TAIL)
        words = relabel_words(r.words, text) if spoken_src != text else r.words
        words = clamp_words(words, wav)
        g = loudness_match(wav)
        if g is not None:
            print(f"  {CH}/{b['beat']}: loudness matched ({g:+.2f} dB, limiter at {tts.PEAK_CEILING_DBFS} dBFS)")
        manifest.append({"beat": b["beat"], "file": wav.name, "seconds": r.seconds, "text": text,
                         "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
                         "words": words, "key": key})
        print(f"  {CH}/{b['beat']}: {r.seconds:.2f}s{'  [override]' if spoken_src != text else ''}")
    man_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def qa(manifest: list[dict]) -> list[dict]:
    rows = []
    ovr = load_overrides()
    for e in manifest:
        wav = OUT / e["file"]
        heard, wsegs = whisper_words(wav, prompt=ovr.get(e["beat"], {}).get("prompt"))
        w, diffs = wer_detail(e["text"], heard)
        wh_end = float(wsegs[-1]["t1"]) if wsegs else 0.0
        m = audio_checks(wav, e["text"], e["spoken_text"], wh_end)
        tail_ok = norm_words(heard)[-3:] == norm_words(e["text"])[-3:]
        words_ok = all(x["t1"] <= m["seconds"] for x in e["words"])
        issues = []
        if w > 0.08:
            issues.append(f"WER {w:.1%}")
        if m["clipped_samples"] or m["peak_dbfs"] > -1.0:
            issues.append("clipping")
        if m["longest_internal_silence_s"] > 0.8:
            issues.append(f"long internal silence {m['longest_internal_silence_s']}s")
        if not (0.1 <= m["lead_s"] <= 0.2) or not (0.1 <= m["tail_s"] <= 0.2):
            issues.append(f"lead/tail {m['lead_s']}/{m['tail_s']}s")
        if not (3.0 <= m["syl_per_s"] <= 5.2) or not (120 <= m["wpm"] <= 210):
            issues.append(f"rate {m['wpm']} wpm / {m['syl_per_s']} syl/s")
        if not tail_ok or m["audio_after_whisper_end_s"] > 0.4:
            issues.append("tail: last words missing or extra audio after the last word")
        if abs(m["lufs"] - TARGET_LUFS) > LUFS_TOL:
            issues.append(f"loudness {m['lufs']} LUFS")
        if m["clicks_in_quiet"]:
            issues.append(f"{m['clicks_in_quiet']} possible click(s) in quiet frames")
        if not words_ok:
            issues.append("word timestamps past end of file")
        row = {"beat": e["beat"], "wer": round(w, 4), "diffs": diffs, "heard": heard,
               "whisper_last_word_end_s": round(wh_end, 3), **m, "issues": issues, "ok": not issues}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("heard", "diffs")}))
        print(f"    heard: {heard}")
        for d in diffs:
            print(f"    diff: {d}")
    (OUT / "qa.json").write_text(json.dumps(rows, indent=1))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--beats", default="")
    ap.add_argument("--qa-only", action="store_true")
    a = ap.parse_args()
    if a.qa_only:
        manifest = json.loads((OUT / "manifest.json").read_text())
    else:
        only = {x for x in a.beats.split(",") if x} or None
        manifest = synth(a.force, only)
    rows = qa(manifest)
    total = sum(e["seconds"] for e in manifest)
    print(f"{CH}: {len(manifest)} beats, {total:.2f}s, all ok: {all(r['ok'] for r in rows)}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
