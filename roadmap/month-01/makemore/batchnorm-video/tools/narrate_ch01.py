#!/usr/bin/env python
"""Chapter 1 narration: synthesise + QA (chapter-local; reads tts.py/lexicon/storyboard, never edits them).

    uv run python tools/narrate_ch01.py synth [b01,b03]   # beats -> audio/ch01/bNN.wav + manifest.json
    uv run python tools/narrate_ch01.py qa [b01,b03]      # whisper + audio checks -> audio/ch01/qa.json
    uv run python tools/narrate_ch01.py try b04 "respelled text" [--prompt P]   # scratch test in /tmp
    uv run python tools/narrate_ch01.py level [b02]       # loudness-match beats to -20 LUFS (synth runs it too)

Spoken text per beat = audio/ch01/overrides.json["beats"][beat]["spoken"] if present, else the
storyboard narration; lexicon.json is applied on top either way (its respellings are verified).

Manifest = the JSON list NarratedScene reads (same fields tts.py writes). Two differences from a
plain `tts.py chapter ch01` run:
  * 0.15 s lead-in and 0.15 s tail (tts.py default: 0.08 / 0.40).
  * `words` are re-anchored onto the storyboard's own whitespace words (Kokoro returns e.g.
    "fan in" as one token and respelled overrides as other words), so b.at("fan in") works.
`key` is tts.py's cache key for the storyboard text, so `tts.py chapter ch01` / `tts.py all`
keep this QA'd audio while the narration and lexicon are unchanged.

Loudness: tts.py sets -20 dBFS RMS but caps the peak at -1.5 dBFS, so a beat with one hot
transient came out ~2.7 LU quieter (b02: -23.4 LUFS vs -20.7). `level` raises/lowers every
beat to TARGET_LUFS integrated loudness (EBU R128) and holds the same -1.5 dBFS ceiling with
a 3 ms look-ahead limiter (latency-compensated, so the sample count and word timestamps
don't move). Beats already within LEVEL_TOL are left alone.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
VD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VD))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import tts  # noqa: E402

CHAPTER = "ch01"
LEAD, TAIL = 0.15, 0.15
TARGET_LUFS = -20.0       # every beat, integrated loudness (matches ch02/ch03/ch06/ch07)
LEVEL_TOL = 0.3           # LU: beats closer than this to TARGET_LUFS are not re-processed
LUFS_TOL = 1.0            # QA: flag a beat further than this from TARGET_LUFS
OUT = tts.AUDIO_DIR / CHAPTER
OVERRIDES = OUT / "overrides.json"
QA_PATH = OUT / "qa.json"

# Terms that must be heard as intended (regex over the canonicalised transcript).
KEY_TERMS = {
    "b01": {"makemore": r"\bmake more\b", "batch norm": r"\bbatch norm\b", "tanh": r"\btanch\b",
            "embedded": r"\bembedded\b", "twenty-seven": r"\btwenty seven\b"},
    "b02": {"tanh": r"\btanch\b", "histogram": r"\bhistogram\b", "gain": r"\bgain\b"},
    "b03": {"weight scale": r"\bweight scale\b", "histograms": r"\bhistograms\b",
            "plus and minus one": r"\bplus and minus one\b"},
    "b04": {"variance": r"\bvariance\b", "fan in": r"\bfan in\b", "init": r"\binit\b",
            "gain squared": r"\bgain squared\b", "one half": r"\bone half\b",
            "tanh": r"\btanch\b", "plus or minus one": r"\bplus or minus one\b"},
    "b05": {"exponentially": r"\bexponentially\b", "brute force": r"\bbrute force\b",
            "batch normalization": r"\bbatch normali[sz]ation\b", "from scratch": r"\bfrom scratch\b"},
}

# ------------------------------------------------------------------ text normalisation (for WER)
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " \
        "fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 0:
        return "minus " + num_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + num_words(n % 100))
    if n < 1_000_000:
        return num_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + num_words(n % 1000))
    return " ".join(_ONES[int(c)] for c in str(n))


def _num_token(m: re.Match) -> str:
    s = m.group(0).replace(",", "")
    sign = ""
    if s[0] in "+-":
        sign, s = ("plus " if s[0] == "+" else "minus "), s[1:]
    if "/" in s:
        a, b = s.split("/")
        if (a, b) == ("1", "2"):
            return sign + "one half"
        return sign + num_words(int(a)) + " over " + num_words(int(b))
    if "." in s:
        a, b = s.split(".")
        return sign + num_words(int(a or 0)) + " point " + " ".join(_ONES[int(c)] for c in b)
    return sign + num_words(int(s))


# variant spellings that are the same spoken word (both sides of the WER compare)
EQUIV = [
    (r"\btan[ -]h\b", "tanh"), (r"\btanch\b", "tanh"), (r"\btench\b", "tench"),
    (r"\bbatchnorm\b", "batch norm"), (r"\bfan-in\b", "fan in"), (r"\bfanin\b", "fan in"),
    (r"\bnormalisation\b", "normalization"),
    (r"±", " plus or minus "), (r"\+", " plus "), (r"\bhere is\b", "here's"), (r"\blet us\b", "let's"),
]


def canon(s: str) -> str:
    """Lowercase, numbers -> words, lexicon respellings, punctuation out; returns a spaced string."""
    s = s.replace("’", "'").replace("‘", "'").replace("—", " ").replace("–", " ")
    s = s.replace("%", " percent ")
    s = re.sub(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?(?:/\d+)?", _num_token, s)
    s = s.lower()
    for pat, rep in EQUIV:
        s = re.sub(pat, rep, s)
    s = tts.apply_lexicon(s, engine="plain").lower()   # tanh->tanch, makemore->make more, ...
    s = s.replace("-", " ")
    s = s.replace("'", "")                              # weights' == weight's, here's == heres
    return " ".join(re.findall(r"[a-z0-9']+", s))


def wer_detail(ref: str, hyp: str) -> tuple[float, list[str]]:
    r, h = canon(ref).split(), canon(hyp).split()
    sm = difflib.SequenceMatcher(a=r, b=h, autojunk=False)
    errs, diffs = 0, []
    # exact Levenshtein count (difflib opcodes are not always minimal)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0], d[0, :] = range(len(r) + 1), range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    errs = int(d[len(r), len(h)])
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            diffs.append(f"{op}: '{' '.join(r[i1:i2])}' -> '{' '.join(h[j1:j2])}'")
    return errs / max(1, len(r)), diffs


# ------------------------------------------------------------------ word re-anchoring
def _nw(w: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", w.lower())


def anchor_words(text: str, tokens: list[dict]) -> list[dict]:
    """Map Kokoro token timestamps onto the storyboard's whitespace words (what Beat.at splits)."""
    orig = [w for w in text.split() if _nw(w)]
    a = [_nw(w) for w in orig]
    b = [_nw(t["w"]) for t in tokens]
    # compare in respelled space too, so lexicon swaps (tanh->tanch) align as equal
    a_sp = [_nw(tts.apply_lexicon(w, engine="plain").replace(" ", "")) for w in orig]
    out: list[dict | None] = [None] * len(orig)
    sm = difflib.SequenceMatcher(a=a_sp, b=[x for x in b], autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            for k in range(i2 - i1):
                t = tokens[j1 + k]
                out[i1 + k] = (t["t0"], t["t1"])
        elif op == "replace":
            t0, t1 = tokens[j1]["t0"], tokens[j2 - 1]["t1"]
            lens = np.array([max(1, len(a[i])) for i in range(i1, i2)], float)
            edges = t0 + (t1 - t0) * np.concatenate([[0], np.cumsum(lens) / lens.sum()])
            for k in range(i2 - i1):
                out[i1 + k] = (float(edges[k]), float(edges[k + 1]))
        elif op == "insert":   # spoken tokens with no storyboard word: stretch the previous word
            prev = i1 - 1
            if prev >= 0 and out[prev]:
                out[prev] = (out[prev][0], tokens[j2 - 1]["t1"])
        # "delete": storyboard words with no token; filled from neighbours below
    for i in range(len(out)):
        if out[i] is None:
            t = out[i - 1][1] if i > 0 and out[i - 1] else (tokens[0]["t0"] if tokens else 0.0)
            out[i] = (t, t)
    return [{"w": re.sub(r"^[^\w]+|[^\w]+$", "", w), "t0": round(t0, 3), "t1": round(t1, 3)}
            for w, (t0, t1) in zip(orig, out)]


def clamp_words(words: list[dict], wav: Path) -> list[dict]:
    """Kokoro's last-token end can run past the trimmed audio (hidden by tts.py's 0.40 s tail);
    clamp every timestamp to the measured end of speech."""
    a, sr = sf.read(str(wav), dtype="float32")
    loud = np.where(frames_db(a, sr, 0.01) > -45)[0]
    end = round((loud[-1] + 1) * 0.01, 3) if loud.size else len(a) / sr
    for w in words:
        w["t0"], w["t1"] = min(w["t0"], end), min(w["t1"], end)
    return words


# ------------------------------------------------------------------ audio checks
def frames_db(a: np.ndarray, sr: int, win_s: float = 0.02) -> np.ndarray:
    win = int(win_s * sr)
    n = len(a) // win
    fr = a[: n * win].reshape(n, win)
    return 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-9)


def audio_checks(wav: Path, n_words: int, words: list[dict]) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    db = frames_db(a, sr)
    loud = np.where(db > -45)[0]
    s, e = loud[0], loud[-1] + 1
    speech_s = (e - s) * 0.02
    quiet = db[s:e] < -45
    runs, cur = [], 0
    for q in quiet:
        cur = cur + 1 if q else 0
        runs.append(cur)
    longest_pause = max(runs) * 0.02 if runs else 0.0
    peak = float(np.abs(a).max())
    clipped = int((np.abs(a) >= 0.999).sum())
    # flat-topped runs at the peak (>=3 identical samples at >= 0.95 of peak)
    hi = np.abs(a) >= 0.95 * peak
    flat = int(np.sum(hi[2:] & hi[1:-1] & hi[:-2] & (a[2:] == a[1:-1]) & (a[1:-1] == a[:-2])))
    last_t1 = max((w["t1"] for w in words), default=0.0)
    speech_end = e * 0.02
    return {
        "seconds": round(len(a) / sr, 3),
        "sr": sr,
        "lead_silence_s": round(s * 0.02, 3),
        "tail_silence_s": round(len(a) / sr - speech_end, 3),
        "speech_s": round(speech_s, 2),
        "wpm": round(n_words / speech_s * 60, 1),
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a**2).mean()) + 1e-12)), 2),
        "clipped_samples": clipped,
        "flat_top_samples": flat,
        "longest_internal_pause_s": round(longest_pause, 2),
        "audio_after_last_word_s": round(speech_end - last_t1, 2),
    }



# ------------------------------------------------------------------ loudness
def lufs(wav: Path) -> tuple[float, float]:
    """Integrated loudness (LUFS) and sample peak (dBFS) via ffmpeg ebur128."""
    err = subprocess.run([tts.FFMPEG, "-hide_banner", "-nostats", "-i", str(wav), "-af",
                          "ebur128=peak=sample", "-f", "null", "-"], capture_output=True, text=True).stderr
    summ = err[err.rfind("Summary:"):]
    i = float(re.search(r"I:\s+(-?[\d.]+) LUFS", summ).group(1))
    pk = float(re.search(r"Peak:\s+(-?[\d.inf]+) dBFS", summ).group(1))
    return i, pk


def level(wav: Path) -> tuple[float, float, float | None]:
    """Gain to TARGET_LUFS + look-ahead limiter at tts.PEAK_CEILING_DBFS. Keeps the exact
    sample count. Returns (LUFS before, LUFS after, gain dB or None if left alone)."""
    i0, _ = lufs(wav)
    gain = TARGET_LUFS - i0
    if abs(gain) <= LEVEL_TOL:
        return i0, i0, None
    a0, sr = sf.read(str(wav), dtype="float32")
    lim = 10 ** (tts.PEAK_CEILING_DBFS / 20)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "lev.wav"
        subprocess.run([tts.FFMPEG, "-y", "-loglevel", "error", "-i", str(wav), "-af",
                        f"volume={gain:.2f}dB,alimiter=limit={lim:.4f}:attack=3:release=40:level=0:latency=1",
                        "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(tmp)], check=True)
        a1, sr1 = sf.read(str(tmp), dtype="float32")
    assert sr1 == sr and a1.ndim == 1, (sr1, a1.shape)
    a1 = a1[:len(a0)] if len(a1) >= len(a0) else np.concatenate([a1, np.zeros(len(a0) - len(a1), np.float32)])
    sf.write(str(wav), a1, sr, subtype="PCM_16")
    i1, _ = lufs(wav)
    return i0, i1, round(gain, 2)


def level_all(only: set[str] | None = None) -> None:
    manifest = json.loads((OUT / "manifest.json").read_text())
    for e in manifest:
        if only and e["beat"] not in only:
            continue
        i0, i1, g = level(OUT / e["file"])
        print(f"  {CHAPTER}/{e['beat']}: {i0:.1f} -> {i1:.1f} LUFS"
              + (f" (gain {g:+.2f} dB, limiter at {tts.PEAK_CEILING_DBFS} dBFS)" if g is not None else " (kept)"))

# ------------------------------------------------------------------ synth / qa
def load_overrides() -> dict:
    if OVERRIDES.exists():
        return json.loads(OVERRIDES.read_text()).get("beats", {})
    return {}


def spoken_input(beat: dict, ov: dict) -> str:
    o = ov.get(beat["beat"])
    return o["spoken"] if o and o.get("spoken") else beat["text"]


def synth(only: set[str] | None = None) -> list[dict]:
    beats = tts.chapter_beats(CHAPTER)
    ov = load_overrides()
    lex = tts.load_lexicon()
    voice, speed = tts.DEFAULT_VOICE, tts.voice_speed(tts.DEFAULT_VOICE)
    man_path = OUT / "manifest.json"
    old = {}
    if man_path.exists():
        old = {e["beat"]: e for e in json.loads(man_path.read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for b in beats:
        if not b["text"].strip():
            continue
        wav = OUT / f"{b['beat']}.wav"
        if only and b["beat"] not in only and b["beat"] in old and wav.exists():
            manifest.append(old[b["beat"]])
            continue
        r = tts.synthesize(spoken_input(b, ov), wav, voice=voice, speed=speed, lexicon=lex,
                           lead=LEAD, tail=TAIL)
        words = clamp_words(anchor_words(b["text"], r.words), wav)
        entry = {"beat": b["beat"], "file": wav.name, "seconds": r.seconds, "text": b["text"],
                 "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
                 "words": words,
                 "key": tts._cache_key(b["text"], voice, speed, tts.apply_lexicon(b["text"], lex))}
        manifest.append(entry)
        print(f"  {CHAPTER}/{b['beat']}: {r.seconds:.2f}s  "
              f"{'(override)' if b['beat'] in ov else ''}")
    man_path.write_text(json.dumps(manifest, indent=1))
    print(f"{CHAPTER}: {len(manifest)} beats, {sum(e['seconds'] for e in manifest):.2f}s -> {man_path}")
    level_all(only)
    return manifest


def qa_entry(e: dict, prompt: str | None = None) -> dict:
    wav = OUT / e["file"]
    heard = tts.transcribe(wav, prompt=prompt)
    w, diffs = wer_detail(e["text"], heard)
    ch = canon(heard)
    terms = {k: bool(re.search(p, ch)) for k, p in KEY_TERMS.get(e["beat"], {}).items()}
    ref_tail = canon(e["text"]).split()[-3:]
    tail_ok = ch.split()[-len(ref_tail):] == ref_tail
    m = audio_checks(wav, len(canon(e["text"]).split()), e["words"])
    issues = []
    if w > 0.08:
        issues.append(f"WER {w:.1%}")
    bad_terms = [k for k, v in terms.items() if not v]
    if bad_terms:
        issues.append("key terms not heard: " + ", ".join(bad_terms))
    if not tail_ok:
        issues.append("tail words differ")
    if m["clipped_samples"] or m["flat_top_samples"]:
        issues.append("clipping")
    if m["longest_internal_pause_s"] > 0.8:
        issues.append(f"long pause {m['longest_internal_pause_s']}s")
    if abs(m["lead_silence_s"] - LEAD) > 0.06 or abs(m["tail_silence_s"] - TAIL) > 0.06:
        issues.append("lead/tail silence off target")
    if not 130 <= m["wpm"] <= 185:
        issues.append(f"rate {m['wpm']} wpm")
    if m["audio_after_last_word_s"] > 0.6:
        issues.append("sound after the last word (garbled tail?)")
    m["lufs"], _ = lufs(wav)
    if abs(m["lufs"] - TARGET_LUFS) > LUFS_TOL:
        issues.append(f"loudness {m['lufs']} LUFS (want {TARGET_LUFS} +- {LUFS_TOL}; run `level`)")
    return {"beat": e["beat"], "wer": round(w, 4), "diffs": diffs, "key_terms": terms,
            "tail_ok": tail_ok, **m, "heard": heard, "prompt": prompt,
            "spoken_text": e["spoken_text"], "pass": not issues, "issues": issues}


def qa(only: set[str] | None = None) -> list[dict]:
    manifest = json.loads((OUT / "manifest.json").read_text())
    prev = {}
    if QA_PATH.exists():
        prev = {r["beat"]: r for r in json.loads(QA_PATH.read_text()).get("beats", [])}
    rows = []
    for e in manifest:
        if only and e["beat"] not in only and e["beat"] in prev:
            rows.append(prev[e["beat"]])
            continue
        r = qa_entry(e)
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("beat", "wer", "pass", "issues", "wpm", "seconds",
                                            "lead_silence_s", "tail_silence_s",
                                            "longest_internal_pause_s", "peak_dbfs", "lufs")}))
        print("   heard:", r["heard"])
        for d in r["diffs"]:
            print("   ", d)
    total = round(sum(e["seconds"] for e in manifest), 2)
    QA_PATH.write_text(json.dumps({"chapter": CHAPTER, "total_seconds": total,
                                   "lead": LEAD, "tail": TAIL, "beats": rows}, indent=1))
    print(f"total {total}s, pass {sum(r['pass'] for r in rows)}/{len(rows)} -> {QA_PATH}")
    return rows


def try_text(beat_id: str, text: str, prompt: str | None = None) -> None:
    ref = next(b["text"] for b in tts.chapter_beats(CHAPTER) if b["beat"] == beat_id)
    d = Path(tempfile.mkdtemp(prefix=f"bnv_try_{beat_id}_"))
    wav = d / f"{beat_id}.wav"
    r = tts.synthesize(text, wav, lead=LEAD, tail=TAIL)
    heard = tts.transcribe(wav, prompt=prompt)
    w, diffs = wer_detail(ref, heard)
    print(json.dumps({"wav": str(wav), "seconds": r.seconds, "wer": round(w, 4),
                      "spoken": r.spoken_text, "heard": heard, "diffs": diffs}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "synth"
    arg = sys.argv[2] if len(sys.argv) > 2 else ""
    only = {x for x in arg.split(",") if x} or None
    if cmd == "synth":
        synth(only)
    elif cmd == "qa":
        qa(only)
    elif cmd == "level":
        level_all(only)
    elif cmd == "try":
        p = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else None
        try_text(sys.argv[2], sys.argv[3], p)
    else:
        sys.exit(__doc__)
