#!/usr/bin/env python
"""Chapter-local narration build + QA for ch14 ("Recap").

tts.py (shared, read-only for chapter stages) has no per-beat override hook, so this
wraps tts.synthesize() and adds:

  build  storyboard narration, or overrides.json "spoken" when present
         -> audio/ch14/bNN.wav with lead/tail silence set to EDGE seconds
         -> audio/ch14/manifest.json in tts.py's format (NarratedScene reads it):
            JSON list of {beat, file, seconds, text, spoken_text, voice, speed, words, key}
  qa     whisper-cli transcript (16 kHz mono, unprompted and name-prompted) + WER vs the
         narration (case, punctuation, number words, spelled-out letters and lexicon
         spellings normalised), clipping, edge/internal silences, garbled-tail check,
         speaking rate, misaki phonemes of each beat -> audio/ch14/qa.json

overrides.json: {"b04": {"spoken": "...", "why": "...", "tried": [...]}}. The lexicon is
still applied on top of "spoken", so only the problem words need respelling. Prefer
misaki inline phonemes `[word](/phonemes/)`: they keep the original word in the word
timestamps, so Beat.at("word") still works.

The manifest "key" is the key tts.py itself computes for the storyboard text, so a later
`tts.py chapter ch14` / `tts.py all` treats these files as cached and does not overwrite
the QA'd audio (it regenerates only if text, lexicon output, voice or speed change).

Usage (from VD):
    uv run python audio/ch14/build_ch14.py build [--force] [--beats b01,b02]
    uv run python audio/ch14/build_ch14.py qa [--beats b01,b02]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
VD = HERE.parents[1]
sys.path.insert(0, str(VD))
import tts  # noqa: E402

CHAPTER = "ch14"
OUT = HERE
OVERRIDES = OUT / "overrides.json"
EDGE = 0.15            # seconds of silence kept before and after speech
SIL_DB = -50.0         # speech/silence threshold for edges (dBFS, 10 ms windows)
GAP_DB = -45.0         # internal-silence threshold
WIN = 0.010
# Proper names only (lexicon convention): lets whisper spell names, not fix sounds.
PROMPT = "Kaiming init, RMSNorm, backprop."


# ------------------------------------------------------------------ audio utils
def _db_frames(a: np.ndarray, sr: int) -> np.ndarray:
    w = int(WIN * sr)
    n = len(a) // w
    fr = a[: n * w].reshape(n, w).astype(np.float64)
    return 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-12)


def speech_bounds(a: np.ndarray, sr: int, thresh: float = SIL_DB) -> tuple[int, int]:
    db = _db_frames(a, sr)
    loud = np.where(db > thresh)[0]
    w = int(WIN * sr)
    if loud.size == 0:
        return 0, len(a)
    return int(loud[0] * w), int(min(len(a), (loud[-1] + 1) * w))


def set_edges(wav: Path, words: list[dict]) -> tuple[float, list[dict]]:
    """Re-pad wav so exactly EDGE s of silence precede and follow speech; shift words."""
    a, sr = sf.read(str(wav), dtype="float32")
    s, e = speech_bounds(a, sr)
    pad = np.zeros(int(EDGE * sr), np.float32)
    out = np.concatenate([pad, a[s:e], pad])
    sf.write(str(wav), out, sr, subtype="PCM_16")
    shift = EDGE - s / sr
    total = len(out) / sr
    # Kokoro's last-word end runs into the trailing silence; clamp to real speech end
    end = EDGE + (e - s) / sr
    new = [{"w": w["w"], "t0": round(min(end, max(0.0, w["t0"] + shift)), 3),
            "t1": round(min(end, max(0.0, w["t1"] + shift)), 3)} for w in words]
    return round(total, 3), new


# ------------------------------------------------------------------ build
def load_overrides() -> dict:
    if OVERRIDES.exists():
        return {k: v for k, v in json.loads(OVERRIDES.read_text()).items()
                if not k.startswith("_")}
    return {}


def _src_key(spoken: str, voice: str, speed: float) -> str:
    return hashlib.sha1(json.dumps([spoken, voice, speed, EDGE, SIL_DB, tts.LEAD_SILENCE,
                                    tts.TAIL_SILENCE, tts.TARGET_RMS_DBFS]).encode()
                        ).hexdigest()[:16]


def build(only: set[str] | None, force: bool) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.json"
    old = {}
    if man_path.exists():
        try:
            old = {e["beat"]: e for e in json.loads(man_path.read_text())}
        except Exception:
            old = {}
    lex = tts.load_lexicon()
    ovr = load_overrides()
    voice = tts.DEFAULT_VOICE
    speed = tts.voice_speed(voice, tts.DEFAULT_SPEED)
    manifest = []
    for b in tts.chapter_beats(CHAPTER):
        text = b["text"]
        if not text.strip():
            continue
        src = ovr.get(b["beat"], {}).get("spoken") or text
        spoken = tts.apply_lexicon(src, lex)
        skey = _src_key(spoken, voice, speed)
        wav = OUT / f"{b['beat']}.wav"
        prev = old.get(b["beat"])
        skip = only is not None and b["beat"] not in only
        if prev and wav.exists() and (skip or (not force and prev.get("src_key") == skey)):
            manifest.append(prev)
            print(f"  {CHAPTER}/{b['beat']}: kept ({prev['seconds']:.2f}s)")
            continue
        r = tts.synthesize(src, wav, voice=voice, speed=speed, lexicon=lex)
        seconds, words = set_edges(wav, r.words)
        entry = {
            "beat": b["beat"], "file": wav.name, "seconds": seconds, "text": text,
            "spoken_text": r.spoken_text, "voice": voice, "speed": speed, "words": words,
            # tts.py-compatible key -> `tts.py chapter ch14` keeps these files
            "key": tts._cache_key(text, voice, speed, tts.apply_lexicon(text, lex)),
            "src_key": skey, "override": src != text, "edge_silence": EDGE,
        }
        manifest.append(entry)
        print(f"  {CHAPTER}/{b['beat']}: {seconds:.2f}s{'  [override]' if src != text else ''}")
    man_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"{CHAPTER}: {len(manifest)} beats, {sum(e['seconds'] for e in manifest):.1f}s")
    return manifest


# ------------------------------------------------------------------ WER normalisation
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMWORDS = set(ONES) | set(TENS) | {"hundred", "thousand", "million", "point"}


def int_words(n: int) -> list[str]:
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [ONES[n // 100], "hundred"] + (int_words(n % 100) if n % 100 else [])
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            return int_words(n // div) + [name] + (int_words(n % div) if n % div else [])
    return [str(n)]


def num_to_words(tok: str) -> str:
    tok = tok.replace(",", "")
    ip, _, fp = tok.partition(".")
    out = int_words(int(ip)) if ip else ["zero"]
    if fp:
        out += ["point"] + [ONES[int(d)] for d in fp]
    return " ".join(out)


def _num(t: str) -> str:
    pct = t.endswith("%")
    t = t.rstrip("%")
    if not re.fullmatch(r"\d[\d,]*(\.\d+)?|\.\d+", t):
        return t
    return " " + num_to_words(t) + (" percent" if pct else "") + " "


def normalise(s: str, lex: dict) -> list[str]:
    s = s.replace("’", "'").replace("‘", "'")
    # spelled-out initialisms: "R M S norm" / "R.M.S. norm" -> "RMS norm"
    s = re.sub(r"\b(?:[A-Z]\.? ){1,}[A-Z]\b\.?",
               lambda m: re.sub(r"[ .]", "", m.group(0)), s)
    # map accepted heard variants of lexicon terms (their `expect` regex) to the term
    for term, e in sorted(lex.items(), key=lambda kv: -len(kv[0])):
        if isinstance(e, dict) and e.get("expect"):
            s = re.sub(e["expect"], term, s, flags=re.IGNORECASE)
    s = s.lower()
    s = re.sub(r"(?<=[a-z])\.(?=[a-z])", " dot ", s)           # model.eval -> model dot eval
    s = re.sub(r"(\d[\d,]*)?\.?\d+%?", lambda m: _num(m.group(0)), s)
    s = s.replace("-", " ").replace("_", " ")
    toks = [t.strip("'") for t in re.findall(r"[a-z0-9']+", s)]
    toks = [t for t in toks if t]
    return [t for i, t in enumerate(toks)
            if not (t == "and" and 0 < i < len(toks) - 1
                    and toks[i - 1] in NUMWORDS and toks[i + 1] in NUMWORDS)]


def merge_compounds(a: list[str], b: list[str]) -> list[str]:
    """Join adjacent words of `a` whose concatenation is one word of `b`
    ("back prop" vs "backprop") so the spelling of compounds is not an error."""
    vocab, out, i = set(b), [], 0
    while i < len(a):
        if i + 1 < len(a) and a[i] + a[i + 1] in vocab:
            out.append(a[i] + a[i + 1])
            i += 2
        else:
            out.append(a[i])
            i += 1
    return out


def align(r: list[str], h: list[str]) -> tuple[float, list[str]]:
    """WER plus a list of edit ops for the report."""
    r, h = merge_compounds(r, h), merge_compounds(h, r)
    n_ref = len(r)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    ops, i, j = [], len(r), len(h)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            if r[i - 1] != h[j - 1]:
                ops.append(f"{r[i - 1]}->{h[j - 1]}")
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(f"-{r[i - 1]}")
            i -= 1
        else:
            ops.append(f"+{h[j - 1]}")
            j -= 1
    return d[len(r), len(h)] / max(1, n_ref), ops[::-1]


# ------------------------------------------------------------------ QA
def audio_checks(wav: Path, words: list[dict], n_words: int) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    s, e = speech_bounds(a, sr)
    lead, tail = s / sr, (len(a) - e) / sr
    span = a[s:e]
    db = _db_frames(span, sr)
    quiet = db < GAP_DB
    runs, cur = [], 0
    for q in quiet:
        if q:
            cur += 1
        elif cur:
            runs.append(cur * WIN)
            cur = 0
    runs.append(cur * WIN)
    peak = float(np.abs(a).max())
    speech_s = (e - s) / sr
    last_t0 = max((w["t0"] for w in words), default=e / sr)
    return {
        "seconds": round(len(a) / sr, 3), "sr": sr,
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a**2).mean()) + 1e-12)), 2),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
        "lead_s": round(lead, 3), "tail_s": round(tail, 3),
        "longest_gap_s": round(max(runs), 2),
        "gaps_over_0.6s": [round(x, 2) for x in runs if x > 0.6],
        # speech from the start of the last word to the end: one word ~0.3-0.9 s;
        # much more means a garbled / babbling tail
        "last_word_to_end_s": round(e / sr - last_t0, 3),
        "wpm": round(n_words / speech_s * 60, 1),
    }


def qa(only: set[str] | None) -> list[dict]:
    lex = tts.load_lexicon()
    man = json.loads((OUT / "manifest.json").read_text())
    pipe = tts.get_pipeline()
    rows = []
    for e in man:
        if only and e["beat"] not in only:
            continue
        wav = OUT / e["file"]
        ref = normalise(e["text"], lex)
        heard = tts.transcribe(wav)
        heard_p = tts.transcribe(wav, prompt=PROMPT)
        w0, ops0 = align(ref, normalise(heard, lex))
        w1, ops1 = align(ref, normalise(heard_p, lex))
        ps, _ = pipe.g2p(e["spoken_text"])
        m = audio_checks(wav, e["words"], len(ref))
        hyp_tail = normalise(heard_p, lex)[-3:]
        flags = []
        if min(w0, w1) > 0.08:
            flags.append("wer")
        if m["clipped_samples"] or m["peak_dbfs"] > -1.0:
            flags.append("clip")
        if m["longest_gap_s"] > 1.0:
            flags.append("long_gap")
        if m["last_word_to_end_s"] > 1.3:
            flags.append("garbled_tail")
        if hyp_tail != ref[-3:] and normalise(heard, lex)[-3:] != ref[-3:]:
            flags.append("tail_words")
        if abs(m["lead_s"] - EDGE) > 0.03 or abs(m["tail_s"] - EDGE) > 0.03:
            flags.append("edges")
        if not 130 <= m["wpm"] <= 190:
            flags.append("rate")
        row = dict(beat=e["beat"], wer=round(w0, 3), wer_prompted=round(w1, 3),
                   errors=ops0, errors_prompted=ops1, heard=heard, heard_prompted=heard_p,
                   phonemes=ps, spoken_text=e["spoken_text"],
                   override=e.get("override", False), flags=flags, **m)
        rows.append(row)
        print(f"{e['beat']} {m['seconds']:6.2f}s wer={w0:.3f} wer_p={w1:.3f} "
              f"wpm={m['wpm']:5.1f} peak={m['peak_dbfs']:6.2f} lead={m['lead_s']:.2f} "
              f"tail={m['tail_s']:.2f} gap={m['longest_gap_s']:.2f} "
              f"lastword={m['last_word_to_end_s']:.2f} flags={flags}")
        if ops0 or ops1:
            print(f"     errs={ops0}  errs_prompted={ops1}")
        print(f"     heard:   {heard}")
        print(f"     heard_p: {heard_p}")
        print(f"     ps:      {ps}")
    qa_path = OUT / "qa.json"
    prev = {}
    if qa_path.exists() and only:
        prev = {r["beat"]: r for r in json.loads(qa_path.read_text())}
    prev.update({r["beat"]: r for r in rows})
    order = [e["beat"] for e in man]
    qa_path.write_text(json.dumps([prev[b] for b in order if b in prev], indent=1,
                                  ensure_ascii=False))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "qa"])
    ap.add_argument("--beats", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    only = {b for b in a.beats.split(",") if b} or None
    if a.cmd == "build":
        build(only, a.force)
    else:
        qa(only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
