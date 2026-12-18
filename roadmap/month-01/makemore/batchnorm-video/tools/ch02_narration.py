#!/usr/bin/env python
"""Chapter 2 narration: synthesise every beat with tts.py, then QA it.

Chapter-local. tts.py, lexicon.json and storyboard.json are read, never edited.

    uv run python tools/ch02_narration.py                 # synth (cached) + QA all beats
    uv run python tools/ch02_narration.py --force         # re-synthesise every beat
    uv run python tools/ch02_narration.py --beats b03     # only these beats (manifest keeps the rest)
    uv run python tools/ch02_narration.py --qa-only       # QA the existing wavs

Outputs in audio/ch02/:
  bNN.wav          24 kHz mono 16-bit, lead/tail silence 0.15 s
  manifest.json    the list format NarratedScene reads (same fields as tts.synthesize_beats)
  overrides.json   {beat: {"spoken": text fed to TTS instead of the narration, "why": ...}}
  qa.json          per-beat QA metrics and the whisper transcript

Overrides: "spoken" replaces the storyboard narration as TTS input (the lexicon is
still applied on top). Prefer misaki inline phonemes `[word](/ipa/)`, which keep the
original word in the word timestamps, so b.at("word") in the scene still works.
The manifest keeps the storyboard text in "text" and stores tts.py's standard cache
key, so a later `tts.py chapter ch02` treats these QA'd beats as cached and keeps
them (until the storyboard text changes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

VD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VD))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import tts  # noqa: E402

CH = "ch02"
OUT = tts.AUDIO_DIR / CH
OVERRIDES = OUT / "overrides.json"
QA_PATH = OUT / "qa.json"
LEAD = 0.15          # seconds of silence before speech
TAIL = 0.15          # seconds of silence after speech
WER_MAX = 0.08
WPM_RANGE = (125, 205)        # loose: words/min swings with word length
SYL_RANGE = (3.4, 5.0)        # syllables/s of speech; audition paragraph = 4.19
VOWELS = set("aɑɐɒæʌɔəɚɛɜɪiʊuᵻᵊAIOWYQ")  # misaki vowel nuclei (diphthongs are 1 char)
MAX_INTERNAL_SILENCE = 0.75   # seconds (sentence pauses are ~0.2-0.5 s)
SILENCE_DB = -45.0
KEY_TERMS = ["tanh", "tanhs", "preactivations", "saturated", "saturate", "goldilocks", "gradient",
             "gradients", "linear", "neuron", "deviation"]

# ---------------------------------------------------------------- text normalisation

try:
    from num2words import num2words
except ImportError:  # pragma: no cover
    num2words = None

# spellings that are the same word (TTS respellings, whisper spellings, compounds)
CANON = [
    (r"\btan\s*h\b", "tanh"), (r"\btanch\b", "tanh"), (r"\btange?\b", "tanh"),
    (r"\btan\s*hs\b", "tanhs"), (r"\btan(?:ch|ges?)s?\b(?=s?)", lambda m: "tanhs" if m.group(0).endswith("s") else "tanh"),
    (r"\bpre\s+activations?\b", lambda m: m.group(0).replace(" ", "")),
    (r"\bbatch\s+norm\b", "batchnorm"),
    (r"\bgoldy\s*locks\b", "goldilocks"),
    (r"\band a half\b", "point five"),
]


def _num_to_words(m: re.Match) -> str:
    t = m.group(0).replace(",", "")
    if num2words is None:
        return t
    if "." in t:
        ip, fp = t.split(".", 1)
        return f"{num2words(int(ip or 0))} point " + " ".join(num2words(int(d)) for d in fp)
    return num2words(int(t))


def norm_words(s: str) -> list[str]:
    s = s.lower()
    s = s.replace("±", " plus or minus ").replace("+/-", " plus or minus ")
    s = re.sub(r"(\d)\s*%", r"\1 percent", s).replace("%", " percent")
    s = re.sub(r"(?<![\w.])\.(\d)", r"0.\1", s)                 # ".97" -> "0.97"
    s = re.sub(r"\d[\d,]*(?:\.\d+)?", _num_to_words, s)
    s = s.replace("-", " ").replace("’", "'")
    s = re.sub(r"'s\b", "s", s).replace("'", "")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = " ".join(s.split())
    for pat, rep in CANON:
        s = re.sub(pat, rep, s)
    return s.split()


def align(ref: list[str], hyp: list[str]) -> tuple[int, list[tuple[str, str, str]]]:
    """Levenshtein alignment -> (edits, [(op, ref_word, hyp_word)]) with op in = S D I."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = range(n + 1)
    d[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    return int(d[n, m]), ops[::-1]


# ---------------------------------------------------------------- audio checks


def frame_db(a: np.ndarray, sr: int, win_s: float = 0.01) -> np.ndarray:
    win = int(win_s * sr)
    n = len(a) // win
    fr = a[: n * win].reshape(n, win)
    return 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-12)


def audio_checks(wav: Path, words: list[dict], n_ref_words: int) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    db = frame_db(a, sr)
    loud = np.where(db > SILENCE_DB)[0]
    dur = len(a) / sr
    lead = loud[0] * 0.01 if loud.size else dur
    tail = dur - (loud[-1] + 1) * 0.01 if loud.size else dur
    # internal silences: runs of quiet frames inside the speech span
    gaps, run = [], 0
    for q in db[loud[0]:loud[-1] + 1] < SILENCE_DB if loud.size else []:
        if q:
            run += 1
        else:
            if run:
                gaps.append(run * 0.01)
            run = 0
    speech = (loud[-1] + 1 - loud[0]) * 0.01 if loud.size else 0.0
    last_word_t1 = max((w["t1"] for w in words), default=0.0)
    speech_end = (loud[-1] + 1) * 0.01 if loud.size else 0.0
    peak = float(np.abs(a).max())
    return {
        "seconds": round(dur, 3),
        "lead_s": round(float(lead), 3),
        "tail_s": round(float(tail), 3),
        "longest_internal_silence_s": round(max(gaps, default=0.0), 2),
        "speech_s": round(float(speech), 2),
        "wpm": round(n_ref_words / speech * 60, 1) if speech else 0.0,
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a**2).mean()) + 1e-12)), 2),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
        # audio energy that runs on after the last timed word = possible garbled tail
        "tail_after_last_word_s": round(float(speech_end - last_word_t1), 3),
    }


# ---------------------------------------------------------------- main


def load_json(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def src_key(text: str, spoken_in: str, voice: str, speed: float) -> str:
    return hashlib.sha1(json.dumps([text, spoken_in, voice, speed, LEAD, TAIL,
                                    tts.TARGET_RMS_DBFS]).encode()).hexdigest()[:16]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--qa-only", action="store_true")
    ap.add_argument("--prompt", default="", help="whisper prompt for a second transcript")
    a = ap.parse_args(argv)
    only = {b for b in a.beats.split(",") if b} or None

    OUT.mkdir(parents=True, exist_ok=True)
    beats = tts.chapter_beats(CH)
    overrides = load_json(OVERRIDES, {})
    overrides = {k: v for k, v in overrides.items() if not k.startswith("_")}
    lex = tts.load_lexicon()
    voice = tts.DEFAULT_VOICE
    speed = tts.voice_speed(voice)
    old_man = {e["beat"]: e for e in load_json(OUT / "manifest.json", [])}
    qa = load_json(QA_PATH, {})

    manifest = []
    for b in beats:
        bid, text = b["beat"], b["text"]
        if "[NUM" in text:
            raise SystemExit(f"{bid}: unresolved [NUM] placeholder")
        ov = overrides.get(bid)
        spoken_in = ov["spoken"] if ov else text
        wav = OUT / f"{bid}.wav"
        key = src_key(text, spoken_in, voice, speed)
        prev = old_man.get(bid)
        todo = only is None or bid in only
        if (a.qa_only or not todo or (not a.force and prev and prev.get("_src") == key)) \
                and prev and wav.exists():
            entry = prev
        else:
            r = tts.synthesize(spoken_in, wav, voice=voice, speed=speed, lexicon=lex,
                               lead=LEAD, tail=TAIL)
            entry = {"beat": bid, "file": wav.name, "seconds": r.seconds, "text": text,
                     "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
                     "words": r.words,
                     # tts.py's own cache key for this storyboard text: a later
                     # `tts.py chapter ch02` keeps this QA'd audio
                     "key": tts._cache_key(text, voice, speed, tts.apply_lexicon(text, lex)),
                     "_src": key}
            print(f"  synth {bid}: {r.seconds:.2f}s")
        manifest.append(entry)

        if not todo:
            continue
        # ---- QA
        heard = tts.transcribe(wav)
        ref_w, hyp_w = norm_words(text), norm_words(heard)
        edits, ops = align(ref_w, hyp_w)
        w = edits / max(1, len(ref_w))
        errs = [f"{o}:{r_}->{h}" for o, r_, h in ops if o != "="]
        key_errs = [e for e in errs if any(t in e.split(":", 1)[1].split("->")[0].split()
                                           for t in KEY_TERMS)]
        res = {"wer": round(w, 4), "heard": heard, "errors": errs, "key_term_errors": key_errs,
               "override": bool(ov)}
        if a.prompt:
            heard_p = tts.transcribe(wav, prompt=a.prompt)
            e2, _ = align(ref_w, norm_words(heard_p))
            res.update(heard_prompted=heard_p, wer_prompted=round(e2 / max(1, len(ref_w)), 4))
        res.update(audio_checks(wav, entry["words"], len(tts._norm_words(text))))
        ps, _ = tts.get_pipeline().g2p(entry["spoken_text"])
        res["syl_per_s"] = round(sum(c in VOWELS for c in ps) / max(res["speech_s"], 1e-6), 2)
        flags = []
        if w > WER_MAX:
            flags.append(f"WER {w:.1%}")
        if key_errs:
            flags.append(f"key term {key_errs}")
        if res["clipped_samples"]:
            flags.append("clipping")
        if res["longest_internal_silence_s"] > MAX_INTERNAL_SILENCE:
            flags.append(f"internal silence {res['longest_internal_silence_s']}s")
        if not (0.08 <= res["lead_s"] <= 0.25 and 0.08 <= res["tail_s"] <= 0.25):
            flags.append(f"lead/tail {res['lead_s']}/{res['tail_s']}")
        if not (SYL_RANGE[0] <= res["syl_per_s"] <= SYL_RANGE[1]) or \
                not (WPM_RANGE[0] <= res["wpm"] <= WPM_RANGE[1]):
            flags.append(f"rate {res['wpm']} wpm / {res['syl_per_s']} syl/s")
        if res["tail_after_last_word_s"] > 0.5:
            flags.append(f"audio runs {res['tail_after_last_word_s']}s past last word")
        res["flags"] = flags
        hist = qa.get(bid, {}).get("history", [])
        if entry.get("_src") != qa.get(bid, {}).get("_src"):
            hist = hist + [{"spoken": spoken_in, "wer": res["wer"], "heard": heard}]
        res["history"] = hist
        res["attempts"] = len(hist)
        res["_src"] = entry.get("_src")
        qa[bid] = res
        status = "OK " if not flags else "BAD"
        print(f"[{status}] {bid} wer={w:.1%} {res['seconds']:.2f}s {res['wpm']}wpm "
              f"lead={res['lead_s']} tail={res['tail_s']} gap={res['longest_internal_silence_s']} "
              f"peak={res['peak_dbfs']}dB  {flags}")
        print(f"       ref:   {text}")
        print(f"       heard: {heard}")
        if errs:
            print(f"       diff:  {errs}")
        if a.prompt:
            print(f"       heard (prompted, wer={res['wer_prompted']:.1%}): {res['heard_prompted']}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    QA_PATH.write_text(json.dumps(qa, indent=1))
    total = sum(e["seconds"] for e in manifest)
    print(f"{CH}: {len(manifest)} beats, {total:.2f}s -> {OUT / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
