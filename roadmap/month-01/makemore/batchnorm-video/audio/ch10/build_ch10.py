#!/usr/bin/env python
"""Chapter 10 ("Where it goes") narration: synthesis + QA, with chapter-local overrides.

Run from VD:
    uv run python audio/ch10/build_ch10.py            # synthesise every beat, QA, write manifest
    uv run python audio/ch10/build_ch10.py --beats b03 # redo only some beats (others kept)
    uv run python audio/ch10/build_ch10.py --qa-only   # QA the existing wavs

It uses VD/tts.py (read-only) for synthesis and writes audio/ch10/<beat>.wav and
audio/ch10/manifest.json in the format NarratedScene reads: a JSON list of
{beat, file, seconds, text, spoken_text, voice, speed, words, key}.

overrides.json (same dir) maps a beat id to {"spoken": "..."}: the text fed to Kokoro
instead of the storyboard narration. The lexicon is still applied on top of it, and
misaki inline phonemes like [Karpathy](/kɑɹpˈæθi/) keep the original word in the
word timestamps, so Beat.at("Karpathy") still works.

The manifest `key` is the key tts.py would compute for the storyboard text, so a later
`tts.py chapter ch10` sees these beats as cached and does not overwrite the QA'd audio
(it re-synthesises only if the narration, voice, speed or lexicon output changes).
QA results go to audio/ch10/qa.json.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VD = HERE.parents[1]
sys.path.insert(0, str(VD))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import tts  # noqa: E402

CHAPTER = "ch10"
OVERRIDES = HERE / "overrides.json"
MANIFEST = HERE / "manifest.json"
QA_PATH = HERE / "qa.json"
NAME_PROMPT = "Andrej Karpathy, ResNet, ReLU, tanh, batch norm."

# ---------------------------------------------------------------- WER normalisation
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen " \
       "fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + num_words(rest))
    return " ".join(ONES[int(d)] for d in str(n))


CONTRACTIONS = {"that's": "that is", "you'll": "you will", "it's": "it is",
                "don't": "do not", "isn't": "is not", "here's": "here is",
                "what's": "what is", "there's": "there is", "we'll": "we will"}

# spelling variants that sound the same (compared after lowercasing / de-hyphenating)
CANON = [
    (r"\bbatch ?norms?\b", "batchnorm"),
    (r"\b(tanh|tanch|tan h)\b", "tanh"),
    (r"\b(res ?net|rez ?net)\b", "resnet"),
    (r"\b(relu|re lu|ray ?lu|ray ?loo|reloo)\b", "relu"),
    (r"\bnon ?linearity\b", "nonlinearity"),
    (r"\blojits\b", "logits"),
    (r"\bkarpathy's\b", "karpathy s"),
]


def norm_words(s: str) -> list[str]:
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[-/_]", " ", s)
    s = re.sub(r"\d+", lambda m: " " + num_words(int(m.group(0))) + " ", s)
    words = re.findall(r"[a-z']+", s)
    words = [w.strip("'") for w in words]
    s = " ".join(CONTRACTIONS.get(w, w) for w in words if w)
    for pat, rep in CANON:
        s = re.sub(pat, rep, s)
    return s.split()


def wer_detail(ref: str, hyp: str) -> tuple[float, list[str]]:
    r, h = norm_words(ref), norm_words(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    # backtrace for a readable error list
    i, j, errs = len(r), len(h), []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            if r[i - 1] != h[j - 1]:
                errs.append(f"{r[i - 1]}->{h[j - 1]}")
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            errs.append(f"-{r[i - 1]}")
            i -= 1
        else:
            errs.append(f"+{h[j - 1]}")
            j -= 1
    return d[len(r), len(h)] / max(1, len(r)), errs[::-1]


# ---------------------------------------------------------------- whisper
def whisper(wav: Path, prompt: str | None = None) -> tuple[str, list[dict]]:
    """Transcript + whisper tokens [{text, t0, t1}] (seconds) via whisper-cli JSON."""
    with tempfile.TemporaryDirectory() as td:
        w16 = Path(td) / "a16.wav"
        tts.to_16k_mono(wav, w16)
        of = Path(td) / "out"
        cmd = [tts.WHISPER_BIN, "-m", str(tts.WHISPER_MODEL), "-f", str(w16), "-np",
               "-l", "en", "-t", "6", "-ojf", "-of", str(of)]
        if prompt:
            cmd += ["--prompt", prompt]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads((of.with_suffix(".json")).read_text())
    text = " ".join(" ".join(s["text"] for s in data["transcription"]).split())
    toks = []
    for s in data["transcription"]:
        for t in s.get("tokens", []):
            if t["text"].startswith("[_") or not re.search(r"\w", t["text"]):
                continue
            toks.append({"text": t["text"], "t0": t["offsets"]["from"] / 1000,
                         "t1": t["offsets"]["to"] / 1000})
    return text, toks


# ---------------------------------------------------------------- signal checks
def signal_checks(wav: Path, words: list[dict], text: str) -> dict:
    a, sr = sf.read(str(wav))
    a = a.astype(np.float32)
    win = int(0.01 * sr)
    n = len(a) // win
    db = 20 * np.log10(np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(1)) + 1e-12)
    loud = np.where(db > -45)[0]
    lead = loud[0] * win / sr
    speech_end = (loud[-1] + 1) * win / sr
    tail = len(a) / sr - speech_end
    # longest internal pause (frames below -40 dBFS inside the speech span)
    quiet = db[loud[0]: loud[-1] + 1] < -40
    longest, run = 0, 0
    for q in quiet:
        run = run + 1 if q else 0
        longest = max(longest, run)
    speech = speech_end - lead
    nwords = len(norm_words(text))
    peak = float(np.abs(a).max())
    return {
        "seconds": round(len(a) / sr, 3),
        "lead_s": round(lead, 3),
        "tail_s": round(tail, 3),
        "speech_s": round(speech, 3),
        "longest_pause_s": round(longest * win / sr, 3),
        "wpm": round(nwords / speech * 60, 1),
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a ** 2).mean()) + 1e-12)), 2),
        "last_word_t1": words[-1]["t1"] if words else None,
        "speech_end_s": round(speech_end, 3),
    }


def qa_beat(beat: str, text: str, wav: Path, words: list[dict]) -> dict:
    heard, toks = whisper(wav)
    w, errs = wer_detail(text, heard)
    prompted = None
    if w > 0:  # retry with a name prompt so whisper can spell proper names
        heard_p, toks_p = whisper(wav, NAME_PROMPT)
        w_p, errs_p = wer_detail(text, heard_p)
        prompted = {"heard": heard_p, "wer": round(w_p, 4), "errors": errs_p}
    sig = signal_checks(wav, words, text)
    whisper_end = toks[-1]["t1"] if toks else 0.0
    sig["whisper_last_word_end_s"] = round(whisper_end, 2)
    # garbled tail: sound well after the last word whisper recognised
    sig["after_last_word_s"] = round(sig["speech_end_s"] - whisper_end, 2)
    issues = []
    best_wer = min(w, prompted["wer"]) if prompted else w
    if best_wer > 0.08:
        issues.append(f"WER {best_wer:.1%}")
    if sig["clipped_samples"] or sig["peak_dbfs"] > -1.0:
        issues.append("clipping")
    if sig["longest_pause_s"] > 0.9:
        issues.append(f"long pause {sig['longest_pause_s']}s")
    if sig["lead_s"] > 0.15:
        issues.append(f"lead {sig['lead_s']}s")
    if sig["tail_s"] > tts.TAIL_SILENCE + 0.05:
        issues.append(f"tail {sig['tail_s']}s")
    if sig["after_last_word_s"] > 0.6:
        issues.append(f"possible garbled tail ({sig['after_last_word_s']}s after last word)")
    if not 130 <= sig["wpm"] <= 185:
        issues.append(f"rate {sig['wpm']} wpm")
    return {"beat": beat, "heard": heard, "wer": round(w, 4), "errors": errs,
            "prompted": prompted, **sig, "issues": issues}


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beats", default="", help="comma list; default all")
    ap.add_argument("--qa-only", action="store_true")
    a = ap.parse_args()
    only = {b for b in a.beats.split(",") if b}

    beats = tts.chapter_beats(CHAPTER)
    lex = tts.load_lexicon()
    voice = tts.DEFAULT_VOICE
    speed = tts.voice_speed(voice, tts.DEFAULT_SPEED)
    overrides = json.loads(OVERRIDES.read_text()) if OVERRIDES.exists() else {}
    old = {e["beat"]: e for e in json.loads(MANIFEST.read_text())} if MANIFEST.exists() else {}
    old_qa = {q["beat"]: q for q in json.loads(QA_PATH.read_text())} if QA_PATH.exists() else {}

    manifest, qa = [], []
    for b in beats:
        bid, text = b["beat"], b["text"]
        wav = HERE / f"{bid}.wav"
        redo = not a.qa_only and (not only or bid in only)
        if redo:
            src = overrides.get(bid, {}).get("spoken", text)
            r = tts.synthesize(src, wav, voice=voice, speed=speed, lexicon=lex)
            entry = {"beat": bid, "file": wav.name, "seconds": r.seconds, "text": text,
                     "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
                     "words": r.words,
                     "key": tts._cache_key(text, voice, speed, tts.apply_lexicon(text, lex))}
        else:
            entry = old[bid]
        manifest.append(entry)
        if redo or a.qa_only or bid not in old_qa:
            q = qa_beat(bid, text, wav, entry["words"])
            q["override"] = bid in overrides
            q["spoken_text"] = entry["spoken_text"]
        else:
            q = old_qa[bid]
        qa.append(q)
        flag = "OK " if not q["issues"] else "BAD"
        print(f"[{flag}] {bid} {q['seconds']:.2f}s wer={q['wer']:.3f} "
              f"wpm={q['wpm']} lead={q['lead_s']} tail={q['tail_s']} "
              f"pause={q['longest_pause_s']} peak={q['peak_dbfs']} "
              f"after_last={q['after_last_word_s']} {q['issues']}")
        print(f"      heard: {q['heard']}")
        if q["errors"]:
            print(f"      errors: {q['errors']}")
        if q.get("prompted"):
            print(f"      prompted: wer={q['prompted']['wer']} {q['prompted']['errors']}")

    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    QA_PATH.write_text(json.dumps(qa, indent=1, ensure_ascii=False))
    total = sum(e["seconds"] for e in manifest)
    print(f"{CHAPTER}: {len(manifest)} beats, {total:.2f}s -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
