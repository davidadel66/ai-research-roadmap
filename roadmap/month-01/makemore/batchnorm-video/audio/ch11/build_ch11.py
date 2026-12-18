#!/usr/bin/env python
"""Chapter 11 ("Its effect on training") narration: synthesis + QA, chapter-local overrides.

Run from VD:
    uv run python audio/ch11/build_ch11.py              # synthesise every beat, QA, write manifest
    uv run python audio/ch11/build_ch11.py --beats b04  # redo only some beats (others kept)
    uv run python audio/ch11/build_ch11.py --qa-only    # QA the existing wavs

Uses VD/tts.py read-only (Kokoro-82M, default voice and speed). Writes
audio/ch11/<beat>.wav, audio/ch11/manifest.json (the JSON list NarratedScene reads:
{beat, file, seconds, text, spoken_text, voice, speed, words, key}) and audio/ch11/qa.json.

Edges: speech is trimmed and padded to EDGE s of silence at both ends (0.15 s, the same
as ch06-ch09), so beats chain tightly and the scene, not the wav, owns the pauses.

overrides.json maps a beat id to {"spoken": "..."}: the text fed to Kokoro instead of
the storyboard narration (lexicon.json is still applied on top). Misaki inline phonemes
like [Karpathy's](/kɑɹpˈæθiz/) keep the original word in the word timestamps, so
Beat.at("Karpathy's") keeps working. If an override respells words, the timestamps are
mapped back onto the storyboard words.

An override may also set "text": the plain words actually narrated, when a review asked
for a wording change (the storyboard is a shared file this chapter does not edit). Then
word timestamps are mapped onto that text, QA compares whisper against it, and the
manifest records it as `narrated_text` (`text` stays the storyboard line).

The manifest `key` is the key tts.py computes for the storyboard text, so a later
`tts.py chapter ch11` treats these QA'd takes as cached instead of overwriting them.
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

HERE = Path(__file__).resolve().parent
VD = HERE.parents[1]
sys.path.insert(0, str(VD))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import tts  # noqa: E402

CHAPTER = "ch11"
EDGE = 0.15                      # lead and tail silence, seconds
OVERRIDES = HERE / "overrides.json"
MANIFEST = HERE / "manifest.json"
QA_PATH = HERE / "qa.json"
NAME_PROMPT = "Andrej Karpathy's diagnostic plots, batch norm, init, histograms."

# Key terms that must be heard as intended (regex on the normalised whisper transcript).
KEY_TERMS = {
    "b01": [r"\bbatchnorm\b", r"\bhistograms\b", r"\bgain\b"],
    "b02": [r"\bhistograms\b", r"\bbatchnorm\b", r"\bscale invariance\b"],
    "b03": [r"\bchapter three\b", r"\bbatchnorm\b"],
    "b04": [r"\bkarpathy s\b", r"\bdiagnostic\b", r"\bgradients\b"],
    "b05": [r"\bbatchnorm\b", r"\bretune\b", r"\blearning rate\b"],
    "b06": [r"\btwo point zero eight\b", r"\btwo point zero nine\b", r"\binit\b.*\binit\b",
            r"\bbatchnorm\b"],
}

# ---------------------------------------------------------------- WER normalisation
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + num_words(rest))
    if n < 1_000_000:
        rest = n % 1000
        return num_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + num_words(rest))
    return " ".join(ONES[int(d)] for d in str(n))


def _decimal_words(m: re.Match) -> str:
    whole, frac = m.group(1), m.group(2)
    return f" {num_words(int(whole))} point {' '.join(ONES[int(d)] for d in frac)} "


CONTRACTIONS = {"that's": "that is", "don't": "do not", "it's": "it is",
                "isn't": "is not", "what's": "what is", "you'll": "you will"}

# spelling variants that sound the same (applied after lowercasing / de-hyphenating)
CANON = [
    (r"\bbatch ?norms?\b", "batchnorm"),
    (r"\b(innit|in it)\b", "init"),
    (r"\bre tune\b", "retune"),
    (r"\bkarpathy ?s\b", "karpathy s"),
    (r"\bhisto ?grams\b", "histograms"),
    (r"\bnote ?book\b", "notebook"),
]


def norm_words(s: str) -> list[str]:
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"(\d+)\.(\d+)", _decimal_words, s)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"[-/_]", " ", s)
    s = re.sub(r"\d+", lambda m: " " + num_words(int(m.group(0))) + " ", s)
    words = [w.strip("'") for w in re.findall(r"[a-z']+", s)]
    s = " ".join(CONTRACTIONS.get(w, w) for w in words if w)
    s = s.replace("'", " ")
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


# ---------------------------------------------------------------- word timestamps
def _nw(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def remap_words(text: str, words: list[dict]) -> list[dict]:
    """Map Kokoro word timestamps from a respelled override back onto the storyboard
    words, so Beat.at() can search the words the scene author sees."""
    ref = [w for w in re.findall(r"\S+", text) if _nw(w)]
    hyp = [w for w in words if _nw(w["w"])]
    a, b = [_nw(w) for w in ref], [_nw(w["w"]) for w in hyp]
    if a == b:
        return words
    out: list[dict] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out.append({"w": re.sub(r"[^\w']", "", ref[i1 + k]),
                            "t0": hyp[j1 + k]["t0"], "t1": hyp[j1 + k]["t1"]})
        elif i2 > i1 and j2 > j1:   # replaced span: spread its time over the original words
            t0, t1 = hyp[j1]["t0"], hyp[j2 - 1]["t1"]
            n = i2 - i1
            for k in range(n):
                out.append({"w": re.sub(r"[^\w']", "", ref[i1 + k]),
                            "t0": round(t0 + (t1 - t0) * k / n, 3),
                            "t1": round(t0 + (t1 - t0) * (k + 1) / n, 3)})
    return out


def clamp_words(wav: Path, words: list[dict]) -> list[dict]:
    """Kokoro's last word end includes the trimmed utterance-final pause, so with a
    0.15 s tail t1 can land past the end of the file. Clamp to the end of speech."""
    a, sr = sf.read(str(wav), dtype="float32")
    _, e = tts._trim_bounds(a)
    end = round(e / sr, 3)
    return [dict(w, t0=float(min(w["t0"], end)), t1=float(min(w["t1"], end))) for w in words]


# ---------------------------------------------------------------- whisper
def whisper(wav: Path, prompt: str | None = None) -> tuple[str, list[dict]]:
    """16 kHz mono -> whisper-cli JSON. Returns transcript + tokens [{text, t0, t1}]."""
    with tempfile.TemporaryDirectory() as td:
        w16 = Path(td) / "a16.wav"
        tts.to_16k_mono(wav, w16)
        of = Path(td) / "out"
        cmd = [tts.WHISPER_BIN, "-m", str(tts.WHISPER_MODEL), "-f", str(w16), "-np",
               "-l", "en", "-t", "6", "-ojf", "-of", str(of)]
        if prompt:
            cmd += ["--prompt", prompt]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(of.with_suffix(".json").read_text())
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
def signal_checks(wav: Path, text: str) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    win = int(0.01 * sr)
    n = len(a) // win
    db = 20 * np.log10(np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(1)) + 1e-12)
    loud = np.where(db > -45)[0]
    lead = loud[0] * win / sr
    speech_end = (loud[-1] + 1) * win / sr
    tail = len(a) / sr - speech_end
    quiet = db[loud[0]: loud[-1] + 1] < -40
    longest, run = 0, 0
    for q in quiet:
        run = run + 1 if q else 0
        longest = max(longest, run)
    speech = speech_end - lead
    peak = float(np.abs(a).max())
    return {
        "seconds": round(len(a) / sr, 3),
        "lead_s": round(lead, 3),
        "tail_s": round(tail, 3),
        "speech_s": round(speech, 3),
        "longest_pause_s": round(longest * win / sr, 3),
        "wpm": round(len(norm_words(text)) / speech * 60, 1),
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a ** 2).mean()) + 1e-12)), 2),
        "speech_end_s": round(speech_end, 3),
    }


def qa_beat(beat: str, text: str, wav: Path) -> dict:
    heard, toks = whisper(wav)
    w, errs = wer_detail(text, heard)
    prompted = None
    if w > 0:  # retry with a name prompt so whisper can spell proper names
        heard_p, _ = whisper(wav, NAME_PROMPT)
        w_p, errs_p = wer_detail(text, heard_p)
        prompted = {"heard": heard_p, "wer": round(w_p, 4), "errors": errs_p}
    sig = signal_checks(wav, text)
    whisper_end = toks[-1]["t1"] if toks else 0.0
    sig["whisper_last_word_end_s"] = round(whisper_end, 2)
    sig["after_last_word_s"] = round(sig["speech_end_s"] - whisper_end, 2)
    best = prompted if prompted and prompted["wer"] < w else None
    best_heard = best["heard"] if best else heard
    best_wer = best["wer"] if best else w
    hn = " ".join(norm_words(best_heard))
    terms = {p: bool(re.search(p, hn)) for p in KEY_TERMS.get(beat, [])}
    tail_ok = norm_words(best_heard)[-3:] == norm_words(text)[-3:]
    issues = []
    if best_wer > 0.08:
        issues.append(f"WER {best_wer:.1%}")
    missing = [p for p, ok in terms.items() if not ok]
    if missing:
        issues.append(f"key terms not heard: {missing}")
    if sig["clipped_samples"] or sig["peak_dbfs"] > -1.0:
        issues.append("clipping")
    if sig["longest_pause_s"] > 0.9:
        issues.append(f"long pause {sig['longest_pause_s']}s")
    if not 0.10 <= sig["lead_s"] <= 0.20:
        issues.append(f"lead {sig['lead_s']}s")
    if not 0.10 <= sig["tail_s"] <= 0.20:
        issues.append(f"tail {sig['tail_s']}s")
    if not tail_ok or sig["after_last_word_s"] > 0.6:
        issues.append(f"possible garbled tail ({sig['after_last_word_s']}s after last word)")
    # Rate: every chapter uses the one calibrated speed (0.92), and short openers in
    # ch02/ch03/ch06/ch07 measured 194-203 wpm at it. So 185-205 is a note, not a failure.
    notes = []
    if not 120 <= sig["wpm"] <= 205:
        issues.append(f"rate {sig['wpm']} wpm")
    elif not 130 <= sig["wpm"] <= 185:
        notes.append(f"rate {sig['wpm']} wpm (inside the 194-203 wpm range other chapters "
                     f"accepted at the shared speed 0.92)")
    return {"beat": beat, "heard": heard, "wer": round(w, 4), "errors": errs,
            "prompted": prompted, "best_wer": round(best_wer, 4), "key_terms": terms,
            "tail_ok": tail_ok, **sig, "issues": issues, "notes": notes}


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
        redo = not a.qa_only and (not only or bid in only or bid not in old)
        o = overrides.get(bid) if isinstance(overrides.get(bid), dict) else None
        ref = (o.get("text") or text) if o else text     # the words actually narrated
        if redo:
            src = o["spoken"] if o else text
            r = tts.synthesize(src, wav, voice=voice, speed=speed, lexicon=lex,
                               lead=EDGE, tail=EDGE)
            words = clamp_words(wav, remap_words(ref, r.words) if o else r.words)
            entry = {"beat": bid, "file": wav.name, "seconds": r.seconds, "text": text,
                     "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
                     "words": words,
                     "key": tts._cache_key(text, voice, speed, tts.apply_lexicon(text, lex))}
            if ref != text:
                entry["narrated_text"] = ref
        else:
            entry = old[bid]
        manifest.append(entry)
        if redo or a.qa_only or bid not in old_qa:
            q = qa_beat(bid, ref, wav)
            q["override"] = o is not None
            q["spoken_text"] = entry["spoken_text"]
        else:
            q = old_qa[bid]
        qa.append(q)
        flag = "OK " if not q["issues"] else "BAD"
        print(f"[{flag}] {bid} {q['seconds']:.2f}s wer={q['wer']:.3f} best={q['best_wer']:.3f} "
              f"wpm={q['wpm']} lead={q['lead_s']} tail={q['tail_s']} "
              f"pause={q['longest_pause_s']} peak={q['peak_dbfs']} "
              f"after_last={q['after_last_word_s']} {q['issues']}")
        print(f"      heard: {q['heard']}")
        if q["errors"]:
            print(f"      errors: {q['errors']}")
        if q.get("prompted"):
            print(f"      prompted: wer={q['prompted']['wer']} {q['prompted']['errors']}"
                  f" | {q['prompted']['heard']}")

    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    QA_PATH.write_text(json.dumps(qa, indent=1, ensure_ascii=False))
    total = sum(e["seconds"] for e in manifest)
    print(f"{CHAPTER}: {len(manifest)} beats, {total:.2f}s -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
