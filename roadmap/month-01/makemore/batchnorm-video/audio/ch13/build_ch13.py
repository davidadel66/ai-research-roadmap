#!/usr/bin/env python
"""Chapter 13 ("Beyond BatchNorm") narration: synthesis + QA, with chapter-local overrides.

Run from VD:
    uv run python audio/ch13/build_ch13.py build              # synthesise every beat, QA, write manifest
    uv run python audio/ch13/build_ch13.py build --beats b04  # redo only some beats (others kept)
    uv run python audio/ch13/build_ch13.py qa                 # QA the existing wavs
    uv run python audio/ch13/build_ch13.py try b04 "spoken text"   # audition a respelling (temp dir only)

Synthesis goes through VD/tts.py (read-only) with the default voice. Output:
audio/ch13/<beat>.wav and audio/ch13/manifest.json in the format NarratedScene reads
(a JSON list, in beat order, of {beat, file, seconds, text, spoken_text, voice, speed,
words: [{w, t0, t1}], key}).

overrides.json (same dir) maps a beat id to {"spoken": "..."}: the text fed to Kokoro
instead of the storyboard narration. lexicon.json is still applied to it, except inside
misaki inline-phoneme spans like [Zhang](/ʤˈɑŋ/), which are left alone. Inline spans
keep the original word in the timestamps, and word texts are mapped back to the
storyboard words, so Beat.at("Zhang") keeps working.

Edges: leading and trailing silence are re-padded to 0.15 s each (same -45 dB trim rule
as tts.py), matching chapters 2, 4, 7 and 9.

The manifest `key` is the key tts.py computes for the storyboard text, so a later
`tts.py chapter ch13` treats these beats as cached and keeps the QA'd audio. QA results
go to audio/ch13/qa.json.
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

CHAPTER = "ch13"
OVERRIDES = HERE / "overrides.json"
MANIFEST = HERE / "manifest.json"
QA_PATH = HERE / "qa.json"
LEAD, TAIL = 0.15, 0.15          # target edge silence (s)
SIL_DB = -45.0                   # trim threshold (same as tts._trim_bounds)
WER_MAX = 0.08
SYLL_RATE = (3.3, 4.8)           # plausible narration rate, syllables per second
NAME_PROMPT = ("Layer norm from Ba, Kiros and Hinton. RMSNorm from Zhang and Sennrich. "
               "Batch norm, batchmates, Llama-style models.")

# Key terms that must be heard as intended, per beat. Regexes run on the normalised
# transcript (see norm_words). Alternatives are true homophones / spelling variants only.
KEY_TERMS = {
    "b01": [r"\bbatch\b", r"\bnormali[sz]ed\b", r"\baxis\b"],
    "b02": [r"\bbatch norm\b", r"\blayer norm\b", r"\b(ba|bah)\b", r"\bkiros\b",
            r"\bhinton\b", r"\btwenty sixteen\b", r"\btransformer\b", r"\btoken\b"],
    "b03": [r"\bbatchmates\b", r"\bjitter\b", r"\brunning statistics\b", r"\binference\b",
            r"\btransformers\b"],
    "b04": [r"\brms norm\b", r"\b(zhang|jang|jahng)\b", r"\b(sennrich|senrich|sennrick|senrick)\b",
            r"\btwenty nineteen\b", r"\bbeta\b", r"\broot mean square\b"],
    "b05": [r"\brecentering\b", r"\blayer norm\b", r"\bcompute\b", r"\bnormali[sz]er\b",
            r"\bllama style\b", r"\bmonth one\b", r"\btransformer\b"],
    "b06": [r"\brms norm\b", r"\bcentering\b", r"\baxis\b", r"\brecipe\b"],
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
    if 1100 <= n <= 2099 and not 2000 <= n <= 2009:   # years: 2016 -> twenty sixteen
        hi, lo = divmod(n, 100)
        if lo == 0:
            return num_words(hi) + " hundred"
        return num_words(hi) + " " + (num_words(lo) if lo >= 10 else "oh " + ONES[lo])
    if n < 1_000_000:
        th, rest = divmod(n, 1000)
        return num_words(th) + " thousand" + ("" if rest == 0 else " " + num_words(rest))
    return " ".join(ONES[int(d)] for d in str(n))


CONTRACTIONS = {"that's": "that is", "you'll": "you will", "it's": "it is",
                "don't": "do not", "isn't": "is not", "here's": "here is",
                "what's": "what is", "there's": "there is", "we'll": "we will",
                "you're": "you are", "we're": "we are", "they're": "they are"}

# spelling variants that sound the same (applied after lowercasing / de-hyphenating)
CANON = [
    (r"\br m s\b", "rms"),
    (r"\brms ?norm(s?)\b", r"rms norm\1"),
    (r"\blayer ?norm(s?)\b", r"layer norm\1"),
    (r"\bbatch ?norm(s?)\b", r"batch norm\1"),
    (r"\bbatch ?mates\b", "batchmates"),
    (r"\bre ?centering\b", "recentering"),
    (r"\blama\b", "llama"),
    (r"\bbah\b", "ba"),
    (r"\bnormalis", "normaliz"),
]


def norm_words(s: str) -> list[str]:
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"(\d)%", r"\1 percent", s)
    s = re.sub(r"[-/_]", " ", s)
    s = re.sub(r"\d+", lambda m: " " + num_words(int(m.group(0))) + " ", s)
    words = [w.strip("'") for w in re.findall(r"[a-z']+", s)]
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
def signal_checks(wav: Path, words: list[dict], text: str) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    info = sf.info(str(wav))
    win = int(0.01 * sr)
    n = len(a) // win
    db = 20 * np.log10(np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(1)) + 1e-12)
    loud = np.where(db > SIL_DB)[0]
    lead = loud[0] * win / sr
    speech_end = (loud[-1] + 1) * win / sr
    tail = len(a) / sr - speech_end
    quiet = db[loud[0]: loud[-1] + 1] < -40          # internal pauses (< -40 dBFS)
    longest, run = 0, 0
    for q in quiet:
        run = run + 1 if q else 0
        longest = max(longest, run)
    speech = speech_end - lead
    peak = float(np.abs(a).max())
    return {
        "seconds": round(len(a) / sr, 3),
        "sample_rate": sr, "channels": info.channels, "subtype": info.subtype,
        "lead_s": round(lead, 3), "tail_s": round(tail, 3),
        "speech_s": round(speech, 3),
        "longest_pause_s": round(longest * win / sr, 3),
        "wpm": round(len(norm_words(text)) / speech * 60, 1),
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a ** 2).mean()) + 1e-12)), 2),
        "kokoro_last_word_t1": words[-1]["t1"] if words else None,
        "speech_end_s": round(speech_end, 3),
    }


def key_term_check(beat: str, *transcripts: str) -> dict:
    """Each key-term regex must match at least one transcript (unprompted first)."""
    out = {}
    norms = [" ".join(norm_words(t)) for t in transcripts if t]
    for pat in KEY_TERMS.get(beat, []):
        hit = next((k for k, s in enumerate(norms) if re.search(pat, s)), None)
        out[pat] = "unprompted" if hit == 0 else ("prompted" if hit == 1 else "MISSING")
    return out


VOWELS = re.compile(r"[AIOWYQaeiouæɑɐɒɔəɛɜɪʊʌᵊɚ]")   # misaki: A I O W Y are diphthongs


def syllables(spoken: str) -> int:
    """Syllable count = vowel symbols in misaki's phonemes for the spoken text."""
    pipe = tts.get_pipeline()
    return sum(len(VOWELS.findall(r.phonemes or ""))
               for r in pipe(spoken, voice=tts._voice_path(tts.DEFAULT_VOICE), model=False))


def qa_beat(beat: str, text: str, wav: Path, words: list[dict], spoken: str) -> dict:
    heard, toks = whisper(wav)
    w, errs = wer_detail(text, heard)
    heard_p, toks_p = whisper(wav, NAME_PROMPT)
    w_p, errs_p = wer_detail(text, heard_p)
    sig = signal_checks(wav, words, text)
    whisper_end = max(toks[-1]["t1"] if toks else 0.0, toks_p[-1]["t1"] if toks_p else 0.0)
    sig["whisper_last_word_end_s"] = round(whisper_end, 2)
    sig["after_last_word_s"] = round(sig["speech_end_s"] - whisper_end, 2)
    terms = key_term_check(beat, heard, heard_p)
    ref_tail = norm_words(text)[-2:]
    ends_ok = norm_words(heard)[-2:] == ref_tail or norm_words(heard_p)[-2:] == ref_tail
    issues = []
    best = min(w, w_p)
    if best > WER_MAX:
        issues.append(f"WER {best:.1%}")
    missing = [p for p, v in terms.items() if v == "MISSING"]
    if missing:
        issues.append(f"key terms not heard: {missing}")
    if sig["clipped_samples"] or sig["peak_dbfs"] > -1.0:
        issues.append("clipping")
    if sig["longest_pause_s"] > 0.9:
        issues.append(f"long pause {sig['longest_pause_s']}s")
    if abs(sig["lead_s"] - LEAD) > 0.05 or abs(sig["tail_s"] - TAIL) > 0.05:
        issues.append(f"edges lead {sig['lead_s']} tail {sig['tail_s']}")
    if sig["after_last_word_s"] > 0.6 or not ends_ok:
        issues.append(f"possible garbled tail ({sig['after_last_word_s']}s after last word, "
                      f"ends_ok={ends_ok})")
    # Speaking rate: syllables/s (from misaki phonemes) is the real test, because short
    # words inflate wpm. Accepted chapters 9 and 10 span 3.7-4.7 syll/s.
    sig["syllables"] = syllables(spoken)
    sig["syll_per_s"] = round(sig["syllables"] / sig["speech_s"], 2)
    if not SYLL_RATE[0] <= sig["syll_per_s"] <= SYLL_RATE[1]:
        issues.append(f"rate {sig['syll_per_s']} syll/s ({sig['wpm']} wpm)")
    if (sig["sample_rate"], sig["channels"]) != (tts.SAMPLE_RATE, 1):
        issues.append("format")
    return {"beat": beat, "text": text, "heard": heard, "wer": round(w, 4), "errors": errs,
            "prompted": {"heard": heard_p, "wer": round(w_p, 4), "errors": errs_p},
            "best_wer": round(best, 4), "key_terms": terms, "ends_ok": ends_ok,
            **sig, "issues": issues}


# ---------------------------------------------------------------- synthesis
INLINE = re.compile(r"(\[[^\]]+\]\(/[^/]+/\))")


def spoken_text(src: str, lex: dict) -> str:
    """Apply the shared lexicon outside misaki inline-phoneme spans."""
    parts = INLINE.split(src)
    return "".join(p if INLINE.fullmatch(p) else tts.apply_lexicon(p, lex) for p in parts)


def repad(wav: Path, words: list[dict]) -> tuple[float, list[dict]]:
    """Trim edge silence (-45 dB rule) and pad to LEAD/TAIL; shift and clamp word times."""
    a, sr = sf.read(str(wav), dtype="float32")
    s, e = tts._trim_bounds(a, SIL_DB)          # keeps a 10 ms margin each side
    core = a[s:e]
    shift = LEAD - s / sr
    out = np.concatenate([np.zeros(int(round(LEAD * sr)), np.float32), core,
                          np.zeros(int(round(TAIL * sr)), np.float32)])
    sf.write(str(wav), out, sr, subtype="PCM_16")
    end = round(LEAD + len(core) / sr, 3)
    new = [{"w": w["w"], "t0": round(min(end, max(0.0, w["t0"] + shift)), 3),
            "t1": round(min(end, max(0.0, w["t1"] + shift)), 3)} for w in words]
    return round(len(out) / sr, 3), new


def _nw(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())     # same rule as common._norm_word


def restore_word_text(words: list[dict], text: str, lex: dict) -> list[dict]:
    """Map Kokoro tokens back to the storyboard words, so b.at('phrase') matches the
    storyboard wording even after respellings. Equal counts: zip. Otherwise align:
    a storyboard word may span several tokens (lexicon 'batchmates' -> 'batch mates'),
    matched on its own spelling or its lexicon respelling. Falls back to raw tokens."""
    ref = [t for t in re.findall(r"[\w'’-]+", text) if re.search(r"\w", t)]
    if len(ref) == len(words):
        return [dict(w, w=r) for w, r in zip(words, ref)]
    # Greedy two-pointer alignment on normalised text: grow whichever side is shorter
    # until both spell the same string. n refs <- 1 token (an inline-phoneme span like
    # [R M S](/../)) shares the token's time span in proportion to letter count.
    def forms(r: str) -> set[str]:
        return {_nw(r), _nw(tts.apply_lexicon(r, lex, engine="plain"))}

    out, i, j = [], 0, 0
    while j < len(ref):
        if i >= len(words):
            break
        rs, ws = [ref[j]], [words[i]]
        racc, wacc = forms(ref[j]), _nw(words[i]["w"])
        while wacc not in racc:
            if any(f.startswith(wacc) for f in racc) and i + len(ws) < len(words):
                ws.append(words[i + len(ws)])
                wacc += _nw(ws[-1]["w"])
            elif any(wacc.startswith(f) for f in racc) and j + len(rs) < len(ref):
                rs.append(ref[j + len(rs)])
                racc = {a + b for a in racc for b in forms(rs[-1])}
            else:
                print(f"    note: could not align {ref[j]!r}; raw token text kept")
                return words
        t0, t1 = ws[0]["t0"], ws[-1]["t1"]
        if len(rs) == 1:
            out.append({"w": rs[0], "t0": t0, "t1": t1})
        else:
            lens = np.array([max(1, len(_nw(r))) for r in rs], float)
            cuts = t0 + (t1 - t0) * np.concatenate([[0], np.cumsum(lens) / lens.sum()])
            out += [{"w": r, "t0": round(float(cuts[k]), 3), "t1": round(float(cuts[k + 1]), 3)}
                    for k, r in enumerate(rs)]
        i, j = i + len(ws), j + len(rs)
    return out if (i, j) == (len(words), len(ref)) else words


def synth_beat(bid: str, text: str, src: str, wav: Path, lex: dict) -> dict:
    voice = tts.DEFAULT_VOICE
    speed = tts.voice_speed(voice, tts.DEFAULT_SPEED)
    sp = spoken_text(src, lex)
    r = tts.synthesize(sp, wav, voice=voice, speed=speed, lexicon=False)
    secs, words = repad(wav, r.words)
    words = restore_word_text(words, text, lex)
    return {"beat": bid, "file": wav.name, "seconds": secs, "text": text,
            "spoken_text": sp, "voice": voice, "speed": speed, "words": words,
            "key": tts._cache_key(text, voice, speed, tts.apply_lexicon(text, lex))}


def load_overrides() -> dict:
    if not OVERRIDES.exists():
        return {}
    return {k: v for k, v in json.loads(OVERRIDES.read_text()).items() if not k.startswith("_")}


def show(q: dict) -> None:
    flag = "OK " if not q["issues"] else "BAD"
    print(f"[{flag}] {q['beat']} {q['seconds']:.2f}s wer={q['wer']:.3f} "
          f"prompted={q['prompted']['wer']:.3f} wpm={q['wpm']} syll/s={q['syll_per_s']} lead={q['lead_s']} "
          f"tail={q['tail_s']} pause={q['longest_pause_s']} peak={q['peak_dbfs']} "
          f"after_last={q['after_last_word_s']} {q['issues']}")
    print(f"      heard:    {q['heard']}")
    if q["errors"]:
        print(f"      errors:   {q['errors']}")
    print(f"      prompted: {q['prompted']['heard']}")
    if q["prompted"]["errors"]:
        print(f"      p-errors: {q['prompted']['errors']}")
    print(f"      terms:    {q['key_terms']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--beats", default="", help="comma list; default all")
    sub.add_parser("qa")
    p = sub.add_parser("try")
    p.add_argument("beat")
    p.add_argument("spoken")
    a = ap.parse_args()

    beats = tts.chapter_beats(CHAPTER)
    texts = {b["beat"]: b["text"] for b in beats}
    lex = tts.load_lexicon()

    if a.cmd == "try":
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / f"{a.beat}.wav"
            e = synth_beat(a.beat, texts[a.beat], a.spoken, wav, lex)
            q = qa_beat(a.beat, texts[a.beat], wav, e["words"], e["spoken_text"])
            print(f"      spoken:   {e['spoken_text']}")
            print("      words:    " + " ".join(f"{w['w']}@{w['t0']:.2f}" for w in e["words"]))
            show(q)
        return 0

    only = {b for b in getattr(a, "beats", "").split(",") if b}
    overrides = load_overrides()
    old = {e["beat"]: e for e in json.loads(MANIFEST.read_text())} if MANIFEST.exists() else {}
    old_qa = {q["beat"]: q for q in json.loads(QA_PATH.read_text())} if QA_PATH.exists() else {}
    manifest, qa = [], []
    for b in beats:
        bid, text = b["beat"], b["text"]
        wav = HERE / f"{bid}.wav"
        redo = a.cmd == "build" and (not only or bid in only)
        if redo or bid not in old:
            src = overrides.get(bid, {}).get("spoken", text)
            entry = synth_beat(bid, text, src, wav, lex)
            print(f"  {CHAPTER}/{bid}: {entry['seconds']:.2f}s  spoken={entry['spoken_text']!r}")
            redo = True
        else:
            entry = old[bid]
        manifest.append(entry)
        if redo or a.cmd == "qa" or bid not in old_qa:
            q = qa_beat(bid, text, wav, entry["words"], entry["spoken_text"])
            q["override"] = bid in overrides
            q["spoken_text"] = entry["spoken_text"]
        else:
            q = old_qa[bid]
        qa.append(q)
        show(q)

    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    QA_PATH.write_text(json.dumps(qa, indent=1, ensure_ascii=False))
    total = sum(e["seconds"] for e in manifest)
    bad = [q["beat"] for q in qa if q["issues"]]
    print(f"{CHAPTER}: {len(manifest)} beats, {total:.2f}s -> {MANIFEST}; failing: {bad or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
