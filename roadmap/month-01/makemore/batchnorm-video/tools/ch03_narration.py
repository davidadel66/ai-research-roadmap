#!/usr/bin/env python
"""Chapter 3 narration: synthesise every beat with tts.py, then QA it (chapter-local).

Reads tts.py / lexicon.json / storyboard.json and never edits them. Chapter-specific
respellings live in audio/ch03/overrides.json:

    {"b02": {"spoken": "text Kokoro should read instead of the narration",
             "why": "what was wrong", "heard": "what whisper heard after the fix"}}

"spoken" may use misaki inline phonemes, e.g. "[Kaiming](/kˈImɪŋ/)", which keep the
original word in the manifest's word timestamps. The lexicon is still applied to the
rest of the override text.

Run from VD:
    uv run python tools/ch03_narration.py build            # all beats -> audio/ch03 + manifest + QA
    uv run python tools/ch03_narration.py build b02 b04    # only these beats (others kept)
    uv run python tools/ch03_narration.py qa               # QA the existing audio only
    uv run python tools/ch03_narration.py try b02 "respelled text"   # scratch trial in /tmp

QA per beat: 16 kHz mono -> whisper-cli (large-v3-turbo) -> WER against the narration
(case, punctuation, hyphens and number words normalised; lexicon spellings treated as
equal), key-term check, clipping, lead/tail silence, longest internal pause, energy
after the last word (garbled tail) and speaking rate. Results -> audio/ch03/qa.json.

Note: a plain `tts.py chapter ch03` re-run keeps non-override beats (same cache key)
but re-synthesises override beats from the lexicon text. Re-run this script instead.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VD))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import tts  # noqa: E402

CH = "ch03"
OUT = VD / "audio" / CH
MANIFEST = OUT / "manifest.json"
OVERRIDES = OUT / "overrides.json"
QA_PATH = OUT / "qa.json"
SCRATCH = Path(tempfile.gettempdir()) / "bnv_scratch" / CH

LEAD = 0.15        # seconds of silence before the first word (task spec: ~0.15 s)
TAIL = 0.15        # seconds after the last word
SIL_DB = -45.0     # frame RMS below this = silence (same threshold as tts._trim_bounds)
WER_MAX = 0.08
LONG_PAUSE = 1.0   # internal silence longer than this is flagged
SYL_RANGE = (3.0, 5.2)   # plausible narration rate (syllables per second of speech)

# Key terms of this chapter: (pattern in the narration, regex whisper must produce).
KEY_TERMS = [
    (r"\bKaiming\b", r"kaiming|kai[ -]?ming"),
    (r"\bfan in\b", r"fan[ -]?in\b"),
    (r"\btanh\b", r"\btanh\b|\btanch\b|\btan[ -]?h\b"),
    (r"\bPyTorch\b", r"py ?torch"),
    (r"\bfive thirds\b", r"five[ -]thirds|5/3|5 thirds"),
    (r"\bzero point three\b", r"zero point three|0\.3\b"),
    (r"\bzero point one seven\b", r"zero point one seven|0\.17\b"),
    (r"\bembeddings\b", r"embeddings"),
    (r"\binitialization\b", r"initiali[sz]ation"),
    (r"\bsaturation\b", r"saturation"),
    (r"\btwo thousand\b", r"two thousand|2,?000"),
    (r"\barchitecture\b", r"architecture"),
    (r"\bdistribution\b", r"distribution"),
]

# Spelling variants that are the same spoken word (not mishearings).
EQUIV = [
    (r"\bkai[ -]?ming\b", "kye ming"),
    (r"\btan[ -]h\b", "tanch"),
    (r"\bpy[ -]torch\b", "pie torch"),
    (r"\bfan-in\b", "fan in"),
    (r"\bfanin\b", "fan in"),
    (r"\binitialisation\b", "initialization"),
]

# ---------------------------------------------------------------- number words
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_DENOM = {2: ("half", "halves"), 3: ("third", "thirds"), 4: ("quarter", "quarters"),
          5: ("fifth", "fifths"), 8: ("eighth", "eighths"), 10: ("tenth", "tenths")}


def int_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + int_words(n % 100))
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            rest = n % div
            return int_words(n // div) + f" {name}" + ("" if rest == 0 else " " + int_words(rest))
    return str(n)


def numbers_to_words(s: str) -> str:
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)                      # 2,000 -> 2000

    def frac(m):
        a, b = int(m.group(1)), int(m.group(2))
        one, many = _DENOM.get(b, (int_words(b) + "th", int_words(b) + "ths"))
        return f"{int_words(a)} {one if a == 1 else many}"

    s = re.sub(r"\b(\d+)\s*/\s*(\d+)\b", frac, s)
    s = re.sub(r"(\d+)%", r"\1 percent", s)
    s = re.sub(r"\b(\d*)\.(\d+)\b",
               lambda m: f"{int_words(int(m.group(1) or 0))} point "
                         + " ".join(_ONES[int(d)] for d in m.group(2)), s)
    s = re.sub(r"\b\d+\b", lambda m: int_words(int(m.group(0))), s)
    return s


def norm_words(s: str) -> list[str]:
    s = s.replace("’", "'").replace("‘", "'")
    s = tts.apply_lexicon(s, engine="plain")          # Kaiming -> kye-ming, tanh -> tanch ...
    s = numbers_to_words(s).lower()
    for pat, rep in EQUIV:
        s = re.sub(pat, rep, s)
    s = s.replace("-", " ")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s)


def wer_details(ref: str, hyp: str) -> tuple[float, list[str]]:
    r, h = norm_words(ref), norm_words(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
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
def whisper(wav: Path, prompt: str | None = None) -> str:
    """16 kHz mono conversion + whisper-cli transcript (plain text)."""
    with tempfile.TemporaryDirectory() as td:
        w16 = Path(td) / "a16.wav"
        tts.to_16k_mono(wav, w16)
        cmd = [tts.WHISPER_BIN, "-m", str(tts.WHISPER_MODEL), "-f", str(w16), "-nt", "-np",
               "-l", "en", "-t", "8"]
        if prompt:
            cmd += ["--prompt", prompt]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def beat_prompt(text: str) -> str | None:
    """Whisper initial prompt for proper names in this beat (lexicon 'prompt' fields)."""
    lex = tts.load_lexicon()
    prompts = []
    for term, e in lex.items():
        if isinstance(e, dict) and e.get("prompt") and tts._term_regex(term, bool(e.get("case"))).search(text):
            if e["prompt"] not in prompts:
                prompts.append(e["prompt"])
    return " ".join(prompts) or None


# ---------------------------------------------------------------- audio checks
def syllables(word: str) -> int:
    """Crude English syllable count (vowel groups, silent final e)."""
    w = word.lower()
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def spoken_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[a-z]+)?", text.replace("’", "'"))


def audio_checks(wav: Path, words: list[dict], text: str) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    win = int(0.01 * sr)
    n = len(a) // win
    fr = a[: n * win].reshape(n, win)
    db = 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-12)
    loud = np.where(db > SIL_DB)[0]
    first, last = int(loud[0]), int(loud[-1])
    lead = first * 0.01
    tail = len(a) / sr - (last + 1) * 0.01
    # longest internal pause
    quiet = db[first:last + 1] <= SIL_DB
    longest, run = 0, 0
    for q in quiet:
        run = run + 1 if q else 0
        longest = max(longest, run)
    speech = (last + 1 - first) * 0.01
    last_t1 = max((w["t1"] for w in words), default=0.0)
    after_last = (last + 1) * 0.01 - last_t1          # sound after the last aligned word
    peak = float(np.abs(a).max())
    return {
        "seconds": round(len(a) / sr, 3),
        "sample_rate": sr,
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
        "lead_silence": round(lead, 3),
        "tail_silence": round(tail, 3),
        "longest_pause": round(longest * 0.01, 2),
        "sound_after_last_word": round(after_last, 3),
        "speech_seconds": round(speech, 2),
        "wpm": round(len(spoken_words(text)) / speech * 60, 1),
        "syl_per_sec": round(sum(syllables(w) for w in spoken_words(text)) / speech, 2),
    }


def key_term_check(text: str, heard: str) -> list[str]:
    bad = []
    for pat, want in KEY_TERMS:
        if re.search(pat, text, re.IGNORECASE) and not re.search(want, heard, re.IGNORECASE):
            bad.append(re.sub(r"\\b", "", pat))
    return bad


def qa_beat(beat: str, text: str, wav: Path, words: list[dict]) -> dict:
    prompt = beat_prompt(text)
    heard_raw = whisper(wav)
    heard = whisper(wav, prompt) if prompt else heard_raw
    w_raw, e_raw = wer_details(text, heard_raw)
    w, errs = wer_details(text, heard)
    checks = audio_checks(wav, words, text)
    bad_terms = key_term_check(text, heard)
    bad_terms_raw = key_term_check(text, heard_raw)
    ref_tail = norm_words(text)[-2:]
    hyp_tail = norm_words(heard)[-2:]
    issues = []
    if w > WER_MAX:
        issues.append(f"WER {w:.1%} > {WER_MAX:.0%}")
    if bad_terms:
        issues.append("key terms not heard: " + ", ".join(bad_terms))
    if checks["clipped_samples"]:
        issues.append(f"{checks['clipped_samples']} clipped samples")
    if checks["longest_pause"] > LONG_PAUSE:
        issues.append(f"internal pause {checks['longest_pause']}s")
    if ref_tail != hyp_tail or checks["sound_after_last_word"] > 0.35:
        issues.append(f"tail: heard {hyp_tail} vs {ref_tail}, {checks['sound_after_last_word']}s after last word")
    if not (0.10 <= checks["lead_silence"] <= 0.20 and 0.10 <= checks["tail_silence"] <= 0.20):
        issues.append(f"lead/tail silence {checks['lead_silence']}/{checks['tail_silence']}s")
    if not (SYL_RANGE[0] <= checks["syl_per_sec"] <= SYL_RANGE[1]):
        issues.append(f"speaking rate {checks['syl_per_sec']} syllables/s ({checks['wpm']} wpm)")
    warnings = []
    if bad_terms_raw and not bad_terms:
        warnings.append("unprompted whisper missed: " + ", ".join(bad_terms_raw)
                        + " (heard with the lexicon name prompt)")
    return {"beat": beat, "wer": round(w, 4), "errors": errs, "wer_unprompted": round(w_raw, 4),
            "errors_unprompted": e_raw, "heard": heard, "heard_unprompted": heard_raw,
            "prompt": prompt, "key_terms_missed": bad_terms, "key_terms_missed_unprompted": bad_terms_raw,
            **checks, "issues": issues, "warnings": warnings, "ok": not issues}


# ---------------------------------------------------------------- synthesis
_INLINE = re.compile(r"\[[^\]]+\]\(/[^)]*/\)")


def spoken_form(text: str, lex: dict) -> str:
    """Apply the lexicon, leaving misaki inline-phoneme segments untouched."""
    stash: list[str] = []

    def put(m):
        stash.append(m.group(0))
        return f"\u0001{len(stash) - 1}\u0001"

    prot = _INLINE.sub(put, text)
    out = tts.apply_lexicon(prot, lex)
    return re.sub("\u0001(\\d+)\u0001", lambda m: stash[int(m.group(1))], out)


def split_words(words: list[dict]) -> list[dict]:
    """'fan in' (one Kokoro token) -> 'fan', 'in' with times split by letter count, so
    Beat.at('fan in') and Beat.at('in') can find them."""
    out = []
    for w in words:
        parts = w["w"].split()
        if len(parts) < 2:
            out.append(w)
            continue
        total = sum(len(p) for p in parts)
        t = w["t0"]
        for p in parts:
            dt = (w["t1"] - w["t0"]) * len(p) / total
            out.append({"w": p, "t0": round(t, 3), "t1": round(t + dt, 3)})
            t += dt
    return out


def load_overrides() -> dict:
    if not OVERRIDES.exists():
        return {}
    d = json.loads(OVERRIDES.read_text())
    return {k: v for k, v in d.items() if not k.startswith("_")}


def synth_beat(beat: str, text: str, ovr: dict | None, wav: Path, lex: dict) -> dict:
    src = (ovr or {}).get("spoken") or text
    spoken = spoken_form(src, lex)
    voice = tts.DEFAULT_VOICE
    speed = tts.voice_speed(voice, tts.DEFAULT_SPEED)
    r = tts.synthesize(spoken, wav, voice=voice, speed=speed, lexicon=False, lead=LEAD, tail=TAIL)
    return {"beat": beat, "file": wav.name, "seconds": r.seconds, "text": text,
            "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
            "words": clamp_words(wav, split_words(r.words)),
            "key": tts._cache_key(text, voice, speed, spoken)}


def clamp_words(wav: Path, words: list[dict]) -> list[dict]:
    """Kokoro over-estimates the last token's end by ~0.25 s, which with a 0.15 s tail
    lands past the end of the file. Clamp every t1 (and t0) to the measured speech end."""
    a, sr = sf.read(str(wav), dtype="float32")
    win = int(0.01 * sr)
    n = len(a) // win
    db = 20 * np.log10(np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(axis=1)) + 1e-12)
    end = round((int(np.where(db > SIL_DB)[0][-1]) + 1) * 0.01, 3)
    return [{"w": w["w"], "t0": min(w["t0"], end), "t1": min(w["t1"], end)} for w in words]


def print_row(q: dict) -> None:
    flag = "OK " if q["ok"] else "BAD"
    print(f"[{flag}] {q['beat']} {q['seconds']:5.2f}s wer={q['wer']:.1%} (unprompted {q['wer_unprompted']:.1%}) "
          f"wpm={q['wpm']} syl/s={q['syl_per_sec']} peak={q['peak_dbfs']}dB lead/tail={q['lead_silence']}/{q['tail_silence']} "
          f"pause={q['longest_pause']} after={q['sound_after_last_word']}")
    print(f"      heard: {q['heard']}")
    if q["errors"]:
        print(f"      errors: {q['errors']}")
    if q["errors_unprompted"] and q["errors_unprompted"] != q["errors"]:
        print(f"      unprompted: {q['heard_unprompted']}  errors: {q['errors_unprompted']}")
    for i in q["issues"]:
        print(f"      ! {i}")
    for i in q["warnings"]:
        print(f"      ~ {i}")


def run_qa(manifest: list[dict]) -> list[dict]:
    rows = []
    for e in manifest:
        q = qa_beat(e["beat"], e["text"], OUT / e["file"], e["words"])
        q["override"] = e["spoken_text"] != spoken_form(e["text"], tts.load_lexicon())
        rows.append(q)
        print_row(q)
    QA_PATH.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    tot = sum(e["seconds"] for e in manifest)
    print(f"{CH}: {len(rows)} beats, {tot:.2f}s, {sum(not r['ok'] for r in rows)} with issues -> {QA_PATH}")
    return rows


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "build"
    beats = tts.chapter_beats(CH)
    lex = tts.load_lexicon()
    if cmd == "try":
        bid, spoken = argv[1], argv[2]
        text = next(b["text"] for b in beats if b["beat"] == bid)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        n = len(list(SCRATCH.glob(f"{bid}_try*.wav"))) + 1
        wav = SCRATCH / f"{bid}_try{n}.wav"
        e = synth_beat(bid, text, {"spoken": spoken}, wav, lex)
        print("spoken:", e["spoken_text"])
        print_row(qa_beat(bid, text, wav, e["words"]))
        return 0
    if cmd == "qa":
        run_qa(json.loads(MANIFEST.read_text()))
        return 0
    only = set(argv[1:])
    old = {}
    if MANIFEST.exists():
        old = {e["beat"]: e for e in json.loads(MANIFEST.read_text())}
    ovr = load_overrides()
    manifest = []
    for b in beats:
        if not b["text"].strip():
            continue
        if only and b["beat"] not in only and b["beat"] in old:
            manifest.append(old[b["beat"]])
            continue
        e = synth_beat(b["beat"], b["text"], ovr.get(b["beat"]), OUT / f"{b['beat']}.wav", lex)
        print(f"  {CH}/{b['beat']}: {e['seconds']:.2f}s{'  (override)' if b['beat'] in ovr else ''}")
        manifest.append(e)
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    rows = run_qa(manifest)
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
