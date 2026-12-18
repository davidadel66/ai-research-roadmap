#!/usr/bin/env python
"""Chapter 4 narration: build (with chapter-local overrides) + QA.

Run from VD:
    uv run python audio/ch04/qa_ch04.py qa                 # QA the current audio/ch04
    uv run python audio/ch04/qa_ch04.py build b02 b05      # re-synthesise beats (uses overrides.json)
    uv run python audio/ch04/qa_ch04.py pad                # re-pad every beat to LEAD/TAIL seconds
    uv run python audio/ch04/qa_ch04.py try b02 "spoken text"   # audition a respelling (no write)

Read-only use of the shared toolkit (tts.py, lexicon.json, storyboard.json): this file
never edits them. Overrides live in audio/ch04/overrides.json:
    {"b02": {"spoken": "<text sent to Kokoro instead of the storyboard narration>", ...}}
The lexicon is still applied on top of the override text.

Manifest entries keep the exact tts.py format. `key` is the key tts.py itself would
compute for the storyboard text, so a plain `tts.py chapter ch04` re-run treats these
beats as cached and does not overwrite the overridden audio (use --force only if you
mean to drop the overrides).
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
VD = HERE.parents[1]
sys.path.insert(0, str(VD))
import tts  # noqa: E402

CH = "ch04"
MAN = HERE / "manifest.json"
OVR = HERE / "overrides.json"
LEAD = 0.15          # target leading silence (s)
TAIL = 0.15          # target trailing silence (s)
SIL_DB = -45.0       # same threshold tts.py trims at
LONG_PAUSE = 0.9     # internal silence longer than this is flagged (s)
WPM_RANGE = (125, 190)
NAMES_PROMPT = ("Ioffe, Szegedy, Santurkar, Andrej Karpathy, Sergey, Sennrich, Kiros, "
                "micrograd, Llama.")

# Key terms per beat: regex the (lower-cased) transcript must contain.
KEY_TERMS = {
    "b01": {"batch normalization": r"batch normali[sz]ation",
            "Ioffe": r"ioffe|yoff?i?e|yoff?i|yoff?y",
            "Szegedy": r"szegedy|segedy|seged[iy]",
            "Google": r"google",
            "twenty fifteen": r"2015|twenty[ -]fifteen"},
    "b02": {"Karpathy": r"karpathy", "unit Gaussian": r"unit gaussian",
            "pre-activations": r"pre-? ?activations", "coax": r"\bcoax",
            "initialization": r"initiali[sz]ation", "standardize": r"standardi[sz]e"},
    "b03": {"pre-activations": r"pre-? ?activations", "standard deviation": r"standard deviation",
            "centered": r"centere?d|centred"},
    "b04": {"tanh": r"\btanh\b|\btanch\b|\btan[ -]h\b|\btaunch\b",
            "Goldilocks": r"goldilocks", "distribution": r"distribution"},
    "b05": {"micrograd": r"micro ?grad", "backprop": r"back ?prop",
            "standard deviation": r"standard deviation"},
    "b06": {"backprop": r"back ?prop", "gradient descent": r"gradient descent",
            "normalization": r"normali[sz]ation", "bias": r"\bbias\b"},
    "b07": {"thirty-two": r"\b32\b|thirty[ -]two", "batch normalization": r"batch normali[sz]ation",
            "training set": r"training set"},
}
# Accepted spellings of the same sound (applied to both sides before WER).
EQUIV = {"yoffi": "ioffe", "yofi": "ioffe", "carpathy": "karpathy", "carpathy's": "karpathy's", "yoffe": "ioffe", "yoffy": "ioffe", "segedy": "szegedy",
         "tanch": "tanh", "taunch": "tanh", "centred": "centered", "standardise": "standardize",
         "normalisation": "normalization", "initialisation": "initialization",
         "microgrid": "micrograd"}

# ------------------------------------------------------------------ number words
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        r = n % 100
        return _ONES[n // 100] + " hundred" + ("" if r == 0 else " " + _num_words(r))
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            r = n % div
            return _num_words(n // div) + " " + name + ("" if r == 0 else " " + _num_words(r))
    return str(n)


def _digits_to_words(m: re.Match) -> str:
    s = m.group(0).replace(",", "")
    if "." in s:
        a, b = s.split(".", 1)
        return _num_words(int(a or 0)) + " point " + " ".join(_ONES[int(c)] for c in b)
    n = int(s)
    if len(s) == 4 and 1100 <= n <= 2099 and n % 100 != 0:   # year style: 2015 -> twenty fifteen
        return _num_words(n // 100) + " " + (_num_words(n % 100) if n % 100 >= 10
                                              else "oh " + _ONES[n % 100])
    return _num_words(n)


def norm_words(s: str) -> list[str]:
    s = s.replace("’", "'").replace("‘", "'").lower()
    s = re.sub(r"\d[\d,]*(\.\d+)?", _digits_to_words, s)
    s = s.replace("-", " ").replace("%", " percent")
    s = re.sub(r"\bbatchnorm", "batch norm", s)
    words = re.findall(r"[a-z0-9']+", s)
    words = [w.strip("'") for w in words if w.strip("'")]
    return [EQUIV.get(w, w) for w in words]


def wer(ref: str, hyp: str) -> tuple[float, list[str]]:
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
                errs.append(f"sub {r[i - 1]}->{h[j - 1]}")
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            errs.append(f"del {r[i - 1]}")
            i -= 1
        else:
            errs.append(f"ins {h[j - 1]}")
            j -= 1
    return d[len(r), len(h)] / max(1, len(r)), errs[::-1]


# ------------------------------------------------------------------ signal checks
def frame_db(a: np.ndarray, sr: int, win_s: float = 0.01) -> np.ndarray:
    win = int(win_s * sr)
    n = len(a) // win
    fr = a[: n * win].reshape(n, win)
    return 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-12)


def signal_report(wav: Path, text: str, words: list[dict]) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    raw = sf.read(str(wav), dtype="int16")[0]
    db = frame_db(a, sr)
    loud = np.where(db > SIL_DB)[0]
    lead = loud[0] * 0.01
    tail = len(a) / sr - (loud[-1] + 1) * 0.01
    # internal silences inside the speech span
    span = db[loud[0]: loud[-1] + 1] <= SIL_DB
    pauses, run = [], 0
    for q in span:
        if q:
            run += 1
        else:
            if run:
                pauses.append(run * 0.01)
            run = 0
    speech = (loud[-1] + 1 - loud[0]) * 0.01
    n_words = len(norm_words(text))
    last_t1 = max((w["t1"] for w in words), default=0.0)
    speech_end = (loud[-1] + 1) * 0.01
    return {
        "seconds": round(len(a) / sr, 3), "sr": sr,
        "peak_dbfs": round(20 * np.log10(np.abs(a).max() + 1e-12), 2),
        "clipped_samples": int((np.abs(raw.astype(np.int32)) >= 32767).sum()),
        "lead_s": round(lead, 3), "tail_s": round(tail, 3),
        "max_pause_s": round(max(pauses, default=0.0), 2),
        "long_pauses": [round(p, 2) for p in pauses if p > LONG_PAUSE],
        "speech_s": round(speech, 2), "wpm": round(n_words / speech * 60, 1),
        # speech continuing well past the last aligned word = garbled/extra tail
        "tail_after_last_word_s": round(speech_end - last_t1, 2),
        "rms_dbfs": round(20 * np.log10(np.sqrt((a**2).mean()) + 1e-12), 2),
    }


# ------------------------------------------------------------------ transcripts
def transcribe(wav: Path, prompt: str | None = None) -> str:
    return tts.transcribe(wav, prompt=prompt)


def key_term_check(beat: str, heard: str) -> dict:
    h = heard.lower()
    return {k: bool(re.search(p, h)) for k, p in KEY_TERMS.get(beat, {}).items()}


def qa_beat(entry: dict) -> dict:
    wav = HERE / entry["file"]
    sig = signal_report(wav, entry["text"], entry["words"])
    plain = transcribe(wav)
    prompted = transcribe(wav, NAMES_PROMPT)
    w_plain, e_plain = wer(entry["text"], plain)
    w_prompt, e_prompt = wer(entry["text"], prompted)
    terms_plain = key_term_check(entry["beat"], plain)
    terms_prompt = key_term_check(entry["beat"], prompted)
    issues = []
    if min(w_plain, w_prompt) > 0.08:
        issues.append(f"WER {min(w_plain, w_prompt):.1%}")
    bad_terms = [k for k in terms_plain if not (terms_plain[k] or terms_prompt[k])]
    if bad_terms:
        issues.append("key terms not heard: " + ", ".join(bad_terms))
    if sig["clipped_samples"] or sig["peak_dbfs"] > -1.0:
        issues.append("clipping")
    if sig["long_pauses"]:
        issues.append(f"long pauses {sig['long_pauses']}")
    if abs(sig["lead_s"] - LEAD) > 0.05 or abs(sig["tail_s"] - TAIL) > 0.05:
        issues.append(f"edge silence lead {sig['lead_s']} tail {sig['tail_s']}")
    if not (WPM_RANGE[0] <= sig["wpm"] <= WPM_RANGE[1]):
        issues.append(f"rate {sig['wpm']} wpm")
    if sig["tail_after_last_word_s"] > 0.6:
        issues.append(f"audio {sig['tail_after_last_word_s']}s past last word")
    return {"beat": entry["beat"], **sig, "wer_plain": round(w_plain, 3),
            "wer_prompted": round(w_prompt, 3), "errors_plain": e_plain,
            "errors_prompted": e_prompt, "heard_plain": plain, "heard_prompted": prompted,
            "terms_plain": terms_plain, "terms_prompted": terms_prompt, "issues": issues}


# ------------------------------------------------------------------ build / pad
def load_overrides() -> dict:
    if not OVR.exists():
        return {}
    return {k: v for k, v in json.loads(OVR.read_text()).items() if not k.startswith("_")}


def repad(wav: Path, words: list[dict], lead: float = LEAD, tail: float = TAIL) -> tuple[float, list[dict]]:
    """Trim edge silence (same -45 dB rule as tts.py) and pad to lead/tail; shift word times."""
    a, sr = sf.read(str(wav), dtype="float32")
    s, e = tts._trim_bounds(a, SIL_DB)          # keeps 10 ms margin each side
    core = a[s:e]
    shift = lead - s / sr
    out = np.concatenate([np.zeros(int(round(lead * sr)), np.float32), core,
                          np.zeros(int(round(tail * sr)), np.float32)])
    sf.write(str(wav), out, sr, subtype="PCM_16")
    # Kokoro's last token end includes its own trailing pause; clamp to the audible end
    # so b.at(..., end=True) never points past the speech (or past the file).
    end = round(lead + len(core) / sr, 3)
    new_words = [{"w": w["w"], "t0": round(min(end, max(0.0, w["t0"] + shift)), 3),
                  "t1": round(min(end, max(0.0, w["t1"] + shift)), 3)} for w in words]
    return round(len(out) / sr, 3), new_words


def _restore_word_text(words: list[dict], text: str) -> list[dict]:
    """Respellings change Kokoro's token text; map tokens back to the storyboard words
    when the counts line up, so NarratedScene's b.at('phrase') keeps working."""
    ref = [t for t in re.findall(r"[\w'’-]+", text) if re.search(r"\w", t)]
    if len(ref) == len(words):
        return [dict(w, w=r) for w, r in zip(words, ref)]
    return words


def build(beats: list[str]) -> None:
    sb_beats = {b["beat"]: b["text"] for b in tts.chapter_beats(CH)}
    manifest = json.loads(MAN.read_text())
    idx = {e["beat"]: i for i, e in enumerate(manifest)}
    ovr = load_overrides()
    lex = tts.load_lexicon()
    voice, speed = tts.DEFAULT_VOICE, tts.voice_speed(tts.DEFAULT_VOICE)
    for bid in beats:
        text = sb_beats[bid]
        src = ovr.get(bid, {}).get("spoken", text)
        wav = HERE / f"{bid}.wav"
        r = tts.synthesize(src, wav, voice=voice, speed=speed, lexicon=lex)
        secs, words = repad(wav, r.words)
        if src != text:
            words = _restore_word_text(words, text)
        entry = {"beat": bid, "file": wav.name, "seconds": secs, "text": text,
                 "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
                 "words": words, "key": tts._cache_key(text, voice, speed, tts.apply_lexicon(text, lex))}
        if bid in idx:
            manifest[idx[bid]] = entry
        else:
            manifest.append(entry)
        print(f"  {CH}/{bid}: {secs:.2f}s  spoken={r.spoken_text!r}")
    order = [b for b in sb_beats]
    manifest.sort(key=lambda e: order.index(e["beat"]))
    MAN.write_text(json.dumps(manifest, indent=1))


def pad_all() -> None:
    manifest = json.loads(MAN.read_text())
    for e in manifest:
        e["seconds"], e["words"] = repad(HERE / e["file"], e["words"])
        print(f"  {e['beat']}: {e['seconds']:.2f}s")
    MAN.write_text(json.dumps(manifest, indent=1))


def try_spoken(bid: str, spoken: str) -> None:
    text = {b["beat"]: b["text"] for b in tts.chapter_beats(CH)}[bid]
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / f"{bid}.wav"
        r = tts.synthesize(spoken, wav)
        repad(wav, r.words)
        e = {"beat": bid, "file": str(wav), "text": text, "words": r.words}
        res = qa_beat_path(e, wav)
        print(json.dumps({"spoken_text": r.spoken_text, **res}, indent=1, default=float))


def qa_beat_path(entry: dict, wav: Path) -> dict:
    global HERE
    old = HERE
    try:
        HERE = wav.parent
        return qa_beat(dict(entry, file=wav.name))
    finally:
        HERE = old


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "qa"
    if cmd == "build":
        build(argv[1:] or [b["beat"] for b in tts.chapter_beats(CH)])
    elif cmd == "pad":
        pad_all()
    elif cmd == "try":
        try_spoken(argv[1], argv[2])
    elif cmd == "qa":
        manifest = json.loads(MAN.read_text())
        only = set(argv[1:])
        rows = [qa_beat(e) for e in manifest if not only or e["beat"] in only]
        (HERE / "qa_report.json").write_text(json.dumps(rows, indent=1, default=float))
        for r in rows:
            print(f"{r['beat']}: {r['seconds']:6.2f}s wer {r['wer_plain']:.3f}/{r['wer_prompted']:.3f} "
                  f"wpm {r['wpm']} peak {r['peak_dbfs']} lead {r['lead_s']} tail {r['tail_s']} "
                  f"maxpause {r['max_pause_s']} past_last {r['tail_after_last_word_s']} "
                  f"issues={r['issues']}")
            print(f"     plain:    {r['heard_plain']}")
            print(f"     prompted: {r['heard_prompted']}")
            if r["errors_plain"] or r["errors_prompted"]:
                print(f"     errs: {r['errors_plain']} | {r['errors_prompted']}")
        total = sum(r["seconds"] for r in rows)
        print(f"total {total:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
