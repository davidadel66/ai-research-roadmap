#!/usr/bin/env python
"""Chapter-local narration driver + QA for ch08 ("The weird side effect").

Run from VD:
    uv run python audio/ch08/make_ch08_audio.py synth [--beats b02,b03] [--force]
    uv run python audio/ch08/make_ch08_audio.py qa    [--beats b02]

synth: storyboard beats -> audio/ch08/<beat>.wav + manifest.json (same schema tts.py
       writes and NarratedScene reads). If audio/ch08/overrides.json has an entry for a
       beat, its "spoken" text is sent to Kokoro verbatim (lexicon NOT re-applied) and the
       word timestamps are mapped onto the tokens tts.py emits for the unmodified text, so b.at("...") still
       works with the narration as written. Clips get LEAD/TAIL = 0.15 s of silence.
qa:    16 kHz mono -> whisper-cli; WER vs narration (case, punctuation, hyphens, digits
       vs number words, known compounds normalised), clipping, lead/tail silence,
       internal silences, speaking rate, tail integrity. Writes audio/ch08/qa.json.

Uses only tts.py's public functions; never edits tts.py, lexicon.json or storyboard.json.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # VD/audio/ch08
VD = HERE.parents[1]
sys.path.insert(0, str(VD))
import tts  # noqa: E402

CHAPTER = "ch08"
LEAD = 0.15
TAIL = 0.15
OVERRIDES = HERE / "overrides.json"
MANIFEST = HERE / "manifest.json"
QA_PATH = HERE / "qa.json"

# ------------------------------------------------------------------ helpers


def load_overrides() -> dict:
    if not OVERRIDES.exists():
        return {}
    data = json.loads(OVERRIDES.read_text())
    return {k: (v if isinstance(v, dict) else {"spoken": v})
            for k, v in data.items() if not k.startswith("_")}


def _nw(s: str) -> str:
    """Same normalisation as common._norm_word (what Beat.at compares)."""
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def remap_words(target: str, words: list[dict]) -> list[dict]:
    """Map Kokoro word timestamps of an override onto the tokens tts.py would emit for
    `target` (the lexicon-applied narration), so override beats expose the same word
    list as normal beats (e.g. 'thirty-one' stays one token, 'batch' 'mates' two)."""
    target = re.sub(r"\[([^\]]+)\]\(/[^)]*/\)", r"\1", target)   # [term](/ipa/) -> term
    ref = [t for t in (re.sub(r"^[^\w]+|[^\w]+$", "", s) for s in target.split()) if _nw(t)]
    hyp = [w for w in words if _nw(w["w"])]
    a, b = [_nw(w) for w in ref], [_nw(w["w"]) for w in hyp]
    out: list[dict] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out.append({"w": ref[i1 + k], **_ts(hyp[j1 + k])})
        elif i2 - i1 == j2 - j1:    # same-length replacement: one-to-one
            for k in range(i2 - i1):
                out.append({"w": ref[i1 + k], **_ts(hyp[j1 + k])})
        elif i2 > i1 and j2 > j1:   # replaced span: spread its time over the target words
            t0, t1 = hyp[j1]["t0"], hyp[j2 - 1]["t1"]
            n = i2 - i1
            for k in range(n):
                out.append({"w": ref[i1 + k],
                            "t0": round(t0 + (t1 - t0) * k / n, 3),
                            "t1": round(t0 + (t1 - t0) * (k + 1) / n, 3)})
        # pure insertions/deletions are dropped (no reliable timestamp)
    return out


def _ts(w: dict) -> dict:
    return {"t0": w["t0"], "t1": w["t1"]}


def clamp_words(wav: Path, words: list[dict]) -> list[dict]:
    """Kokoro's last-word end includes the utterance-final pause that was trimmed away,
    so with a 0.15 s tail t1 can land past the end of the file. Clamp every timestamp
    to the end of audible speech (b.at(word, end=True) then stays inside the beat)."""
    import soundfile as sf

    a, sr = sf.read(str(wav), dtype="float32")
    _, e = tts._trim_bounds(a)
    end = round(e / sr, 3)
    return [dict(w, t0=float(min(w["t0"], end)), t1=float(min(w["t1"], end))) for w in words]


# ------------------------------------------------------------------ synth


def synth(beats_only: set | None, force: bool) -> list[dict]:
    beats = tts.chapter_beats(CHAPTER)
    ov = load_overrides()
    old = {}
    if MANIFEST.exists():
        old = {e["beat"]: e for e in json.loads(MANIFEST.read_text())}
    lex = tts.load_lexicon()
    voice = tts.DEFAULT_VOICE
    speed = tts.voice_speed(voice, tts.DEFAULT_SPEED)
    manifest = []
    for b in beats:
        text = b["text"]
        default_spoken = tts.apply_lexicon(text, lex)
        # Same key tts.py would compute for this storyboard text + voice + speed, so a
        # later `tts.py chapter ch08` treats these QA'd takes as cached instead of
        # clobbering the chapter overrides.
        key = tts._cache_key(text, voice, speed, default_spoken)
        o = ov.get(b["beat"])
        spoken_in = o["spoken"] if o else default_spoken
        prev = old.get(b["beat"])
        wav = HERE / f"{b['beat']}.wav"
        redo = force or beats_only is None or b["beat"] in beats_only
        if prev and wav.exists() and not redo and prev.get("spoken_text") == spoken_in \
                and prev.get("key") == key:
            manifest.append(prev)
            print(f"  {b['beat']}: kept ({prev['seconds']:.2f}s)")
            continue
        if not redo and prev and wav.exists():
            manifest.append(prev)
            print(f"  {b['beat']}: kept (stale?) ({prev['seconds']:.2f}s)")
            continue
        r = tts.synthesize(spoken_in, wav, voice=voice, speed=speed, lexicon=False,
                           lead=LEAD, tail=TAIL)
        words = clamp_words(wav, remap_words(default_spoken, r.words) if o else r.words)
        manifest.append({"beat": b["beat"], "file": wav.name, "seconds": r.seconds,
                         "text": text, "spoken_text": r.spoken_text, "voice": voice,
                         "speed": speed, "words": words, "key": key})
        print(f"  {b['beat']}: {r.seconds:.2f}s{'  [override]' if o else ''}")
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"{CHAPTER}: {len(manifest)} beats, {sum(e['seconds'] for e in manifest):.1f}s")
    return manifest


# ------------------------------------------------------------------ QA

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen " \
       "fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + int_words(n % 100))
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            rest = n % div
            return int_words(n // div) + " " + name + ("" if rest == 0 else " " + int_words(rest))
    return str(n)


def num_to_words(m: re.Match) -> str:
    s = m.group(0).replace(",", "")
    if "." in s:
        a, b = s.split(".", 1)
        return (int_words(int(a)) if a else "") + " point " + " ".join(ONES[int(d)] for d in b)
    return int_words(int(s))


# spelling-only equivalences (both sides), not pronunciation fixes
EQUIV = [
    (r"\bbatch\s+mates?\b", lambda m: "batchmates" if m.group(0).endswith("s") else "batchmate"),
    (r"\bbatchnorm\b", "batch norm"),
    (r"\bnormaliz", "normaliz"),
    (r"\bnormalis", "normaliz"),
    (r"\bregularis", "regulariz"),
    (r"\bmemoris", "memoriz"),
    (r"\babe\b", "a b e"),
    (r"\bel\b", "l"),
]


def norm_words(s: str) -> list[str]:
    s = s.replace("’", "'").replace("%", " percent ")
    s = re.sub(r"\d[\d,]*(?:\.\d+)?", num_to_words, s)
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    for pat, rep in EQUIV:
        s = re.sub(pat, rep, s)
    return [w.strip("'") for w in s.split() if w.strip("'")]


def wer_words(r: list[str], h: list[str]) -> tuple[float, list]:
    sm = difflib.SequenceMatcher(None, r, h, autojunk=False)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    diffs = [(t, " ".join(r[i1:i2]), " ".join(h[j1:j2]))
             for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    return d[len(r), len(h)] / max(1, len(r)), diffs


def audio_checks(wav: Path, n_words: int, words: list[dict]) -> dict:
    import soundfile as sf

    a, sr = sf.read(str(wav), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    dur = len(a) / sr
    win = int(0.01 * sr)
    n = len(a) // win
    rms = np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-12)
    loud = db > -40.0
    idx = np.where(loud)[0]
    lead = idx[0] * 0.01 if idx.size else dur
    trail = dur - (idx[-1] + 1) * 0.01 if idx.size else dur
    # internal silent runs
    gaps, run = [], 0
    for k in range(idx[0], idx[-1] + 1) if idx.size else []:
        if not loud[k]:
            run += 1
        else:
            if run:
                gaps.append(run * 0.01)
            run = 0
    speech = (idx[-1] + 1 - idx[0]) * 0.01 if idx.size else 0.0
    peak = float(np.abs(a).max())
    clipped = int((np.abs(a) >= 32700 / 32768).sum())
    last_t1 = max((w["t1"] for w in words), default=0.0)
    after_last = (idx[-1] + 1) * 0.01 - last_t1 if idx.size else 0.0
    return {
        "seconds": round(dur, 3), "lead_s": round(lead, 3), "trail_s": round(trail, 3),
        "speech_s": round(speech, 3), "wpm": round(n_words / speech * 60, 1) if speech else 0,
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2), "clipped_samples": clipped,
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a**2).mean()) + 1e-12)), 2),
        "longest_internal_silence_s": round(max(gaps, default=0.0), 2),
        "internal_silences_over_0p6s": [round(g, 2) for g in gaps if g > 0.6],
        "audio_after_last_word_s": round(after_last, 3),
    }


def prompt_for(text: str) -> str | None:
    lex = tts.load_lexicon()
    for term, e in lex.items():
        if isinstance(e, dict) and e.get("prompt") and re.search(rf"\b{re.escape(term)}\b", text, re.I):
            return e["prompt"]
    return None


def qa(beats_only: set | None) -> list[dict]:
    man = json.loads(MANIFEST.read_text())
    old = {}
    if QA_PATH.exists():
        old = {e["beat"]: e for e in json.loads(QA_PATH.read_text())}
    report = []
    for e in man:
        if beats_only and e["beat"] not in beats_only:
            if e["beat"] in old:
                report.append(old[e["beat"]])
            continue
        wav = HERE / e["file"]
        ref = norm_words(e["text"])
        hyp_txt = tts.transcribe(wav)
        w, diffs = wer_words(ref, norm_words(hyp_txt))
        row = {"beat": e["beat"], "text": e["text"], "spoken_text": e["spoken_text"],
               "whisper": hyp_txt, "wer": round(w, 4), "diffs": diffs,
               "wer_tts_py": round(tts.wer(e["text"], hyp_txt), 4)}
        p = prompt_for(e["text"])
        if p:
            hp = tts.transcribe(wav, prompt=p)
            wp, dp = wer_words(ref, norm_words(hp))
            row.update(whisper_prompted=hp, wer_prompted=round(wp, 4), diffs_prompted=dp)
        row.update(audio_checks(wav, len(ref), e["words"]))
        # tail integrity: the last 3 narration words are the last 3 words whisper heard
        hyp = norm_words(hyp_txt)
        row["tail_ok"] = hyp[-3:] == ref[-3:]
        flags = []
        if min(row["wer"], row.get("wer_prompted", 9)) > 0.08:
            flags.append("WER>8%")
        if row["clipped_samples"]:
            flags.append("clipping")
        if row["longest_internal_silence_s"] > 0.8:
            flags.append("internal silence > 0.8 s")
        if not (0.08 <= row["lead_s"] <= 0.25 and 0.08 <= row["trail_s"] <= 0.25):
            flags.append("lead/trail silence")
        if not (130 <= row["wpm"] <= 190):
            flags.append("speaking rate")
        if not row["tail_ok"] or row["audio_after_last_word_s"] > 0.45:
            flags.append("tail")
        row["flags"] = flags
        report.append(row)
        print(f"{e['beat']}: WER {row['wer']:.3f}"
              + (f" (prompted {row['wer_prompted']:.3f})" if p else "")
              + f"  {row['seconds']:.2f}s  {row['wpm']} wpm  lead {row['lead_s']} trail "
              f"{row['trail_s']}  peak {row['peak_dbfs']} dBFS  maxgap "
              f"{row['longest_internal_silence_s']}s  after-last {row['audio_after_last_word_s']}"
              f"  flags {flags}")
        print(f"   ref: {e['text']}")
        print(f"   hyp: {hyp_txt}")
        if diffs:
            print(f"   diffs: {diffs}")
        if p:
            print(f"   hyp(prompted): {row['whisper_prompted']}  diffs {row['diffs_prompted']}")
    report.sort(key=lambda r: r["beat"])
    QA_PATH.write_text(json.dumps(report, indent=1))
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "qa", "all"])
    ap.add_argument("--beats", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    only = {b.strip() for b in a.beats.split(",") if b.strip()} or None
    if a.cmd in ("synth", "all"):
        synth(only, a.force)
    if a.cmd in ("qa", "all"):
        qa(only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
