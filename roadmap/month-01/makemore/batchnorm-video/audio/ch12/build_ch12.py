#!/usr/bin/env python
"""Chapter 12 ("Why it really works") narration: synthesis + QA, chapter-local overrides.

Run from VD:
    uv run python audio/ch12/build_ch12.py all                  # synth every beat, then QA
    uv run python audio/ch12/build_ch12.py synth --beats b04    # redo only some beats
    uv run python audio/ch12/build_ch12.py qa                   # QA the existing wavs

synth: storyboard beats -> audio/ch12/<beat>.wav + manifest.json, in the schema tts.py
       writes and NarratedScene reads: a JSON list, in beat order, of
       {beat, file (relative), seconds, text, spoken_text, voice, speed, words, key}.
       Default voice and per-voice speed from tts.py. Clips get 0.15 s of lead and tail
       silence. `key` is the key `tts.py chapter ch12` would compute for the storyboard
       text, so a later tts.py run treats these QA'd takes as cached.
       overrides.json (same dir): beat -> {"spoken": ...}, sent to Kokoro verbatim
       (lexicon NOT re-applied, so it must already contain any respellings / misaki
       inline phonemes). Word timestamps are mapped back onto the storyboard words, so
       b.at("...") works with the narration as written.
qa:    16 kHz mono -> whisper-cli (unprompted, plus a name prompt for proper names);
       WER vs the narration (case, punctuation, hyphens, contractions, digits vs number
       words normalised); clipping, lead/tail silence, longest internal silence, speaking
       rate, tail integrity. Writes audio/ch12/qa.json.

Uses tts.py's functions read-only; never edits tts.py, lexicon.json or storyboard.json.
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

HERE = Path(__file__).resolve().parent          # VD/audio/ch12
VD = HERE.parents[1]
sys.path.insert(0, str(VD))
import tts  # noqa: E402

CHAPTER = "ch12"
LEAD = 0.15
TAIL = 0.15
OVERRIDES = HERE / "overrides.json"
MANIFEST = HERE / "manifest.json"
QA_PATH = HERE / "qa.json"
NAME_PROMPT = "Santurkar, Tsipras, Ilyas, Madry, batch norm, internal covariate shift."

# ------------------------------------------------------------------ synth helpers


def load_overrides() -> dict:
    if not OVERRIDES.exists():
        return {}
    data = json.loads(OVERRIDES.read_text())
    return {k: (v if isinstance(v, dict) else {"spoken": v})
            for k, v in data.items() if not k.startswith("_")}


def _nw(s: str) -> str:
    return re.sub(r"[^a-z0-9']", "", s.lower().replace("’", "'"))


def _ts(w: dict) -> dict:
    return {"t0": w["t0"], "t1": w["t1"]}


def remap_words(narration: str, words: list[dict]) -> list[dict]:
    """Map Kokoro word timestamps (of the respelled text) back onto the narration's words."""
    ref = [w for w in re.split(r"[\s\-]+", narration) if _nw(w)]
    hyp = [w for w in words if _nw(w["w"])]
    a, b = [_nw(w) for w in ref], [_nw(w["w"]) for w in hyp]
    out: list[dict] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out.append({"w": re.sub(r"[^\w']", "", ref[i1 + k]), **_ts(hyp[j1 + k])})
        elif i2 > i1 and j2 > j1:   # replaced span: spread its time over the original words
            t0, t1 = hyp[j1]["t0"], hyp[j2 - 1]["t1"]
            n = i2 - i1
            for k in range(n):
                out.append({"w": re.sub(r"[^\w']", "", ref[i1 + k]),
                            "t0": round(t0 + (t1 - t0) * k / n, 3),
                            "t1": round(t0 + (t1 - t0) * (k + 1) / n, 3)})
    return out


def clamp_words(wav: Path, words: list[dict]) -> list[dict]:
    """Kokoro's last-word end includes the trimmed utterance-final pause, so with a
    0.15 s tail t1 can land past the end of the file. Clamp to the end of speech."""
    import soundfile as sf

    a, sr = sf.read(str(wav), dtype="float32")
    _, e = tts._trim_bounds(a)
    end = round(e / sr, 3)
    return [dict(w, t0=float(min(w["t0"], end)), t1=float(min(w["t1"], end))) for w in words]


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
        if "[NUM" in text:
            raise SystemExit(f"{b['beat']}: unresolved [NUM: ...] placeholder")
        default_spoken = tts.apply_lexicon(text, lex)
        key = tts._cache_key(text, voice, speed, default_spoken)
        o = ov.get(b["beat"])
        spoken_in = o["spoken"] if o else default_spoken
        prev = old.get(b["beat"])
        wav = HERE / f"{b['beat']}.wav"
        redo = force or beats_only is None or b["beat"] in beats_only
        if not redo and prev and wav.exists():
            manifest.append(prev)
            print(f"  {b['beat']}: kept ({prev['seconds']:.2f}s)")
            continue
        r = tts.synthesize(spoken_in, wav, voice=voice, speed=speed, lexicon=False,
                           lead=LEAD, tail=TAIL)
        words = clamp_words(wav, remap_words(text, r.words) if o else r.words)
        manifest.append({"beat": b["beat"], "file": wav.name, "seconds": r.seconds,
                         "text": text, "spoken_text": r.spoken_text, "voice": voice,
                         "speed": speed, "words": words, "key": key})
        print(f"  {b['beat']}: {r.seconds:.2f}s{'  [override]' if o else ''}")
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"{CHAPTER}: {len(manifest)} beats, {sum(e['seconds'] for e in manifest):.2f}s")
    return manifest


# ------------------------------------------------------------------ WER normalisation

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen " \
       "fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if 1100 <= n < 2000 or 2010 <= n < 2100:   # years: 2018 -> twenty eighteen
        hi, lo = divmod(n, 100)
        return int_words(hi) + " " + (int_words(lo) if lo >= 10 else
                                      ("hundred" if lo == 0 else "oh " + ONES[lo]))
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
    return " " + int_words(int(s)) + " "


CONTRACTIONS = {"here's": "here is", "it's": "it is", "didn't": "did not",
                "that's": "that is", "doesn't": "does not", "don't": "do not",
                "isn't": "is not", "what's": "what is", "there's": "there is",
                "paper's": "paper s"}

# spelling-only equivalences (applied to both sides), not pronunciation fixes
EQUIV = [
    (r"\bbatch ?norms?\b", "batchnorm"),
    (r"\bnormalis", "normaliz"),
    (r"\bregularis", "regulariz"),
    (r"\binitialis", "initializ"),
]


def norm_words(s: str) -> list[str]:
    s = s.replace("’", "'").replace("‘", "'").replace("%", " percent ")
    s = re.sub(r"\d[\d,]*(?:\.\d+)?", num_to_words, s)
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    words = [w.strip("'") for w in s.split() if w.strip("'")]
    s = " ".join(CONTRACTIONS.get(w, w) for w in words)
    for pat, rep in EQUIV:
        s = re.sub(pat, rep, s)
    return s.split()


def wer_words(r: list[str], h: list[str]) -> tuple[float, list]:
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    sm = difflib.SequenceMatcher(None, r, h, autojunk=False)
    diffs = [(t, " ".join(r[i1:i2]), " ".join(h[j1:j2]))
             for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    return d[len(r), len(h)] / max(1, len(r)), diffs


# ------------------------------------------------------------------ whisper + signal


def whisper(wav: Path, prompt: str | None = None) -> tuple[str, float]:
    """(transcript, end time of the last recognised word in s) via whisper-cli JSON."""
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
    end = 0.0
    for s in data["transcription"]:
        for t in s.get("tokens", []):
            if t["text"].startswith("[_") or not re.search(r"\w", t["text"]):
                continue
            end = max(end, t["offsets"]["to"] / 1000)
    return text, end


def audio_checks(wav: Path, n_words: int, words: list[dict]) -> dict:
    import soundfile as sf

    a, sr = sf.read(str(wav), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    dur = len(a) / sr
    win = int(0.01 * sr)
    n = len(a) // win
    db = 20 * np.log10(np.sqrt((a[: n * win].reshape(n, win) ** 2).mean(axis=1) + 1e-12))
    loud = db > -40.0
    idx = np.where(loud)[0]
    lead = idx[0] * 0.01 if idx.size else dur
    speech_end = (idx[-1] + 1) * 0.01 if idx.size else dur
    trail = dur - speech_end
    gaps, run = [], 0
    for k in (range(idx[0], idx[-1] + 1) if idx.size else []):
        if not loud[k]:
            run += 1
        else:
            if run:
                gaps.append(run * 0.01)
            run = 0
    speech = speech_end - lead
    peak = float(np.abs(a).max())
    last_t1 = max((w["t1"] for w in words), default=0.0)
    return {
        "seconds": round(dur, 3), "lead_s": round(lead, 3), "tail_s": round(trail, 3),
        "speech_s": round(speech, 3), "wpm": round(n_words / speech * 60, 1) if speech else 0,
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "clipped_samples": int((np.abs(a) >= 32700 / 32768).sum()),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a ** 2).mean()) + 1e-12)), 2),
        "longest_internal_silence_s": round(max(gaps, default=0.0), 2),
        "internal_silences_over_0p6s": [round(g, 2) for g in gaps if g > 0.6],
        "speech_end_s": round(speech_end, 3),
        "kokoro_last_word_t1": round(last_t1, 3),
    }


def qa(beats_only: set | None) -> list[dict]:
    man = json.loads(MANIFEST.read_text())
    ov = load_overrides()
    old = {}
    if QA_PATH.exists():
        old = {e["beat"]: e for e in json.loads(QA_PATH.read_text())}
    report = []
    for e in man:
        if beats_only and e["beat"] not in beats_only and e["beat"] in old:
            report.append(old[e["beat"]])
            continue
        wav = HERE / e["file"]
        ref = norm_words(e["text"])
        heard, w_end = whisper(wav)
        w, diffs = wer_words(ref, norm_words(heard))
        row = {"beat": e["beat"], "text": e["text"], "spoken_text": e["spoken_text"],
               "override": e["beat"] in ov, "whisper": heard, "wer": round(w, 4),
               "diffs": diffs}
        if w > 0:  # whisper may not know proper names: retry with a name prompt
            hp, _ = whisper(wav, NAME_PROMPT)
            wp, dp = wer_words(ref, norm_words(hp))
            row.update(whisper_prompted=hp, wer_prompted=round(wp, 4), diffs_prompted=dp)
        row.update(audio_checks(wav, len(ref), e["words"]))
        row["whisper_last_word_end_s"] = round(w_end, 2)
        row["after_last_word_s"] = round(row["speech_end_s"] - w_end, 2)
        hyp = norm_words(heard)
        row["tail_ok"] = hyp[-3:] == ref[-3:]
        best = min(row["wer"], row.get("wer_prompted", 9))
        flags = []
        if best > 0.08:
            flags.append(f"WER {best:.1%}")
        if row["clipped_samples"] or row["peak_dbfs"] > -1.0:
            flags.append("clipping")
        if row["longest_internal_silence_s"] > 0.9:  # sentence breaks run 0.6-0.85 s
            flags.append(f"internal silence {row['longest_internal_silence_s']} s")
        if not (0.08 <= row["lead_s"] <= 0.25 and 0.08 <= row["tail_s"] <= 0.25):
            flags.append("lead/tail silence")
        if not (130 <= row["wpm"] <= 190):
            flags.append(f"rate {row['wpm']} wpm")
        if not row["tail_ok"] or row["after_last_word_s"] > 0.6:
            flags.append("tail")
        row["flags"] = flags
        report.append(row)
        print(f"[{'OK ' if not flags else 'BAD'}] {e['beat']}: WER {row['wer']:.3f}"
              + (f" (prompted {row['wer_prompted']:.3f})" if "wer_prompted" in row else "")
              + f"  {row['seconds']:.2f}s  {row['wpm']} wpm  lead {row['lead_s']} tail "
              f"{row['tail_s']}  peak {row['peak_dbfs']}  maxgap "
              f"{row['longest_internal_silence_s']}s  after-last {row['after_last_word_s']}"
              f"  {flags}")
        print(f"   ref: {e['text']}")
        print(f"   hyp: {heard}")
        if diffs:
            print(f"   diffs: {diffs}")
        if "wer_prompted" in row:
            print(f"   hyp(prompted): {row['whisper_prompted']}  diffs {row['diffs_prompted']}")
    report.sort(key=lambda r: r["beat"])
    QA_PATH.write_text(json.dumps(report, indent=1, ensure_ascii=False))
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
