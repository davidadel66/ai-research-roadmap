#!/usr/bin/env python
"""Chapter 6 narration: overrides, padding and QA (chapter-local; tts.py is not edited).

Run from VD:
    uv run python tools/ch06_audio.py build        # tts.py chapter ch06, apply overrides, pad, QA
    uv run python tools/ch06_audio.py qa           # QA only -> audio/ch06/qa.json
    uv run python tools/ch06_audio.py regen b03    # re-synthesise one beat from overrides.json

overrides.json (audio/ch06/overrides.json):
    {"b03": {"spoken": "<text fed to synthesize(); lexicon still applied>",
             "speed": 0.85 (optional; default = the manifest's speed), "note": "..."}}
Use misaki inline phonemes `[word](/ipa/)` in "spoken" where possible: they keep the
original word in the word timestamps, so Beat.at("word") still works.

Padding: every beat is re-cut to PAD seconds of silence before and after speech
(tts.py writes 0.08 s / 0.40 s). Word timestamps are shifted to match.
Loudness: every beat is then normalised to LUFS_TARGET integrated loudness with a
TP_TARGET true-peak ceiling (ffmpeg loudnorm, two-pass). tts.py's RMS gain is capped by
the peak ceiling, which left peaky beats ~3 dB quieter than the rest. The sample count
is kept exactly, so word timestamps stay valid.
The manifest keeps tts.py's own cache key for each beat, so a later `tts.py chapter ch06`
or `tts.py all` keeps the override audio instead of overwriting it. If the storyboard
text changes, the key changes, tts.py re-synthesises the beat and this script then
re-applies the matching override (an override for older text is reported as stale).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

VD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VD))
import tts  # noqa: E402

CH = "ch06"
OUT = tts.AUDIO_DIR / CH
MAN = OUT / "manifest.json"
OVR = OUT / "overrides.json"
QA = OUT / "qa.json"
SR = tts.SAMPLE_RATE
PAD = 0.15                 # target lead / tail silence (s)
SIL_DB = -45.0             # silence threshold (same as tts._trim_bounds)
LONG_PAUSE = 0.85          # internal silence longer than this is flagged (s)
WER_MAX = 0.08
SYL_RATE_RANGE = (3.2, 4.6)   # syllables/s of speech; wpm is reported but depends on word length
LUFS_TARGET = -20.0        # integrated loudness per beat (EBU R128)
TP_TARGET = -1.5           # true-peak ceiling (dBTP)
LUFS_TOL = 1.0             # QA: flag a beat more than this far from LUFS_TARGET
# key terms in this chapter -> regex that whisper's transcript must contain
KEY_TERMS = {
    "gamma": r"\bgamma", "beta": r"\bbeta\b|\bbayta\b", "tanh": r"\btanh\b|\btanch\b|\btan[ -]h\b",
    "PyTorch": r"py ?torch", "affine": r"\baffine\b", "logits": r"\blogits\b",
    "softmax": r"soft ?max", "batch norm": r"batch ?norm", "normalization": r"normali[sz]ation",
    "twenty-seven": r"twenty[ -]seven|\b27\b", "natural log": r"natural log",
}

# ------------------------------------------------------------------ text normalisation
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen " \
       "fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + int_words(rest))
    if n < 1_000_000:
        rest = n % 1000
        return int_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + int_words(rest))
    return str(n)


def num_words(tok: str) -> str:
    tok = tok.replace(",", "")
    if "." in tok:
        a, b = tok.split(".", 1)
        return (int_words(int(a or 0)) + " point " + " ".join(ONES[int(d)] for d in b if d.isdigit()))
    return int_words(int(tok))


def normalise(s: str) -> str:
    """Lowercase words; digits -> words; lexicon respellings on both sides; fold variants."""
    s = s.replace("’", "'").replace("‘", "'").replace("%", " percent")
    s = re.sub(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])", lambda m: " " + num_words(m.group(1)) + " ", s)
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)
    s = tts.apply_lexicon(s, engine="plain")
    s = s.lower().replace("-", " ")
    s = re.sub(r"\btan h\b", "tanch", s)
    s = re.sub(r"\btanh\b", "tanch", s)
    return " ".join(re.findall(r"[a-z0-9']+", s))


def wer_detail(ref: str, hyp: str) -> tuple[float, list[str]]:
    r, h = normalise(ref).split(), normalise(hyp).split()
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    # backtrace for a readable diff
    i, j, ops = len(r), len(h), []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            if r[i - 1] != h[j - 1]:
                ops.append(f"{r[i-1]}->{h[j-1]}")
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(f"-{r[i-1]}")
            i -= 1
        else:
            ops.append(f"+{h[j-1]}")
            j -= 1
    return d[len(r), len(h)] / max(1, len(r)), ops[::-1]


# ------------------------------------------------------------------ audio analysis

def frame_db(a: np.ndarray, win: float = 0.01) -> np.ndarray:
    w = int(win * SR)
    n = len(a) // w
    fr = a[: n * w].reshape(n, w)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-12)


def speech_bounds(a: np.ndarray) -> tuple[float, float]:
    db = frame_db(a)
    loud = np.where(db > SIL_DB)[0]
    if loud.size == 0:
        return 0.0, len(a) / SR
    return loud[0] * 0.01, (loud[-1] + 1) * 0.01


def pauses(a: np.ndarray, s: float, e: float) -> list[tuple[float, float]]:
    db = frame_db(a)
    i0, i1 = int(round(s / 0.01)), int(round(e / 0.01))
    quiet = db[i0:i1] < SIL_DB
    out, start = [], None
    for k, q in enumerate(quiet):
        if q and start is None:
            start = k
        elif not q and start is not None:
            out.append(((i0 + start) * 0.01, (k - start) * 0.01))
            start = None
    return out


def analyse(entry: dict) -> dict:
    wav = OUT / entry["file"]
    a, sr = sf.read(str(wav), dtype="float32")
    assert sr == SR and a.ndim == 1, (sr, a.shape)
    dur = len(a) / SR
    s, e = speech_bounds(a)
    ps = pauses(a, s, e)
    longest = max(ps, key=lambda p: p[1]) if ps else (0.0, 0.0)
    peak = float(np.abs(a).max())
    clipped = int((np.abs(a) >= 0.999).sum())
    words = entry.get("words") or []
    last_t0 = words[-1]["t0"] if words else e
    first_t0 = words[0]["t0"] if words else s
    n_words = len(normalise(entry["text"]).split())
    heard = tts.transcribe(wav)
    phon, _ = tts.get_pipeline().g2p(entry["spoken_text"])
    syl = len(re.findall("[aeiouæɑɐɒɔəɛɜɪʊʌᵊᵻAIOWYɚɝ]+", phon))
    w, ops = wer_detail(entry["text"], heard)
    ref_n, hyp_n = normalise(entry["text"]).split(), normalise(heard).split()
    tail_ok = hyp_n[-2:] == ref_n[-2:]
    missing_terms = [k for k, rx in KEY_TERMS.items()
                     if re.search(rx, entry["text"], re.I) and not re.search(rx, heard, re.I)]
    rms_db = float(20 * np.log10(np.sqrt((a[int(s * SR):int(e * SR)] ** 2).mean()) + 1e-12))
    ln = loudness(wav)
    row = {
        "beat": entry["beat"], "seconds": round(dur, 3),
        "lead_s": round(s, 3), "trail_s": round(dur - e, 3),
        "speech_s": round(e - s, 3), "wpm": round(n_words / (e - s) * 60, 1),
        "syl_per_s": round(syl / (e - s), 2),
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2), "clipped_samples": clipped,
        "rms_dbfs": round(rms_db, 2),
        "lufs": float(ln["input_i"]), "true_peak_dbtp": float(ln["input_tp"]),
        "longest_pause_s": round(longest[1], 2), "longest_pause_at": round(longest[0], 2),
        # Kokoro's last-word t1 runs past the speech (clamped to file end), so judge the
        # tail by how long the final word sounds: a garbled tail makes this balloon
        "last_word_audible_s": round(e - last_t0, 3),
        "first_word_t0_minus_onset_s": round(first_t0 - s, 3),
        "wer": round(w, 4), "diff": ops, "heard": heard, "tail_ok": tail_ok,
        "missing_terms": missing_terms, "override": bool(entry.get("override")),
    }
    issues = []
    if w > WER_MAX:
        issues.append(f"WER {w:.1%}")
    if missing_terms:
        issues.append(f"key terms not heard: {missing_terms}")
    if clipped or peak > 0.95:
        issues.append(f"clipping (peak {peak:.3f}, {clipped} samples)")
    if abs(float(ln["input_i"]) - LUFS_TARGET) > LUFS_TOL:
        issues.append(f"loudness {ln['input_i']} LUFS (want {LUFS_TARGET} +- {LUFS_TOL})")
    if float(ln["input_tp"]) > TP_TARGET + 0.3:
        issues.append(f"true peak {ln['input_tp']} dBTP (ceiling {TP_TARGET})")
    if longest[1] > LONG_PAUSE:
        issues.append(f"long pause {longest[1]:.2f}s at {longest[0]:.2f}s")
    if not tail_ok:
        issues.append("transcript tail differs from narration tail")
    if e - last_t0 > 1.2:
        issues.append(f"final word sounds for {e - last_t0:.2f}s (garbled tail?)")
    if abs(s - PAD) > 0.03 or abs((dur - e) - PAD) > 0.03:
        issues.append(f"padding lead {s:.3f}s / trail {dur - e:.3f}s (want ~{PAD}s)")
    if not SYL_RATE_RANGE[0] <= row["syl_per_s"] <= SYL_RATE_RANGE[1]:
        issues.append(f"speaking rate {row['syl_per_s']} syl/s ({row['wpm']} wpm)")
    row["issues"] = issues
    return row


def loudness(wav: Path, extra: str = "") -> dict:
    """ffmpeg loudnorm analysis (pass 1): input_i / input_tp / input_lra / input_thresh."""
    af = f"loudnorm=I={LUFS_TARGET}:TP={TP_TARGET}:LRA=11:print_format=json{extra}"
    r = subprocess.run([tts.FFMPEG, "-hide_banner", "-nostats", "-i", str(wav), "-af", af,
                        "-f", "null", "-"], capture_output=True, text=True, check=True)
    js = r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1]
    return json.loads(js)


# ------------------------------------------------------------------ pipeline steps

def load_manifest() -> list[dict]:
    return json.loads(MAN.read_text())


def save_manifest(man: list[dict]) -> None:
    MAN.write_text(json.dumps(man, indent=1))


def load_overrides() -> dict:
    if not OVR.exists():
        return {}
    data = json.loads(OVR.read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def repad(entry: dict) -> dict:
    """Cut the beat to PAD s of silence on both sides; shift word timestamps."""
    wav = OUT / entry["file"]
    a, _ = sf.read(str(wav), dtype="float32")
    s, e = speech_bounds(a)
    pad = np.zeros(int(round(PAD * SR)), np.float32)
    seg = a[int(round(s * SR)):int(round(e * SR))]
    out = np.concatenate([pad, seg, pad])
    sf.write(str(wav), out, SR, subtype="PCM_16")
    shift = PAD - s
    hi = len(out) / SR
    for w in entry.get("words") or []:
        w["t0"] = round(min(hi, max(0.0, w["t0"] + shift)), 3)
        w["t1"] = round(min(hi, max(0.0, w["t1"] + shift)), 3)
    entry["seconds"] = round(len(out) / SR, 3)
    entry["pad"] = [PAD, PAD]
    entry.pop("loudnorm", None)
    return entry


def loudnorm(entry: dict) -> dict:
    """Two-pass ffmpeg loudnorm to LUFS_TARGET / TP_TARGET at 24 kHz, same sample count."""
    wav = OUT / entry["file"]
    a0, _ = sf.read(str(wav), dtype="float32")
    m = loudness(wav)
    extra = (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
             f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "ln.wav"
        af = f"loudnorm=I={LUFS_TARGET}:TP={TP_TARGET}:LRA=11{extra}"
        subprocess.run([tts.FFMPEG, "-y", "-loglevel", "error", "-i", str(wav), "-af", af,
                        "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(tmp)], check=True)
        a1, sr1 = sf.read(str(tmp), dtype="float32")
    assert sr1 == SR and a1.ndim == 1, (sr1, a1.shape)
    # loudnorm can add or drop a few resampler samples: restore the exact length
    a1 = a1[:len(a0)] if len(a1) >= len(a0) else np.concatenate([a1, np.zeros(len(a0) - len(a1), np.float32)])
    # keep the digital-silence pads exactly silent (the resampler rings a little)
    s, e = int(round(PAD * SR)), len(a0) - int(round(PAD * SR))
    a1[:max(0, s - int(0.02 * SR))] = 0.0
    a1[min(len(a1), e + int(0.02 * SR)):] = 0.0
    sf.write(str(wav), a1, SR, subtype="PCM_16")
    after = loudness(wav)
    entry["loudnorm"] = [LUFS_TARGET, TP_TARGET]
    entry["lufs"] = round(float(after["input_i"]), 2)
    print(f"  {CH}/{entry['beat']}: loudness {m['input_i']} -> {after['input_i']} LUFS, "
          f"true peak {m['input_tp']} -> {after['input_tp']} dBTP")
    return entry


def regen(beat: str, man: list[dict] | None = None) -> dict:
    """Re-synthesise one beat from overrides.json; keep tts.py's cache key."""
    man = man or load_manifest()
    ovr = load_overrides()[beat]
    i = next(k for k, e in enumerate(man) if e["beat"] == beat)
    entry = man[i]
    wav = OUT / entry["file"]
    speed = float(ovr.get("speed", entry["speed"]))
    r = tts.synthesize(ovr["spoken"], wav, voice=entry["voice"], speed=speed)
    entry.update(seconds=r.seconds, spoken_text=r.spoken_text, words=r.words, speed=speed,
                 override=True, override_spoken=ovr["spoken"])
    entry.pop("pad", None)
    man[i] = loudnorm(repad(entry))
    save_manifest(man)
    print(f"  {CH}/{beat}: override re-synthesised ({man[i]['seconds']:.2f}s)")
    return man[i]


def build() -> list[dict]:
    tts.synthesize_chapter(CH)               # storyboard -> wavs (cached where unchanged)
    man = load_manifest()
    ovr = load_overrides()
    beats = {e["beat"] for e in man}
    for b in ovr:
        if b not in beats:
            print(f"  WARNING: override for unknown beat {b}")
    for k in range(len(man)):
        e = man[k]
        o = ovr.get(e["beat"])
        stale = bool(o and o.get("text") and o["text"] != e["text"])
        if stale:
            print(f"  WARNING: override {e['beat']} was written for older storyboard text; ignored")
        if o and not stale and (e.get("override_spoken") != o["spoken"]
                                or float(o.get("speed", e["speed"])) != float(e["speed"])):
            regen(e["beat"], man)            # edits man[k] in place and saves
        else:
            if e.get("pad") != [PAD, PAD]:
                man[k] = e = repad(e)
            if e.get("loudnorm") != [LUFS_TARGET, TP_TARGET]:
                man[k] = loudnorm(e)
    save_manifest(man)
    return man


def qa(man: list[dict] | None = None) -> list[dict]:
    man = man or load_manifest()
    rows = [analyse(e) for e in man]
    QA.write_text(json.dumps(rows, indent=1))
    for r in rows:
        flag = "OK " if not r["issues"] else "BAD"
        print(f"[{flag}] {r['beat']} {r['seconds']:5.2f}s wpm={r['wpm']:5.1f} syl/s={r['syl_per_s']:.2f} WER={r['wer']:.1%} "
              f"pause={r['longest_pause_s']:.2f}s peak={r['peak_dbfs']}dB {r['lufs']}LUFS lead={r['lead_s']} "
              f"trail={r['trail_s']} {'; '.join(r['issues'])}")
        print(f"      heard: {r['heard']}")
        if r["diff"]:
            print(f"      diff : {r['diff']}")
    total = sum(r["seconds"] for r in rows)
    print(f"{CH}: {len(rows)} beats, {total:.2f}s total")
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        qa(build())
    elif cmd == "qa":
        qa()
    elif cmd == "regen":
        for b in sys.argv[2:]:
            regen(b)
        qa()
    else:
        sys.exit(__doc__)
