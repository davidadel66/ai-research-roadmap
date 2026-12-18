#!/usr/bin/env python
"""Chapter 5 ("The mechanics") narration: synthesise every beat, QA it, write the manifest.

Run from VD:  uv run python audio/ch05/narrate_ch05.py [--force] [--beats b03,b07]

What it does (chapter-local; tts.py, lexicon.json and storyboard.json are only read):
1. Reads ch05 beats from script/storyboard.json and optional respellings from
   audio/ch05/overrides.json ({"b03": {"spoken": "...", "why": "..."}}).
2. Synthesises each beat with tts.synthesize (default voice, lexicon applied) to
   audio/ch05/<beat>.wav, then trims the tail silence to ~0.15 s (the lead is already
   ~0.09 s, so the word timestamps stay valid). When an override was used, the word
   timestamps are relabelled back to the storyboard words so Beat.at('...') still works.
3. QA per beat: 16 kHz mono -> whisper-cli -> WER (case, punctuation, number words and
   lexicon respellings normalised); clipping; lead/tail silence; internal pauses;
   tail sanity (last spoken word vs end of speech, transcript ending); speaking rate.
4. Writes audio/ch05/manifest.json (the list format NarratedScene reads, identical
   fields to tts.py) and audio/ch05/qa_report.json.
5. Extra clips: overrides.json "extras" ({"b03_sigma": {"beat", "text", "speed_factor"}})
   are short lines that are not in the storyboard beat text. Each gets its own wav
   (audio/ch05/<name>.wav), the same trim/level/QA steps, and an entry in
   audio/ch05/extras.json (seconds + word timestamps). The scene plays them itself at a
   chosen moment (Ch05TheMechanics.start_extra), so manifest.json is untouched.
   speed_factor scales the voice speed (a 7-word line otherwise reads at ~215 wpm).

The manifest `key` is the one tts.py would compute for the storyboard text, so a later
plain `tts.py chapter ch05` treats these files as cached and keeps the overrides
(`--force` there would regenerate without them).
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
VD = HERE.parents[1]
sys.path.insert(0, str(VD))
import tts  # noqa: E402

CHAPTER = "ch05"
OVERRIDES = HERE / "overrides.json"
MANIFEST = HERE / "manifest.json"
REPORT = HERE / "qa_report.json"
STATE = HERE / ".synth_state.json"   # which input text produced each wav (override-aware)

TAIL_TARGET = 0.15          # seconds of silence kept after the last speech frame
SIL_DB = -45.0              # same threshold tts.py uses for trimming
WER_MAX = 0.08
PAUSE_MAX = 0.80            # internal silence longer than this is flagged
WPM_RANGE = (125, 190)
TARGET_LUFS = -20.0         # tts.py aims at -20 dBFS RMS, but its peak ceiling leaves
LUFS_TOL = 0.5              # peaky beats up to ~4 dB quieter; we level them here
PEAK_CEILING_DB = tts.PEAK_CEILING_DBFS

# Terms whose pronunciation matters in this chapter (checked in the transcript + phonemes).
KEY_TERMS = ["batch norm", "mu", "sigma", "variance", "biased", "PyTorch", "standardize",
             "x hat", "epsilon", "normalize", "neuron", "neurons", "square root"]

# ---------------------------------------------------------------- text normalisation
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen " \
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + int_words(rest))
    if n < 1_000_000:
        rest = n % 1000
        return int_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + int_words(rest))
    return str(n)


_GREEK = {"μ": " mu ", "σ²": " sigma squared ", "σ": " sigma ", "ε": " epsilon ",
          "γ": " gamma ", "β": " beta ", "x̂": " x hat ", "²": " squared "}
_SPELLING = {"standardise": "standardize", "normalise": "normalize", "centred": "centered",
             "okay": "ok", "batchnorm": "batch norm"}


def normalise(s: str) -> str:
    """Lower-case words for WER: Greek symbols, exponents and digits become words, the
    lexicon's plain respellings are applied (so 'mu' and a heard 'mew' compare equal)."""
    s = s.replace("’", "'").replace("‘", "'")
    for k, v in _GREEK.items():
        s = s.replace(k, v)
    # 10^-5, 10⁻⁵, 1e-5 -> "ten to the minus five"
    s = re.sub(r"\b10\s*(\^|\*\*)\s*\(?\s*[-−]\s*(\d+)\)?", lambda m: f" ten to the minus {m.group(2)} ", s)
    s = re.sub(r"\b10\s*⁻⁵", " ten to the minus five ", s)
    s = re.sub(r"\b1e-(\d+)\b", lambda m: f" ten to the minus {m.group(1)} ", s)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"\d+", lambda m: " " + int_words(int(m.group(0))) + " ", s)
    s = tts.apply_lexicon(s, engine="plain")
    s = s.lower().replace("-", " ")
    s = re.sub(r"\ba hundred\b", "one hundred", s)
    s = re.sub(r"\ba thousand\b", "one thousand", s)
    words = re.findall(r"[a-z0-9']+", s)
    words = [_SPELLING.get(w, w) for w in words]
    return " ".join(words)


def wer_details(ref: str, hyp: str) -> tuple[float, list[str]]:
    r, h = normalise(ref).split(), normalise(hyp).split()
    sm = difflib.SequenceMatcher(a=r, b=h, autojunk=False)
    errs = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            errs.append(f"{op}: '{' '.join(r[i1:i2])}' -> '{' '.join(h[j1:j2])}'")
    return tts.wer(" ".join(r), " ".join(h)), errs


# ---------------------------------------------------------------- audio analysis


def frame_db(a: np.ndarray, sr: int, win_s: float = 0.01) -> np.ndarray:
    win = int(win_s * sr)
    n = len(a) // win
    fr = a[: n * win].reshape(n, win)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(axis=1)) + 1e-12)


def analyse(wav: Path, text: str, words: list[dict]) -> dict:
    a, sr = sf.read(str(wav), dtype="float32")
    dur = len(a) / sr
    db = frame_db(a, sr)
    loud = np.where(db > SIL_DB)[0]
    lead = loud[0] * 0.01 if loud.size else dur
    speech_end = (loud[-1] + 1) * 0.01 if loud.size else 0.0
    tail = dur - speech_end
    # internal silences: runs of quiet frames between first and last loud frame
    pauses = []
    if loud.size:
        q = db[loud[0]:loud[-1] + 1] <= SIL_DB
        run = 0
        for i, v in enumerate(q):
            if v:
                run += 1
            else:
                if run * 0.01 >= 0.35:
                    pauses.append((round((loud[0] + i - run) * 0.01, 2), round(run * 0.01, 2)))
                run = 0
    peak = float(np.abs(a).max())
    clipped = int((np.abs(a) >= 0.999).sum())
    n_words = len(normalise(text).split())
    speech = speech_end - lead
    last_t1 = words[-1]["t1"] if words else 0.0
    return {
        "seconds": round(dur, 3),
        "lead_s": round(float(lead), 3),
        "tail_s": round(float(tail), 3),
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt((a ** 2).mean()) + 1e-12)), 2),
        "clipped_samples": clipped,
        "pauses": pauses,                       # [(start_s, length_s)] >= 0.35 s
        "max_pause_s": max([p[1] for p in pauses], default=0.0),
        "wpm": round(n_words / max(speech, 1e-3) * 60, 1),
        "speech_end_minus_last_word_s": round(speech_end - last_t1, 3),
    }


def ffmpeg_silences(wav: Path) -> list[str]:
    out = subprocess.run([tts.FFMPEG, "-hide_banner", "-nostats", "-i", str(wav), "-af",
                          f"silencedetect=noise={SIL_DB}dB:d={PAUSE_MAX}", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return re.findall(r"silence_(?:start|end): [\d.]+(?: \| silence_duration: [\d.]+)?", out)


def trim_tail(wav: Path, target: float = TAIL_TARGET) -> tuple[float, float]:
    """Cut the tail pad to `target` s after the last speech frame -> (seconds, speech_end)."""
    a, sr = sf.read(str(wav), dtype="float32")
    db = frame_db(a, sr)
    loud = np.where(db > SIL_DB)[0]
    if loud.size == 0:
        return round(len(a) / sr, 3), round(len(a) / sr, 3)
    speech_end = (loud[-1] + 1) * 0.01
    end = int((speech_end + target) * sr)
    if end < len(a):
        a = a[:end]
        n = int(0.01 * sr)          # 10 ms fade into the cut (the cut is in silence anyway)
        a[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    sf.write(str(wav), a, sr, subtype="PCM_16")
    return round(len(a) / sr, 3), round(float(speech_end), 3)


def clamp_words(words: list[dict], speech_end: float) -> list[dict]:
    """Kokoro's last-word end includes the predicted final pause (~0.25 s), which now
    lies past the trimmed file end; clamp every timestamp to the end of speech."""
    out = []
    for w in words:
        t1 = min(w["t1"], speech_end)
        out.append(dict(w, t0=round(min(w["t0"], t1), 3), t1=round(t1, 3)))
    return out


def lufs(wav: Path) -> float:
    out = subprocess.run([tts.FFMPEG, "-hide_banner", "-nostats", "-i", str(wav), "-af",
                          "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    vals = re.findall(r"I:\s+(-?[\d.]+) LUFS", out)
    return float(vals[-1])


def level_loudness(wav: Path, target: float = TARGET_LUFS, tol: float = LUFS_TOL) -> dict:
    """Gain the beat to `target` LUFS; a 5 ms look-ahead limiter (latency-compensated)
    holds the peaks at the tts.py ceiling. Length and timing are unchanged."""
    before = lufs(wav)
    if abs(before - target) <= tol:
        return {"lufs_before": before, "gain_db": 0.0}
    a0, sr = sf.read(str(wav), dtype="float32")
    gain = round(target - before, 2)
    ceil = 10 ** (PEAK_CEILING_DB / 20)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "lev.wav"
        subprocess.run([tts.FFMPEG, "-y", "-loglevel", "error", "-i", str(wav), "-af",
                        f"volume={gain}dB:precision=double,"
                        f"alimiter=limit={ceil:.4f}:attack=5:release=60:level=0:latency=1",
                        "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(out)], check=True)
        a, _ = sf.read(str(out), dtype="float32")
    if len(a) < len(a0):
        a = np.concatenate([a, np.zeros(len(a0) - len(a), np.float32)])
    a = a[: len(a0)]
    # timing check: the leveled signal must line up with the original (no limiter delay)
    lag = int(np.argmax(np.correlate(a[: sr], a0[: sr], "full")) - (sr - 1))
    if abs(lag) > 2:
        raise RuntimeError(f"{wav.name}: limiter shifted audio by {lag} samples")
    sf.write(str(wav), a, sr, subtype="PCM_16")
    return {"lufs_before": before, "gain_db": gain}


# ---------------------------------------------------------------- words relabelling


def _g2p_words(spoken: str) -> list[str]:
    pipe = tts.get_pipeline()
    _, toks = pipe.g2p(spoken)
    return [t.text for t in toks if re.search(r"\w", t.text)]


def _key(w: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", w.lower())


def relabel_words(words: list[dict], storyboard_spoken: str) -> list[dict]:
    """Map timestamps produced from an override back onto the words Kokoro would have
    produced for the storyboard text (so Beat.at() finds storyboard phrases)."""
    target = _g2p_words(storyboard_spoken)
    src = [w["w"] for w in words]
    sm = difflib.SequenceMatcher(a=[_key(x) for x in src], b=[_key(x) for x in target],
                                 autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                out.append(dict(words[i1 + k], w=target[j1 + k]))
        elif op in ("replace", "insert"):
            if i2 > i1:
                t0, t1 = words[i1]["t0"], words[i2 - 1]["t1"]
            else:  # nothing spoken for these target words: zero-length at the boundary
                t0 = t1 = words[i1 - 1]["t1"] if i1 > 0 else (words[0]["t0"] if words else 0.0)
            n = j2 - j1
            for k in range(n):
                a = t0 + (t1 - t0) * k / n
                b = t0 + (t1 - t0) * (k + 1) / n
                out.append({"w": target[j1 + k], "t0": round(a, 3), "t1": round(b, 3)})
        # 'delete': spoken-only tokens with no storyboard counterpart are dropped
    return out


def phonemes(spoken: str) -> str:
    pipe = tts.get_pipeline()
    ps, _ = pipe.g2p(spoken)
    return ps


# ---------------------------------------------------------------- main


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--beats", default="")
    ap.add_argument("--prompt", default=None, help="optional whisper prompt (diagnostics)")
    a = ap.parse_args(argv)
    only = {b for b in a.beats.split(",") if b}

    beats = tts.chapter_beats(CHAPTER)
    overrides = load_json(OVERRIDES, {})
    state = load_json(STATE, {})
    old_man = {e["beat"]: e for e in load_json(MANIFEST, [])}
    old_rep = {r["beat"]: r for r in load_json(REPORT, {}).get("beats", [])}
    lex = tts.load_lexicon()
    voice = tts.DEFAULT_VOICE
    speed = tts.voice_speed(voice, tts.DEFAULT_SPEED)

    manifest, report = [], []
    for b in beats:
        bid, text = b["beat"], b["text"]
        if not text.strip():
            continue
        if "[NUM" in text:
            raise SystemExit(f"{bid}: unresolved [NUM] placeholder")
        ov = overrides.get(bid, {}).get("spoken")
        src = ov or text
        sb_spoken = tts.apply_lexicon(text, lex)
        spoken = tts.apply_lexicon(src, lex)
        key = tts._cache_key(text, voice, speed, sb_spoken)       # tts.py-compatible
        skey = hashlib.sha1(json.dumps([key, spoken, TAIL_TARGET, TARGET_LUFS]).encode()).hexdigest()[:16]
        wav = HERE / f"{bid}.wav"
        wav_sha = hashlib.sha1(wav.read_bytes()).hexdigest()[:16] if wav.exists() else None
        redo = a.force or bid in only or state.get(bid) != skey or not wav.exists() \
            or bid not in old_man or state.get(bid + "_wav") != wav_sha   # e.g. tts.py --force
        if redo:
            r = tts.synthesize(src, wav, voice=voice, speed=speed, lexicon=lex)
            words = r.words
            if ov:
                words = relabel_words(words, sb_spoken)
            secs, speech_end = trim_tail(wav)
            words = clamp_words(words, speech_end)
            lev = level_loudness(wav)
            entry = {"beat": bid, "file": wav.name, "seconds": secs, "text": text,
                     "spoken_text": r.spoken_text, "voice": voice, "speed": speed,
                     "words": words, "key": key}
            state[bid] = skey
            state[bid + "_level"] = lev
            state[bid + "_wav"] = hashlib.sha1(wav.read_bytes()).hexdigest()[:16]
            STATE.write_text(json.dumps(state, indent=1))
            print(f"  {bid}: synthesised {secs:.2f}s" + (" (override)" if ov else ""))
        else:
            entry = old_man[bid]
            print(f"  {bid}: cached {entry['seconds']:.2f}s")
        manifest.append(entry)

        if redo or bid not in old_rep or a.prompt:
            heard = tts.transcribe(wav, prompt=a.prompt)
            w, errs = wer_details(text, heard)
            m = analyse(wav, text, entry["words"])
            m["lufs"] = lufs(wav)
            m.update(state.get(bid + "_level", {}))
            ref_tail = normalise(text).split()[-3:]
            hyp_tail = normalise(heard).split()[-3:]
            issues = []
            if w > WER_MAX:
                issues.append(f"WER {w:.1%}")
            if m["clipped_samples"] or m["peak_dbfs"] > -1.0:
                issues.append("clipping")
            if m["max_pause_s"] > PAUSE_MAX:
                issues.append(f"long pause {m['max_pause_s']}s")
            if not (0.03 <= m["lead_s"] <= 0.2) or not (0.08 <= m["tail_s"] <= 0.22):
                issues.append(f"lead/tail {m['lead_s']}/{m['tail_s']}")
            if ref_tail != hyp_tail:
                issues.append(f"tail words {hyp_tail} != {ref_tail}")
            if m["speech_end_minus_last_word_s"] > 0.35:
                issues.append(f"audio continues {m['speech_end_minus_last_word_s']}s after last word")
            if abs(m["lufs"] - TARGET_LUFS) > 1.0:
                issues.append(f"loudness {m['lufs']} LUFS")
            if not (WPM_RANGE[0] <= m["wpm"] <= WPM_RANGE[1]):
                issues.append(f"rate {m['wpm']} wpm")
            rep = {"beat": bid, "wer": round(w, 4), "errors": errs, "heard": heard,
                   "override": ov, "spoken_text": entry["spoken_text"],
                   "phonemes": phonemes(spoken), "ffmpeg_silences": ffmpeg_silences(wav),
                   "issues": issues, **m}
        else:
            rep = old_rep[bid]
        report.append(rep)
        flag = "OK " if not rep["issues"] else "BAD"
        print(f"[{flag}] {bid} wer={rep['wer']:.3f} {rep['seconds']:.2f}s {rep['wpm']}wpm "
              f"lead={rep['lead_s']} tail={rep['tail_s']} peak={rep['peak_dbfs']} "
              f"maxpause={rep['max_pause_s']} lufs={rep.get('lufs')} gain={rep.get('gain_db')} "
              f"{rep['issues']}")
        print(f"      heard: {rep['heard']}")
        for e in rep["errors"]:
            print(f"      {e}")

    ex_report = do_extras(overrides.get("extras", {}), state, lex, voice, speed, a.force, only, a.prompt)

    MANIFEST.write_text(json.dumps(manifest, indent=1))
    total = round(sum(e["seconds"] for e in manifest), 2)
    REPORT.write_text(json.dumps({"chapter": CHAPTER, "total_seconds": total,
                                  "beats": report, "extras": ex_report}, indent=1, ensure_ascii=False))
    print(f"{CHAPTER}: {len(manifest)} beats, {total}s -> {MANIFEST}")
    return 0 if all(not r["issues"] for r in report + ex_report) else 1


# ---------------------------------------------------------------- extra clips
# overrides.json "extras": {"b03_sigma": {"beat": "b03", "text": "...", "spoken": optional}}
# Extra clips are short narration lines that are NOT part of a storyboard beat's text.
# The scene places them itself (NarratedScene.add_narration at a chosen moment), so
# they get their own wav + word timestamps in audio/ch05/extras.json. They never touch
# manifest.json, so tts.py's cache logic for the storyboard beats is unaffected.
EXTRAS = HERE / "extras.json"


def do_extras(extras: dict, state: dict, lex, voice, speed, force: bool, only: set,
              prompt: str | None) -> list[dict]:
    old = load_json(EXTRAS, {})
    old_rep = {r["beat"]: r for r in load_json(REPORT, {}).get("extras", [])}
    out, report = {}, []
    for name, ex in extras.items():
        text = ex["text"]
        src = ex.get("spoken") or text
        spoken = tts.apply_lexicon(src, lex)
        sp = round(speed * float(ex.get("speed_factor", 1.0)), 3)   # short lines read fast
        skey = hashlib.sha1(json.dumps([text, spoken, voice, sp, TAIL_TARGET,
                                        TARGET_LUFS]).encode()).hexdigest()[:16]
        wav = HERE / f"{name}.wav"
        sk = f"extra:{name}"
        wav_sha = hashlib.sha1(wav.read_bytes()).hexdigest()[:16] if wav.exists() else None
        redo = force or name in only or state.get(sk) != skey or not wav.exists() \
            or name not in old or state.get(sk + "_wav") != wav_sha
        if redo:
            r = tts.synthesize(src, wav, voice=voice, speed=sp, lexicon=lex)
            words = r.words
            if ex.get("spoken"):
                words = relabel_words(words, tts.apply_lexicon(text, lex))
            secs, speech_end = trim_tail(wav)
            words = clamp_words(words, speech_end)
            lev = level_loudness(wav)
            entry = {"name": name, "beat": ex.get("beat"), "file": wav.name, "seconds": secs,
                     "text": text, "spoken_text": r.spoken_text, "voice": voice, "speed": sp,
                     "words": words}
            state[sk] = skey
            state[sk + "_level"] = lev
            state[sk + "_wav"] = hashlib.sha1(wav.read_bytes()).hexdigest()[:16]
            STATE.write_text(json.dumps(state, indent=1))
            print(f"  {name}: synthesised {secs:.2f}s (extra)")
        else:
            entry = old[name]
            print(f"  {name}: cached {entry['seconds']:.2f}s (extra)")
        out[name] = entry
        if redo or name not in old_rep or prompt:
            heard = tts.transcribe(wav, prompt=prompt)
            w, errs = wer_details(text, heard)
            m = analyse(wav, text, entry["words"])
            m["lufs"] = lufs(wav)
            m.update(state.get(sk + "_level", {}))
            issues = []
            if w > WER_MAX:
                issues.append(f"WER {w:.1%}")
            if m["clipped_samples"] or m["peak_dbfs"] > -1.0:
                issues.append("clipping")
            if m["max_pause_s"] > PAUSE_MAX:
                issues.append(f"long pause {m['max_pause_s']}s")
            if not (0.03 <= m["lead_s"] <= 0.2) or not (0.08 <= m["tail_s"] <= 0.22):
                issues.append(f"lead/tail {m['lead_s']}/{m['tail_s']}")
            if normalise(text).split()[-3:] != normalise(heard).split()[-3:]:
                issues.append("tail words differ")
            if abs(m["lufs"] - TARGET_LUFS) > 1.0:
                issues.append(f"loudness {m['lufs']} LUFS")
            if not (WPM_RANGE[0] <= m["wpm"] <= WPM_RANGE[1]):
                issues.append(f"rate {m['wpm']} wpm")
            rep = {"beat": name, "wer": round(w, 4), "errors": errs, "heard": heard,
                   "spoken_text": entry["spoken_text"], "phonemes": phonemes(spoken),
                   "issues": issues, **m}
        else:
            rep = old_rep[name]
        report.append(rep)
        flag = "OK " if not rep["issues"] else "BAD"
        print(f"[{flag}] {name} wer={rep['wer']:.3f} {rep['seconds']:.2f}s {rep['wpm']}wpm "
              f"lead={rep['lead_s']} tail={rep['tail_s']} lufs={rep.get('lufs')} {rep['issues']}")
        print(f"      heard: {rep['heard']}")
    EXTRAS.write_text(json.dumps(out, indent=1))
    return report


if __name__ == "__main__":
    sys.exit(main())
