#!/usr/bin/env python
"""Narration TTS for the BatchNorm video: Kokoro-82M (Apache-2.0, open weights).

Kokoro is an 82M-parameter StyleTTS2-style model. It runs locally on the CPU of an
Apple Silicon Mac several times faster than real time, and its top American
English voices (af_heart, af_bella) are among the most natural open-source voices.

Switch voice: change DEFAULT_VOICE below (one line), or pass --voice / voice=.
Voices can be blended: "af_heart,af_bella" averages the two voice embeddings.

Usage (run from the video dir, VD):

    uv run python tts.py say "Batch norm keeps tanh happy." -o /tmp/x.wav
    uv run python tts.py chapter ch03            # storyboard beats -> audio/ch03/*.wav + manifest.json
    uv run python tts.py chapter ch03 --force    # re-synthesise even if cached
    uv run python tts.py all                     # every chapter in the storyboard
    uv run python tts.py lexicon-test            # synthesise + whisper-check every lexicon entry
    uv run python tts.py lexicon-test --terms tanh,ReLU
    uv run python tts.py transcribe some.wav     # whisper.cpp transcript
    uv run python tts.py audition                # audition/<voice>.wav for the 4 shortlisted voices
    uv run python tts.py voices                  # list voices with model-card grades

Python:

    from tts import synthesize
    res = synthesize("The mean is mu.", "out.wav")   # -> SynthResult(seconds=..., words=[...])

Pronunciation lexicon (lexicon.json) is applied before synthesis. Each entry maps a
term as written in the script to how it should be spoken: "say" is a plain-English
respelling (engine-agnostic); optional "ipa" is a Kokoro/misaki phoneme string used
instead of "say" when present (more precise). Matching is whole-word and
case-insensitive unless the entry sets "case": true.

Audio post-processing: leading/trailing silence is trimmed, then a fixed lead-in and
tail pad are added (so consecutive beats chain naturally), and loudness is
normalised to the same RMS with a peak ceiling so every beat sits at one level.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

VD = Path(__file__).resolve().parent

# ---------------------------------------------------------------- configuration
DEFAULT_VOICE = "af_heart"          # <- one-line voice switch (see audition/*.wav)
DEFAULT_SPEED = None                # None = per-voice speed below (~155 words/min for all)
# Kokoro speed per voice, calibrated so every shortlisted voice reads at ~155 wpm
# (measured on AUDITION_TEXT; speed 1.0 gives af_heart 169, am_fenrir 197 wpm).
VOICE_SPEED = {"af_heart": 0.92, "af_bella": 0.95, "am_michael": 1.0, "am_fenrir": 0.8,
               "af_sarah": 0.9, "af_aoede": 0.86, "af_kore": 0.8, "am_puck": 0.78}
SAMPLE_RATE = 24_000
LEAD_SILENCE = 0.08                 # seconds of silence before speech
TAIL_SILENCE = 0.40                 # seconds of silence after speech (breath between beats)
CHUNK_GAP = 0.18                    # pause inserted between Kokoro chunks (paragraph breaks)
TARGET_RMS_DBFS = -20.0
PEAK_CEILING_DBFS = -1.5

LEXICON_PATH = VD / "lexicon.json"
STORYBOARD_PATH = VD / "script" / "storyboard.json"
AUDIO_DIR = VD / "audio"
AUDITION_DIR = VD / "audition"
WHISPER_MODEL = Path.home() / ".local/share/whisper-models/ggml-large-v3-turbo-q5_0.bin"
WHISPER_BIN = "whisper-cli"
FFMPEG = "ffmpeg"
KOKORO_REPO = "hexgrad/Kokoro-82M"

# Grades from the Kokoro-82M model card (VOICES.md), American English.
VOICE_GRADES = {
    "af_heart": "A", "af_bella": "A-", "af_nicole": "B-", "af_aoede": "C+",
    "af_kore": "C+", "af_sarah": "C+", "af_alloy": "C", "af_nova": "C",
    "af_sky": "C-", "af_jessica": "D", "af_river": "D",
    "am_fenrir": "C+", "am_michael": "C+", "am_puck": "C+", "am_echo": "D",
    "am_eric": "D", "am_liam": "D", "am_onyx": "D", "am_santa": "D-", "am_adam": "F+",
}
# Shortlist for audition/ (chosen by whisper accuracy + prosody, see NOTES-setup.md).
AUDITION_VOICES = ["af_heart", "af_bella", "am_michael", "am_fenrir"]

AUDITION_TEXT = (
    "Here is the problem. At initialization, the pre-activations feeding our tanh "
    "layers are too wide, so most of them land in the flat tails, where the gradient "
    "is almost zero. Batch normalization fixes this directly: for every neuron, it "
    "subtracts the batch mean mu, divides by the standard deviation sigma, and then "
    "lets the network learn its own scale gamma and shift beta."
)

# ---------------------------------------------------------------- lexicon


def load_lexicon(path: Path | str = LEXICON_PATH) -> dict:
    """Return {term: entry} from lexicon.json (keys starting with '_' are comments)."""
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    entries = data.get("entries", data)
    return {k: v for k, v in entries.items() if not k.startswith("_")}


def _term_regex(term: str, case: bool) -> re.Pattern:
    # whole-word match; spaces in the term match any run of spaces/hyphens
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", term.strip())]
    body = r"[\s\-]+".join(parts)
    return re.compile(rf"(?<![\w]){body}(?![\w])", 0 if case else re.IGNORECASE)


def apply_lexicon(text: str, lexicon: dict | None = None, engine: str = "kokoro") -> str:
    """Replace lexicon terms with their spoken form.

    engine="kokoro": entries with "ipa" become misaki inline phonemes `[term](/ipa/)`
    (keeps the original word for timestamps); others use the "say" respelling.
    engine="plain": always use the "say" respelling (for other TTS engines).
    """
    lex = load_lexicon() if lexicon is None else lexicon
    # longest terms first so "BatchNorm1d" wins over "BatchNorm"
    items = sorted(lex.items(), key=lambda kv: -len(kv[0]))
    # protect replacements from later passes with placeholders
    stash: list[str] = []

    def put(s: str) -> str:
        stash.append(s)
        return f"\u0000{len(stash) - 1}\u0000"

    for term, entry in items:
        if isinstance(entry, str):
            entry = {"say": entry}
        pat = _term_regex(term, bool(entry.get("case", False)))
        if engine == "kokoro" and entry.get("ipa"):
            text = pat.sub(lambda m, e=entry: put(f"[{m.group(0)}](/{e['ipa']}/)"), text)
        elif "say" in entry:
            text = pat.sub(lambda m, e=entry: put(e["say"]), text)
    text = re.sub("\u0000(\\d+)\u0000", lambda m: stash[int(m.group(1))], text)
    return text


# ---------------------------------------------------------------- engine

_PIPELINE = None


def _espeak_fix() -> None:
    """The espeakng-loader wheel ships a library with a CI-runner data path baked in;
    point phonemizer at Homebrew's espeak-ng instead (brew install espeak-ng)."""
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    import misaki.espeak  # noqa: F401  (sets the broken defaults first)

    for prefix in ("/opt/homebrew", "/usr/local"):
        lib = Path(prefix) / "lib" / "libespeak-ng.dylib"
        data = Path(prefix) / "share" / "espeak-ng-data"
        if lib.exists() and data.exists():
            EspeakWrapper.set_library(str(lib))
            EspeakWrapper.set_data_path(str(data))
            return
    warnings.warn("Homebrew espeak-ng not found; out-of-vocabulary words may fail")


def _hf_file(filename: str) -> str:
    """Local path of a Kokoro repo file: cache hit -> no network; else download once
    into the default Hugging Face cache (~/.cache/huggingface, outside the repo)."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    p = try_to_load_from_cache(KOKORO_REPO, filename)
    if isinstance(p, str) and os.path.exists(p):
        return p
    return hf_hub_download(KOKORO_REPO, filename)


def _voice_path(voice: str) -> str:
    """'af_heart' or blend 'af_heart,af_bella' -> comma-joined local .pt paths."""
    return ",".join(v if v.endswith(".pt") else _hf_file(f"voices/{v}.pt")
                    for v in voice.split(",") if v)


def get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        warnings.filterwarnings("ignore")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        _espeak_fix()
        from kokoro import KModel, KPipeline
        from loguru import logger as _kokoro_log

        _kokoro_log.disable("kokoro")  # silences "language mismatch" for .pt voice paths
        # Official package only. Weights: torch.load(weights_only=True) inside KModel.
        model = KModel(repo_id=KOKORO_REPO, config=_hf_file("config.json"),
                       model=_hf_file("kokoro-v1_0.pth")).eval()
        _PIPELINE = KPipeline(lang_code="a", repo_id=KOKORO_REPO, model=model)
    return _PIPELINE


def voice_speed(voice: str, speed: float | None = None) -> float:
    """Explicit speed wins; else the calibrated per-voice speed (blends: average)."""
    if speed is not None:
        return float(speed)
    parts = [v for v in voice.split(",") if v]
    return round(sum(VOICE_SPEED.get(v, 1.0) for v in parts) / max(1, len(parts)), 3)


@dataclass
class SynthResult:
    path: str
    seconds: float
    voice: str
    speed: float
    spoken_text: str
    words: list[dict] = field(default_factory=list)  # [{"w": str, "t0": s, "t1": s}]


def _trim_bounds(audio: np.ndarray, thresh_db: float = -45.0) -> tuple[int, int]:
    if audio.size == 0:
        return 0, 0
    win = int(0.01 * SAMPLE_RATE)
    n = len(audio) // win
    if n == 0:
        return 0, len(audio)
    frames = audio[: n * win].reshape(n, win)
    rms = np.sqrt((frames**2).mean(axis=1) + 1e-12)
    loud = np.where(20 * np.log10(rms + 1e-12) > thresh_db)[0]
    if loud.size == 0:
        return 0, len(audio)
    s = max(0, loud[0] * win - win)
    e = min(len(audio), (loud[-1] + 1) * win + win)
    return s, e


def _normalise(audio: np.ndarray) -> np.ndarray:
    rms = np.sqrt((audio**2).mean() + 1e-12)
    gain = 10 ** (TARGET_RMS_DBFS / 20) / rms
    peak = np.abs(audio).max() * gain
    ceiling = 10 ** (PEAK_CEILING_DBFS / 20)
    if peak > ceiling:
        gain *= ceiling / peak
    return (audio * gain).astype(np.float32)


def synthesize(
    text: str,
    out_wav: str | Path,
    voice: str = DEFAULT_VOICE,
    speed: float | None = DEFAULT_SPEED,
    *,
    lexicon: bool | dict = True,
    lead: float = LEAD_SILENCE,
    tail: float = TAIL_SILENCE,
) -> SynthResult:
    """Synthesise `text` to a 24 kHz mono 16-bit WAV at `out_wav`.

    Applies lexicon.json first (lexicon=False to skip, or pass a dict). Newlines in
    `text` become short paragraph pauses. Returns SynthResult with duration in
    seconds and per-word timestamps (seconds from the start of the file).
    """
    import soundfile as sf

    speed = voice_speed(voice, speed)
    lex = load_lexicon() if lexicon is True else (lexicon or {})
    spoken = apply_lexicon(text, lex) if lex else text
    pipe = get_pipeline()

    pieces: list[np.ndarray] = []
    words: list[dict] = []
    offset = 0.0
    gap = np.zeros(int(CHUNK_GAP * SAMPLE_RATE), dtype=np.float32)
    for res in pipe(spoken, voice=_voice_path(voice), speed=speed, split_pattern=r"\n+"):
        if res.audio is None:
            continue
        a = res.audio.detach().cpu().numpy().astype(np.float32)
        if pieces:
            pieces.append(gap)
            offset += len(gap) / SAMPLE_RATE
        for t in res.tokens or []:
            if t.start_ts is None or not re.search(r"\w", t.text):
                continue
            words.append({"w": t.text, "t0": round(offset + t.start_ts, 3),
                          "t1": round(offset + (t.end_ts or t.start_ts), 3)})
        pieces.append(a)
        offset += len(a) / SAMPLE_RATE
    if not pieces:
        raise RuntimeError(f"Kokoro produced no audio for: {text!r}")
    audio = np.concatenate(pieces)
    s, e = _trim_bounds(audio)
    audio = _normalise(audio[s:e])
    shift = lead - s / SAMPLE_RATE
    for w in words:
        w["t0"] = round(max(0.0, w["t0"] + shift), 3)
        w["t1"] = round(max(0.0, w["t1"] + shift), 3)
    audio = np.concatenate([np.zeros(int(lead * SAMPLE_RATE), np.float32), audio,
                            np.zeros(int(tail * SAMPLE_RATE), np.float32)])
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, SAMPLE_RATE, subtype="PCM_16")
    return SynthResult(str(out_wav), round(len(audio) / SAMPLE_RATE, 3), voice, speed,
                       spoken, words)


# ---------------------------------------------------------------- storyboard

TEXT_KEYS = ("narration", "text", "vo", "voiceover", "script")


def load_storyboard(path: Path | str = STORYBOARD_PATH) -> dict:
    return json.loads(Path(path).read_text())


def storyboard_chapters(sb: dict) -> list[dict]:
    """Normalise the storyboard to a list of chapter dicts with 'id' and 'beats'."""
    chs = sb.get("chapters", sb) if isinstance(sb, dict) else sb
    if isinstance(chs, dict):
        chs = [dict(v, id=v.get("id", k)) for k, v in chs.items()]
    out = []
    for ch in chs:
        cid = ch.get("id") or ch.get("chapter")
        if isinstance(cid, int):
            cid = f"ch{cid:02d}"
        out.append(dict(ch, id=cid))
    return out


def chapter_beats(chapter: str, sb: dict | None = None) -> list[dict]:
    """[{'beat': 'b01', 'text': '...'}] for a chapter id like 'ch03'."""
    sb = load_storyboard() if sb is None else sb
    for ch in storyboard_chapters(sb):
        if ch["id"] == chapter:
            beats = []
            for i, b in enumerate(ch.get("beats", []), 1):
                bid = b.get("id") or b.get("beat") or f"b{i:02d}"
                text = next((b[k] for k in TEXT_KEYS if b.get(k)), "")
                beats.append({"beat": bid, "text": text})
            return beats
    raise KeyError(f"chapter {chapter!r} not in storyboard")


def _cache_key(text: str, voice: str, speed: float, spoken: str) -> str:
    h = hashlib.sha1(json.dumps([text, spoken, voice, speed, LEAD_SILENCE, TAIL_SILENCE,
                                 TARGET_RMS_DBFS]).encode()).hexdigest()
    return h[:16]


def synthesize_beats(chapter: str, beats: list[dict], voice: str = DEFAULT_VOICE,
                     speed: float | None = DEFAULT_SPEED, force: bool = False) -> list[dict]:
    """Synthesise [{'beat': 'b01', 'text': ...}, ...] -> audio/<chapter>/<beat>.wav + manifest.json.

    Manifest = JSON list of {beat, file (relative to the manifest), seconds, text,
    spoken_text, voice, speed, words, key}. Beats whose text/voice/speed/lexicon
    output are unchanged are reused (unless force=True).
    """
    out_dir = AUDIO_DIR / chapter
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.json"
    old = {}
    if man_path.exists():
        try:
            old = {e["beat"]: e for e in json.loads(man_path.read_text())}
        except Exception:
            old = {}
    lex = load_lexicon()
    speed = voice_speed(voice, speed)
    manifest = []
    for b in beats:
        if not b["text"].strip():
            continue
        spoken = apply_lexicon(b["text"], lex)
        key = _cache_key(b["text"], voice, speed, spoken)
        wav = out_dir / f"{b['beat']}.wav"
        prev = old.get(b["beat"])
        if not force and prev and prev.get("key") == key and wav.exists():
            manifest.append(prev)
            print(f"  {chapter}/{b['beat']}: cached ({prev['seconds']:.2f}s)")
            continue
        r = synthesize(b["text"], wav, voice=voice, speed=speed, lexicon=lex)
        entry = {"beat": b["beat"], "file": wav.name, "seconds": r.seconds,
                 "text": b["text"], "spoken_text": r.spoken_text, "voice": voice,
                 "speed": speed, "words": r.words, "key": key}
        manifest.append(entry)
        print(f"  {chapter}/{b['beat']}: {r.seconds:.2f}s")
    man_path.write_text(json.dumps(manifest, indent=1))
    total = sum(e["seconds"] for e in manifest)
    print(f"{chapter}: {len(manifest)} beats, {total:.1f}s -> {man_path}")
    return manifest


def synthesize_chapter(chapter: str, voice: str = DEFAULT_VOICE,
                       speed: float | None = DEFAULT_SPEED, force: bool = False,
                       sb: dict | None = None) -> list[dict]:
    """All beats of a storyboard chapter -> audio/<chapter>/ (see synthesize_beats)."""
    return synthesize_beats(chapter, chapter_beats(chapter, sb), voice=voice, speed=speed,
                            force=force)


# ---------------------------------------------------------------- whisper check


def to_16k_mono(wav: str | Path, out: str | Path) -> None:
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(wav), "-ar", "16000",
                    "-ac", "1", "-c:a", "pcm_s16le", str(out)], check=True)


def transcribe(wav: str | Path, prompt: str | None = None) -> str:
    """Transcribe with whisper.cpp (large-v3-turbo). Converts to 16 kHz mono first."""
    with tempfile.TemporaryDirectory() as td:
        w16 = Path(td) / "a16.wav"
        to_16k_mono(wav, w16)
        cmd = [WHISPER_BIN, "-m", str(WHISPER_MODEL), "-f", str(w16), "-nt", "-np",
               "-l", "en", "-t", "6"]
        if prompt:
            cmd += ["--prompt", prompt]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def _norm_words(s: str) -> list[str]:
    s = s.lower().replace("-", " ")
    return re.findall(r"[a-z0-9']+", s)


def wer(ref: str, hyp: str) -> float:
    r, h = _norm_words(ref), _norm_words(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = range(len(r) + 1)
    d[0, :] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r), len(h)] / max(1, len(r))


def lexicon_test(terms: list[str] | None = None, voice: str = DEFAULT_VOICE,
                 out_dir: Path | None = None) -> list[dict]:
    """For each lexicon entry: synthesise its test sentence, transcribe with whisper,
    and check the transcript against the entry's `expect` regex."""
    lex = load_lexicon()
    out_dir = Path(out_dir or tempfile.mkdtemp(prefix="lexicon_test_"))
    results = []
    for term, entry in lex.items():
        if terms and term not in terms:
            continue
        sentence = entry.get("test") or f"The next idea is {term}, and it matters here."
        wav = out_dir / (re.sub(r"\W+", "_", term) + ".wav")
        synthesize(sentence, wav, voice=voice, lexicon=lex)
        heard = transcribe(wav, prompt=entry.get("prompt"))
        expect = entry.get("expect") or re.escape(term)
        ok = re.search(expect, heard, re.IGNORECASE) is not None
        results.append({"term": term, "ok": ok, "heard": heard, "expect": expect})
        print(f"[{'OK ' if ok else 'BAD'}] {term:14s} -> {heard}")
    n_ok = sum(r["ok"] for r in results)
    print(f"{n_ok}/{len(results)} entries heard as intended (wavs in {out_dir})")
    return results


# ---------------------------------------------------------------- prosody metrics


def pitch_track(audio: np.ndarray, sr: int = SAMPLE_RATE, fmin=70.0, fmax=400.0) -> np.ndarray:
    """Crude autocorrelation F0 tracker (Hz per 20 ms frame; 0 where unvoiced)."""
    win, hop = int(0.04 * sr), int(0.02 * sr)
    lo, hi = int(sr / fmax), int(sr / fmin)
    f0 = []
    for s in range(0, len(audio) - win, hop):
        fr = audio[s:s + win] * np.hanning(win)
        if np.sqrt((fr**2).mean()) < 0.01:
            f0.append(0.0)
            continue
        ac = np.correlate(fr, fr, "full")[win - 1:]
        ac /= ac[0] + 1e-12
        lag = lo + int(np.argmax(ac[lo:hi]))
        f0.append(sr / lag if ac[lag] > 0.45 else 0.0)
    return np.array(f0)


def prosody_metrics(wav: str | Path, text: str) -> dict:
    import soundfile as sf

    a, sr = sf.read(str(wav))
    a = a.astype(np.float32)
    s, e = _trim_bounds(a)
    speech = a[s:e]
    dur = len(speech) / sr
    f0 = pitch_track(speech, sr)
    v = f0[f0 > 0]
    semis = 12 * np.log2(v / np.median(v)) if v.size else np.array([0.0])
    # pause ratio: fraction of 20 ms frames below -40 dBFS inside the speech span
    hop = int(0.02 * sr)
    n = len(speech) // hop
    fr = speech[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt((fr**2).mean(axis=1)) + 1e-9)
    return {
        "seconds": round(dur, 2),
        "wpm": round(len(_norm_words(text)) / dur * 60, 1),
        "f0_median_hz": round(float(np.median(v)) if v.size else 0.0, 1),
        "f0_range_st": round(float(np.percentile(semis, 95) - np.percentile(semis, 5)), 2),
        "f0_std_st": round(float(semis.std()), 2),
        "pause_ratio": round(float((db < -40).mean()), 3),
    }


def audition(voices: list[str] | None = None, text: str = AUDITION_TEXT,
             out_dir: Path = AUDITION_DIR) -> list[dict]:
    voices = voices or AUDITION_VOICES
    rows = []
    for v in voices:
        wav = Path(out_dir) / f"{v}.wav"
        synthesize(text, wav, voice=v)
        heard = transcribe(wav)
        m = prosody_metrics(wav, text)
        # compare in respelled space so "tanh" vs heard "tanch" is not an error
        w = wer(apply_lexicon(text, engine="plain"), apply_lexicon(heard, engine="plain"))
        m.update(voice=v, grade=VOICE_GRADES.get(v, "?"), speed=voice_speed(v),
                 wer=round(w, 3), heard=heard)
        rows.append(m)
        print(json.dumps(m))
    return rows


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("say", help="synthesise one text")
    p.add_argument("text")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    p.add_argument("--no-lexicon", action="store_true")

    p = sub.add_parser("chapter", help="synthesise a storyboard chapter")
    p.add_argument("chapter")
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("all", help="synthesise every storyboard chapter")
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("lexicon-test", help="whisper-check lexicon entries")
    p.add_argument("--terms", default="")
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--out-dir", default=None)

    p = sub.add_parser("transcribe")
    p.add_argument("wav")

    p = sub.add_parser("audition")
    p.add_argument("--voices", default=",".join(AUDITION_VOICES))
    p.add_argument("--out-dir", default=str(AUDITION_DIR))

    sub.add_parser("voices")

    a = ap.parse_args(argv)
    if a.cmd == "say":
        r = synthesize(a.text, a.out, voice=a.voice, speed=a.speed,
                       lexicon=not a.no_lexicon)
        print(json.dumps({k: v for k, v in asdict(r).items() if k != "words"}))
    elif a.cmd == "chapter":
        synthesize_chapter(a.chapter, voice=a.voice, speed=a.speed, force=a.force)
    elif a.cmd == "all":
        sb = load_storyboard()
        for ch in storyboard_chapters(sb):
            synthesize_chapter(ch["id"], voice=a.voice, speed=a.speed, force=a.force, sb=sb)
    elif a.cmd == "lexicon-test":
        terms = [t for t in a.terms.split(",") if t] or None
        res = lexicon_test(terms, voice=a.voice, out_dir=a.out_dir)
        return 0 if all(r["ok"] for r in res) else 1
    elif a.cmd == "transcribe":
        print(transcribe(a.wav))
    elif a.cmd == "audition":
        audition([v for v in a.voices.split(",") if v], out_dir=Path(a.out_dir))
    elif a.cmd == "voices":
        for v, g in VOICE_GRADES.items():
            mark = " (default)" if v == DEFAULT_VOICE else ""
            print(f"{v:12s} {g}{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
