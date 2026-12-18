#!/usr/bin/env python
"""Assemble the final video from the 14 chapter renders.

Run from VD (uses VD/.venv: numpy + soundfile; ffmpeg/ffprobe from PATH):

    uv run python tools/assemble.py                 # plan -> captions -> audio -> video -> verify
    uv run python tools/assemble.py plan captions   # selected stages
    uv run python tools/assemble.py --fps 30        # use the 1080p30 renders instead
    uv run python tools/assemble.py verify --whisper   # + caption sync check against whisper-cli

Stages (intermediates in media/final/build/):
  plan      storyboard chapters -> render paths; ffprobe every render (1920x1080, fps, frame
            count); find where each narration clip (audio/chNN/manifest.json beats plus
            audio/chNN/extras.json) sits in the chapter's own audio track by normalised
            cross-correlation (exact copy -> NCC ~ 1.0). -> plan.json
  captions  manifest word timestamps -> written-form tokens (tools/caption_display.json)
            -> cues (<= 2 lines, <= 42 chars/line, <= 6 s, break at sentence/clause ends)
            -> media/final/batchnorm-explained.srt; chapter list -> chapters.ffmeta
  audio     every chapter's audio, resampled to 48 kHz and padded/trimmed to exactly its
            video length (frames / fps), concatenated -> master.wav; two-pass loudnorm
            (-16 LUFS integrated, true peak target TP_TARGET) -> norm.wav
  video     one ffmpeg pass: concat the 14 videos (BT.601 -> BT.709 matrix, tagged),
            libx264 High yuv420p, keyframe at every chapter start; AAC 48 kHz; mov_text
            soft subtitles; chapter markers -> media/final/batchnorm-explained.mp4
  verify    ffprobe streams/chapters, decoded loudness + true peak of the final AAC,
            palette colours decoded as BT.709, caption rule check; --whisper also
            transcribes the final audio and measures caption-vs-speech offset.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

VD = Path(__file__).resolve().parents[1]
FINAL = VD / "media" / "final"
BUILD = FINAL / "build"
NAME = "batchnorm-explained"
SR = 48000
LUFS_TARGET = -16.0
TP_LIMIT = -1.5          # requirement on the delivered file (dBTP)
TP_TARGET = -2.0         # loudnorm target: 0.5 dB margin for AAC overshoot
LRA_TARGET = 11.0
MAX_LINE, MAX_LINES, MAX_CUE = 42, 2, 6.0
TITLE = "Batch Normalization, explained"
WHISPER_MODEL = Path.home() / ".local/share/whisper-models/ggml-large-v3-turbo-q5_0.bin"
STAGES = ["plan", "captions", "audio", "video", "verify"]


def run(cmd, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], check=True, text=True, capture_output=True, **kw)


def log(msg: str) -> None:
    print(msg, flush=True)


# ============================================================================ plan
def storyboard_chapters() -> list[dict]:
    sb = json.loads((VD / "script" / "storyboard.json").read_text())
    out = []
    for ch in sb["chapters"]:
        n = int(re.sub(r"\D", "", str(ch["id"])))
        out.append({"n": n, "key": f"ch{n:02d}", "title": ch["title"], "slug": ch["slug"]})
    return sorted(out, key=lambda c: c["n"])


def scene_class(py: Path, key: str) -> str:
    m = re.search(rf"^class ({key.capitalize()}[A-Za-z0-9]*)\(", py.read_text(), re.M)
    if not m:
        raise SystemExit(f"no scene class Ch.. found in {py}")
    return m.group(1)


def probe(path: Path) -> dict:
    j = json.loads(run(["ffprobe", "-v", "error", "-count_packets", "-show_streams",
                        "-show_format", "-of", "json", path]).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    num, den = (int(x) for x in v["r_frame_rate"].split("/"))
    return {"width": int(v["width"]), "height": int(v["height"]), "fps": num / den,
            "frames": int(v["nb_read_packets"]), "pix_fmt": v["pix_fmt"],
            "profile": v.get("profile"), "duration": float(j["format"]["duration"]),
            "has_audio": any(s["codec_type"] == "audio" for s in j["streams"])}


def load_mono(path: Path, sr: int) -> np.ndarray:
    """Any audio file -> mono float32 at `sr` (ffmpeg swr, long filter)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
                          "-af", "aresample=filter_size=64:phase_shift=10:cutoff=0.97", "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def locate(hay: np.ndarray, clip: np.ndarray, lo: int = 0) -> tuple[int, float]:
    """Best lag k >= lo of `clip` inside `hay` by normalised cross-correlation."""
    n, m = len(hay), len(clip)
    if m > n:
        return 0, 0.0
    size = 1 << int(np.ceil(np.log2(n + m)))
    num = np.fft.irfft(np.fft.rfft(hay, size) * np.conj(np.fft.rfft(clip, size)), size)[: n - m + 1]
    c2 = np.concatenate([[0.0], np.cumsum(hay.astype(np.float64) ** 2)])
    win = c2[m:] - c2[: n - m + 1]
    ncc = num / (np.sqrt(np.maximum(win, 1e-12)) * np.linalg.norm(clip) + 1e-12)
    ncc[: max(0, lo)] = -1
    k = int(np.argmax(ncc))
    return k, float(ncc[k])


def stage_plan(fps: int) -> dict:
    chapters = storyboard_chapters()
    offset_frames = 0
    for ch in chapters:
        py = next((VD / "chapters").glob(f"{ch['key']}_*.py"))
        cls = scene_class(py, ch["key"])
        out_dir = VD / "media" / ch["key"] / "videos" / py.stem / f"1080p{fps}"
        mp4, wav = out_dir / f"{cls}.mp4", out_dir / f"{cls}.wav"
        if not mp4.exists():
            raise SystemExit(f"missing render {mp4} (run build.sh render)")
        info = probe(mp4)
        if (info["width"], info["height"]) != (1920, 1080) or abs(info["fps"] - fps) > 1e-6:
            raise SystemExit(f"{mp4}: {info['width']}x{info['height']} @ {info['fps']} fps")
        ch.update(file=str(py.relative_to(VD)), scene_class=cls, mp4=str(mp4), wav=str(wav),
                  frames=info["frames"], seconds=info["frames"] / fps,
                  start_frame=offset_frames, start=offset_frames / fps)
        offset_frames += info["frames"]

        # where every narration clip sits inside the chapter's own audio
        hay = load_mono(wav if wav.exists() else mp4, 24000)
        ch["audio_seconds"] = len(hay) / 24000
        clips = []
        adir = VD / "audio" / ch["key"]
        man = json.loads((adir / "manifest.json").read_text())
        entries = [dict(e, kind="beat") for e in man]
        if (adir / "extras.json").exists():
            ex = json.loads((adir / "extras.json").read_text())
            entries += [dict(e, kind="extra", beat=e.get("name", k)) for k, e in ex.items()]
        lo = 0
        for e in entries:
            clip = load_mono(adir / e["file"], 24000)
            k, ncc = locate(hay, clip, lo if e["kind"] == "beat" else 0)
            if e["kind"] == "beat":
                lo = k + int(0.5 * len(clip))
            clips.append({"id": e["beat"], "kind": e["kind"], "start": k / 24000,
                          "seconds": len(clip) / 24000, "ncc": round(ncc, 4),
                          "text": e.get("narrated_text") or e["text"], "words": e.get("words", [])})
            if ncc < 0.95:
                log(f"  WARNING {ch['key']}/{e['beat']}: weak match NCC {ncc:.3f}")
        clips.sort(key=lambda c: c["start"])
        ch["clips"] = clips
        end = max(c["start"] + c["seconds"] for c in clips)
        log(f"{ch['key']} {cls:24s} {ch['frames']:5d} frames {ch['seconds']:7.2f}s  "
            f"audio {ch['audio_seconds']:6.2f}s  clips {len(clips)} "
            f"(min NCC {min(c['ncc'] for c in clips):.3f}, last speech ends {end:6.2f}s)")
        if end > ch["seconds"] + 0.05:
            log(f"  WARNING {ch['key']}: narration runs {end - ch['seconds']:.2f}s past the video")
    plan = {"fps": fps, "frames": offset_frames, "seconds": offset_frames / fps,
            "chapters": chapters}
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "plan.json").write_text(json.dumps(plan, indent=1))
    log(f"total {offset_frames} frames = {plan['seconds']:.2f}s -> {BUILD / 'plan.json'}")
    return plan


# ======================================================================== captions
def norm_tok(s: str) -> str:
    return re.sub(r"[^a-z0-9']", "", s.lower().replace("’", "'"))


def align_tokens(text: str, words: list[dict], dur: float) -> list[dict]:
    """Storyboard tokens (as written) with times from the TTS word timestamps
    (which may be respelled, e.g. 'PyTorch' -> 'pie torch')."""
    toks = text.split()
    if not words:  # no timestamps: spread evenly by characters
        w = np.cumsum([0] + [len(t) + 1 for t in toks]) / (len(text) + 1) * dur
        return [{"w": t, "t0": w[i], "t1": w[i + 1]} for i, t in enumerate(toks)]
    a, b = [norm_tok(t) for t in toks], [norm_tok(w["w"]) for w in words]
    out: list[dict | None] = [None] * len(toks)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for d in range(i2 - i1):
                out[i1 + d] = {"w": toks[i1 + d], "t0": words[j1 + d]["t0"], "t1": words[j1 + d]["t1"]}
        elif op == "replace":
            t0, t1 = words[j1]["t0"], words[j2 - 1]["t1"]
            lens = np.array([len(t) for t in toks[i1:i2]], float)
            edges = t0 + np.concatenate([[0], np.cumsum(lens)]) / lens.sum() * (t1 - t0)
            for d in range(i2 - i1):
                out[i1 + d] = {"w": toks[i1 + d], "t0": edges[d], "t1": edges[d + 1]}
    for i, o in enumerate(out):  # 'delete': text with no spoken word -> zero width
        if o is None:
            prev = next((out[k]["t1"] for k in range(i - 1, -1, -1) if out[k]), words[0]["t0"])
            out[i] = {"w": toks[i], "t0": prev, "t1": prev}
    return out


def apply_display(tokens: list[dict], phrases: list[list[str]]) -> list[dict]:
    pats = sorted(((p.split(), d) for p, d in phrases), key=lambda x: -len(x[0]))
    out, i = [], 0
    while i < len(tokens):
        for words, disp in pats:
            n = len(words)
            seg = tokens[i:i + n]
            if len(seg) == n and all(norm_tok(s["w"]) == norm_tok(w) for s, w in zip(seg, words)) \
                    and not any(re.search(r"[^\w'’-]$", s["w"]) for s in seg[:-1]):
                tail = re.search(r"[^\w'’%)]*$", seg[-1]["w"]).group(0)
                out.append({"w": disp + tail, "t0": seg[0]["t0"], "t1": seg[-1]["t1"]})
                i += n
                break
        else:
            out.append(dict(tokens[i]))
            i += 1
    return out


def wrap(words: list[str]) -> list[str] | None:
    """<= MAX_LINES lines of <= MAX_LINE chars; balanced, prefer a break after punctuation."""
    return wrap_cost(words)[0]


def wrap_cost(words: list[str]) -> tuple[list[str] | None, float]:
    s = " ".join(words)
    if len(s) <= MAX_LINE:
        return [s], 0.0
    best, best_cost, best_bad = None, 1e9, 0.0
    for k in range(1, len(words)):
        l1, l2 = " ".join(words[:k]), " ".join(words[k:])
        if len(l1) > MAX_LINE or len(l2) > MAX_LINE:
            continue
        cost = abs(len(l1) - len(l2)) - (10 if re.search(r"[,;:.?!]$", words[k - 1]) else 0) \
            + (2 if len(l1) > len(l2) else 0)          # slight bottom-heavy preference
        bad = (14 if norm_tok(words[k - 1]) in FUNCTION_WORDS else 0) \
            + (20 if (norm_tok(words[k - 1]), norm_tok(words[k])) in GLUE else 0)  # no "the" / "of" at line end
        cost += bad
        if cost < best_cost:
            best, best_cost, best_bad = [l1, l2], cost, bad
    return best, (best_bad if best else 0.0)


# a line or cue should not end on these (captioning style guides: keep articles,
# prepositions and conjunctions with the words they introduce)
FUNCTION_WORDS = {"a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "from", "with", "into",
                  "and", "or", "but", "so", "its", "their", "your", "my", "his", "her", "is", "are",
                  "than", "as", "that", "this", "each", "every", "no", "not", "one's", "how", "what",
                  "under", "about", "it", "over"}
GLUE = {("batch", "norm"), ("layer", "norm"), ("fan", "in"), ("tanh", "squared"), ("loss", "landscape"),
        ("standard", "deviation"), ("training", "mode"), ("running", "mean"), ("running", "averages"),
        ("square", "root"), ("unit", "gaussian"), ("data", "augmentation"), ("state", "dict"),
        ("linear", "layer"), ("linear", "layer's"), ("linear", "layers"), ("one", "linear"), ("one", "minus"),
        ("one", "batch"), ("far", "too"), ("takes", "away"), ("come", "out"), ("same", "number"),
        ("same", "accuracy"), ("own", "mean"), ("current", "batch"), ("weight", "scale"),
        ("smaller", "weights"), ("random", "noise"), ("scale", "errors"), ("plus", "and"), ("plus", "or"),
        ("brute", "force"), ("batch", "normalization"), ("hand-written", "version")}


def break_cost(tok: str, nxt: str | None) -> float:
    if nxt is None or re.search(r"[.?!]$", tok):
        return 0.0
    if re.search(r"[:;]$", tok):
        return 1.0
    if re.search(r"[,]$", tok) or tok.endswith("—"):
        return 2.0
    if norm_tok(tok) in FUNCTION_WORDS or (norm_tok(tok), norm_tok(nxt)) in GLUE:
        return 14.0
    if nxt.lower() in {"and", "but", "so", "or", "because", "which", "that", "then", "until",
                       "while", "where", "when", "like", "with", "without", "since", "yet"}:
        return 5.0
    return 9.0


def segment(tokens: list[dict]) -> list[list[dict]]:
    """Optimal cue split of one narration clip (dynamic programming over break points)."""
    n = len(tokens)
    best = [0.0] + [1e18] * n
    back = [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            seg = tokens[i:j]
            dur = seg[-1]["t1"] - seg[0]["t0"]
            if dur > MAX_CUE - 0.3 and j - i > 1:
                break
            lines, wcost = wrap_cost([t["w"] for t in seg])
            if lines is None:
                if j - i > 1:
                    break
                lines, wcost = [seg[0]["w"]], 0.0
            cost = 6.0 + 0.8 * wcost                        # per cue: fewer, fuller cues; bad line break
            cost += break_cost(seg[-1]["w"], tokens[j]["w"] if j < n else None) * 2
            inner = sum(1 for t in seg[:-1] if re.search(r"[.?!]$", t["w"]))
            cost += 14.0 * inner                             # cue spans a sentence end
            if dur < 1.0 or len(seg) < 3:
                cost += 6.0                                  # flashes / orphans
            cost += 0.02 * max(0, 30 - sum(len(t["w"]) + 1 for t in seg))
            if best[i] + cost < best[j]:
                best[j], back[j] = best[i] + cost, i
    cues, j = [], n
    while j > 0:
        cues.append(tokens[back[j]:j])
        j = back[j]
    return cues[::-1]


def srt_time(t: float) -> str:
    ms = int(round(max(t, 0) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def stage_captions(plan: dict) -> list[dict]:
    phrases = json.loads((VD / "tools" / "caption_display.json").read_text())["phrases"]
    cues = []
    for ch in plan["chapters"]:
        for c in ch["clips"]:
            toks = apply_display(align_tokens(c["text"], c["words"], c["seconds"]), phrases)
            base = ch["start"] + c["start"]
            for seg in segment(toks):
                cues.append({"chapter": ch["key"], "clip": c["id"],
                             "t0": base + seg[0]["t0"], "speech_end": base + seg[-1]["t1"],
                             "lines": wrap([t["w"] for t in seg]) or [" ".join(t["w"] for t in seg)]})
    cues.sort(key=lambda q: q["t0"])
    frame = 1 / plan["fps"]
    for k, q in enumerate(cues):  # display times: lead-in, linger, close small gaps, cap 6 s
        nxt = cues[k + 1]["t0"] - 0.05 if k + 1 < len(cues) else plan["seconds"]
        q["t0"] = max(0.0, q["t0"] - 0.05)
        end = max(q["speech_end"] + 0.35, q["t0"] + 1.0)
        if nxt - end < 0.6:
            end = nxt
        q["t1"] = min(end, nxt, q["t0"] + MAX_CUE)
        if q["t1"] - q["t0"] < 0.5:
            log(f"  note: short cue {q['t1'] - q['t0']:.2f}s at {q['t0']:.2f}: {' / '.join(q['lines'])}")
    FINAL.mkdir(parents=True, exist_ok=True)
    srt = "\n".join(f"{i}\n{srt_time(q['t0'])} --> {srt_time(q['t1'] - frame / 2)}\n" + "\n".join(q["lines"]) + "\n"
                    for i, q in enumerate(cues, 1))
    (FINAL / f"{NAME}.srt").write_text(srt, encoding="utf-8")
    (BUILD / "cues.json").write_text(json.dumps(cues, indent=1))

    meta = [";FFMETADATA1", f"title={TITLE}", "artist=Original explainer (Manim CE + Kokoro-82M)",
            "comment=Narration: Kokoro-82M (Apache-2.0), voice af_heart. Animation: Manim Community Edition (MIT).", ""]
    total_ms = int(round(plan["frames"] / plan["fps"] * 1000))
    for k, ch in enumerate(plan["chapters"]):
        s = int(round(ch["start"] * 1000))
        e = int(round(plan["chapters"][k + 1]["start"] * 1000)) if k + 1 < len(plan["chapters"]) else total_ms
        meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={s}", f"END={e}", f"title={ch['title']}", ""]
    (BUILD / "chapters.ffmeta").write_text("\n".join(meta))
    log(f"{len(cues)} cues -> {FINAL / (NAME + '.srt')}; chapters -> {BUILD / 'chapters.ffmeta'}")
    return cues


# =========================================================================== audio
def loudnorm_json(stderr: str) -> dict:
    blob = stderr[stderr.rindex("{"): stderr.rindex("}") + 1]
    return json.loads(blob)


def stage_audio(plan: dict) -> dict:
    spf = SR / plan["fps"]
    parts = []
    for ch in plan["chapters"]:
        src = Path(ch["wav"]) if Path(ch["wav"]).exists() else Path(ch["mp4"])
        x = load_mono(src, SR)
        n = int(round(ch["frames"] * spf))
        if len(x) > n:
            cut = x[n:]
            if np.abs(cut).max() > 1e-3:
                log(f"  WARNING {ch['key']}: trimming {len(cut) / SR:.2f}s of non-silent audio")
            x = x[:n]
        parts.append(np.pad(x, (0, n - len(x))))
    master = np.concatenate(parts)
    assert len(master) == int(round(plan["frames"] * spf))
    sf.write(BUILD / "master.wav", master, SR, subtype="FLOAT")
    lf = f"loudnorm=I={LUFS_TARGET}:TP={TP_TARGET}:LRA={LRA_TARGET}"
    p1 = loudnorm_json(subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(BUILD / "master.wav"),
                                       "-af", f"{lf}:print_format=json", "-f", "null", "-"],
                                      capture_output=True, text=True, check=True).stderr)
    log(f"pass 1: I {p1['input_i']} LUFS, TP {p1['input_tp']} dBTP, LRA {p1['input_lra']} LU")
    f2 = (f"{lf}:measured_I={p1['input_i']}:measured_TP={p1['input_tp']}:measured_LRA={p1['input_lra']}"
          f":measured_thresh={p1['input_thresh']}:offset={p1['target_offset']}:linear=true:print_format=json")
    r2 = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-i", str(BUILD / "master.wav"),
                         "-af", f"{f2},aresample={SR}:filter_size=64:phase_shift=10:cutoff=0.97", "-ar", str(SR), "-c:a", "pcm_f32le",
                         str(BUILD / "norm.wav")], capture_output=True, text=True, check=True)
    p2 = loudnorm_json(r2.stderr)
    log(f"pass 2 ({p2['normalization_type']}): out I {p2['output_i']} LUFS, TP {p2['output_tp']} dBTP")
    y, _ = sf.read(BUILD / "norm.wav", dtype="float32")
    if len(y) != len(master):  # loudnorm may pad/trim a few samples at the resampler edge
        y = np.pad(y, (0, max(0, len(master) - len(y))))[: len(master)]
        sf.write(BUILD / "norm.wav", y, SR, subtype="FLOAT")
    res = {"pass1": p1, "pass2": p2}
    (BUILD / "loudnorm.json").write_text(json.dumps(res, indent=1))
    return res


# =========================================================================== video
def stage_video(plan: dict, preset: str, crf: int) -> Path:
    out = FINAL / f"{NAME}.mp4"
    tmp = FINAL / f".{NAME}.tmp.mp4"
    chs = plan["chapters"]
    cmd = ["ffmpeg", "-hide_banner", "-y", "-nostats", "-loglevel", "warning", "-stats_period", "30"]
    for ch in chs:
        cmd += ["-i", ch["mp4"]]
    na = len(chs)
    cmd += ["-i", BUILD / "norm.wav", "-i", FINAL / f"{NAME}.srt", "-i", BUILD / "chapters.ffmeta"]
    fps = plan["fps"]
    chain = ",".join([
        "setpts=PTS-STARTPTS", f"fps={fps}",
        "scale=in_color_matrix=bt601:out_color_matrix=bt709:in_range=tv:out_range=tv"
        ":flags=accurate_rnd+full_chroma_int",
        "format=yuv420p", "setsar=1",
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"])
    fc = ";".join(f"[{i}:v]{chain}[v{i}]" for i in range(na))
    fc += ";" + "".join(f"[v{i}]" for i in range(na)) + f"concat=n={na}:v=1:a=0[v]"
    keys = ",".join(f"{ch['start']:.4f}" for ch in chs)
    cmd += ["-filter_complex", fc, "-map", "[v]", "-map", f"{na}:a", "-map", f"{na + 1}:s",
            "-map_metadata", str(na + 2), "-map_chapters", str(na + 2),
            "-c:v", "libx264", "-profile:v", "high", "-preset", preset, "-crf", str(crf),
            "-tune", "animation", "-pix_fmt", "yuv420p", "-r", str(fps), "-g", str(2 * fps),
            "-force_key_frames", keys,
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
            "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "handler_name=English",
            "-metadata:s:a:0", "language=eng", "-metadata:s:v:0", "handler_name=Video",
            "-frames:v", str(plan["frames"]), "-movflags", "+faststart", tmp]
    log("encoding (one pass, all chapters) ...")
    subprocess.run([str(c) for c in cmd], check=True)
    tmp.replace(out)
    log(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


# ========================================================================== verify
PALETTE = {"BG": "0F141C", "INK": "ECE6DA", "ACT": "2EC4B6", "XHAT": "9BE7E0", "GRAD": "FF9F1C",
           "STAT": "FFD166", "RUN": "4CC9F0", "GAMMA": "8AC926", "BETA": "B388FF", "DANGER": "EF476F"}


def grab_rgb(video, t: float, matrix: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", str(video), "-frames:v", "1", "-vf",
                          f"scale=in_color_matrix={matrix}:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,"
                          "format=rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3).astype(int)


def stage_verify(plan: dict, whisper: bool) -> dict:
    out = FINAL / f"{NAME}.mp4"
    issues: list[str] = []
    j = json.loads(run(["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-show_format",
                        "-show_chapters", "-of", "json", out]).stdout)
    st = {s["codec_type"]: s for s in j["streams"]}
    v, a, s = st.get("video"), st.get("audio"), st.get("subtitle")
    rep = {"duration": float(j["format"]["duration"]), "size_mb": int(j["format"]["size"]) / 1e6,
           "video": {k: v.get(k) for k in ("codec_name", "profile", "width", "height", "pix_fmt", "r_frame_rate",
                                           "nb_read_packets", "color_space", "color_primaries", "color_transfer")},
           "audio": {k: a.get(k) for k in ("codec_name", "profile", "sample_rate", "channels", "nb_read_packets")},
           "subtitle": {k: s.get(k) for k in ("codec_name", "nb_read_packets")} if s else None,
           "chapters": [(c["tags"]["title"], round(float(c["start_time"]), 3)) for c in j["chapters"]]}
    if int(v["nb_read_packets"]) != plan["frames"]:
        issues.append(f"frame count {v['nb_read_packets']} != planned {plan['frames']}")
    if v["profile"] != "High" or v["pix_fmt"] != "yuv420p" or int(a["sample_rate"]) != SR:
        issues.append("stream format mismatch")
    if len(j["chapters"]) != len(plan["chapters"]):
        issues.append("chapter count mismatch")
    # loudness of what a viewer actually hears (decoded AAC)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(out), "-map", "0:a",
                        "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
                       capture_output=True, text=True)
    summ = r.stderr[r.stderr.rfind("Summary:"):]
    I = float(re.search(r"I:\s+(-?[\d.]+) LUFS", summ).group(1))
    lra = float(re.search(r"LRA:\s+(-?[\d.]+) LU", summ).group(1))
    tp = float(re.search(r"True peak:\s+Peak:\s+(-?[\d.]+|-inf) dBFS", summ).group(1))
    rep["loudness"] = {"integrated_lufs": I, "true_peak_dbtp": tp, "lra_lu": lra}
    if abs(I - LUFS_TARGET) > 0.5:
        issues.append(f"integrated loudness {I} LUFS (target {LUFS_TARGET})")
    if tp > TP_LIMIT:
        issues.append(f"true peak {tp} dBTP > {TP_LIMIT}")
    # colour: flat palette regions of the source render (decoded as Manim's BT.601) must come
    # back unchanged when the final is decoded with its tagged BT.709 matrix
    worst = 0
    pal_rep = {}
    for key, t in (("ch06", 20.0), ("ch09", 50.0), ("ch06", 60.0)):
        ch = next(c for c in plan["chapters"] if c["key"] == key)
        a, b = grab_rgb(ch["mp4"], t, "bt601"), grab_rgb(out, ch["start"] + t, "bt709")
        for name, h in PALETTE.items():
            p = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)])
            m = np.abs(a - p).sum(-1) <= 6
            m[1:-1, 1:-1] &= m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
            if m.sum() < 50:
                continue
            err = int(np.abs(np.round(b[m].mean(0)) - p).max())
            pal_rep[f"{key}@{t:g}s {name}"] = err
            worst = max(worst, err)
    rep["palette_max_err"] = {"worst": worst, "checked": pal_rep}
    if worst > 4:
        issues.append(f"palette colour off by {worst} levels after BT.709 decode")
    # caption rules
    cues = json.loads((BUILD / "cues.json").read_text())
    bad = [q for q in cues if len(q["lines"]) > MAX_LINES or any(len(l) > MAX_LINE for l in q["lines"])
           or q["t1"] - q["t0"] > MAX_CUE + 1e-6]
    overlap = sum(1 for p, q in zip(cues, cues[1:]) if q["t0"] < p["t1"] - 1e-6)
    rep["captions"] = {"cues": len(cues), "rule_violations": len(bad), "overlaps": overlap,
                       "max_chars": max(len(l) for q in cues for l in q["lines"]),
                       "max_dur": round(max(q["t1"] - q["t0"] for q in cues), 3),
                       "min_dur": round(min(q["t1"] - q["t0"] for q in cues), 3)}
    if bad or overlap:
        issues.append(f"caption rules: {len(bad)} violations, {overlap} overlaps")
    if whisper:
        rep["whisper"] = whisper_sync(out, cues)
        if rep["whisper"]["median_abs_offset"] > 0.3:
            issues.append(f"caption sync median offset {rep['whisper']['median_abs_offset']} s")
    rep["issues"] = issues
    (BUILD / "verify.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    log(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


def whisper_sync(out: Path, cues: list[dict]) -> dict:
    """Transcribe the final audio with whisper-cli (word-level) and compare each cue's first
    word time with whisper's time for the same word."""
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a16k.wav"
        run(["ffmpeg", "-v", "error", "-i", out, "-map", "0:a", "-ac", "1", "-ar", "16000", wav])
        run(["whisper-cli", "-m", WHISPER_MODEL, "-f", wav, "-ml", "1", "-sow", "-oj", "-of", Path(td) / "w",
             "-l", "en", "-np"])
        segs = json.loads((Path(td) / "w.json").read_text())["transcription"]
    ww = [(norm_tok(s["text"]), s["offsets"]["from"] / 1000) for s in segs if norm_tok(s["text"])]
    wtok = [w for w, _ in ww]
    ours, owner = [], []
    for k, q in enumerate(cues):
        for i, wd in enumerate(" ".join(q["lines"]).split()):
            ours.append((norm_tok(wd), q["t0"] + 0.05 if i == 0 else None))
            owner.append(k)
    sm = difflib.SequenceMatcher(None, [o[0] for o in ours], wtok, autojunk=False)
    offs, worst = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for d in range(i2 - i1):
                if ours[i1 + d][1] is not None:
                    offs.append(ww[j1 + d][1] - ours[i1 + d][1])
                    q = cues[owner[i1 + d]]
                    worst.append((abs(offs[-1]), round(offs[-1], 2), round(ours[i1 + d][1], 2), " / ".join(q["lines"])))
    offs = np.array(offs)
    worst = [w[1:] for w in sorted(worst, reverse=True)[:10]]
    ratio = sm.ratio()
    return {"cue_starts_matched": int(len(offs)), "of_cues": len(cues), "token_match_ratio": round(ratio, 3),
            "median_abs_offset": round(float(np.median(np.abs(offs))), 3) if len(offs) else None,
            "p90_abs_offset": round(float(np.percentile(np.abs(offs), 90)), 3) if len(offs) else None,
            "mean_offset_whisper_minus_cue": round(float(offs.mean()), 3) if len(offs) else None,
            "worst_whisper_minus_cue": worst}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", default=STAGES, help=f"subset of {STAGES}")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--whisper", action="store_true", help="verify: check caption sync with whisper-cli")
    args = ap.parse_args()
    for s in args.stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s}; choose from {STAGES}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not on PATH")
    BUILD.mkdir(parents=True, exist_ok=True)
    plan = stage_plan(args.fps) if "plan" in args.stages else json.loads((BUILD / "plan.json").read_text())
    if "captions" in args.stages:
        stage_captions(plan)
    if "audio" in args.stages:
        stage_audio(plan)
    if "video" in args.stages:
        stage_video(plan, args.preset, args.crf)
    if "verify" in args.stages:
        rep = stage_verify(plan, args.whisper)
        if rep["issues"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
