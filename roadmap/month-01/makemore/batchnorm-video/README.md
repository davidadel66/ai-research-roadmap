# Batch Normalization, explained

An original 17-minute explainer on Batch Normalization, made to go with Andrej Karpathy's
*makemore part 3* lecture. Its running example is **your** model: the character-level MLP on
`names.txt` with five `Linear -> BatchNorm1d -> Tanh` blocks and 47,024 parameters. Every
histogram, curve and number on screen comes from that model (`precomputed/*.json`). Anything
that is not real data is tagged *illustration* or *schematic*.

The animation is Manim Community Edition and the narration is Kokoro-82M, an open-weight
neural TTS model. Both run locally on this Mac.

**Watch:** `media/final/batchnorm-explained.mp4`. It has chapter markers and a soft English
subtitle track. Toggle the captions in the player (QuickTime: View > Subtitles; VLC: Subtitle >
Sub Track). The mp4 muxer marks the only subtitle track as enabled, so some players start with
captions on. The same captions are also in `media/final/batchnorm-explained.srt`.

| | |
|---|---|
| Duration | **17:05** (1025.18 s, 61,511 frames) |
| Video | 1920x1080, 60 fps, H.264 High, yuv420p, BT.709 (converted from Manim's BT.601 output and tagged) |
| Audio | AAC-LC 48 kHz stereo 192 kb/s; **-16.1 LUFS** integrated, true peak **-4.0 dBTP**, LRA 4.0 LU (two-pass `loudnorm`; target -16 LUFS, ceiling -1.5 dBTP) |
| Captions | 270 cues, at most 2 lines of 42 characters each, each cue at most 6 s; soft `mov_text` track plus `.srt` |
| Narration | Kokoro-82M, voice **af_heart** (American English, speed 0.92, about 155 words/min) |

## Chapters

| # | Start | Chapter | Length |
|---|---|---|---|
| 1 | 0:00 | Deep nets break | 1:07 |
| 2 | 1:06 | The Goldilocks zone | 1:13 |
| 3 | 2:20 | Why careful init isn't enough | 1:05 |
| 4 | 3:24 | The big idea | 1:25 |
| 5 | 4:50 | The mechanics | 1:28 |
| 6 | 6:18 | Gamma and beta | 1:23 |
| 7 | 7:41 | Why the bias disappears | 0:45 |
| 8 | 8:27 | The weird side effect | 1:05 |
| 9 | 9:32 | Inference: no batch | 1:48 |
| 10 | 11:19 | Where it goes | 0:49 |
| 11 | 12:09 | Its effect on training | 1:10 |
| 12 | 13:18 | Why it really works | 1:22 |
| 13 | 14:41 | Beyond BatchNorm | 1:10 |
| 14 | 15:50 | Recap | 1:14 |

The video deliberately leaves out the BatchNorm backward-pass formulas. Chapter 14 hands
them to you as the "backprop ninja" exercise.

## Narration: model and voice

- **Model:** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (`kokoro` 0.9.4 pip
  package + `misaki` G2P + espeak-ng). It is an 82M-parameter StyleTTS2-style model that runs
  on the CPU about 5x faster than real time. Weights are cached in `~/.cache/huggingface`
  (outside the repo) and loaded with `torch.load(..., weights_only=True)`. Only the official
  pip package runs.
- **Voice:** `af_heart`, the model card's top-rated voice. Nine voices were scored on the same
  paragraph (whisper word error rate, speaking rate, pitch variation). Details are in
  `NOTES-setup.md` section 3.
- **Pronunciation:** `lexicon.json` holds the shared respellings (36 terms, each checked with
  whisper), for example PyTorch, tanh, Ioffe, Szegedy and ReLU. `audio/chNN/overrides.json`
  holds per-chapter fixes. Every beat was transcribed with whisper-cli and checked against
  the script (`audio/chNN/qa.json`).

### Switch the voice

1. Listen to `audition/af_heart.wav`, `af_bella.wav`, `am_michael.wav` and
   `am_fenrir.wav`. They read the same ~24 s paragraph.
2. Edit one line at the top of `tts.py`: `DEFAULT_VOICE = "af_heart"`. Blends work too, for
   example `"af_heart,af_bella"`. Per-voice speeds that keep about 155 wpm are in `VOICE_SPEED`.
3. Run `./build.sh narrate render assemble`. The narrate stage sees that the voice changed and
   re-synthesises every chapter. The scenes are timed by the narration (`NarratedScene`), so
   the animation re-times itself, and the captions follow the new word timestamps.
4. Check the QA reports (`audio/chNN/qa.json` or `qa_report.json`). The respelling overrides
   were tuned by ear for af_heart, so another voice may need a few new ones.

## Rebuild

```bash
cd roadmap/month-01/makemore/batchnorm-video
./build.sh                                # env -> precompute -> narrate -> render -> assemble
./build.sh render assemble                # only these stages
CHAPTERS="ch05" ./build.sh render assemble   # re-render one chapter, then re-assemble
FORCE=1 CHAPTERS="ch09" ./build.sh narrate   # re-synthesise one chapter's narration
WHISPER=1 ./build.sh assemble             # also check caption sync against whisper-cli
```

Every stage is cached and skips work that is already up to date.

| Stage | What it does | Time on the M3 Pro |
|---|---|---|
| `env` | checks the Homebrew packages (cairo, pango, pkgconf, espeak-ng, ffmpeg, whisper-cpp), then `uv sync --frozen` builds `VD/.venv`. The repo-root env is never used. | seconds |
| `precompute` | `precompute/make_stats.py` + `ch11_extra.py`: seeded runs of your model -> `precomputed/*.json` | ~5 min (only if files are missing) |
| `narrate` | each chapter's driver (`tools/*narration*.py`, `audio/chNN/*.py`): Kokoro synthesis, overrides, padding, loudness, whisper QA | ~1-2 min per chapter |
| `render` | Manim at 1920x1080, `FPS` (60), `JOBS` (3) chapters in parallel. A chapter re-renders when its scene, `common.py`, storyboard, audio manifest or data is newer than its mp4 | ~8 min for all 14 |
| `assemble` | `tools/assemble.py`: captions, chapters, loudness, one-pass encode, verification | ~6 min (encode ~4.5 min) |

How `assemble` works (`tools/assemble.py`, stages `plan captions audio video verify`):

- **Plan.** It probes every render and finds each narration clip inside the chapter's own
  audio track by normalised cross-correlation. All 91 clips matched with NCC 1.000, so the
  caption times are exact rather than estimated.
- **Captions.** Kokoro's word timestamps are aligned to the script text, where TTS respellings
  like "pie torch" map back to "PyTorch". The spoken forms are then rewritten for reading
  (`tools/caption_display.json`, for example "zero point one" -> "0.1", "model dot eval" ->
  "model.eval()"). Cues come from an optimal split: break at sentence and clause ends, never
  end a line on "the" or "of", and keep "batch norm" together.
- **Audio.** Each chapter's audio is padded or trimmed to exactly its video length at 48 kHz
  (800 samples per frame), so A/V sync cannot drift across chapters. Then two-pass `loudnorm`
  runs on the whole programme. The narration needed +4.6 dB, which would overshoot the peak
  limit, so loudnorm used its dynamic mode. LRA stayed at about 4 LU, so the dynamics are
  essentially unchanged. The mono narration goes out as stereo, with each channel at -3 dB
  (ffmpeg's standard upmix). Loudness is the same when measured as stereo, and the true peak
  comes out lower (-4.0 dBTP).
- **Video.** It concatenates all 14 renders in one libx264 pass (CRF 18, `-tune animation`)
  with a keyframe at every chapter start. It also converts Manim's untagged BT.601 YUV to
  tagged BT.709, so the palette colours come out exactly right in players.
- **Verify.** It checks the stream formats, frame count, chapters, decoded loudness and true
  peak, palette colours and caption rules. The results are in `media/final/build/verify.json`.

## File layout

```text
batchnorm-video/                 (VD; its own uv project: pyproject.toml, uv.lock, .venv)
  build.sh                       end-to-end rebuild
  README.md                      this file
  NOTES-setup.md                 environment, commands, TTS details, common.py API, gotchas
  common.py                      shared Manim toolkit (palette, type, components, NarratedScene)
  tts.py  lexicon.json           Kokoro wrapper (DEFAULT_VOICE) + pronunciation lexicon
  script/                        script.md, storyboard.json (beats + narration), CHANGES.md
  precompute/                    make_stats.py, ch11_extra.py (real data from your model)
  precomputed/*.json             the data every chart reads            (generated, git-ignored)
  chapters/chNN_slug.py          one Manim scene per chapter
  audio/chNN/                    bNN.wav + manifest.json + qa.json     (generated, git-ignored)
             overrides.json, *.py   chapter respellings + narration drivers (tracked)
  audition/<voice>.wav           voice auditions                       (generated, git-ignored)
  tools/
    assemble.py                  final assembly (this README, "Rebuild")
    caption_display.json         spoken -> written forms for captions
    render_one.sh                render one chapter at final quality (FPS=60|30)
    render_progress.sh           seconds rendered so far per chapter
    frames.sh                    extract frames + contact sheet for inspection
    narrate_ch01.py, chNN_narration.py, ch06_audio.py   narration drivers for ch01-03, 06, 07, 09
                                 (ch04, 05, 08, 10-14 keep theirs in audio/chNN/)
  media/                         (generated, git-ignored)
    chNN/videos/.../1080p60/     chapter renders (mp4 + Manim's wav)
    final/batchnorm-explained.mp4   the video
    final/batchnorm-explained.srt   captions
    final/build/                 plan.json, cues.json, chapters.ffmeta, loudnorm.json, verify.json,
                                 master.wav + norm.wav (~200 MB each; safe to delete, `assemble` remakes them)
    logs/                        render and encode logs
  frames/                        inspection frames (generated, git-ignored)
```

## Licences and credits

- **Kokoro-82M** weights and the `kokoro` package: Apache-2.0 (hexgrad). `misaki` G2P: Apache-2.0.
- **Manim Community Edition**: MIT.
- Tools used to build it, not shipped inside the video: espeak-ng (GPL-3.0, phonemizer
  back end), FFmpeg/x264 (GPL build from Homebrew), whisper.cpp (MIT, QA only), matplotlib
  (PSF-style licence, equation glyphs).
  Fonts: Avenir Next (macOS system font), Menlo, Computer Modern via matplotlib mathtext.
- `names.txt` comes from Karpathy's makemore repository (MIT).
- Content is original: our own visual style and our own wording. Karpathy's lecture is
  paraphrased, never quoted, and no frames or audio from it are used. Papers cited on screen:
  Ioffe & Szegedy 2015, He et al. 2015 (ResNet), Ba, Kiros & Hinton 2016 (LayerNorm),
  Santurkar et al. 2018, Zhang & Sennrich 2019 (RMSNorm).
