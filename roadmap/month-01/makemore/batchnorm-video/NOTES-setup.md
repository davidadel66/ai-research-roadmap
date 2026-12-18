# BatchNorm video: setup, commands, TTS, and the common.py API

The video is an original ~15 min explainer on Batch Normalization, built on David's
makemore part 3 model. It is made with Manim Community Edition and narrated with the
open-source Kokoro-82M voice model. Everything lives in this folder (VD). The repo-root
Python project (`pyproject.toml`, `uv.lock`, `.venv`) is not touched.

## 1. Environment

| What | Value |
|---|---|
| Project | its own uv project: `VD/pyproject.toml`, `VD/uv.lock`, `VD/.venv` (Python 3.12.16, pinned in `.python-version`) |
| Manim | Community Edition 0.22.1 (+ manimpango 0.7.1), **no LaTeX** |
| TTS | `kokoro` 0.9.4 + `misaki` 0.9.4 (G2P), torch 2.15, `en_core_web_sm` 3.8.0 (spaCy model as a pinned wheel) |
| Math | matplotlib 3.11.2 mathtext, Computer Modern (`cm`) fontset |
| Homebrew (no sudo) | cairo 1.18.6, pango 1.59.0, pkgconf 3.0.11, espeak-ng 1.52.0 |
| Already present | ffmpeg, whisper.cpp 1.9.6 (`whisper-cli`) with `~/.local/share/whisper-models/ggml-large-v3-turbo-q5_0.bin` |
| Fonts (Pango, verified) | `Avenir Next` (text, weights NORMAL/MEDIUM/SEMIBOLD/BOLD), `Menlo` (code), CM via mathtext (equations) |

Recreate on a fresh machine:

```bash
brew install cairo pango pkg-config espeak-ng
cd roadmap/month-01/makemore/batchnorm-video
uv sync                      # builds VD/.venv from VD/uv.lock
uv run python tts.py voices  # first TTS call downloads Kokoro weights to ~/.cache/huggingface
```

Always run `uv run ...` from VD. If David's root `.venv` is active in the shell, uv prints a
"VIRTUAL_ENV does not match" warning and still uses VD/.venv. That is expected.

## 2. Commands

All commands run from VD. Replace `ch05`, the file and the class name with your chapter's.

```bash
# draft: 720p30, fast, cached (one media dir per chapter)
uv run manim render -qm --media_dir media/ch05 chapters/ch05_the_mechanics.py Ch05
#   -> media/ch05/videos/ch05_the_mechanics/720p30/Ch05.mp4

# final: 1920x1080, 60 fps
uv run manim render -qh -r 1920,1080 --fps 60 --media_dir media/ch05 chapters/ch05_the_mechanics.py Ch05
#   -> media/ch05/videos/ch05_the_mechanics/1080p60/Ch05.mp4

# last frame only (layout check, seconds)
uv run manim render -qm -s --media_dir media/ch05 chapters/ch05_the_mechanics.py Ch05

# render only some beats (others are skipped instantly; audio stays in sync)
BEATS=b03,b04 uv run manim render -qm --media_dir media/ch05 chapters/ch05_the_mechanics.py Ch05

# frames to inspect with the Read tool: one every 2 s + exact times + contact.png
tools/frames.sh media/ch05/videos/ch05_the_mechanics/720p30/Ch05.mp4 frames/ch05 2 12.5 31.0

# narration for a chapter: storyboard beats -> audio/ch05/bNN.wav + manifest.json
uv run python tts.py chapter ch05          # cached per beat; --force to redo
uv run python tts.py all                   # every chapter
```

Chapter file header (VD/chapters/chNN_slug.py):

```python
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *
```

Style test (every component and math feature): `uv run manim render -qm --media_dir
media/style_test style_test.py -a`, frames in `frames/style_test/<Scene>/`.

## 3. Narration (TTS)

**Model: Kokoro-82M** (hexgrad/Kokoro-82M, Apache-2.0, `kokoro` pip package, American
English `lang_code="a"`). It was chosen because it works on this Mac with no GPU or
compiler, runs about 5x faster than real time on the M3 Pro CPU, and its top voices are among
the most natural open-weight voices. No fallback model was needed.

How it is loaded safely:
- Only the official pip package runs. No code from the model repo is executed.
- The weights are `kokoro-v1_0.pth` (the repo ships no safetensors version). `KModel`
  loads them with `torch.load(..., weights_only=True)`, and voices load the same way.
- Files are cached in `~/.cache/huggingface` (outside the repo). After the first download,
  `tts.py` reads them from the cache and makes no network calls. It works with `HF_HUB_OFFLINE=1`.
- The voice file SHA-256 prefixes match the model card: af_heart `0ab5709b`,
  af_bella `8cb64e02`, am_michael `9a443b79`, am_fenrir `98e507ec`.
- espeak-ng fix: the `espeakng-loader` wheel has a broken baked-in data path, so
  `tts.py` points phonemizer at Homebrew's `libespeak-ng.dylib` and `espeak-ng-data` instead.

**Default voice: `af_heart`.** It is the model card's top-rated voice (grade A). Two other
facts support it:
- Voice scores: 9 voices were scored on the same audition paragraph with whisper word
  error rate, speaking rate, pitch variation and pause ratio. Every voice scored 0 word
  errors. af_heart was the most natural of the top two, with pitch variation of 3.1
  semitones (std) and 9.5 semitones (range).
- Speed: per-voice speed is calibrated so every shortlisted voice reads at about 155
  words/min. The real ch01 narration came out at 154 wpm, and the storyboard assumes 150.

| voice | card grade | speed | wpm | F0 median | F0 range (st) | WER |
|---|---|---|---|---|---|---|
| **af_heart** (default) | A | 0.92 | 161 | 200 Hz | 9.5 | 0 |
| af_bella | A- | 0.95 | 159 | 207 Hz | 8.8 | 0 |
| am_michael | C+ | 1.00 | 156 | 120 Hz | 10.3 | 0 |
| am_fenrir | C+ | 0.80 | 157 | 134 Hz | 14.6 | 0 |

`af_nicole` was rejected: it is whispery, slow (112 wpm) and pauses too much. `af_kore`,
`am_puck` and `af_aoede` read at about 185 to 205 wpm before slowing.

Auditions: `audition/<voice>.wav` has the same ~24 s paragraph from the video in the
four voices above. **Switching voice is one line:** `DEFAULT_VOICE = "af_heart"` at the top of
`tts.py` (or `--voice am_michael` per command). Blends also work, for example
`"af_heart,af_bella"` averages the two voices. Re-run `tts.py all`, and only changed beats
re-synthesise (the cache key includes voice and speed).

**Pronunciation lexicon (`lexicon.json`, 36 entries).** It is applied before synthesis with
whole-word matching that ignores case, unless an entry sets `"case": true`.
- `say` is a plain respelling, for example `"tanh" -> "tanch"`.
- `ipa` is an optional misaki phoneme string, used when present. For example
  `"Szegedy" -> sˈɛɡədi` becomes `[Szegedy](/sˈɛɡədi/)`, which keeps the original word
  for word timestamps.
- Every entry was checked by synthesising its test sentence, converting it to 16 kHz mono,
  transcribing it with whisper-cli and matching it against `expect`. Result: **36/36**
  (`uv run python tts.py lexicon-test`).
- Proper names use a whisper `prompt` so whisper can spell them. Whisper still writes the
  phonetic "Yoffi" for Ioffe, and that is accepted.
- The storyboard writes tanh as "tan h". Kokoro reads that as "tan H", which matches the
  script's intent. Raw "tanh" in other text is read as "tanch".
- Add an entry: give it `say` (and `ipa` if needed), `test` and `expect`, then run
  `tts.py lexicon-test --terms NewWord`.

Audio post-processing: silence is trimmed, then each clip gets 0.08 s of lead-in and
0.40 s of tail. Level is set to -20 dBFS RMS with a -1.5 dBFS peak ceiling, so all
beats sound equally loud. Output is 24 kHz mono 16-bit WAV.

`audio/chNN/manifest.json` is a JSON **list** of beat entries:
`{beat, file (relative), seconds, text, spoken_text, voice, speed, words: [{w, t0, t1}], key}`.
The `words` timestamps come from Kokoro's duration predictor, in seconds from the start
of the file.

Storyboard fields read by `tts.py` and `NarratedScene`:
- `chapters[]` with `id` (int 5 or "ch05"), `title`, optional `subtitle`, and `beats[]`.
- Each beat has `id` ("b01") and `narration`. `text`, `vo` and `script` are also accepted.
- Narration must have every `[NUM: ...]` placeholder replaced with spoken-word numbers before TTS.

## 4. common.py API (compact reference)

`from common import *` exports all of Manim plus everything below. Never use
MathTex, Tex, DecimalNumber, Integer, `include_numbers`, BraceLabel or BraceText,
because they need LaTeX. Don't `import math` after the star import. `math.sqrt` and
`math.pi` still work, because our `math` forwards to the stdlib module.

**Palette** (storyboard roles):
- `BG` #0F141C. `INK` #ECE6DA for text, curves and outlines. `MUTED` #6E7B8B for
  footnotes and dimmed items.
- `ACT` #2EC4B6 for activations. `XHAT` #9BE7E0 for normalized values. `GRAD` #FF9F1C for gradients.
- `STAT` #FFD166 for mu_B and sigma_B. BN blocks are gold-outlined. `RUN` #4CC9F0 for
  running stats and eval mode.
- `GAMMA` #8AC926. `BETA` #B388FF. `DANGER` #EF476F. `WEIGHT` #8D99AE.
- Structural colours: `PANEL`, `PANEL_2`, `GRID`, `AXIS`, `DIM` (secondary label text), `FAINT`.
- Aliases: `TEXT=INK`, `MU=SIGMA=STAT`, `HILITE=INK`. `DATA_NEG`/`DATA_POS` are the
  batch-matrix colours (ACT family, no red).

**Type:** `SIZE_TITLE 68, H1 48, H2 38, BODY 32, LABEL 26, SMALL 22, TINY 18 (minimum),
MATH 40, MATH_BIG 56, CODE 22`. `SANS="Avenir Next"`, `MONO="Menlo"`.

```text
txt(s, size=SIZE_BODY, color=INK, weight=NORMAL) -> Text      # smart apostrophes
mono(s, size=SIZE_CODE, color=INK) -> Text;  headline(s) -> Text at top
bullets([..], size, dot_color=ACT) -> VGroup (even baseline pitch)
text_baseline(mob) -> y;  align_baselines(*mobs, y=None) -> VGroup

math(expr, color=INK, scale=1, font_size=SIZE_MATH, tex_to_color=None) -> MathSVG
    expr is mathtext with or without $..$; cached under media/mathcache
  .get_part(sub, occurrence=None) -> VGroup   .set_color_by_tex({sub: color})
  .part_indices(sub)  .rules() (fraction/sqrt bars)  .glyphs()  .baseline  .align_baseline(y|mob)
math_row(*pieces, buff=None) -> VGroup on one baseline (MathSVG, Text, LiveNumber)
TransformMatchingGlyphs(a, b, **kw)  # morph equations by glyph identity
BN_MEAN BN_VAR BN_XHAT BN_Y BN_RUN_MEAN BN_RUN_VAR (storyboard notation), BN_COLORS
bn_equations(font_size) -> VGroup of the 4 training equations aligned on '='

LiveNumber(value, fmt="{:.2f}" | callable, size, color, font="math"|SANS, align="left")
  .set_value(v)  .track(tracker|callable)  .animate_value(v, run_time=..)  .baseline
Readout(label_tex, value, fmt, color, size) -> "mu = 0.00"; .number, .set_value, .track

class NarratedScene(Scene): chapter = "ch05"
  with self.beat("b03", min_dur=None, gap=None) as b:  # adds audio at the current time
      b.dur  b.elapsed  b.remaining  b.text  b.has_audio
      b.at("word or phrase", nth=1, end=False) -> seconds from beat start
      b.wait_until("phrase" | seconds)
  # on exit: waits out the audio; warns if visuals overran
  # no audio yet: duration = words / 2.6 + 0.5 s from the storyboard text
  self.title_card(number=None, title=None, subtitle=None, hold=1.6)  # lower-left card -> corner label
  self.set_chapter_label()  self.fade_all(keep=[..])  self.add_narration(wav)
ComponentAnimation(owner, update(owner, alpha), temps=(), on_finish=None, run_time=..)

panel(mob) pill(text, color, filled=False) focus_box(mob) underline(mob) arrow(a, b)
callout(text, target, direction) dim(*mobs) schematic_tag(mob, "schematic"|"illustration")
value_color(v, vmax) value_colors(arr, vmax) gaussian_pdf(x, mu, sd)
TANH_SAT=0.97  TANH_SAT_X=2.092  gauss_fraction_within(a, sd)  load_precomputed(name)
make_axes(x_range, y_range, width, height, x_labels=[..], y_labels=[..], x_title, y_title)

TanhPlot(x_max=6, width=7, height=3, inputs=None, outputs=True, show_grad=False, ...)   # tanh_rail
  .ax .curve .zones .zone_label .thresh_lines .guides .in_hist .out_hist(vertical) .curve_label
  .c2p(x,y) .point_on_curve(x) .sample_dots(xs, on="axis"|"curve"|"input") .project(dots, xs)
  .feed(xs, run_time=4)  .set_inputs(v)  .animate_inputs(v, run_time=2)
Histogram(data=None, x_range, bins=48, width=5, height=2.4, color=ACT, y_max=None,
          gaussian=False, mean_line=False, stats=False, sat_x=None, sat_readout=False,
          counts=None, vertical=False, x_ticks=None, label=None)
  .set_data(data|counts=, mean=, std=, sat=)  .animate_data(...)  .sweep([d0, d1, ..])  .morph_fn(...)
  .x_to_point(x, y)  .axis_line .bars .stats .sat_readout
HistogramRow(datasets, x_range=(-1,1), width=1.5, readout="sat"|"std"|"both"|None)
  .animate_data(list)  .set_data(list)  .align_under(net)  .hists .labels .readouts
BatchMatrix(values (B,N), width=None, cell=None, vmax=None, row_label="auto", col_label="auto")
  # Group, not VGroup; image mode when B*N > 400
  .cell(i,j) .row(i) .column(j) .highlight_column(j) .highlight_row(i) .recolor(v)
  .normalize_columns(target=None) -> (anim, xhat)  .focus_column(j)  .unfocus()
  .add_stat_rows()  .column_stats("mean"|"std")  .mark(mask)  .values
NetworkStrip(bn=False)                                     # network_strip (LayerStack alias)
  .emb .linears[6] .slots[6] .bns[6] .tanhs[5] .logits .wires .dim_labels .groups[5]
  .fill_bn()  .brackets()  .pulse(backward=False)  .anchor_xs()  .blocks  .blocks_of(k)  .block(l, k)
DotPlot(values, x_range, width=8, dot_r=0.07)              # number_line
  .animate_values(v) .shift_to_zero() .squeeze() .highlight(i) .ghost() .dots .mean_marker .sigma_bracket
GainDial(value=5/3, vmin=0, vmax=3, label="gain")  .animate_to(v)  .set_value(v)
TrainEvalSwitch(mode="train")  .flip(to=None)  .src_train .src_eval .bn .lever
ComputeGraph(nodes, edges)  .node(n) .edge(a, b) .pulse(path=None, backward=True)
bn_compute_graph()  # x -> mean -> minus -> square -> mean -> +eps -> sqrt -> divide -> x_hat
TitleCard(n, title, subtitle)  .intro() .outro();  ChapterLabel(n, title)
bn_block(w, h)  tanh_glyph(size)  fade_to(target, ref, e)
code_block(src, language="python", size=SIZE_CODE, line_numbers=False) -> Code (.code_lines[i])
code_highlight(code, [line_idx..]) -> bars to add behind lines
```

Example scene:

```python
class Ch02(NarratedScene):
    chapter = "ch02"
    def construct(self):
        self.title_card()
        x = np.random.default_rng(0).standard_normal(5000)   # use load_precomputed(...) in real chapters
        with self.beat("b01") as b:
            rail = TanhPlot(inputs=x).shift(LEFT)
            self.play(FadeIn(rail), run_time=0.25 * b.dur)
            b.wait_until("ride")                     # a word from this beat's narration
            self.play(rail.feed(x[:60]), run_time=max(1, min(4, b.remaining)))
        with self.beat("b02") as b:
            self.play(rail.animate_inputs(3 * x), run_time=2)
```

## 5. Gotchas (all handled in common.py; know them when writing custom code)

1. **AnimationGroup, LaggedStart or Succession over parts of a component** moves those parts
   into a new top-level Group. This changes z-order: a block's opaque box can cover its
   icon, and faded helpers can reappear. For animations inside a component, use the
   component's own method or `ComponentAnimation`. For whole top-level mobjects, groups are fine.
2. **Scene.add_sound is silently dropped after a cached play()**, which is a Manim 0.22
   behaviour. NarratedScene uses `add_narration`, which survives the cache. Re-renders
   with caching were verified to keep their audio.
3. **Don't swap a mobject's submobjects mid-animation**, because the old ones keep drawing.
   LiveNumber reuses a glyph pool for this reason.
4. **BatchMatrix in image mode is a Group.** Combine it with `Group(M, other)`, not VGroup.
5. **Data rule (storyboard):** a visual that does not use VD/precomputed data needs a
   `schematic_tag(mob, "illustration")`.
6. **Content rule:** never show BatchNorm backward-pass gradient formulas.
   `ComputeGraph.pulse` shows the gradient flow only.
