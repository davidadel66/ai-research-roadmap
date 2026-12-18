"""Chapter 5 - The mechanics.

One real batch (bn_mechanics.json: 32 examples x 100 neurons, BN layer 1 input of the
fully trained BN model) is normalised by hand: pick neuron 28, compute its batch mean
and (biased) batch variance, shift and squeeze it into x-hat, then let every other
column do the same. Ends with why epsilon sits under the square root (illustration).

Narration: audio/ch05/bNN.wav (storyboard beats) plus two chapter-local extra clips,
made by audio/ch05/narrate_ch05.py (timestamps: audio/ch05/extras.json):
  b03_sigma.wav ("Its square root, sigma, is the spread."), placed inside b03 when the
    variance square unfolds into the +-sigma bracket;
  b08_rows.wav ("Without epsilon, their tiny differences get blown up a thousand times.
    With it, only about three hundred."), played right after b08's own audio while the
    two rows (without / with epsilon) run.

Render (from VD):
  uv run manim render -qm --media_dir media/ch05 chapters/ch05_the_mechanics.py Ch05TheMechanics
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

# =============================================================================
# Real data (VD/precomputed/bn_mechanics.json)
# =============================================================================
MECH = load_precomputed("bn_mechanics")
X = np.array(MECH["x"], float)            # (32, 100) Linear(30->100) outputs = BN input
XN = np.array(MECH["x_hat"], float)       # (32, 100) normalised (PyTorch, training mode)
J = int(MECH["highlight"]["col"])         # hero neuron: 28
COL = X[:, J]                             # its 32 values
CTX, TGT = MECH["contexts"], MECH["targets"]
EPS = float(MECH["eps"])                  # 1e-5
HL = MECH["highlight"]
MEAN_J, VAR_J, SD_J = float(HL["mean"]), float(HL["var"]), float(HL["std"])   # 2.836, 5.896, 2.428
SUM_J = float(COL.sum())                                      # 90.76 (sum of the 32 values)
SSQ_J = float(((COL - COL.mean()) ** 2).sum())                # 188.66 (sum of squared deviations)
assert abs(COL.mean() - MEAN_J) < 1e-3 and abs(COL.var() - VAR_J) < 2e-3
B, N = X.shape
VMAX = 2.5                                # heatmap colour scale (values beyond saturate; 2.5 shows the per-neuron stripes)
K_WORK = int(np.argmax(COL))              # worked example for the variance: x = 7.59
DEV_K = float(COL[K_WORK] - MEAN_J)       # 4.76 -> squared 22.6

# Illustration data for the epsilon beats (seeded, not from the model)
_rng = np.random.default_rng(11)
CONST = 1.3                                                   # the constant column value
SPREAD = np.clip(CONST + 0.6 * _rng.standard_normal(32), -2.8, 2.8)
_n = _rng.standard_normal(32)
_n = (_n - _n.mean()) / _n.std() * 1e-3                       # sample std exactly 0.001
NEAR = CONST + _n                                             # near-identical column
XN_NOEPS = (NEAR - NEAR.mean()) / NEAR.std()                  # std 1.00: noise blown up 1000x
XN_EPS = (NEAR - NEAR.mean()) / np.sqrt(NEAR.var() + EPS)     # std 0.30
STD_NOEPS, STD_EPS = float(XN_NOEPS.std()), float(XN_EPS.std())
GAIN_NOEPS = 1.0 / float(NEAR.std())                          # 1000x
GAIN_EPS = 1.0 / float(np.sqrt(NEAR.var() + EPS))             # ~302x (cap 1/sqrt(eps) = 316x)

# storyboard variance with plain parentheses (mathtext shrinks \left( \right) here);
# thin spaces around 1/32 so its focus box (b04) clears '=' and the sum's 'i=1'
VAR_EXPR = r"\sigma_{\mathcal{B}}^{2} = \,\dfrac{1}{32}\;\sum_{i=1}^{32} (x_i - \mu_{\mathcal{B}})^{2}"
SQDEV = r"(x_i - \mu_{\mathcal{B}})^{2}"
XN_EXPR = r"\hat{x}_i = \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^{2}}}"
ZERO_EXPR = r"\sigma_{\mathcal{B}}^{2} = 0 \;\Rightarrow\; \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{0}}"
SAFE_EXPR = r"\sigma_{\mathcal{B}}^{2} = 0 \;\Rightarrow\; \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{0 + \epsilon}} = 0"
EQ0_FS = 34                      # font size of the zero / safe equations (b07, b08)

# Layout
BIG_W = 9.86                     # matrix width in b01 / b06 (cell pitch ~0.099)
BIG_LEFT, BIG_TOP = -3.9, 2.62   # row labels + legend keep >= 0.6 units from the left edge
THUMB_K = 0.45                   # thumbnail scale (b02-b05)
THUMB_LEFT, THUMB_TOP = -6.62, 2.95
LINE_Y = -0.55                   # number line height (b02-b05)
STRIP_TOP = -1.74                # top of the squares strip (b03)
ROW_Y = (-1.95, -2.55, -3.15)    # worked arithmetic rows (b03): mu, sigma^2, sigma
FAN_LO, FAN_HI = 0.16, 1.22      # deviation fan levels above the dots (b03), right side
FAN_L_LO, FAN_L_HI = FAN_LO + 0.05, FAN_HI - 0.12   # left side: offset so the two longest never join
FAN_GAP = 0.045                  # each deviation line stops this far short of mu (guide stays visible)
RIGHT_EDGE = 6.4                 # keep text left of this x (5% title-safe at 16:9 is x <= 6.40)
SQ_K = 0.35                      # squares are drawn at 0.35x the number-line scale

# b08 two-row comparison (same x scale): row A = without eps, row B = with eps
ROW_A_Y, ROW_B_Y = -0.45, -2.15
ROWS_X, ROWS_W = -2.6, 7.0
RP_X = 1.4                       # left edge of the right-hand panel (b08)

# Extra narration clip(s), made by audio/ch05/narrate_ch05.py
EXTRAS_FILE = AUDIO_DIR / "ch05" / "extras.json"
EXTRA_EST = {"b03_sigma": {"square": 0.28, "root": 0.77, "sigma": 1.22, "spread": 2.14, "_end": 2.88},
             "b08_rows": {"without": 0.05, "tiny": 1.41, "differences": 1.8, "blown": 2.55, "thousand": 3.08,
                          "with": 4.63, "three": 5.93, "hundred": 6.2, "_end": 6.79}}


def _load_extras() -> dict:
    try:
        return json.loads(EXTRAS_FILE.read_text())
    except Exception:
        return {}


# =============================================================================
# Small chapter helpers (chapter-local; common.py is read-only for chapters)
# =============================================================================
def _remember(m):
    for s in m.family_members_with_points():
        if not hasattr(s, "_base_fill"):
            s._base_fill = float(s.get_fill_opacity())
            s._base_stroke = float(s.get_stroke_opacity())


def set_alpha(mob, a: float):
    """Scale every fill/stroke opacity in mob's family by a (relative to its base)."""
    _remember(mob)
    for s in mob.family_members_with_points():
        s.set_fill(opacity=s._base_fill * a, family=False)
        s.set_stroke(opacity=s._base_stroke * a, family=False)
    return mob


def tween(mob, fn, **kw):
    """UpdateFromAlphaFunc with a smooth default (fn(mob, alpha))."""
    kw.setdefault("rate_func", smooth)
    return UpdateFromAlphaFunc(mob, fn, **kw)


def fade_comp(owner, part, a0: float, a1: float, **kw):
    """Fade a part of a component in place (no re-parenting)."""
    def upd(m, a):
        set_alpha(part, a0 + (a1 - a0) * a)
    kw.setdefault("rate_func", smooth)
    return ComponentAnimation(owner, upd, **kw)


def place_matrix(M, left: float, top: float, width: float, **kw):
    """Move + scale a BatchMatrix so its cell frame has this left/top/width."""
    st = {}

    def upd(m, a):
        if not st:
            st["w0"] = m.frame.width
            st["l0"], st["t0"] = m.frame.get_left()[0], m.frame.get_top()[1]
        w = st["w0"] + (width - st["w0"]) * a
        l = st["l0"] + (left - st["l0"]) * a
        t = st["t0"] + (top - st["t0"]) * a
        m.scale(w / m.frame.width, about_point=m.frame.get_corner(UL))
        m.shift(np.array([l, t, 0]) - m.frame.get_corner(UL))
    kw.setdefault("rate_func", smooth)
    return UpdateFromAlphaFunc(M, upd, **kw)


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def lag_alpha(a, k, n, lag):
    """Local alpha of item k of n in a LaggedStart-style schedule (lag_ratio = lag)."""
    d = 1.0 / (1 + (n - 1) * lag)
    return float(np.clip((a - k * lag * d) / d, 0, 1))


def square_pts(x_anchor, y_top, w, h, sign=1.0):
    """Corners of a w x h rectangle hanging down from y_top, extending from x_anchor
    to the right (sign > 0) or left (sign < 0)."""
    x2 = x_anchor + sign * w
    return [[x_anchor, y_top, 0], [x2, y_top, 0], [x2, y_top - h, 0], [x_anchor, y_top - h, 0],
            [x_anchor, y_top, 0]]


def seg(color, width: float, opacity: float = 1.0) -> VMobject:
    """A 2-point polyline (safe to set to zero length, unlike Line)."""
    m = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity, fill_opacity=0)
    m.set_points_as_corners([ORIGIN, RIGHT * 1e-4])
    return m


def set_seg(m: VMobject, p0, p1) -> VMobject:
    p0, p1 = np.array(p0, float), np.array(p1, float)
    if np.linalg.norm(p1 - p0) < 1e-4:
        p1 = p0 + RIGHT * 1e-4
    m.set_points_as_corners([p0, p1])
    return m


def open_fraction(eq: MathSVG, gap: float) -> MathSVG:
    """Push a fraction's denominator down by `gap` so the fraction bar and a square-root
    overbar right under it don't read as one double rule. Baseline is preserved."""
    rules = eq.rules()
    if not len(rules):
        return eq
    base = eq.baseline
    bar = max(rules, key=lambda r: r.width)            # fraction bar = widest rule
    y, xl, xr = bar.get_center()[1], bar.get_left()[0] - 0.05, bar.get_right()[0] + 0.05
    for sm in eq.submobjects:
        if sm is bar:
            continue
        if sm.get_center()[1] < y and sm.get_left()[0] >= xl and sm.get_right()[0] <= xr:
            sm.shift(DOWN * gap)
    eq._depth_frac = (base - eq.get_bottom()[1]) / max(eq.height, 1e-9)
    return eq


def frac_parts(eq: MathSVG) -> tuple[VGroup, VGroup, VGroup]:
    """(rest, denominator, tail) of an equation with one fraction: the denominator is
    everything under the widest rule (the fraction bar), the tail everything right of it.
    (get_part can grab the fraction bar instead of a sqrt overbar, so select by position.)"""
    bar = max(eq.rules(), key=lambda r: r.width)
    y, xl, xr = bar.get_center()[1], bar.get_left()[0] - 0.05, bar.get_right()[0] + 0.05
    den = [sm for sm in eq.submobjects
           if sm is not bar and sm.get_center()[1] < y and sm.get_left()[0] >= xl and sm.get_right()[0] <= xr]
    tail = [sm for sm in eq.submobjects if sm.get_left()[0] > xr]
    rest = [sm for sm in eq.submobjects if all(sm is not d for d in den + tail)]
    return VGroup(*rest), VGroup(*den), VGroup(*tail)


def early(frac: float):
    """rate_func that finishes in the first `frac` of the run."""
    return lambda t: smoothstep(t / frac)


def late(frac: float):
    """rate_func that runs in the last `frac` of the run."""
    return lambda t: smoothstep((t - (1 - frac)) / frac)


def hero_xhat(expr: str, font_size: float) -> MathSVG:
    eq = math(expr, font_size=font_size, tex_to_color=BN_COLORS)
    return open_fraction(eq, 0.12 * font_size / 44)


def eps_label(words: str, color, size=SIZE_LABEL, weight=MEDIUM, tail: str = "") -> VGroup:
    """'without ϵ' etc.: the epsilon is mathtext, so it matches the formula's glyph."""
    parts = [txt(words, size=size, color=color, weight=weight),
             math(r"\epsilon", font_size=size * 1.2, color=color)]
    if tail:
        parts.append(txt(tail, size=size, color=color, weight=weight))
    return math_row(*parts, buff=0.1)


class Ch05TheMechanics(NarratedScene):
    chapter = "ch05"

    # ------------------------------------------------------------------ build
    def construct(self):
        self.extras = _load_extras()
        self.title_card(hold=0.5)
        self.b01_matrix()
        self.b02_pick_column()
        self.b03_mean_var()
        self.b04_biased()
        self.b05_standardize()
        self.b06_all_columns()
        self.b07_zero_variance()
        self.b08_epsilon()
        self.pad_audio_to_end()

    @contextmanager
    def beat(self, beat_id: str, min_dur: float | None = None, gap: float | None = None):
        with super().beat(beat_id, min_dur=min_dur, gap=gap) as b:
            logger.info(f"ch05 beat {beat_id} starts at {self.time:.2f}s")
            yield b

    def pad_audio_to_end(self, secs: float = 2.0):
        """Silent tail so the audio track lasts as long as the video (the last beat's gap
        and fade are silent); keeps later chapters in sync when joined with ffmpeg concat."""
        import wave
        f = MEDIA_DIR / "ch05" / "_pad_silence_24k.wav"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(f), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
                w.writeframes(b"\x00\x00" * int(24000 * secs))
        self.add_narration(str(f), time_offset=-secs)

    # ---- extra narration clips (not part of a storyboard beat) ----------------
    def start_extra(self, name: str) -> dict:
        """Play an extra clip now; returns a handle for wait_extra()."""
        info = self.extras.get(name)
        h = {"t0": self.time, "words": [], "seconds": EXTRA_EST[name]["_end"], "est": EXTRA_EST[name]}
        f = EXTRAS_FILE.parent / info["file"] if info else None
        if info and f.exists():
            self.add_narration(str(f))
            h.update(words=info.get("words", []), seconds=float(info["seconds"]))
            logger.info(f"ch05 extra {name} starts at {self.time:.2f}s ({h['seconds']:.2f}s)")
        else:
            logger.warning(f"ch05: extra clip {name} missing; run audio/ch05/narrate_ch05.py")
        return h

    def wait_extra(self, h: dict, word: str) -> None:
        t = next((w["t0"] for w in h["words"] if w["w"].lower().strip(".,") == word), h["est"][word])
        dt = h["t0"] + t - self.time
        if dt > 1e-3:
            self.wait(dt)

    # ------------------------------------------------------------------ b01
    def b01_matrix(self):
        M = BatchMatrix(X, width=BIG_W, vmax=VMAX, row_label=None, col_label=None)
        M.shift(np.array([BIG_LEFT, BIG_TOP, 0]) - M.frame.get_corner(UL))
        self.M = M
        F = M.frame
        M._alpha = np.zeros((B, N))
        M._paint(M.values)

        # rulers + dimension labels
        r_x = F.get_right()[0] + 0.2
        vrule = VGroup(Line([r_x, F.get_top()[1], 0], [r_x, F.get_bottom()[1], 0], color=DIM, stroke_width=2),
                       Line([r_x - 0.07, F.get_top()[1], 0], [r_x + 0.07, F.get_top()[1], 0], color=DIM, stroke_width=2),
                       Line([r_x - 0.07, F.get_bottom()[1], 0], [r_x + 0.07, F.get_bottom()[1], 0], color=DIM, stroke_width=2))
        vlab = txt("batch: 32 examples", size=SIZE_SMALL, color=DIM).rotate(-PI / 2).next_to(vrule, RIGHT, buff=0.14)
        t_y = F.get_top()[1] + 0.2
        hrule = VGroup(Line([F.get_left()[0], t_y, 0], [F.get_right()[0], t_y, 0], color=DIM, stroke_width=2),
                       Line([F.get_left()[0], t_y - 0.07, 0], [F.get_left()[0], t_y + 0.07, 0], color=DIM, stroke_width=2),
                       Line([F.get_right()[0], t_y - 0.07, 0], [F.get_right()[0], t_y + 0.07, 0], color=DIM, stroke_width=2))
        hlab = txt("features: 100 neurons", size=SIZE_SMALL, color=DIM).next_to(hrule, UP, buff=0.12)

        # row labels for rows 0-7 (fanned out with leader lines), '.' = start of name
        labels, leaders = VGroup(), VGroup()
        lx = F.get_left()[0] - 0.62
        for i in range(8):
            col = INK if i == 0 else DIM
            t = mono(f"{CTX[i]} → {TGT[i]}", size=SIZE_TINY, color=col)
            t.move_to([0, F.get_top()[1] - 0.14 - i * 0.3, 0], aligned_edge=RIGHT).set_x(lx - t.width / 2)
            labels.add(t)
            y_row = M.cell_center(i, 0)[1]
            leaders.add(Line([lx + 0.08, t.get_center()[1], 0], [F.get_left()[0] - 0.05, y_row, 0],
                             color=INK if i == 0 else FAINT, stroke_width=1.5))
        legend = txt("'.' = start of name", size=SIZE_TINY, color=MUTED)
        legend.next_to(labels, DOWN, buff=0.22).align_to(labels, RIGHT)
        head = txt("context → next", size=SIZE_TINY, color=MUTED).next_to(labels, UP, buff=0.2).align_to(labels, RIGHT)
        self.b01_decor = VGroup(vrule, vlab, hrule, hlab, labels, leaders, legend, head)

        # mini pipeline: Linear(30->100) -> [x] -> BatchNorm (dashed: not applied yet) -> tanh
        lin = VGroup(RoundedRectangle(width=2.5, height=0.62, corner_radius=0.12, stroke_color=WEIGHT,
                                      stroke_width=2.5, fill_color=WEIGHT, fill_opacity=0.14),
                     txt("Linear 30→100", size=SIZE_SMALL, color=INK))
        bnb = VGroup(DashedVMobject(RoundedRectangle(width=2.0, height=0.62, corner_radius=0.12, stroke_color=STAT,
                                                     stroke_width=2.5), num_dashes=34),
                     txt("BatchNorm", size=SIZE_SMALL, color=STAT))
        tnh = VGroup(RoundedRectangle(width=0.95, height=0.62, corner_radius=0.12, stroke_color=INK, stroke_width=2),
                     tanh_glyph(0.44))
        lin[1].move_to(lin[0]); bnb[1].move_to(bnb[0]); tnh[1].move_to(tnh[0])
        row = VGroup(lin, bnb, tnh).arrange(RIGHT, buff=1.6)
        tnh.shift(LEFT * 0.9)
        row.move_to([F.get_center()[0], -2.35, 0])
        w1 = Arrow(lin.get_right(), bnb.get_left(), buff=0.08, color=DIM, stroke_width=2.5,
                   max_tip_length_to_length_ratio=0.12, tip_length=0.14)
        w2 = Arrow(bnb.get_right(), tnh.get_left(), buff=0.08, color=DIM, stroke_width=2.5,
                   max_tip_length_to_length_ratio=0.3, tip_length=0.14)
        tap = 0.5 * (lin.get_right() + bnb.get_left())
        pipe = VGroup(lin, w1, bnb, w2, tnh)
        self.pipe = pipe

        with self.beat("b01", gap=0.3) as b:
            # rows assemble top to bottom (slight left-to-right skew)
            ii = np.arange(B)[:, None] / (B - 1)
            jj = np.arange(N)[None, :] / (N - 1)
            start = 0.78 * ii + 0.12 * jj

            def reveal(m, a):
                m._alpha = np.clip((a - start) / 0.1, 0, 1)
                m._paint(m.values)
            self.add(M)
            self.play(ComponentAnimation(M, reveal, run_time=2.9, rate_func=linear))
            b.wait_until("thirty-two")
            self.play(Create(vrule), FadeIn(vlab, shift=0.1 * DOWN),
                      LaggedStart(*[AnimationGroup(Create(ld), FadeIn(t)) for ld, t in zip(leaders, labels)],
                                  lag_ratio=0.12),
                      FadeIn(head), run_time=1.3)
            self.play(FadeIn(legend), run_time=0.4)
            b.wait_until("hundred")
            self.play(Create(hrule), FadeIn(hlab, shift=0.1 * UP), run_time=1.0)
            # one cell: example 0 ('..s -> h'), neuron 28
            b.wait_until("Each cell")
            cell_box = SurroundingRectangle(M.cell(0, J), color=INK, buff=0.03, stroke_width=2.5)
            self.play(Create(cell_box), Indicate(labels[0], color=INK, scale_factor=1.1), run_time=0.5)
            chip = M.cell(0, J)
            self.add(chip)
            val = math(f"{COL[0]:.2f}", font_size=30, color=ACT)
            self.play(FadeIn(pipe, lag_ratio=0.15), run_time=0.6)
            chip_t = Square(0.34, stroke_color=INK, stroke_width=2, fill_color=value_color(COL[0], VMAX),
                            fill_opacity=1).move_to(tap)
            val.next_to(chip_t, UP, buff=0.14)
            b.wait_until("linear")
            self.play(Transform(chip, chip_t, path_arc=-0.5), Indicate(lin, color=WEIGHT, scale_factor=1.06),
                      run_time=0.8)
            self.play(FadeIn(val, shift=0.1 * UP), run_time=0.4)
            b.wait_until("before")
            self.play(Indicate(bnb, color=STAT, scale_factor=1.08), run_time=0.9)
            self.b01_cell = VGroup(cell_box, chip, val)

    # ------------------------------------------------------------------ b02
    def b02_pick_column(self):
        M = self.M
        # range covers the raw values (-1.8..7.6) and the shifted ones (-4.6..4.8) without clipping
        dp = DotPlot(COL, x_range=(-5, 8), width=12.4, dot_r=0.085, ticks=list(range(-5, 9)))
        dp.shift(np.array([0, LINE_Y, 0]) - dp.line.get_center())
        self.dp = dp
        self.kx = dp.line.get_length() / 13.0
        # the built-in mu / +-sigma labels are replaced by live readouts below
        set_alpha(dp.mean_marker, 0)
        set_alpha(dp.sigma_bracket, 0)
        set_alpha(VGroup(dp.line, dp.tick_marks, dp.tick_labels), 0)
        for d in dp.dots:               # hidden until each one peels off its cell
            d.set_fill(opacity=0)
        targets = dp.positions(COL)
        axis_name = math("x", font_size=32, color=ACT).next_to(dp.line, RIGHT, buff=0.25)
        self.axis_name = axis_name
        tag = txt("neuron 28", size=SIZE_SMALL, color=DIM)
        # (the "all 100 columns in one call" code note lives in b06, where the narration says it)

        with self.beat("b02", gap=0.35) as b:
            # one column at a time: a cursor steps across the columns
            scan = M.highlight_column(0, color=STAT)
            xs = [M.cell_center(0, j)[0] for j in range(N)]
            self.play(FadeOut(self.b01_decor), FadeOut(self.b01_cell), FadeOut(self.pipe), FadeIn(scan), run_time=0.5)

            def step(m, a):
                j = int(min(N - 1, np.floor(a * N)))
                m.set_x(xs[j])
            self.play(tween(scan, step, rate_func=linear, run_time=1.7))
            b.wait_until("Pick")
            self.play(tween(scan, lambda m, a: m.set_x(xs[-1] + (xs[J] - xs[-1]) * a), run_time=0.3))
            # focus the column and shrink the matrix to a thumbnail, top-left; the number line appears
            self.add(dp)
            self.play(place_matrix(M, THUMB_LEFT, THUMB_TOP, BIG_W * THUMB_K, run_time=0.85),
                      M.focus_column(J, others=0.3, run_time=0.45),
                      tween(scan, lambda m, a: m.become(M.highlight_column(J, color=STAT)).set_stroke(
                          opacity=1 - a), rate_func=linear, run_time=0.45),
                      fade_comp(dp, VGroup(dp.line, dp.tick_marks, dp.tick_labels), 0, 1, run_time=0.85),
                      FadeIn(axis_name, run_time=0.85), run_time=0.85)
            self.remove(scan)
            tag.next_to(M.focus_box, DOWN, buff=0.12)
            # the 32 cells peel off and fall onto the number line
            starts = np.array([M.cell_center(i, J) for i in range(B)])
            cw = M.cell_size * M._k()
            cols0 = [value_color(v, VMAX) for v in COL]
            for d, p, c in zip(dp.dots, starts, cols0):
                d.move_to(p).set_width(cw).set_fill(c, opacity=0)
            _remember(dp.dots)
            for d in dp.dots:
                d._base_fill = 1.0
            r2 = 2 * dp.r

            def fall(m, a):
                for i, d in enumerate(m.dots):
                    t = lag_alpha(a, i, B, 0.05)
                    if t <= 0:
                        d.set_fill(opacity=0)
                        continue
                    p0, p1 = starts[i], targets[i]
                    e = smoothstep(t)
                    x = p0[0] + (p1[0] - p0[0]) * e
                    y = p0[1] + (p1[1] - p0[1]) * (t ** 1.7) + 0.35 * np.sin(np.pi * t) * (1 - t)
                    d.move_to([x, y, 0])
                    g = smoothstep(min(1.0, 2.5 * t))
                    d.set_width(cw + (r2 - cw) * g)
                    d.set_fill(interpolate_color(ManimColor(cols0[i]), ManimColor(ACT), g), opacity=1)
            b.wait_until("its")
            self.play(ComponentAnimation(dp, fall, run_time=2.0, rate_func=linear), FadeIn(tag, run_time=0.5),
                      run_time=2.0)
            self.tag = tag

    # ------------------------------------------------------------------ b03
    def b03_mean_var(self):
        dp, kx = self.dp, self.kx
        tri, vl, _ = dp.mean_marker
        br, _ = dp.sigma_bracket
        x0 = dp.x0

        # equations, top right, side by side
        eq_mean = math(BN_MEAN, font_size=33, tex_to_color=BN_COLORS)
        eq_var = math(VAR_EXPR, font_size=33, tex_to_color=BN_COLORS)
        eqs = VGroup(eq_mean, eq_var).arrange(RIGHT, buff=0.7)
        eq_var.align_baseline(eq_mean)
        eqs.move_to([0, 2.62, 0]).set_x(RIGHT_EDGE - eqs.width / 2)
        self.eq_mean, self.eq_var = eq_mean, eq_var

        # live readouts riding on the mean marker and the sigma bracket
        def cur_mu():
            return (tri.get_center()[0] - dp.line.get_start()[0]) / kx + x0

        def cur_sd():
            return (br.get_right()[0] - br.get_left()[0]) / 2 / kx

        mu_ro = Readout(r"\mu_{\mathcal{B}}", MEAN_J, "{:.2f}", color=STAT, size=SIZE_LABEL)
        mu_ro.add_updater(lambda m: (m.set_value(cur_mu()), m.next_to(tri, DOWN, buff=0.1)))
        sd_ro = Readout(r"\sigma_{\mathcal{B}}", SD_J, "{:.2f}", color=STAT, size=SIZE_LABEL)
        sd_ro.add_updater(lambda m: (m.set_value(cur_sd()), m.next_to(br, UP, buff=0.1)))
        mean_ro = Readout(r"\mathrm{mean}", MEAN_J, "{:.2f}", color=STAT, size=SIZE_LABEL)
        mean_ro.add_updater(lambda m: (m.set_value(cur_mu()), m.next_to(tri, DOWN, buff=0.1)))
        std_ro = Readout(r"\mathrm{std}", SD_J, "{:.2f}", color=STAT, size=SIZE_LABEL)
        std_ro.add_updater(lambda m: (m.set_value(cur_sd()), m.next_to(br, UP, buff=0.1)))
        self.mu_ro, self.sd_ro, self.mean_ro, self.std_ro = mu_ro, sd_ro, mean_ro, std_ro

        # worked arithmetic, lower left: the '=' signs line up
        FS = 28
        y1, y2, y3 = ROW_Y
        eq_x = -6.35 + max(math(r"\sum_i x_i =", font_size=FS).width,
                           math(r"\sigma_{\mathcal{B}}^{2} =", font_size=FS).width)
        sum_lab = math(r"\sum_i x_i =", font_size=FS, tex_to_color={"x_i": ACT})
        mu_lab = math(r"\mu_{\mathcal{B}} =", font_size=FS, tex_to_color={r"\mu_{\mathcal{B}}": STAT})
        num1 = LiveNumber(0.0, "{:.2f}", size=FS, color=INK, align="left")
        num1.move_to([eq_x + 0.12, 0, 0], aligned_edge=LEFT).align_baseline(y1)
        for lab in (sum_lab, mu_lab):
            lab.align_baseline(y1)
            lab.shift(RIGHT * (eq_x - lab.get_part("=")[0].get_right()[0]))
        num1.set_value(0.0)
        div1 = math(r"/\;32 =", font_size=FS)
        res1 = math(f"{MEAN_J:.2f}", font_size=FS, color=STAT)
        num1_ref = math(f"{SUM_J:.2f}", font_size=FS).move_to(num1, aligned_edge=LEFT).align_baseline(y1)
        div1.next_to(num1_ref, RIGHT, buff=0.12).align_baseline(y1)
        res1.next_to(div1, RIGHT, buff=0.12).align_baseline(y1)
        row2 = math(rf"\sigma_{{\mathcal{{B}}}}^{{2}} = {SSQ_J:.2f}\;/\;32 = {VAR_J:.2f}", font_size=FS,
                    tex_to_color={r"\sigma_{\mathcal{B}}^{2}": STAT, f"{VAR_J:.2f}": STAT})
        row2.align_baseline(y2)
        row2.shift(RIGHT * (eq_x - row2.get_part("=")[0].get_right()[0]))
        row3 = math(rf"\sigma_{{\mathcal{{B}}}} = \sqrt{{{VAR_J:.2f}}} = {SD_J:.2f}", font_size=FS,
                    tex_to_color={r"\sigma_{\mathcal{B}}": STAT, f"{SD_J:.2f}": STAT})
        row3.align_baseline(y3)
        row3.shift(RIGHT * (eq_x - row3.get_part("=")[0].get_right()[0]))
        self.rows = VGroup(mu_lab, num1, div1, res1, row2, row3)

        sum_t = ValueTracker(0.0)

        with self.beat("b03") as b:
            b.wait_until("mean")
            self.play(Write(eq_mean), run_time=0.9)
            # add up the 32 values: dots pulse left to right (so it reads as counting),
            # and the running sum adds each value as its dot pulses
            b.wait_until("add up")
            num1.track(sum_t)
            r = dp.r
            rank = np.empty(B, int)
            rank[np.argsort(COL, kind="stable")] = np.arange(B)

            def pulse(m, a):
                for i, d in enumerate(m.dots):
                    t = lag_alpha(a, rank[i], B, 0.03)
                    s = np.sin(np.pi * t)
                    d.set_width(2 * r * (1 + 0.35 * s))
                    d.set_fill(interpolate_color(ManimColor(ACT), ManimColor(INK), s), opacity=1)

            def summ(m, a):
                tot = 0.0
                for i in range(B):
                    tot += COL[i] * smoothstep(2 * lag_alpha(a, rank[i], B, 0.03))
                m.set_value(tot)
            self.add(num1)
            self.play(ComponentAnimation(dp, pulse, run_time=1.5), tween(sum_t, summ, rate_func=linear, run_time=1.5),
                      FadeIn(sum_lab, run_time=0.3),
                      Indicate(eq_mean.get_part(r"\sum_{i=1}^{32} x_i"), color=ACT, scale_factor=1.12, run_time=1.5))
            num1.clear_updaters()
            num1.set_value(SUM_J)
            div1.next_to(num1, RIGHT, buff=0.12).align_baseline(y1)
            res1.next_to(div1, RIGHT, buff=0.12).align_baseline(y1)
            # ... and divide by 32: the mean marker drops onto the line
            b.wait_until("divide")
            self.play(ReplacementTransform(sum_lab, mu_lab), FadeIn(div1, shift=0.1 * LEFT),
                      Indicate(eq_mean.get_part(r"\dfrac{1}{32}"), color=INK, scale_factor=1.2), run_time=0.5)

            def drop(m, a):
                m._decorate(m.values, m.positions(m.values))
                set_alpha(VGroup(tri, vl), min(1.0, 2 * a))
                tri.shift(UP * (1 - a) * 1.2)
                vl.shift(UP * (1 - a) * 1.2)
            self.play(FadeIn(res1, scale=1.3), ComponentAnimation(dp, drop, run_time=0.7, rate_func=rush_into),
                      run_time=0.7)
            self.add(mu_ro)
            self.play(FadeIn(mu_ro), Flash(tri.get_center(), color=STAT, line_length=0.15, flash_radius=0.2),
                      run_time=0.4)

            # variance
            b.wait_until("Then")
            self.play(Write(eq_var), run_time=0.9)
            b.wait_until("sigma squared")
            self.play(Indicate(eq_var.get_part(r"\sigma_{\mathcal{B}}^{2}"), color=STAT, scale_factor=1.2),
                      run_time=0.5)
            self.b03_variance(b, eq_var, row2, row3, mu_ro, sd_ro)

    def b03_variance(self, b, eq_var, row2, row3, mu_ro, sd_ro):
        """Squared distances -> their average (sigma^2) -> its square root (sigma)."""
        dp, kx = self.dp, self.kx
        tri, vl, _ = dp.mean_marker
        br, _ = dp.sigma_bracket
        pos = dp.positions(dp.values)
        px = pos[:, 0]
        mu_x = dp._x(MEAN_J)[0]
        dev = COL - MEAN_J
        side = SQ_K * np.abs(dev) * kx
        sgn = np.sign(dev)
        r = dp.r

        # deviation fan: one horizontal line per example, from the dot's x to mu, each at its
        # own height (per side, the longer the higher, so no leader crosses another line).
        # A thin leader rises from the top of the dot's stack to its line. The left side
        # uses a lower band than the right, and every line stops FAN_GAP short of mu, so a
        # left and a right line never merge into one long line across the guide.
        lvl = np.zeros(B)
        for side_mask, lo, hi in ((dev < 0, FAN_L_LO, FAN_L_HI), (dev >= 0, FAN_LO, FAN_HI)):
            idx = np.where(side_mask)[0]
            order = idx[np.argsort(np.abs(px[idx] - mu_x), kind="stable")]
            for rk, i in enumerate(order):
                lvl[i] = lo + (hi - lo) * rk / max(len(order) - 1, 1)
        x_end = mu_x - np.sign(mu_x - px) * np.minimum(FAN_GAP, 0.5 * np.abs(mu_x - px))
        stack_top = {}
        for i in range(B):
            k = round(px[i], 4)
            stack_top[k] = max(stack_top.get(k, -1e9), pos[i][1])
        y0 = np.array([stack_top[round(px[i], 4)] + r + 0.03 for i in range(B)])
        leaders = VGroup(*[seg(DIM, 1.3, 0) for _ in range(B)])
        knobs = VGroup(*[Dot(radius=0.042, color=ACT).set_fill(opacity=0).move_to([px[i], y0[i], 0])
                         for i in range(B)])
        dlines = VGroup(*[seg(STAT, 2.4, 0) for _ in range(B)])
        fan = VGroup(leaders, dlines, knobs)
        guide = DashedLine([mu_x, vl.get_end()[1], 0], [mu_x, FAN_HI + 0.12, 0], color=STAT, stroke_width=2,
                           dash_length=0.07).set_stroke(opacity=0.75)

        def fan_item(i, t):
            """t in [0, 1]: the leader rises (0-0.45), then the line runs to mu (0.4-0.85)."""
            a1 = smoothstep(t / 0.45)
            a2 = smoothstep((t - 0.4) / 0.45)
            yt = y0[i] + (lvl[i] - y0[i]) * a1
            set_seg(leaders[i], [px[i], y0[i], 0], [px[i], yt, 0])
            leaders[i].set_stroke(opacity=0.85 if t > 0 else 0)
            knobs[i].move_to([px[i], yt, 0]).set_fill(opacity=1 if t > 0 else 0)
            set_seg(dlines[i], [px[i], lvl[i], 0], [px[i] + (x_end[i] - px[i]) * a2, lvl[i], 0])
            dlines[i].set_stroke(opacity=0.9 if a2 > 0 else 0)

        # squares strip: each square hangs from mu at 0.35x scale (so the biggest fits)
        sqs = VGroup(*[Polygon(*[np.array(p) for p in square_pts(mu_x, STRIP_TOP, 0.001, 0.001)][:4],
                               stroke_color=STAT, stroke_width=1.5, stroke_opacity=0,
                               fill_color=STAT, fill_opacity=0) for _ in range(B)])
        for s in sqs:
            s.set_points_as_corners(square_pts(mu_x, STRIP_TOP, 0.001, 0.001))

        def sq_item(i, g, s):
            """g: growth 0..1, s: flash 0..1 (brighter while it grows)."""
            w = max(side[i] * g, 0.001)
            sqs[i].set_points_as_corners(square_pts(mu_x, STRIP_TOP, w, w, sgn[i]))
            on = 1.0 if g > 0 else 0.0
            sqs[i].set_stroke(opacity=on * (0.7 + 0.3 * s), width=1.5 + 1.5 * s)
            sqs[i].set_fill(opacity=on * (0.15 + 0.25 * s))

        def flash_col(s):
            return interpolate_color(ManimColor(ACT), ManimColor(STAT), s)

        # worked example labels
        K = K_WORK
        lab_d = math(f"{abs(DEV_K):.2f}", font_size=24, color=STAT)
        lab_d.next_to([0.5 * (px[K] + mu_x), lvl[K], 0], UP, buff=0.08)
        lab_sq = math(rf"{abs(DEV_K):.2f}^{{2}} \approx {DEV_K ** 2:.1f}", font_size=26, color=STAT)
        lab_sq.move_to([mu_x + side[K] + 0.25, STRIP_TOP - 0.55 * side[K], 0], aligned_edge=LEFT)
        scale_note = txt("squares drawn at 0.35× scale", size=SIZE_TINY, color=DIM)
        scale_note.next_to(lab_sq, DOWN, buff=0.2, aligned_edge=LEFT)
        self.add(fan, sqs)

        # 1) one worked example: x = 7.59, distance 4.76 to the mean, squared 22.6
        def work_fan(m, a):
            fan_item(K, a)
        self.play(FadeIn(guide), tween(fan, work_fan, rate_func=linear, run_time=0.8),
                  ComponentAnimation(dp, lambda m, a: m.dots[K].set_fill(
                      interpolate_color(ManimColor(ACT), ManimColor(INK), np.sin(np.pi * a)), opacity=1),
                      run_time=0.8),
                  FadeIn(lab_d, shift=0.08 * UP, run_time=0.8, rate_func=lambda t: smoothstep((t - 0.6) / 0.4)),
                  run_time=0.8)
        b.wait_until(b.at("squared", nth=2) - 0.25)

        def work_sq(m, a):
            s = np.sin(np.pi * a)
            sq_item(K, smoothstep(a), s)
        self.play(tween(sqs, work_sq, rate_func=linear, run_time=0.55),
                  ComponentAnimation(dp, lambda m, a: m.dots[K].set_fill(flash_col(np.sin(np.pi * a)), opacity=1),
                                     run_time=0.55),
                  tween(knobs, lambda m, a: m[K].set_fill(flash_col(np.sin(np.pi * a))), rate_func=linear,
                        run_time=0.55),
                  run_time=0.55)
        self.play(FadeIn(lab_sq, shift=0.1 * RIGHT), FadeIn(scale_note), run_time=0.3)

        # 2) the other 31 in parallel, left to right: line, then square; dot, knob and square flash together
        others = [i for i in np.argsort(px, kind="stable") if i != K]
        n_o, LAG = len(others), 0.04

        def local(a, k):
            t = lag_alpha(a, k, n_o, LAG)
            return t, smoothstep((t - 0.5) / 0.5), float(np.sin(np.pi * np.clip((t - 0.5) / 0.5, 0, 1)))

        def all_fan(m, a):
            for k, i in enumerate(others):
                t, _, s = local(a, k)
                fan_item(i, min(1.0, t / 0.6))
                knobs[i].set_fill(flash_col(s))

        def all_sq(m, a):
            for k, i in enumerate(others):
                _, g, s = local(a, k)
                sq_item(i, g, s)

        def all_dots(m, a):
            for k, i in enumerate(others):
                _, _, s = local(a, k)
                m.dots[i].set_fill(flash_col(s), opacity=1)
        T = 1.3
        self.play(tween(fan, all_fan, rate_func=linear, run_time=T), tween(sqs, all_sq, rate_func=linear, run_time=T),
                  ComponentAnimation(dp, all_dots, run_time=T),
                  Indicate(eq_var.get_part(SQDEV), color=STAT, scale_factor=1.1, run_time=T), run_time=T)
        sq_item(K, 1.0, 0.0)

        # 3) left squares flip over to the right, then all merge into their average
        self.play(tween(sqs, lambda m, a: [s.set_points_as_corners(
            square_pts(mu_x, STRIP_TOP, side[i], side[i], sgn[i] + (1 - sgn[i]) * a)) for i, s in enumerate(m)],
            run_time=0.4), FadeOut(fan), FadeOut(guide), FadeOut(lab_d), FadeOut(lab_sq), run_time=0.4)
        S = SQ_K * SD_J * kx
        mean_sq = Polygon(*[np.array(p) for p in square_pts(mu_x, STRIP_TOP, S, S)][:4], stroke_color=STAT,
                          stroke_width=3, fill_color=STAT, fill_opacity=0.25)
        mean_sq.set_points_as_corners(square_pts(mu_x, STRIP_TOP, S, S))
        sq_lab = math(r"\sigma_{\mathcal{B}}^{2}", font_size=26, color=STAT).move_to(mean_sq)

        def merge(m, a):
            for i, s in enumerate(m):
                w = side[i] + (S - side[i]) * a
                s.set_points_as_corners(square_pts(mu_x, STRIP_TOP, w, w))
                s.set_fill(opacity=0.15 + (0.02 - 0.15) * a)
                s.set_stroke(opacity=0.7 + (0.08 - 0.7) * a, width=1.5)
        self.play(tween(sqs, merge, run_time=0.6), Indicate(eq_var.get_part(r"\dfrac{1}{32}"), color=INK,
                                                            scale_factor=1.2, run_time=0.6))

        # 4) "Its square root, sigma, is the spread": the average square grows to full
        #    number-line scale (side = sigma, from mu to mu + sigma), then its top edge
        #    becomes the +-sigma bracket
        dp._decorate(dp.values, dp.positions(dp.values))
        set_alpha(br, 1)
        br_target = br.copy()
        set_alpha(br, 0)
        y_br = br_target.get_top()[1]
        S1 = SD_J * kx
        clip = self.start_extra("b03_sigma")
        self.play(FadeIn(mean_sq), FadeOut(sqs), FadeIn(sq_lab), FadeIn(row2, shift=0.1 * UP), run_time=0.35)
        self.wait_extra(clip, "square")

        def lift(m, a):
            s = S + (S1 - S) * a
            top = STRIP_TOP + (y_br - STRIP_TOP) * a
            m.set_points_as_corners(square_pts(mu_x, top, s, s))
            m.set_fill(opacity=0.25 + (0.12 - 0.25) * a)
        lab_end = [mu_x + S1 / 2, y_br - 0.36, 0]
        self.play(tween(mean_sq, lift, run_time=0.9), sq_lab.animate.scale(1.3).move_to(lab_end),
                  FadeOut(scale_note), tween(mu_ro, lambda m, a: set_alpha(m, 1 - 0.7 * a), run_time=0.9),
                  run_time=0.9)
        edge = seg(STAT, 4.5, 1.0)
        set_seg(edge, [mu_x, y_br, 0], [mu_x + S1, y_br, 0])
        edge_lab = math(r"\sigma_{\mathcal{B}}", font_size=26, color=STAT).next_to(edge, UP, buff=0.1)
        self.wait_extra(clip, "sigma")
        self.play(FadeIn(edge), FadeIn(edge_lab, shift=0.08 * UP), FadeOut(mean_sq), FadeOut(sq_lab),
                  FadeIn(row3, shift=0.1 * UP), run_time=0.5)
        self.wait_extra(clip, "spread")
        sd_ro.update()
        self.add(sd_ro)
        set_alpha(sd_ro, 0)
        tick = br_target.get_top()[1] - br_target.get_bottom()[1]

        def unfold(m, a):
            xl = mu_x - S1 * a
            m.set_points_as_corners([[xl, y_br - tick * a, 0], [xl, y_br, 0], [mu_x + S1, y_br, 0],
                                     [mu_x + S1, y_br - tick * a, 0]])
            m.set_stroke(width=4.5 + (br_target.get_stroke_width() - 4.5) * a)
        self.play(tween(edge, unfold, run_time=0.6),
                  FadeOut(edge_lab, run_time=0.6, rate_func=lambda t: smoothstep(t / 0.4)),
                  tween(sd_ro, lambda m, a: set_alpha(m, smoothstep((a - 0.35) / 0.65)), rate_func=linear,
                        run_time=0.6),
                  tween(mu_ro, lambda m, a: set_alpha(m, 0.3 + 0.7 * a), run_time=0.6), run_time=0.6)
        self.remove(edge)
        set_alpha(br, 1)
        set_alpha(sd_ro, 1)
        set_alpha(mu_ro, 1)
        # the extra clip runs past b03's own audio: extend the beat to cover it
        b.dur = max(b.dur, clip["t0"] + clip["seconds"] - b.start + 0.1)

    # ------------------------------------------------------------------ b04
    def b04_biased(self):
        eq_var = self.eq_var
        frac = eq_var.get_part(r"\dfrac{1}{32}")
        box = focus_box(frac, buff=0.05)
        notm = math(r"\dfrac{1}{32}\ \mathrm{not}\ \dfrac{1}{31}", font_size=23)
        notm.get_part(r"\dfrac{1}{31}").set_fill(MUTED)
        notm.get_part(r"\mathrm{not}").set_fill(DIM)
        chip = pill("training: biased, divide by 32", color=STAT, size=19)
        notm.next_to(eq_var, DOWN, buff=0.08)
        notm.shift(RIGHT * (frac.get_center()[0] - notm.get_part(r"\dfrac{1}{32}").get_center()[0]))
        # the chip sits under '1/32 not 1/31' (it annotates the variance), clear of the sigma readout
        chip.next_to(notm, DOWN, buff=0.07).set_x(notm.get_center()[0])
        chip.shift(RIGHT * max(0.0, self.sd_ro.get_right()[0] + 0.3 - chip.get_left()[0]))
        chip.shift(LEFT * max(0.0, chip.get_right()[0] - RIGHT_EDGE))
        # footnote (storyboard text), DIM at SIZE_SMALL for contrast, as a 3-line block in
        # the empty lower right; it stays up until just before 'Subtract' in b05
        lines = [txt(s, size=SIZE_SMALL, color=DIM) for s in
                 ("nn.BatchNorm1d divides by 32.", "The lecture's hand-written class uses",
                  "x.var(0), which divides by 31.")]
        pitch = 0.4
        for k, ln in enumerate(lines):
            ln.shift(UP * (-k * pitch - text_baseline(ln)))
            ln.align_to(lines[0], LEFT)
        foot = VGroup(*lines)
        foot.move_to([RIGHT_EDGE - foot.width / 2, -1.95 - foot.height / 2, 0])
        self.foot = foot
        div32 = self.rows[4].get_part(r"/\;32")
        self.b04_items = VGroup(box, notm, chip)

        with self.beat("b04", gap=0.3) as b:
            b.wait_until("divides")
            self.play(Create(box), Indicate(frac, color=INK, scale_factor=1.25),
                      Indicate(div32, color=INK, scale_factor=1.25), run_time=0.8)
            b.wait_until("not")
            self.play(FadeIn(notm, shift=0.15 * UP), run_time=0.6)
            b.wait_until("training")
            # (play(run_time=...) overrides each animation's run_time: stagger with rate_funcs)
            self.play(FadeIn(chip, shift=0.15 * UP, rate_func=early(0.67)),
                      FadeIn(foot, shift=0.1 * UP, rate_func=late(0.67)), run_time=0.9)
            b.wait_until("biased")
            self.play(Indicate(chip, color=STAT, scale_factor=1.08), run_time=0.7)

    # ------------------------------------------------------------------ b05
    def b05_standardize(self):
        dp, M = self.dp, self.M
        eq = hero_xhat(XN_EXPR, 44)
        eq.move_to([4.3, -2.6, 0])
        num = eq.get_part(r"x_i - \mu_{\mathcal{B}}")
        den = eq.get_part(r"\sqrt{\sigma_{\mathcal{B}}^{2}}")
        lhs = VGroup(*eq.get_part(r"\hat{x}_i"), *eq.get_part("="))
        bar = VGroup(*[r for r in eq.rules() if r not in den])
        self.eq_x = eq
        ghost = dp.ghost(0.16)
        self.ghost5 = ghost
        new_name = math(r"\hat{x}", font_size=32, color=XHAT).move_to(self.axis_name, aligned_edge=LEFT)

        with self.beat("b05", gap=0.5) as b:
            self.add(ghost)
            self.bring_to_front(dp)
            # b04's notes (and footnote) stay through "Now standardize"; just before "Subtract"
            # mu_B / sigma_B (fixed 2.84 / 2.43) hand over to readouts that track the moving
            # cloud's mean and std. Staggered fades + a small rise: the two labels never
            # sit on top of each other at similar opacity.
            self.mean_ro.update()
            self.std_ro.update()
            b.wait_until(b.at("Subtract") - 0.6)
            self.play(FadeOut(self.b04_items, rate_func=early(0.6)), FadeOut(self.foot, rate_func=early(0.6)),
                      FadeOut(self.mu_ro, rate_func=early(0.6)), FadeOut(self.sd_ro, rate_func=early(0.6)),
                      FadeIn(self.mean_ro, shift=0.12 * UP, rate_func=late(0.6)),
                      FadeIn(self.std_ro, shift=0.12 * UP, rate_func=late(0.6)), run_time=0.6)
            # subtract mu: the cloud slides until it is centred on zero
            b.wait_until("Subtract")
            self.play(Write(num), run_time=0.7)
            b.wait_until("cloud")
            self.play(dp.shift_to_zero(run_time=1.9),
                      Indicate(eq.get_part(r"\mu_{\mathcal{B}}"), color=STAT, scale_factor=1.25, run_time=1.0),
                      run_time=1.9)
            self.play(Indicate(self.mean_ro, color=STAT, scale_factor=1.15), run_time=0.5)
            # divide by sigma: it squeezes until its spread is one
            b.wait_until("Divide")
            self.play(Write(bar), Write(den), run_time=0.7)
            b.wait_until("squeezes")
            self.play(dp.squeeze(run_time=1.7), run_time=1.7)
            ones = VGroup(dp.tick_labels[4], dp.tick_labels[6])     # -1 and 1
            self.play(Indicate(ones, color=STAT, scale_factor=1.35), Indicate(self.std_ro, color=STAT, scale_factor=1.15),
                      run_time=0.6)
            # that's x hat: recolour, and the values go back into column 28
            b.wait_until("That's")
            self.play(Write(lhs), ReplacementTransform(self.axis_name, new_name),
                      ComponentAnimation(dp, lambda m, a: m.dots.set_fill(
                          interpolate_color(ManimColor(ACT), ManimColor(XHAT), a), opacity=1), run_time=0.5),
                      run_time=0.5)
            self.axis_name = new_name
            fly = dp.dots.copy()
            self.add(fly)
            starts = np.array([d.get_center() for d in fly])
            ends = np.array([M.cell_center(i, J) for i in range(B)])
            cw = M.cell_size * M._k()

            def fly_up(m, a):
                for i, d in enumerate(m):
                    t = smoothstep(lag_alpha(a, i, B, 0.03))
                    p = starts[i] + (ends[i] - starts[i]) * t + UP * 0.6 * np.sin(np.pi * t)
                    d.move_to(p)
                    d.set_width(2 * dp.r + (cw - 2 * dp.r) * t)
            newv = M.values.copy()
            newv[:, J] = XN[:, J]
            self.play(tween(fly, fly_up, rate_func=linear, run_time=0.7))
            # the payoff sits in a small thumbnail: as column 28 re-renders, an INK box flashes
            # round it; hold briefly (b06 fades the box with everything else)
            hl = focus_box(M.focus_box, color=HILITE, buff=0.035, width=3.5, radius=0.06)
            self.play(M.recolor(newv, rate_func=early(0.65)), FadeOut(fly, rate_func=early(0.65)),
                      Create(hl, rate_func=late(0.75)), Indicate(self.tag, color=XHAT, scale_factor=1.12),
                      run_time=0.55)
            self.wait(0.3)
            self.b05_hl = hl

    # ------------------------------------------------------------------ b06
    def b06_all_columns(self):
        M = self.M
        dp = self.dp
        olds = [dp, self.ghost5, self.mean_ro, self.std_ro, self.eq_mean, self.eq_var, self.rows, self.eq_x,
                self.axis_name, self.tag, getattr(self, "b05_hl", None)]
        olds = [o for o in olds if o is not None]
        with self.beat("b06", gap=0.3) as b:
            self.mean_ro.clear_updaters()
            self.std_ro.clear_updaters()
            # clear the stage first, then the matrix grows back (no overlap)
            self.play(*[FadeOut(o) for o in olds], run_time=0.35)
            self.play(place_matrix(M, BIG_LEFT, BIG_TOP, BIG_W), M.unfocus(), run_time=0.5)
            rows = M.add_stat_rows()
            # chapter notation: the row labels are the batch stats mu_B / sigma_B, and the
            # sigma = 1 reference is a solid hairline (dashed INK is reserved for ch09's
            # calibrated statistics), so drop the built-in labels and dashed std = 1 line
            zero_line, _, lab_m = rows[0]
            base_line, one_dash, _, lab_s = rows[1]
            new_m = math(r"\mu_{\mathcal{B}}", font_size=26, tex_to_color=BN_COLORS)
            new_m.next_to(zero_line, LEFT, buff=0.2)
            new_s = math(r"\sigma_{\mathcal{B}}", font_size=26, tex_to_color=BN_COLORS)
            new_s.next_to(base_line, LEFT, buff=0.2).shift(UP * 0.15)
            rows[0].remove(lab_m)
            rows[0].add(new_m)
            rows[1].remove(one_dash, lab_s)
            rows[1].add(new_s)
            set_alpha(rows, 0)
            F = M.frame
            # reference line at sigma = 1, drawn over the bars: the bars start above it and settle on it
            one_y = M._std_y0 + M._ss
            ref1 = Line([F.get_left()[0], one_y, 0], [F.get_right()[0], one_y, 0], color=DIM, stroke_width=1.6)
            zero_l = txt("0", size=SIZE_TINY, color=DIM).next_to(rows[0][0], RIGHT, buff=0.15)
            one_l = txt("1", size=SIZE_TINY, color=DIM).next_to(ref1, RIGHT, buff=0.15)
            # one column at a time in the maths, one vectorised call in code (mean only: a bare
            # x.var(0) would be the unbiased variance that b04 warns about)
            cap = VGroup(txt("all 100 columns in one call:", size=SIZE_SMALL, color=DIM),
                         mono("x.mean(0)", size=SIZE_SMALL, color=INK)).arrange(RIGHT, buff=0.2)
            align_baselines(*cap)
            cap.next_to(base_line, DOWN, buff=0.42).set_x(F.get_center()[0])
            self.play(fade_comp(M, rows, 0, 1, run_time=0.45), FadeIn(ref1), FadeIn(zero_l), FadeIn(one_l),
                      run_time=0.45)
            anim, _ = M.normalize_columns(target=XN, run_time=3.6)
            self.play(anim, FadeIn(cap, shift=0.1 * UP, rate_func=lambda t: smoothstep((t - 0.18) / 0.15)),
                      run_time=3.6)
            self.play(Indicate(one_l, color=STAT, scale_factor=1.6), Indicate(zero_l, color=STAT, scale_factor=1.6),
                      run_time=0.6)
            self.b06_lab = VGroup(zero_l, one_l, ref1, cap)

    # ------------------------------------------------------------------ b07
    def b07_zero_variance(self):
        M = self.M
        eq = hero_xhat(XN_EXPR, 52).move_to([0, 2.3, 0])
        den = eq.get_part(r"\sqrt{\sigma_{\mathcal{B}}^{2}}")
        self.eq7 = eq
        dp = DotPlot(SPREAD, x_range=(-3, 3), width=ROWS_W, dot_r=0.045, show_mean=False, show_sigma=False)
        dp.shift(np.array([ROWS_X, ROW_B_Y, 0]) - dp.line.get_center())
        tag = schematic_tag(dp, "illustration", corner=DR, buff=0.12)
        tag.next_to(dp.tick_labels, DOWN, buff=0.12).align_to(dp.line, RIGHT)
        self.dp2, self.tag2 = dp, tag
        kx = dp.line.get_length() / 6.0
        # variance square + readout (follows the dots)
        sq_anchor = np.array([2.3, 1.05, 0])
        var_t = ValueTracker(float(SPREAD.var()))
        sq = Polygon(*[np.array(p) for p in square_pts(sq_anchor[0], sq_anchor[1], 1, 1)][:4], stroke_color=STAT,
                     stroke_width=3, fill_color=STAT, fill_opacity=0.22)
        def sq_upd(m):
            w = max(np.sqrt(max(var_t.get_value(), 0.0)) * kx, 0.002)
            m.set_points_as_corners(square_pts(sq_anchor[0], sq_anchor[1], w, w))
            k = min(1.0, w / 0.12)          # fade out as it shrinks to nothing (no leftover speck)
            m.set_stroke(opacity=k).set_fill(opacity=0.22 * k)
        sq.add_updater(sq_upd)
        ro = Readout(r"\sigma_{\mathcal{B}}^{2}", float(SPREAD.var()), "{:.2f}", color=STAT, size=30)
        ro.move_to([3.35, 0.7, 0], aligned_edge=LEFT)
        ro.number.track(var_t)
        zero_eq = open_fraction(math(ZERO_EXPR, font_size=EQ0_FS, tex_to_color=BN_COLORS), 0.1)
        zero_eq.get_part(r"\sqrt{0}").set_fill(DANGER)
        _safe_w = math(SAFE_EXPR, font_size=EQ0_FS).width
        zero_eq.move_to([RIGHT_EDGE - _safe_w, -1.0, 0], aligned_edge=LEFT)
        nan = txt("divide by 0 → NaN", size=SIZE_BODY, color=DANGER, weight=SEMIBOLD).next_to(zero_eq, DOWN, buff=0.4)
        nan.set_x(RIGHT_EDGE - nan.width / 2)    # right-aligned: its flash stays clear of the axis end
        self.var_t, self.sq7, self.ro7, self.zero_eq, self.nan = var_t, sq, ro, zero_eq, nan

        with self.beat("b07", gap=0.3) as b:
            self.play(FadeOut(M), FadeOut(self.b06_lab), run_time=0.6)
            self.play(Write(eq), run_time=1.0)
            self.play(FadeIn(dp), FadeIn(tag), FadeIn(sq), FadeIn(ro), run_time=0.5)
            # all 32 values identical: the cloud collapses onto one point, the variance square vanishes
            v0 = SPREAD.copy()
            v1 = np.full(32, CONST)

            def var_upd(m, a):
                m.set_value(float((v0 + (v1 - v0) * a).var()))
            b.wait_until("all")
            self.play(dp.animate_values(v1, run_time=1.8), tween(var_t, var_upd, run_time=1.8), run_time=1.8)
            sq.clear_updaters()
            ro.number.clear_updaters()
            ro.set_value(0.0)
            b.wait_until("zero")
            self.play(Indicate(ro, color=STAT, scale_factor=1.2), FadeOut(sq), run_time=0.6)
            # ... and you'd divide by zero
            b.wait_until("you'd")
            self.play(Write(zero_eq), den.animate.set_fill(DANGER), run_time=0.8)
            b.wait_until("zero", nth=2)
            self.play(FadeIn(nan, scale=1.2), Flash(nan.get_left() + LEFT * 0.2, color=DANGER, flash_radius=0.25),
                      run_time=0.5)

    # ------------------------------------------------------------------ b08
    def b08_epsilon(self):
        eq7, dpB = self.eq7, self.dp2
        eq8 = hero_xhat(BN_XHAT, 52).move_to(eq7)
        eps_val = math(r"\epsilon = 10^{-5}", font_size=40, tex_to_color={r"\epsilon": MUTED})
        eps_val.next_to(eq8, RIGHT, buff=0.8)
        eps_val.shift(UP * (eq8.get_part("=")[0].get_center()[1] - eps_val.get_part("=")[0].get_center()[1]))
        safe = open_fraction(math(SAFE_EXPR, font_size=EQ0_FS, tex_to_color=BN_COLORS), 0.1)
        safe.shift(self.zero_eq.get_part("=")[0].get_center() - safe.get_part("=")[0].get_center())

        # two rows on the same x scale: A (top) = without eps, B (bottom, the b07 plot) = with eps
        dpA = DotPlot(XN_NOEPS, x_range=(-3, 3), width=ROWS_W, dot_r=0.045, show_mean=False, show_sigma=False)
        dpA.shift(np.array([ROWS_X, ROW_A_Y, 0]) - dpA.line.get_center())
        axisA = VGroup(dpA.line, dpA.tick_marks, dpA.tick_labels)
        set_alpha(axisA, 0)
        blob = np.array([dpB._x(CONST)[0], ROW_B_Y + 1.6 * dpB.r, 0])
        for d in dpA.dots:
            d.move_to(blob).set_fill(ACT, opacity=0)
        _remember(dpA.dots)
        for d in dpA.dots:
            d._base_fill = 1.0
        posA, posB = dpA.positions(XN_NOEPS), dpB.positions(XN_EPS)
        stack0 = np.array([d.get_center() for d in dpB.dots])
        x_left = dpA.line.get_left()[0]
        lab_a = eps_label("without", DANGER).move_to([x_left, ROW_A_Y + 0.62, 0], aligned_edge=LEFT)
        lab_b = eps_label("with", XHAT).move_to([x_left, ROW_B_Y + 0.62, 0], aligned_edge=LEFT)
        x32 = txt("×32", size=SIZE_TINY, color=DIM).next_to(blob, UR, buff=0.06)

        # right-hand panel: input, then one readout + stretch factor per row
        near_lab = txt("32 nearly identical values: std 0.001", size=SIZE_SMALL, color=DIM)
        near_lab.move_to([RP_X, 0.55, 0], aligned_edge=LEFT)
        std_a = Readout(r"\mathrm{std}(\hat{x})", 0.0, "{:.2f}", color=INK, size=30, value_color=DANGER)
        std_a.move_to([RP_X, 0, 0], aligned_edge=LEFT).align_baseline(ROW_A_Y + 0.05)
        std_b = Readout(r"\mathrm{std}(\hat{x})", 0.0, "{:.2f}", color=INK, size=30, value_color=XHAT)
        std_b.move_to([RP_X, 0, 0], aligned_edge=LEFT).align_baseline(ROW_B_Y + 0.05)
        std_a.number.set_value(STD_NOEPS)       # widest string, for layout
        pill_a = pill(f"{GAIN_NOEPS:,.0f}×".replace(",", ""), color=DANGER, size=22)
        pill_a.next_to(std_a, RIGHT, buff=0.35)
        # "here": 302x is this column's stretch; the note's 316x is the cap as sigma -> 0
        pill_b = pill(f"here ≈ {round(GAIN_EPS, -1):.0f}×", color=XHAT, size=22)
        pill_b.next_to(std_b, RIGHT, buff=0.35).align_to(pill_a, LEFT)
        std_a.number.set_value(0.0)
        note_a = txt("noise stretched to signal size", size=SIZE_SMALL, color=DANGER)
        note_a.next_to(std_a, DOWN, buff=0.22, aligned_edge=LEFT)
        note_b = math_row(math(r"\epsilon", font_size=25, color=DIM),
                          txt("caps the stretch at", size=SIZE_SMALL, color=DIM),
                          math(r"1/\sqrt{\epsilon} \approx 316\!\!\times", font_size=25, color=DIM), buff=0.12)
        note_b.next_to(std_b, DOWN, buff=0.22, aligned_edge=LEFT)
        if note_b.get_right()[0] > RIGHT_EDGE:
            note_b.scale((RIGHT_EDGE - note_b.get_left()[0]) / note_b.width, about_edge=LEFT)
        ta, tb = ValueTracker(0.0), ValueTracker(0.0)
        std_a.number.track(ta)
        std_b.number.track(tb)

        with self.beat("b08", gap=0.0) as b:
            # + epsilon slides in under the square root; the danger clears
            self.play(TransformMatchingGlyphs(eq7, eq8), run_time=1.2)
            b.wait_until("ten")
            self.play(FadeIn(eps_val, shift=0.2 * LEFT), run_time=0.6)
            b.wait_until("keeps")
            # only the denominator changes: sqrt(0) drops out, then sqrt(0 + eps) drops in and
            # '= 0' appears; staggered, so the two denominators never overlap at equal opacity
            z_rest, z_den, _ = frac_parts(self.zero_eq)
            _, s_den, s_tail = frac_parts(safe)
            self.remove(self.zero_eq)
            self.add(z_rest, z_den)
            self.play(FadeOut(z_den, shift=0.22 * DOWN, rate_func=early(0.5)),
                      FadeIn(s_den, shift=0.22 * DOWN, rate_func=late(0.55)),
                      FadeIn(s_tail, rate_func=late(0.4)), FadeOut(self.nan, rate_func=early(0.6)), run_time=0.6)
            self.remove(z_rest, s_den, s_tail)
            self.add(safe)                       # same glyphs, same place (numerator within 0.02)

            # "near-identical values" (std 0.001): at this scale they are one point; the safe
            # equation stays up until row A starts moving
            b.wait_until(b.at("near-identical") - 0.2)
            self.add(dpA)

            def to_blob(m, a):
                e = smoothstep(a)
                for d, p in zip(m.dots, stack0):
                    d.move_to(p + (blob - p) * e)
            self.play(FadeOut(self.ro7, rate_func=early(0.45)),
                      ComponentAnimation(dpB, to_blob),
                      fade_comp(dpA, axisA, 0, 1, rate_func=late(0.65)),
                      FadeIn(lab_a, rate_func=late(0.65)),
                      FadeIn(near_lab, rate_func=late(0.5)),
                      FadeIn(x32, rate_func=late(0.65)), run_time=0.8)

            # extra clip, right after b08's own audio: "Without epsilon, their tiny differences
            # get blown up a thousand times. With it, only about three hundred."
            b.wait_until(b.dur + 0.15)
            clip = self.start_extra("b08_rows")
            self.play(Indicate(lab_a, color=DANGER, scale_factor=1.12), run_time=0.6)

            # row A, without epsilon: divide by the tiny std -> stretched 1000x, std 1.00
            def run_a(m, a):
                for i, d in enumerate(m.dots):
                    t = smoothstep(lag_alpha(a, i, B, 0.02))
                    d.move_to(blob + (posA[i] - blob) * t + UP * 0.25 * np.sin(np.pi * t))
                    d.set_fill(interpolate_color(ManimColor(ACT), ManimColor(DANGER), t), opacity=1 if a > 0 else 0)
            self.add(std_a)
            set_alpha(std_a, 0)
            self.wait_extra(clip, "tiny")
            self.play(ComponentAnimation(dpA, run_a),
                      FadeOut(safe, rate_func=early(0.4)),
                      tween(std_a, lambda m, a: set_alpha(m, smoothstep((a - 0.45) / 0.4)), rate_func=linear),
                      tween(ta, lambda m, a: m.set_value(STD_NOEPS * a)), run_time=1.3)
            self.wait_extra(clip, "thousand")
            self.play(FadeIn(pill_a, scale=1.25), FadeIn(note_a, shift=0.08 * UP), run_time=0.35)

            # row B, with epsilon: the same values, stretched only ~300x, std 0.30
            def run_b(m, a):
                for i, d in enumerate(m.dots):
                    t = smoothstep(lag_alpha(a, i, B, 0.02))
                    d.move_to(blob + (posB[i] - blob) * t)
                    d.set_fill(interpolate_color(ManimColor(ACT), ManimColor(XHAT), t), opacity=1)
            self.add(std_b)
            set_alpha(std_b, 0)
            self.wait_extra(clip, "with")
            self.play(ComponentAnimation(dpB, run_b), FadeIn(lab_b, rate_func=early(0.45)),
                      FadeOut(x32, rate_func=early(0.3)),
                      tween(std_b, lambda m, a: set_alpha(m, smoothstep(a / 0.35)), rate_func=linear),
                      tween(tb, lambda m, a: m.set_value(STD_EPS * a)), run_time=1.0)
            dpB.values = XN_EPS.copy()
            std_a.number.clear_updaters()
            std_b.number.clear_updaters()
            std_a.number.set_value(STD_NOEPS)
            std_b.number.set_value(STD_EPS)
            self.wait_extra(clip, "three")
            self.play(FadeIn(pill_b, scale=1.25), FadeIn(note_b, shift=0.08 * UP), run_time=0.4)
            # short hold to read the cap note, then fade to background inside the beat
            self.wait(1.4)
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
            b.dur = max(b.dur, b.elapsed)
