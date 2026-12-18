"""Chapter 7: Why the bias disappears.

b01  David's own code: every Linear that feeds a BatchNorm has bias=False. Why?
b02  Real data (bn_mechanics.json, BN layer 1, neuron 28, 32 examples): add a bias of 10
     to the neuron's column; the cloud of 32 values jumps 10 to the right, and so does
     the batch mean.
b03  Subtract the mean: both clouds (labels (x + b) - 12.84 and x - 2.84 riding along) land
     on 0 while the view pans so 0 is centred (a shift). Dividing by sigma_B (2.43 for
     both) is then a pure zoom about that fixed 0; the labels merge into x-hat. At
     'exactly' the rings (no bias) lift off the dots (bias) and drop back: max difference
     2.5e-6 in float32 (bias_cancel.json).
Notation (matches ch5): x = Wh is the BN input without the bias (h = the Linear's input),
the cloud is labelled x then x + b, and x-hat is the hat of that x.
b04  The same story inside the layer: neuron 28's 32 values leave W as a packet (named,
     wire = 0) with a no-bias ghost; +b lifts every example, -mu_B removes it, both land
     in the same place. W and b get equal GRAD arrows; b's shrinks to a stub (8e-9 vs
     1e-2), b stays at 10.0 for 1,000 steps while beta moves (0.072). Beta does the
     shifting now, after the normalization.

Render (from VD):
  uv run manim render -qm --media_dir media/ch07 chapters/ch07_bias_disappears.py Ch07BiasDisappears
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *
from common import _fmt_tick   # DotPlot's tick label format (private name, not in *)

# ---------------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------------
MECH = load_precomputed("bn_mechanics")
BIAS = load_precomputed("bias_cancel")

COL = int(MECH["highlight"]["col"])                 # hero neuron 28 (same as ch5/ch6)
EPS = float(MECH["eps"])
X = np.array(MECH["x"], float)                      # (32, 100) pre-BN Linear output
XCOL = np.array(MECH["highlight"]["x"], float)      # neuron 28's 32 values
B_VAL = float(BIAS["bias_value"])                   # 10.0
MU = float(XCOL.mean())                             # 2.836
MU_B = float((XCOL + B_VAL).mean())                 # 12.836


def _norm(v):
    return (v - v.mean()) / np.sqrt(v.var() + EPS)  # biased variance, like PyTorch train mode


XHAT_A = _norm(XCOL)            # without bias
XHAT_B = _norm(XCOL + B_VAL)    # with bias = 10 (same up to float round-off)
SIGMA = float(np.sqrt(XCOL.var() + EPS))            # 2.428 (unchanged by the bias)

MAXDIFF_F32 = float(BIAS["bn_output_max_abs_diff"]["float32"]["max_abs_diff_bias10"])   # 2.5e-6
GRAD_BIAS = float(BIAS["grad"]["bias_abs_max"])                                           # 8.4e-9
GRAD_W = float(BIAS["grad"]["weight_grad_std"])                                           # 9.8e-3
BIAS_CHANGE = float(BIAS["after_1000_steps"]["bias_max_abs_change"])                      # 0.0
BETA_CHANGE = float(BIAS["after_1000_steps"]["beta_max_abs_change"])                      # 0.0725

assert abs(MU - MECH["highlight"]["mean"]) < 2e-3
assert BIAS_CHANGE == 0.0 and abs(B_VAL - 10.0) < 1e-12


def sci_tex(v: float, digits: int = 1) -> str:
    """2.503e-06 -> '2.5\\times10^{-6}', 8.38e-9 -> '8\\times10^{-9}'."""
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    ms = f"{m:.{digits}f}".rstrip("0").rstrip(".")
    return rf"{ms}\times10^{{{e}}}"


# David's notebook, MLP.__init__ (wrapped to fit the screen; tokens unchanged)
CODE_SRC = """layers, fan_in = [], n_emb*block_size
for _ in range(n_layers):
    layers += [nn.Linear(fan_in, n_hidden, bias=False),
               nn.BatchNorm1d(n_hidden), nn.Tanh()]
    fan_in = n_hidden
layers += [nn.Linear(n_hidden, vocab_size, bias=False),
           nn.BatchNorm1d(vocab_size)]"""
CODE_LINES = CODE_SRC.splitlines()


def code_glyphs(code: Code, line: int, sub: str, occurrence: int = 0) -> VGroup:
    """Glyphs of `sub` in code line `line` (Code drops spaces from its glyph lists)."""
    s = CODE_LINES[line]
    start = -1
    for _ in range(occurrence + 1):
        start = s.index(sub, start + 1)
    i0 = len(s[:start].replace(" ", ""))
    n = len(sub.replace(" ", ""))
    return VGroup(*code.code_lines[line][i0:i0 + n])


def chip(expr: str, size: float = SIZE_MATH, color=WEIGHT, text_color=INK) -> VGroup:
    """WEIGHT-outlined chip holding a bias term, e.g. '+ b' or '+10'."""
    m = math(expr, font_size=size, color=text_color)
    r = RoundedRectangle(width=m.width + 0.42, height=max(m.height, 0.42) + 0.3, corner_radius=0.17,
                         stroke_color=color, stroke_width=2.5, fill_color=color, fill_opacity=0.16)
    r.move_to(m)
    g = VGroup(r, m)
    g.box, g.label = r, m
    return g


def smoothstep(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3 - 2 * a)


def cloud_move(dots: VGroup, p0, p1, arc: float = 0.0, lag: float = 0.0, grow: float = 1.0,
               **kw) -> Animation:
    """Move dots from positions p0 to p1 (N, 3), optionally hopping (arc height in scene
    units) with a left-to-right lag, and scaling each dot by `grow` on the way.
    The returned animation has .alphas(a): the eased per-dot progress at alpha a, so
    other animations (e.g. the mean marker) can follow the cloud exactly."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = len(dots)
    rank = np.argsort(np.argsort(p0[:, 0] + 1e-3 * p0[:, 1]))
    w0 = [d.width for d in dots]

    def alphas(a):
        if lag <= 0:
            return np.full(n, smoothstep(a))
        return smoothstep(np.clip((a - lag * rank / max(n - 1, 1)) / (1 - lag), 0, 1))

    def upd(m, a):
        al = alphas(a)
        for i, d in enumerate(m):
            ai = al[i]
            if grow != 1.0:
                d.scale_to_fit_width(w0[i] * (1 + (grow - 1) * ai))
            d.move_to(p0[i] + (p1[i] - p0[i]) * ai + UP * arc * 4 * ai * (1 - ai))

    anim = UpdateFromAlphaFunc(dots, upd, rate_func=linear, **kw)
    anim.alphas = alphas
    return anim


def cloud_anim(dots: VGroup, axis: DotPlot, v0, v1, arc: float = 0.0, lag: float = 0.0, **kw) -> Animation:
    """Move a cloud of dots from the stacks of v0 to the stacks of v1 on `axis`."""
    return cloud_move(dots, axis.positions(v0), axis.positions(v1), arc=arc, lag=lag, **kw)


def code_box(g: Mobject, pad_l: float = 0.07, pad_r: float = 0.03, pad_y: float = 0.07,
             color=HILITE, width: float = 2.5) -> RoundedRectangle:
    """Focus box around code glyphs, tighter on the right so it ends before a ')'."""
    r = RoundedRectangle(width=g.width + pad_l + pad_r, height=g.height + 2 * pad_y, corner_radius=0.08,
                         stroke_color=color, stroke_width=width, fill_opacity=0)
    return r.move_to(g.get_center() + RIGHT * (pad_r - pad_l) / 2)


def h_ruler(xa: float, y: float, color=INK, tick: float = 0.1, width: float = 2.5) -> tuple[VGroup, Callable]:
    """A horizontal ruler starting at xa that can grow to the right: returns (ruler, set_end)."""
    ruler = VGroup(Line([xa, y, 0], [xa + 1e-3, y, 0], color=color, stroke_width=width),
                   Line([xa, y - tick, 0], [xa, y + tick, 0], color=color, stroke_width=width),
                   Line([xa, y - tick, 0], [xa, y + tick, 0], color=color, stroke_width=width))

    def set_end(x):
        ruler[0].put_start_and_end_on(np.array([xa, y, 0]), np.array([max(x, xa + 1e-3), y, 0]))
        ruler[2].move_to([x, y, 0])
        # the whole ruler stays invisible until it is 0.35 long, then ramps up (two ticks
        # close together would read as an 'H' glyph)
        op = float(np.clip((x - xa - 0.35) / 0.3, 0, 1))
        for part in ruler:
            part.set_stroke(opacity=op)

    set_end(xa)
    return ruler, set_end


class LiveTicks(VGroup):
    """Tick marks + labels of a number line whose visible window [vl, vr] pans and zooms
    while the line itself (x0..x1 at height y) stays put. range_fn() -> (vl, vr) is read
    every frame. Ticks slide with the window and fade out past the line's ends; odd ticks
    fade in once a unit is wide enough on screen. Labels (even values) ride with their
    ticks; label_alpha scales every label except 0 (so 0 can stay while the others go).
    At the start it draws exactly what DotPlot draws for the same window."""

    def __init__(self, x0: float, x1: float, y: float, range_fn: Callable, mark_vals, label_vals):
        super().__init__()
        self.x0, self.x1, self.y = x0, x1, y
        self.range_fn = range_fn
        self.label_alpha = ValueTracker(1.0)
        self.mark_vals, self.label_vals = list(mark_vals), list(label_vals)
        self.marks = VGroup(*[Line(UP * 0.06, DOWN * 0.06, color=AXIS, stroke_width=2) for _ in self.mark_vals])
        self.labels = VGroup(*[txt(_fmt_tick(t), size=SIZE_TINY, color=DIM) for t in self.label_vals])
        self.add(self.marks, self.labels)
        self.add_updater(lambda m: m.place())
        self.place()

    def x(self, v: float, rng=None) -> float:
        vl, vr = rng or self.range_fn()
        return self.x0 + (v - vl) / (vr - vl) * (self.x1 - self.x0)

    def label(self, t: int) -> Mobject:
        return self.labels[self.label_vals.index(t)]

    def place(self):
        rng = self.range_fn()
        unit = (self.x1 - self.x0) / (rng[1] - rng[0])
        dens = float(np.clip((unit - 0.8) / 0.5, 0, 1))

        def edge(x, fade):
            return float(np.clip(1 - max(self.x0 - x, x - self.x1, 0) / fade, 0, 1))

        for mk, t in zip(self.marks, self.mark_vals):
            x = self.x(t, rng)
            mk.move_to([x, self.y, 0]).set_stroke(opacity=edge(x, 0.25) * (dens if t % 2 else 1.0))
        la = self.label_alpha.get_value()
        for lb, t in zip(self.labels, self.label_vals):
            x = self.x(t, rng)
            # same spot as DotPlot's next_to(point, DOWN, buff=0.16)
            lb.move_to([x, self.y - 0.16 - lb.height / 2, 0])
            lb.set_opacity(edge(x, 0.35) * (1.0 if t == 0 else la))


def place_marker(mk: VGroup, x: float, y0: float, top: float):
    """Put a mean_marker (line + triangle) at screen x, line from the axis up to y0 + top."""
    mk[0].put_start_and_end_on(np.array([x, y0 - 0.1, 0]), np.array([x, y0 + top, 0]))
    mk[1].move_to([x, y0 - 0.5, 0])


def grad_arrow(x: float, y_tail: float, y_head: float, width: float = 6, tip: float = 0.2) -> VGroup:
    """Upward GRAD arrow (shaft + filled tip). When it is shorter than its tip, only a
    smaller tip is left: a stub."""
    L = max(y_head - y_tail, 1e-3)
    tl = min(tip, L)
    tw = tl * 1.15
    shaft = Line([x, y_tail, 0], [x, y_head - tl + 0.01, 0], color=GRAD, stroke_width=width)
    if L <= tl + 1e-3:
        shaft.set_stroke(opacity=0)
    head = Polygon([x - tw / 2, y_head - tl, 0], [x + tw / 2, y_head - tl, 0], [x, y_head, 0],
                   stroke_width=0, fill_color=GRAD, fill_opacity=1)
    return VGroup(shaft, head)


def mean_marker(axis: DotPlot, tracker: ValueTracker, top: float, opacity: float = 1.0) -> VGroup:
    """STAT mean marker: thin line up through the cloud + triangle under the tick labels."""
    ln = Line(ORIGIN, UP, color=STAT, stroke_width=2.5, stroke_opacity=opacity)
    tri = Triangle(fill_color=STAT, fill_opacity=opacity, stroke_width=0).scale(0.09)
    g = VGroup(ln, tri)

    def upd(m):
        p = axis._x(tracker.get_value())
        y0 = axis.line.get_center()[1]
        ln.put_start_and_end_on(np.array([p[0], y0 - 0.1, 0]), np.array([p[0], y0 + top, 0]))
        tri.move_to([p[0], y0 - 0.5, 0])

    g.add_updater(upd)
    upd(g)
    return g


def bracket(x0: float, x1: float, y: float, color, tick: float = 0.12, down: bool = True) -> VMobject:
    s = -1 if down else 1
    b = VMobject(stroke_color=color, stroke_width=2.5)
    b.set_points_as_corners([[x0, y + s * tick, 0], [x0, y, 0], [x1, y, 0], [x1, y + s * tick, 0]])
    return b


class Ch07BiasDisappears(NarratedScene):
    chapter = "ch07"

    def restore(self, owner, *wrappers):
        # Playing an animation on an ad-hoc VGroup of a component's parts re-parents those
        # parts into the wrapper (Scene.add splits the owner). Put the owner back whole.
        self.remove(*wrappers)
        self.add(owner)

    def construct(self):
        self.camera.background_color = BG
        self.title_card(hold=0.5)
        self.beat_code()
        self.beat_jump()
        self.beat_cancel()
        self.beat_gradient()
        self.pad_audio_to_video()

    def pad_audio_to_video(self):
        """The last beat runs past its narration (min_dur), so the audio track would end
        ~0.7 s before the video. Append silence so both streams have the same length
        (a stream-copy concat of chapters then cannot drift)."""
        fw = self.renderer.file_writer
        if not getattr(fw, "includes_sound", False):
            return
        # video length = whole frames; Manim's AAC encode adds one 1024-sample priming
        # frame at 48 kHz, so aim that much short to land within a few ms of the video
        n_frames = int(round(self.renderer.time * config.frame_rate))
        target = n_frames / config.frame_rate - 1024 / 48000
        gap = target - fw.audio_segment.duration_seconds
        if gap > 1e-3:
            from pydub import AudioSegment
            fw.add_audio_segment(AudioSegment.silent(duration=int(np.ceil(gap * 1000))))
        logger.info(f"ch07 audio padded by {max(gap, 0):.3f}s to {target:.3f}s ({n_frames} frames)")

    # -----------------------------------------------------------------------------
    # b01: the puzzle in David's code
    # -----------------------------------------------------------------------------
    def beat_code(self):
        with self.beat("b01", gap=0.3) as b:
            code = code_block(CODE_SRC, size=24).move_to(UP * 0.15)
            tag = txt("your notebook  ·  MLP.__init__", size=SIZE_SMALL, color=MUTED)
            tag.next_to(code, UP, buff=0.22).align_to(code, LEFT).shift(RIGHT * 0.05)
            self.play(FadeIn(code, shift=0.2 * UP), FadeIn(tag, shift=0.1 * UP), run_time=1.1)

            lin = VGroup(code_glyphs(code, 2, "nn.Linear"), code_glyphs(code, 5, "nn.Linear"))
            bn = VGroup(code_glyphs(code, 3, "nn.BatchNorm1d"), code_glyphs(code, 6, "nn.BatchNorm1d"))
            bias = [code_glyphs(code, 2, "bias=False"), code_glyphs(code, 5, "bias=False")]

            # "Every linear layer ..." : the plumbing lines step back
            b.wait_until("Every")
            self.play(*[code.code_lines[i].animate.set_opacity(0.32) for i in (0, 1, 4)], run_time=0.5)
            # each occurrence pulses about its own centre (a shared centre would push the
            # glyphs into their neighbours); Linear in its WEIGHT role colour, BN in STAT
            # (+ a WEIGHT underline, since slate on off-white text alone reads as a dim)
            b.wait_until("linear")
            ul = VGroup(*[underline(g, color=WEIGHT, buff=0.06, width=3) for g in lin])
            self.play(LaggedStart(*[Indicate(g, color=WEIGHT, scale_factor=1.06) for g in lin], lag_ratio=0.15),
                      LaggedStart(*[Create(u) for u in ul], lag_ratio=0.15), run_time=0.9)
            self.restore(code, lin, *lin)
            b.wait_until("batch")
            self.play(LaggedStart(*[Indicate(g, color=STAT, scale_factor=1.04) for g in bn], lag_ratio=0.15),
                      FadeOut(ul), run_time=0.9)
            self.restore(code, bn, *bn)

            # "... has bias set to false."
            b.wait_until("bias")
            boxes = VGroup(*[code_box(g) for g in bias])
            self.play(LaggedStart(*[Create(bx) for bx in boxes], lag_ratio=0.35), run_time=0.9)

            # "Why throw the bias away?" : the bias term lifts out of the code
            b.wait_until("Why")
            self.bchip = chip(r"+\,b").scale(0.3).move_to(boxes[0])
            target = np.array([boxes[0].get_center()[0] - 0.2, code.get_top()[1] + 0.55, 0])
            self.play(self.bchip.animate.scale(1 / 0.3).move_to(target), run_time=0.8, rate_func=smooth)
            q = txt("?", size=SIZE_H2, color=INK, weight=BOLD).next_to(self.bchip, RIGHT, buff=0.24)
            self.play(FadeIn(q, shift=0.1 * RIGHT), Wiggle(self.bchip, scale_value=1.08, rotation_angle=0.03 * TAU),
                      run_time=0.7)
        self.code_group = [code, tag, *boxes, q]

    # -----------------------------------------------------------------------------
    # b02: add ten to the neuron's column -> the cloud and its mean jump by ten
    # -----------------------------------------------------------------------------
    def beat_jump(self):
        with self.beat("b02", min_dur=9.6) as b:
            # batch matrix thumbnail (the ch5 batch), neuron 28 picked out
            M = BatchMatrix(X, width=5.2, row_label="32 examples", col_label=None)
            M.move_to(UP * 2.05 + RIGHT * 0.4)
            self.M = M

            axis = DotPlot(XCOL, x_range=(-6, 18), width=12.4, show_mean=False, show_sigma=False)
            axis.remove(axis.dots)
            axis.shift(UP * (-1.45 - axis.line.get_center()[1]))   # number line at y = -1.45, x centred
            self.axis = axis
            y0 = axis.line.get_center()[1]

            self.play(*[FadeOut(m, shift=0.4 * UP) for m in self.code_group],
                      self.bchip.animate.move_to([4.6, 2.55, 0]),
                      run_time=0.8)
            self.play(FadeIn(M), FadeIn(axis), run_time=0.6)

            # neuron 28's column, named
            col_lab = txt(f"neuron {COL}", size=SIZE_SMALL, color=INK)
            fc = M.focus_column(COL, others=0.3, run_time=0.5)
            self.play(fc)
            # right-aligned to the focus box: the lane right of the column stays free for the chip
            col_lab.next_to(M.focus_box, UP, buff=0.1).align_to(M.focus_box, RIGHT)
            self.add(col_lab)
            self.col_lab = col_lab

            # its 32 cells drop onto the number line and become the cloud
            cells = VGroup(*[M.cell(i, COL) for i in range(32)])
            pos = axis.positions(XCOL)
            dots = VGroup(*[Dot(p, radius=axis.r, color=ACT) for p in pos])
            self.dots = dots
            mu_t = ValueTracker(MU)
            self.mu_t = mu_t
            marker = mean_marker(axis, mu_t, top=1.2)
            readout = Readout(r"\mu_{\mathcal{B}}", MU, fmt="{:.2f}", color=STAT, size=SIZE_LABEL)
            readout.number.track(mu_t)
            # low enough that the +10 mean ruler and its label (b02 end) clear it
            readout.add_updater(lambda m: m.move_to([axis._x(mu_t.get_value())[0], y0 - 1.5, 0]))
            readout.update()
            self.marker, self.readout = marker, readout
            # x is the BN input, as in ch5; the Linear's input is h (x = Wh)
            lab_a = math("x", font_size=SIZE_LABEL + 4, color=ACT).move_to([axis._x(MU)[0], y0 + 1.6, 0])
            x_tag = math(r"x = Wh", font_size=SIZE_SMALL, color=DIM)
            x_tag.next_to(lab_a, RIGHT, buff=0.32).align_baseline(lab_a)
            self.lab_a = lab_a

            b.wait_until("Add")
            n_chip = chip("+10")
            n_chip.move_to(self.bchip)
            self.play(LaggedStart(*[ReplacementTransform(c, d) for c, d in zip(cells, dots)], lag_ratio=0.03),
                      Transform(self.bchip, n_chip),
                      run_time=1.0)
            fb = M.focus_box
            # the chip runs down just outside the matrix's right edge (so it hides no cells),
            # tied to column 28 by a thin leader at the row being updated
            chip_x = M.frame.get_right()[0] + 0.2 + self.bchip.width / 2
            y_top, y_bot = fb.get_top()[1] - 0.1, fb.get_bottom()[1] + 0.1
            leader = Line(LEFT, RIGHT, color=WEIGHT, stroke_width=1.6, stroke_opacity=0.9)

            def upd_leader(m):
                yc = self.bchip.get_center()[1]
                m.put_start_and_end_on(np.array([fb.get_right()[0] + 0.01, yc, 0]),
                                       np.array([self.bchip.get_left()[0] - 0.02, yc, 0]))

            leader.add_updater(upd_leader)
            self.play(FadeIn(marker), FadeIn(readout, shift=0.1 * UP), FadeIn(lab_a, shift=0.1 * DOWN),
                      FadeIn(x_tag, shift=0.1 * DOWN),
                      self.bchip.animate.move_to([chip_x, y_top, 0]),
                      run_time=0.6)
            upd_leader(leader)
            self.leader = leader

            # "... to every value in our neuron's column": +10 runs down the column, row by
            # row, and each example's dot pulses as its cell lights up
            v0 = M.values.copy()
            v1 = v0.copy()
            v1[:, COL] += B_VAL
            rows = np.arange(M.B)
            L = 0.55

            def front(a):
                return np.clip((a - L * rows / (M.B - 1)) / (1 - L), 0, 1)

            def upd_M(m, a):
                v = v0.copy()
                v[:, COL] = v0[:, COL] + B_VAL * smoothstep(front(a))
                m._paint(v)

            def upd_dots(m, a):
                f = front(a)
                bump = np.sin(np.pi * f) ** 2
                for d, k in zip(m, bump):
                    c = d.get_center()
                    d.scale_to_fit_width(2 * self.axis.r * (1 + 0.7 * k)).move_to(c)

            def upd_chip(m, a):
                t = smoothstep((a - 0.5 * (1 - L)) / L)
                m.move_to([chip_x, y_top + (y_bot - y_top) * t, 0])
                leader.set_stroke(opacity=0.9 * float(np.clip(a / 0.15, 0, 1)))

            M.values = v1.copy()
            leader.set_stroke(opacity=0)
            self.add(leader)
            self.play(ComponentAnimation(M, upd_M), UpdateFromAlphaFunc(dots, upd_dots),
                      UpdateFromAlphaFunc(self.bchip, upd_chip), run_time=1.3, rate_func=linear)

            # "... the whole cloud jumps ten to the right": starts as soon as the last cell
            # is updated, so cells and dots never disagree for long
            t_go = b.at("whole") - 0.15
            if t_go - b.elapsed > 1 / config.frame_rate:     # (a sub-frame wait would round up)
                b.wait_until(t_go)
            ghost = VGroup(*[Circle(radius=axis.r + 0.018, stroke_color=ACT, stroke_width=2,
                                    stroke_opacity=0.75, fill_opacity=0).move_to(d) for d in dots])
            self.gm_t = ValueTracker(MU)
            ghost_marker = mean_marker(axis, self.gm_t, top=1.2, opacity=0.38)
            self.add(ghost, ghost_marker, dots)
            self.ghost, self.ghost_marker = ghost, ghost_marker
            ry = y0 + 2.05
            xa, xb = axis._x(MU)[0], axis._x(MU + B_VAL)[0]
            # the ruler measures how far the cloud's mean has travelled
            ruler, set_end = h_ruler(xa, ry, color=INK)
            ruler.add_updater(lambda m: set_end(axis._x(mu_t.get_value())[0]))
            ten = math("+10", font_size=SIZE_LABEL, color=INK).next_to([(xa + xb) / 2, ry, 0], UP, buff=0.1)
            self.add(ruler)
            # the mean marker flies with its data: at every instant it sits at the mean of
            # the dots on screen (same per-dot easing as the cloud)
            jump = cloud_anim(dots, axis, XCOL, XCOL + B_VAL, arc=0.9, lag=0.25)
            mu_follow = UpdateFromAlphaFunc(mu_t, lambda m, a: m.set_value(MU + B_VAL * float(jump.alphas(a).mean())),
                                            rate_func=linear)
            # the chip settles to mid-column (its leader follows) while the cloud jumps
            self.play(jump, mu_follow,
                      lab_a.animate.set_opacity(0.45), FadeOut(x_tag),
                      self.bchip.animate(rate_func=smooth, run_time=0.5).move_to([chip_x, fb.get_center()[1], 0]),
                      run_time=1.35)
            ruler.clear_updaters()
            lab_b = math(r"x + b", font_size=SIZE_LABEL + 4,
                         tex_to_color={"x": ACT, "b": WEIGHT}).move_to([xb, y0 + 1.6, 0])
            self.play(FadeIn(ten, shift=0.1 * UP), FadeIn(lab_b, shift=0.1 * DOWN), run_time=0.5)
            self.ruler, self.ten, self.lab_b = ruler, ten, lab_b

            # "But so does the batch mean.": a second +10 ruler between the two mean triangles
            b.wait_until("so")
            my = y0 - 0.76
            mr_t = ValueTracker(0.0)
            mruler, set_mend = h_ruler(xa, my, color=STAT, tick=0.07)
            mruler.add_updater(lambda m: set_mend(xa + (xb - xa) * smoothstep(mr_t.get_value())))
            mten = math("+10", font_size=SIZE_SMALL + 2, color=STAT).next_to([(xa + xb) / 2, my, 0], DOWN, buff=0.1)
            self.add(mruler)
            self.play(mr_t.animate(rate_func=linear).set_value(1.0), Indicate(readout, color=STAT, scale_factor=1.12),
                      Succession(Wait(0.35), FadeIn(mten, shift=0.08 * DOWN, run_time=0.4)), run_time=0.9)
            mruler.clear_updaters()
            self.mruler, self.mten = mruler, mten

    # -----------------------------------------------------------------------------
    # b03: subtract the mean -> the ten cancels; normalized values identical
    # -----------------------------------------------------------------------------
    def beat_cancel(self):
        axis, dots, ghost = self.axis, self.dots, self.ghost
        y0 = axis.line.get_center()[1]
        X0, X1 = axis.line.get_start()[0], axis.line.get_end()[0]
        with self.beat("b03", min_dur=7.6) as b:
            eq = math(r"(x + b) - \mathrm{mean}(x + b) = x - \mathrm{mean}(x)", font_size=40,
                      tex_to_color={"x": ACT, "b": WEIGHT, r"\mathrm{mean}": STAT})
            eq.move_to(UP * 2.45)
            # glyphs: 0 ( 1 x 2 + 3 b 4 ) 5 - 6-9 mean 10 ( 11 x 12 + 13 b 14 ) 15 = 16 x 17 - 18-21 mean 22 ( 23 x 24 )
            assert eq.part_indices("b") == [[3], [13]] and eq.part_indices("=") == [[15]]
            eq_x = eq.get_part("=")[0].get_center()[0]
            lhs = VGroup(*[g for g in eq.submobjects if g.get_center()[0] < eq_x - 0.05])
            eqsign = eq.get_part("=")
            plus_b = [VGroup(eq.submobjects[2], eq.submobjects[3]), VGroup(eq.submobjects[12], eq.submobjects[13])]
            self.readout.clear_updaters()

            # The number line becomes a live view: the line stays, the window [vl, vr]
            # pans (subtract the mean: a shift) and later zooms about 0 (divide by sigma:
            # a pure rescale). Its first frame is identical to the static -6..18 ticks.
            view_rng = {"f": lambda: (-6.0, 18.0)}
            view = LiveTicks(X0, X1, y0, lambda: view_rng["f"](), mark_vals=range(-16, 19),
                             label_vals=range(-12, 19, 2))
            axis.remove(axis.tick_marks, axis.tick_labels)
            self.add(view)
            for mk in (self.marker, self.ghost_marker):
                mk.clear_updaters()

            def helper_axis(rng, dot_r=0.07):
                a = DotPlot(XCOL, x_range=rng, width=axis.w, dot_r=dot_r, show_mean=False, show_sigma=False)
                a.remove(a.dots)
                a.shift(UP * (y0 - a.line.get_center()[1]) + RIGHT * (axis.line.get_center()[0]
                                                                      - a.line.get_center()[0]))
                return a

            axisP = helper_axis((-12, 12))           # after the pan: 0 in the middle, same scale
            axis2 = helper_axis((-4, 4), dot_r=0.1)  # after the zoom
            self.axis2 = axis2

            # labels ride with their clouds: the filled dots are (x + b) - 12.84, the rings x - 2.84
            lab_b, lab_a = self.lab_b, self.lab_a
            lab_b2 = math(rf"(x + b) - {MU_B:.2f}", font_size=SIZE_LABEL + 4,
                          tex_to_color={"x": ACT, "b": WEIGHT, f"- {MU_B:.2f}": STAT})
            lab_b2.shift(lab_b.get_center() - lab_b2.get_part("x + b").get_center())
            lab_a2 = math(rf"x - {MU:.2f}", font_size=SIZE_LABEL + 4,
                          tex_to_color={"x": ACT, f"- {MU:.2f}": STAT})
            lab_a2.shift(lab_a.get_center() - lab_a2.get_part("x").get_center())
            cb0, ca0 = lab_b2.get_center(), lab_a2.get_center()
            cb1, ca1 = np.array([0.0, y0 + 2.0, 0]), np.array([0.0, y0 + 1.5, 0])

            # "Subtract the mean": the b02 furniture leaves first (0.35 s), then the
            # equation writes while both clouds travel to zero and the view pans so 0 sits
            # in the middle (one by 2.84, the other by 12.84)
            outs = [FadeOut(m) for m in (self.M, self.col_lab, self.bchip, self.leader, self.ruler, self.ten,
                                         self.readout, self.mruler, self.mten)]
            self.leader.clear_updaters()
            self.play(*outs, TransformMatchingGlyphs(lab_b, lab_b2), TransformMatchingGlyphs(lab_a, lab_a2),
                      run_time=0.35)

            pan_t = ValueTracker(0.0)
            p0d, p1d = axis.positions(XCOL + B_VAL), axisP.positions(XCOL + B_VAL - MU_B)
            p0g, p1g = axis.positions(XCOL), axisP.positions(XCOL - MU)
            top0 = 1.2

            def pan_e():
                return float(smoothstep(pan_t.get_value()))

            view_rng["f"] = lambda: (-6.0 - 6.0 * pan_e(), 18.0 - 6.0 * pan_e())

            def upd_pan(m):
                e = pan_e()
                rng = view_rng["f"]()
                for d, p, q in zip(dots, p0d, p1d):
                    d.move_to(p + (q - p) * e)
                for g, p, q in zip(ghost, p0g, p1g):
                    g.move_to(p + (q - p) * e)
                place_marker(self.marker, view.x(MU_B * (1 - e), rng), y0, top0)
                place_marker(self.ghost_marker, view.x(MU * (1 - e), rng), y0, top0)
                lab_b2.move_to(cb0 + (cb1 - cb0) * e)
                lab_a2.move_to(ca0 + (ca1 - ca0) * e)

            driver = VGroup(dots, ghost, self.marker, self.ghost_marker, lab_b2, lab_a2)
            pan_hook = Mobject()
            pan_hook.add_updater(upd_pan)
            # updaters on the moving objects themselves, so the renderer redraws them
            for m in driver:
                m.add_updater(lambda _m: None)
            self.add(pan_hook)
            self.play(Write(lhs, run_time=1.0), pan_t.animate(run_time=1.1, rate_func=linear).set_value(1.0))
            self.remove(pan_hook)
            for m in driver:
                m.clear_updaters()
            view_rng["f"] = lambda: (-12.0, 12.0)

            # "... and the ten cancels": strike both + b terms
            b.wait_until("ten")
            strikes = VGroup(*[Line(g.get_corner(DL) + LEFT * 0.06 + DOWN * 0.02, g.get_corner(UR) + RIGHT * 0.06,
                                    color=DANGER, stroke_width=4) for g in plus_b])
            self.play(LaggedStart(*[Create(s) for s in strikes], lag_ratio=0.4), run_time=0.6)
            tgt_idx = [16, 17, 18, 19, 20, 21, 22, 23, 24]       # x - mean ( x )
            src_idx = [1, 5, 6, 7, 8, 9, 10, 11, 14]
            assert [eq.keys[i] for i in src_idx] == [eq.keys[i] for i in tgt_idx]
            # what survives the cancellation, as one rigid group (its spacing never
            # changes): it fades in 0.3 below the LHS, travels right and rises into place
            tgt = VGroup(*[eq.submobjects[t] for t in tgt_idx])
            movers = tgt.copy()
            src_c = VGroup(*[eq.submobjects[i] for i in src_idx]).get_center()
            s_pt = np.array([src_c[0], eq.get_bottom()[1] - 0.3 - movers.height / 2, 0])
            e_pt = tgt.get_center()
            movers.move_to(s_pt).set_fill(opacity=0)

            def upd_movers(m, a):
                ex = smoothstep((a - 0.2) / 0.55)
                up = smoothstep((a - 0.62) / 0.38)
                m.move_to([s_pt[0] + (e_pt[0] - s_pt[0]) * ex, s_pt[1] + (e_pt[1] - s_pt[1]) * up, 0])
                m.set_fill(opacity=float(np.clip(a / 0.25, 0, 1)))

            self.play(*[eq.submobjects[k].animate.set_opacity(0.18) for k in (2, 3, 12, 13)],
                      *[s.animate.set_stroke(opacity=0.3) for s in strikes],
                      FadeIn(eqsign), UpdateFromAlphaFunc(movers, upd_movers), run_time=1.0, rate_func=linear)
            self.remove(movers)
            self.add(*tgt)

            # "The normalized values ...": divide by sigma_B, which the bias does not change.
            # The old tick labels go first (0 stays: it does not move), then the view zooms
            # about 0 (ticks move with the scale, odd ticks fade in), then the new labels.
            b.wait_until("normalized")
            div = math(r"\div\,\sigma_{\mathcal{B}}", font_size=SIZE_LABEL + 6, color=STAT)
            sig_note = math_row(math(rf"\sigma_{{\mathcal{{B}}}} = {SIGMA:.2f}", font_size=SIZE_SMALL + 2, color=DIM),
                                txt("for both", size=SIZE_SMALL, color=DIM))
            divg = VGroup(div, sig_note).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
            divg.move_to([-4.75, y0 + 1.7, 0])
            self.play(FadeIn(divg, shift=0.12 * RIGHT), view.label_alpha.animate.set_value(0.0), run_time=0.35)
            for t in view.label_vals:
                if t != 0:
                    view.labels[view.label_vals.index(t)].set_opacity(0)

            zoom_t = ValueTracker(0.0)
            q0d, q0g = axis2.positions(XHAT_B), axis2.positions(XHAT_A)
            ratio = 3.0 / SIGMA                       # on-screen spread of the cloud: x 1.24

            def zoom_e():
                return float(smoothstep(zoom_t.get_value()))

            # geometric zoom (constant speed in log-scale): half-width 12 -> 4
            view_rng["f"] = lambda: (-12.0 * (1 / 3) ** zoom_e(), 12.0 * (1 / 3) ** zoom_e())
            top_new = q0d[:, 1].max() + axis2.r
            by = top_new + 0.3                              # +-1 bracket height
            mk_top1 = by - 0.12 - y0                        # mean lines shorten under the bracket
            wd0, wg0 = [d.width for d in dots], [g.width for g in ghost]
            gd, gg = axis2.r / axis.r, (axis2.r + 0.018) / (axis.r + 0.018)

            def upd_zoom(m):
                e = zoom_e()
                w = (ratio ** e - 1) / (ratio - 1)          # x: the values shrink by sigma while the view grows 3x
                for grp, P, Q, w0, gr in ((dots, p1d, q0d, wd0, gd), (ghost, p1g, q0g, wg0, gg)):
                    for i, d in enumerate(grp):
                        d.scale_to_fit_width(w0[i] * (1 + (gr - 1) * e))
                        d.move_to([P[i, 0] + (Q[i, 0] - P[i, 0]) * w, P[i, 1] + (Q[i, 1] - P[i, 1]) * e, 0])
                for mk in (self.marker, self.ghost_marker):
                    place_marker(mk, view.x(0.0), y0, top0 + (mk_top1 - top0) * e)

            zoom_hook = Mobject()
            zoom_hook.add_updater(upd_zoom)
            zdriver = VGroup(dots, ghost, self.marker, self.ghost_marker)
            for m in zdriver:
                m.add_updater(lambda _m: None)
            self.add(zoom_hook)
            self.play(zoom_t.animate(rate_func=linear).set_value(1.0), run_time=0.85)
            self.remove(zoom_hook)
            for m in zdriver:
                m.clear_updaters()
            view_rng["f"] = lambda: (-4.0, 4.0)

            # landing: both labels merge into x-hat, the new labels appear at their final
            # spots, and the +-1 bracket draws
            new_labels = VGroup(*[txt(_fmt_tick(t), size=SIZE_TINY, color=DIM).next_to(axis2._x(t), DOWN, buff=0.16)
                                  for t in range(-4, 5) if t != 0])
            pm = bracket(axis2._x(-1)[0], axis2._x(1)[0], by, XHAT, down=True)
            pm_lab = math(r"\pm 1", font_size=SIZE_SMALL + 2, color=XHAT).next_to([axis2._x(1)[0], by, 0], RIGHT,
                                                                                    buff=0.14)
            hat = math(r"\hat{x}", font_size=SIZE_LABEL + 4, color=XHAT)
            hat.move_to([axis2._x(0)[0], max(y0 + 1.55, by + 0.45), 0])
            self.play(TransformMatchingGlyphs(VGroup(lab_b2, lab_a2), hat), FadeIn(new_labels),
                      Create(pm), FadeIn(pm_lab, shift=0.05 * LEFT), run_time=0.4)

            # "... exactly the same as before": the rings (no bias) lift off the dots (bias)
            # next to a legend, drop back onto them with one flash, then the measured residual
            b.wait_until("exactly")
            lg_ring = Circle(radius=axis2.r + 0.018, stroke_color=XHAT, stroke_width=2, stroke_opacity=0.9)
            lg_dot = Dot(radius=axis2.r, color=XHAT)
            rows = []
            for glyph, word in ((lg_ring, "without"), (lg_dot, "with")):
                w_ = txt(word, size=SIZE_SMALL, color=DIM)
                bb = math("b", font_size=SIZE_LABEL, color=WEIGHT)
                row = VGroup(glyph, w_, bb).arrange(RIGHT, buff=0.14)
                bb.align_baseline(text_baseline(w_))
                rows.append(row)
            legend = VGroup(*rows).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
            legend.move_to([4.75, y0 + 1.7, 0])
            note = VGroup(txt("max difference", size=SIZE_SMALL, color=DIM),
                          math(sci_tex(MAXDIFF_F32), font_size=SIZE_SMALL + 2, color=DIM),
                          txt("(float32 round-off)", size=SIZE_SMALL, color=MUTED)).arrange(RIGHT, buff=0.16)
            align_baselines(*note)
            note.move_to([axis2._x(0)[0], y0 - 1.1, 0])
            self.play(ghost.animate.shift(UP * 0.3).set_stroke(XHAT, width=2, opacity=0.9),
                      dots.animate.set_color(XHAT), FadeIn(legend, shift=0.1 * LEFT), run_time=0.4)
            self.play(ghost.animate.shift(DOWN * 0.3).set_stroke(INK, width=3, opacity=1), run_time=0.35)
            self.play(ghost.animate.set_stroke(XHAT, width=2, opacity=0.8),
                      FadeIn(note, shift=0.1 * UP), run_time=0.55)

    # -----------------------------------------------------------------------------
    # b04: inside the layer: +b lifted, -mu_B removed; zero gradient; beta takes over
    # -----------------------------------------------------------------------------
    def beat_gradient(self):
        with self.beat("b04", min_dur=16.4) as b:
            yw = 0.75   # wire height
            # pipeline: h -> [W] -x-> (+b) -> [BN: -mu  /sigma  *gamma  +beta] -> tanh
            # (x = Wh is the BN input without the bias, the same x as in ch5 and b02).
            # Laid out inside a 5% title-safe margin (|x| <= 6.4).
            h_in = math("h", font_size=SIZE_MATH, color=DIM).move_to([-6.12, yw, 0])
            lin_box = RoundedRectangle(width=0.95, height=0.9, corner_radius=0.12, stroke_color=WEIGHT,
                                       stroke_width=2.5, fill_color=PANEL, fill_opacity=1)
            lin_lab = math("W", font_size=SIZE_MATH, color=INK)
            lin = VGroup(lin_box, lin_lab.move_to(lin_box)).move_to([-5.12, yw, 0])
            # W -> chip leaves room for the 32-value packet to stop and be named
            bc = chip(r"+\,b").move_to([-3.0, yw, 0])
            bn_x0, bn_x1 = -1.2, 4.85
            bn_box = RoundedRectangle(width=bn_x1 - bn_x0, height=1.5, corner_radius=0.14, stroke_color=STAT,
                                      stroke_width=3, fill_color=STAT, fill_opacity=0.07)
            bn_box.move_to([(bn_x0 + bn_x1) / 2, yw, 0])
            fs = 36
            ops = VGroup(math(r"-\,\mu_{\mathcal{B}}", color=STAT, font_size=fs),
                         math(r"\div\,\sigma_{\mathcal{B}}", color=STAT, font_size=fs),
                         math(r"\times\,\gamma", color=GAMMA, font_size=fs),
                         math(r"+\,\beta", color=BETA, font_size=fs))
            # -mu at the left edge, +beta at the right edge, the rest packed toward beta
            ops[0].move_to([0, yw, 0]).align_to(bn_box, LEFT).shift(RIGHT * 0.28)
            ops[3].move_to([0, yw, 0]).align_to(bn_box, RIGHT).shift(LEFT * 0.25)
            ops[2].move_to([0, yw, 0]).next_to(ops[3], LEFT, buff=0.36)
            ops[1].move_to([0, yw, 0]).next_to(ops[2], LEFT, buff=0.36)
            for o in ops:
                o.set_y(yw)
            bn_cap = txt("BatchNorm1d", size=SIZE_SMALL, color=STAT).next_to(bn_box, DOWN, buff=0.14)
            bn_cap.align_to(bn_box, RIGHT).shift(LEFT * 0.12)
            th = tanh_glyph(0.5).move_to([5.525, yw, 0])
            th_box = RoundedRectangle(width=0.75, height=0.75, corner_radius=0.12, stroke_color=INK, stroke_width=2,
                                      fill_opacity=0).move_to(th)

            def wire(a, b_):
                return Arrow([a, yw, 0], [b_, yw, 0], buff=0.05, color=FAINT, stroke_width=3,
                             max_tip_length_to_length_ratio=0.35, tip_length=0.14)

            wires = VGroup(wire(h_in.get_right()[0] + 0.05, lin.get_left()[0]),
                           wire(lin.get_right()[0], bc.get_left()[0]),
                           wire(bc.get_right()[0], bn_x0), wire(bn_x1, th_box.get_left()[0]),
                           wire(th_box.get_right()[0], 6.4))
            # x written on its wire (below it, so the packet never covers it)
            x_wire = math("x", font_size=SIZE_LABEL + 2, color=ACT)
            x_wire.move_to([0.5 * (lin.get_right()[0] + bc.get_left()[0]), yw - 0.5, 0])

            # b03 leaves first, then the pipeline builds (no double image)
            old = [m for m in self.mobjects if m is not self.chapter_label]
            for m in old:
                m.clear_updaters()
            self.play(*[FadeOut(m, shift=0.3 * DOWN) for m in old], run_time=0.35)
            self.play(LaggedStart(FadeIn(h_in), FadeIn(wires[0]), FadeIn(lin), FadeIn(wires[1]), FadeIn(x_wire),
                                  FadeIn(bc), FadeIn(wires[2]), FadeIn(bn_box), FadeIn(ops, lag_ratio=0.2),
                                  FadeIn(bn_cap), FadeIn(wires[3]), FadeIn(th_box), FadeIn(th), FadeIn(wires[4]),
                                  lag_ratio=0.08, run_time=0.95))

            # the packet: neuron 28's 32 values of x as a sideways dot plot (height above
            # the wire = value, the wire = 0). Faint rings = the same values with no bias.
            s = 0.13
            r = 0.05
            pitch = 2.15 * r
            bins = np.round(XCOL * s / pitch).astype(int)
            offs = np.zeros(len(XCOL))
            seen = {}
            for i in np.argsort(XCOL):
                k = seen.get(bins[i], 0)
                seen[bins[i]] = k + 1
                offs[i] = ((k + 1) // 2) * pitch * (1 if k % 2 else -1)
            ys = bins * pitch
            hw = float(np.abs(offs).max() + r)                          # packet half-width
            park0 = 0.5 * (lin.get_right()[0] + bc.get_left()[0])      # just out of W
            park1 = 0.5 * (bc.get_right()[0] + bn_x0)                  # between the chip and BN
            park2 = 0.5 * (ops[0].get_right()[0] + ops[1].get_left()[0])  # between -mu and /sigma
            lin_r = lin.get_right()[0]
            px_t = ValueTracker(lin.get_center()[0])          # the values come out of W
            x_rise0, x_rise1 = bc.get_right()[0] - 0.15, park1 - 0.05
            x_drop0, x_drop1 = ops[0].get_right()[0] - 0.2, park2 - 0.02

            def drop_at(x):
                return smoothstep((x - x_drop0) / (x_drop1 - x_drop0))

            def shift_at(x):          # with the bias: +10 at the chip, -12.84 at -mu_B
                return B_VAL * smoothstep((x - x_rise0) / (x_rise1 - x_rise0)) - MU_B * drop_at(x)

            def gshift_at(x):         # without it: no lift, -2.84 at -mu_B
                return -MU * drop_at(x)

            packet = VGroup(*[Dot(radius=r, color=ACT) for _ in XCOL])
            gpacket = VGroup(*[Circle(radius=r + 0.014, stroke_color=ACT, stroke_width=1.6, stroke_opacity=0.7)
                               for _ in XCOL])

            def place(m, fn, ring):
                x = px_t.get_value()
                dy = fn(x) * s
                for d, o, y in zip(m, offs, ys):
                    xd = x + o
                    d.move_to([xd, yw + y + dy, 0])
                    # a dot is visible once it has left the W box (as if it was inside it)
                    vis = float(np.clip((xd - lin_r) / 0.1, 0, 1))
                    if ring:
                        d.set_stroke(opacity=0.7 * vis)
                    else:
                        d.set_fill(opacity=vis)

            gpacket.add_updater(lambda m: place(m, gshift_at, True))
            packet.add_updater(lambda m: place(m, shift_at, False))
            gpacket.update()
            packet.update()
            for m in (gpacket, packet):
                m.set_z_index(-1)          # behind the chip and the BN ops: their labels stay readable
            self.add(gpacket, packet)

            # "A bias adds the same number to every example": the packet leaves W and is
            # named (what it is, and that the wire is 0) before it reaches the chip
            cap = VGroup(txt(f"neuron {COL}  ·  32 values", size=SIZE_SMALL, color=DIM),
                         txt("height = value,  wire = 0", size=SIZE_TINY, color=MUTED)).arrange(DOWN, buff=0.1)
            cap.move_to([park0, yw + ys.max() + 0.35 + cap.height / 2, 0])
            self.play(px_t.animate.set_value(park0), Succession(Wait(0.15), FadeIn(cap, shift=0.08 * DOWN, run_time=0.3)),
                      run_time=0.55, rate_func=smooth)
            b.wait_until(b.at("every") + 0.25)
            # then it is lifted by exactly 10 at the chip; the rings (no bias) are not
            self.play(px_t.animate.set_value(park1), FadeOut(cap, run_time=0.3),
                      Indicate(bc, color=WEIGHT, scale_factor=1.12), run_time=0.9, rate_func=smooth)
            xr = park1 + hw + 0.13
            lift = Arrow([xr, yw + MU * s, 0], [xr, yw + MU_B * s, 0], buff=0, color=WEIGHT, stroke_width=3.5,
                         max_tip_length_to_length_ratio=0.25, tip_length=0.16)
            lift_tail = Line([xr - 0.07, yw + MU * s, 0], [xr + 0.07, yw + MU * s, 0], color=WEIGHT, stroke_width=3)
            plus10 = math("+10", font_size=SIZE_LABEL, color=WEIGHT).next_to(lift, RIGHT, buff=0.1)
            no_b = math_row(txt("without", size=SIZE_TINY, color=MUTED), math("b", font_size=SIZE_SMALL, color=WEIGHT))
            no_b.move_to([park1, yw + ys.min() - 0.2 - no_b.height / 2, 0])
            self.play(GrowArrow(lift), FadeIn(lift_tail), FadeIn(plus10, shift=0.1 * UP), FadeIn(no_b), run_time=0.4)

            # "... exactly what subtracting the batch mean removes.": the mean that BN
            # subtracts is 2.84 + 10, so the drop lands the packet centred on 0, on top of
            # the rings (which only drop by their own mean, 2.84)
            b.wait_until("subtracting")
            mu_lab = math(r"\mu_{\mathcal{B}} = 2.84 + 10", font_size=SIZE_LABEL,
                          tex_to_color={r"\mu_{\mathcal{B}}": STAT, "+ 10": WEIGHT})
            mu_lab.next_to(bn_box, DOWN, buff=0.2).set_x(ops[0].get_center()[0] + 0.2)
            self.play(FadeOut(lift), FadeOut(lift_tail), FadeOut(plus10), FadeOut(no_b), px_t.animate.set_value(park2),
                      Succession(Wait(0.35), FadeIn(mu_lab, shift=0.1 * UP, run_time=0.5)),
                      run_time=1.45, rate_func=smooth)
            self.play(Indicate(ops[0], color=STAT, scale_factor=1.2), run_time=0.6)

            # "So its gradient is zero, up to rounding": W and b both get a GRAD arrow of
            # the same length; on 'zero' the bias's shrinks to a stub (it is ~1e-8)
            b.wait_until("So")
            packet.clear_updaters()
            gpacket.clear_updaters()
            xw, xb = lin.get_center()[0], bc.get_center()[0]
            yb_w = lin.get_bottom()[1] - 0.07
            yb_b = bc.get_bottom()[1] - 0.07
            L_g = 1.23
            gw_t, gb_t = ValueTracker(0.0), ValueTracker(0.0)     # grow 0 -> 1
            g_w = always_redraw(lambda: grad_arrow(xw, yb_w - L_g, yb_w - L_g + max(L_g * gw_t.get_value(), 1e-3)))
            gb_len = ValueTracker(L_g)            # later shrinks to a stub, head fixed under the chip

            def bias_arrow():
                head = yb_b - L_g + L_g * gb_t.get_value()
                return grad_arrow(xb, head - min(L_g * gb_t.get_value(), gb_len.get_value()), head)

            g_b = always_redraw(bias_arrow)
            # W's arrow carries its label and its size on its right; b's readout will sit
            # on the right of its stub (parallel layout, clear of the frame edge)
            g_lab = txt("gradient", size=SIZE_SMALL, color=GRAD)
            g_lab.next_to([xw, yb_w - 0.42, 0], RIGHT, buff=0.14)
            r_w = math(r"\approx 10^{-2}", font_size=SIZE_LABEL, color=GRAD)
            r_w.next_to(g_lab, DOWN, buff=0.14).align_to(g_lab, LEFT)
            self.add(g_w, g_b)
            self.play(FadeOut(packet), FadeOut(gpacket), FadeOut(mu_lab),
                      gw_t.animate.set_value(1.0), gb_t.animate.set_value(1.0), FadeIn(g_lab), FadeIn(r_w),
                      run_time=0.7)
            b.wait_until("zero")
            stub = 0.14
            self.play(gb_len.animate.set_value(stub),
                      bc.box.animate.set_stroke(MUTED, opacity=0.6).set_fill(MUTED, opacity=0.05),
                      bc.label.animate.set_fill(MUTED, opacity=0.65),
                      run_time=0.6, rate_func=smooth)
            g_w.clear_updaters()
            g_b.clear_updaters()
            # its readout hangs to the lower right of the stub, clear of the BN box
            r_b = math(r"\approx " + sci_tex(GRAD_BIAS, 0), font_size=SIZE_LABEL, color=GRAD)
            r_b.next_to([xb + 0.12, yb_b - stub, 0], DR, buff=0.06)
            if r_b.get_top()[1] > bn_box.get_bottom()[1] - 0.06:
                r_b.shift(DOWN * (r_b.get_top()[1] - bn_box.get_bottom()[1] + 0.06))
            stub_pt = np.array([xb, yb_b - stub / 2, 0])
            self.play(FadeIn(r_b, shift=0.1 * UP),
                      Flash(stub_pt, color=GRAD, line_length=0.12, num_lines=8, flash_radius=0.16), run_time=0.45)
            ro = txt("(round-off)", size=SIZE_TINY, color=MUTED).next_to(r_b, DOWN, buff=0.12).align_to(r_b, LEFT)
            b.wait_until("rounding")
            self.play(FadeIn(ro, shift=0.05 * UP), run_time=0.4)

            # "after a thousand steps it's still ten": both readouts are changes over the
            # same 1,000 steps, on screen while the counter runs
            b.wait_until("after")
            row_y = yw - 2.75
            row2_y = row_y - 0.58
            b_now = math(r"b = 10.0", font_size=SIZE_LABEL, tex_to_color={"b": WEIGHT})
            b_now.move_to([xb, row_y, 0])
            d_b = math(r"\mathrm{max}\,|\Delta b| = 0", font_size=SIZE_LABEL, color=MUTED)
            d_b.move_to([xb, row2_y, 0])
            d_beta_lab = math(r"\mathrm{max}\,|\Delta\beta| =", font_size=SIZE_LABEL,
                              tex_to_color={r"\Delta\beta": BETA})
            d_beta_val = math(f"{BETA_CHANGE:.3f}", font_size=SIZE_LABEL)
            d_beta = math_row(d_beta_lab, d_beta_val)
            d_beta.move_to([ops[3].get_center()[0], row2_y, 0])
            d_beta.shift(UP * (d_b.baseline - d_beta_lab.baseline))
            step_x = 0.5 * (xb + ops[3].get_center()[0])
            step_t = ValueTracker(0)
            step_lab = txt("step", size=SIZE_SMALL, color=DIM)
            step_num = LiveNumber(0, fmt=lambda v: f"{int(round(v)):,}", size=SIZE_LABEL, color=INK, font=SANS)
            step_row = VGroup(step_lab, step_num).arrange(RIGHT, buff=0.15)
            align_baselines(step_lab, step_num)
            step_row.move_to([step_x, row_y, 0])
            step_row.shift(UP * (b_now.baseline - step_num.baseline))
            step_num.track(step_t)
            bar_bg = RoundedRectangle(width=2.4, height=0.09, corner_radius=0.045, stroke_width=0,
                                      fill_color=GRID, fill_opacity=1)
            bar_bg.move_to([step_x, row2_y, 0])
            bar = Rectangle(width=0.01, height=0.09, stroke_width=0, fill_color=INK, fill_opacity=0.85)
            bar_x0 = bar_bg.get_left()[0]

            def upd_bar(m):
                w = max(2.4 * step_t.get_value() / 1000, 0.01)
                m.stretch_to_fit_width(w)
                m.move_to([bar_x0 + w / 2, bar_bg.get_center()[1], 0])

            bar.add_updater(upd_bar)
            bar.update()
            self.play(FadeIn(b_now, shift=0.1 * UP), FadeIn(d_b, shift=0.1 * UP), FadeIn(d_beta_lab, shift=0.1 * UP),
                      FadeIn(step_row), FadeIn(bar_bg), FadeIn(bar), run_time=0.4)
            self.play(step_t.animate.set_value(1000), run_time=max(1.0, b.at("ten") - b.elapsed + 0.15),
                      rate_func=linear)
            # the real value of beta's change is revealed at 1,000 (no invented trajectory)
            self.play(FadeIn(d_beta_val, scale=1.3), Indicate(b_now, color=INK, scale_factor=1.15), run_time=0.7)

            # "Beta does that job now, after the normalization."
            b.wait_until("Beta")
            beta_box = focus_box(ops[3], color=BETA, buff=0.14, width=3)
            arc = CurvedArrow(bc.get_top() + UP * 0.08, beta_box.get_top() + UP * 0.06, angle=-1.15,
                              color=BETA, stroke_width=3, tip_length=0.2)
            lives = txt("the shift lives here now", size=SIZE_SMALL, color=BETA)
            # centred over beta, kept inside title-safe, and lifted clear of the arc
            lives.next_to(beta_box, UP, buff=0.55).set_x(beta_box.get_center()[0])
            x_max = config.frame_width / 2 - 0.05 * config.frame_width
            if lives.get_right()[0] > x_max:
                lives.shift(LEFT * (lives.get_right()[0] - x_max))
            pts = arc.get_all_points()
            under = pts[(pts[:, 0] > lives.get_left()[0] - 0.1) & (pts[:, 0] < lives.get_right()[0] + 0.1)]
            if len(under):
                need = under[:, 1].max() + 0.14
                if lives.get_bottom()[1] < need:
                    lives.shift(UP * (need - lives.get_bottom()[1]))
            self.play(Create(beta_box), Create(arc), run_time=0.9)
            self.play(FadeIn(lives, shift=0.1 * UP), Indicate(ops[3], color=BETA, scale_factor=1.25), run_time=0.6)

            b.wait_until("after", nth=2)
            nb = bracket(ops[0].get_left()[0] - 0.05, ops[1].get_right()[0] + 0.05, yw + 0.98, XHAT, down=True)
            nlab = txt("normalize", size=SIZE_SMALL, color=XHAT).next_to(nb, UP, buff=0.1)
            self.play(Create(nb), FadeIn(nlab, shift=0.05 * UP), run_time=0.6)

            # fade to BG inside the beat
            self.wait(max(0.0, b.dur - b.elapsed - 0.95))
            for m in self.mobjects:
                m.clear_updaters()
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.85)
