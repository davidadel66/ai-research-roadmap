"""Chapter 6: Gamma and beta.

b01  The tanh_rail returns with x-hat locked at mean 0, std 1 (MUTED clamps). Tugs to
     widen it or move it sideways spring back.
b02  The clamps dissolve. y = gamma x-hat + beta; a gamma dial and a beta slider attach
     to the distribution (GAMMA width bracket, BETA marker riding the tanh curve).
b03  gamma 1 -> 2.5, held through 'tails', back to 1 before 'beta'; then beta 0 -> 1.5 ->
     -1 -> 0 from 'beta'. Input and output histograms and the % saturated counter are
     analytic (z ~ N(0, 1), computed live). Then, inside 'Each neuron learns where on tanh
     it wants to live', three REAL layer-1 neurons (bn_mechanics.json gamma/beta: lowest
     beta 8, neuron 28, highest beta 63), ~1 s each; earlier outlines stay as faint ghosts.
     The counter stays DIM during the tour and is tagged 'if x-hat ~ N(0, 1)'.
b04  The dial and slider are nudged by gradients (curved GRAD arrows follow the needle,
     horizontal ones follow the knob), then become nn.BatchNorm1d(100)'s .weight (gamma,
     all 1) and .bias (beta, all 0) vectors: the affine parameters. The caption 'at init:
     pure standardization' arrives with beta_0 = 0.
b05  The vectors move to the TRAINED values (bn_mechanics.json, 200k steps; GRAD arrows
     rise into both rows) and collapse into strip histograms: gamma 0.89 to 1.77. Neuron
     28 (gamma 1.55, beta -0.47) is called out right after 'one point eight', labels above
     its squares on short vertical leaders.
     At step 5,000 (1 s dwell) the bars span the real 5k ranges (gamma_beta_by_step);
     per-neuron paths between the saved steps are interpolated (tagged).
b06  Neuron 28's real batch (bn_mechanics.json .highlight): its b05 labels carry over
     ('learned: gamma 1.55, beta -0.47'). x-hat dots stretch by gamma = sigma_B = 2.43 and
     slide by beta = mu_B = 2.84 into the ghosts of x; the dial and slider are tagged as a
     what-if, not the learned values.
b07  David's notebook sets the output BN's gamma to 0.1: 27 gamma cells shrink, the
     logits shrink and the softmax flattens to about 1/27 (illustration logits, real
     spread std 0.10 from init_stats.json).
b08  First loss 3.29 (init_stats.json) vs ln 27 = 3.30; the gamma = 1 ghost's loss 3.67
     (storyboard constant) appears on 'three point seven'. Fade to BG. The audio track is
     padded with silence to the video length (stream-copy concat stays in sync).

Audio: tools/ch06_audio.py (overrides, padding, loudness -20 LUFS, QA).

Render (from VD):
  uv run manim render -qm --media_dir media/ch06 chapters/ch06_gamma_and_beta.py Ch06GammaAndBeta
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

# ---------------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------------
MECH = load_precomputed("bn_mechanics")
INIT = load_precomputed("init_stats")

GAMMAS = np.array(MECH["gamma"], float)            # 100 trained gammas, BN layer 1
BETAS = np.array(MECH["beta"], float)              # 100 trained betas
HL = MECH["highlight"]
COL = int(HL["col"])                               # neuron 28
X_COL = np.array(HL["x"], float)                   # its 32 pre-BN values (this batch)
XHAT_COL = np.array(HL["x_hat"], float)            # their x-hat
MU_B = float(HL["mean"])                           # 2.836
SIGMA_B = float(HL["std"])                         # 2.428 = sqrt(var + eps)
G28, B28 = float(GAMMAS[COL]), float(BETAS[COL])   # 1.553, -0.474
GB = MECH["gamma_beta_by_step"]
G_RANGE = MECH["column_stats_summary"]["gamma_range"]   # [0.8928, 1.771]
B_RANGE = MECH["column_stats_summary"]["beta_range"]    # [-0.8134, 1.305]

BN_CFG = INIT["configs"]["bn_tanh_gain1.667"]
LOSS0 = float(BN_CFG["loss_full_train_set"])       # 3.2914
LN27 = float(INIT["ln_27"])                        # 3.2958
LOGIT_STD = float(BN_CFG["batches"]["1024"]["logits_std"])   # 0.10
LOSS_G1 = 3.67           # storyboard data_map.constants_not_in_precomputed (ch6 b08)
NOTEBOOK_LOSS = "3.2885"  # David's notebook, first printed step

assert GB["0"]["gamma_range"] == [1.0, 1.0] and GB["0"]["beta_range"] == [0.0, 0.0]
assert abs(G28 - HL["gamma"]) < 1e-3 and abs(B28 - HL["beta"]) < 1e-3
assert abs(XHAT_COL * SIGMA_B + MU_B - X_COL).max() < 5e-3
assert abs(LOGIT_STD - 0.1) < 1e-3

# three real layer-1 neurons for "each neuron learns where on tanh it wants to live",
# visited left to right: lowest beta (8), neuron 28 (b05/b06's neuron), highest beta (63)
TOUR = [int(np.argmin(BETAS)), COL, int(np.argmax(BETAS))]
assert TOUR == sorted(TOUR, key=lambda j: BETAS[j])


# b05: at step 5,000 only the RANGES are saved (gamma_beta_by_step['5000']). The bars at
# 5k are a rank-preserving affine map of the trained values onto those real ranges.
def _range_map(v, lo, hi):
    return lo + (v - v.min()) / (v.max() - v.min()) * (hi - lo)


G5K = _range_map(GAMMAS, *GB["5000"]["gamma_range"])   # spans [0.847, 1.149]
B5K = _range_map(BETAS, *GB["5000"]["beta_range"])     # spans [-0.123, 0.232]

# illustration logits for b07/b08: 27 seeded N(0, 1) values, standardised exactly,
# shown scaled by gamma_out (1.0 -> 0.1, the real init spread)
_z = np.random.default_rng(27).standard_normal(27)
Z27 = (_z - _z.mean()) / _z.std()


# ---------------------------------------------------------------------------------
# Analytic helpers: z ~ N(0, 1), y = gamma z + beta, tanh(y)
# ---------------------------------------------------------------------------------
def Phi(x):
    x = np.asarray(x, float)
    return 0.5 * (1.0 + np.array([math.erf(v / math.sqrt(2.0)) for v in x.ravel()]).reshape(x.shape))


def in_counts(edges, g, b):
    """Probability mass of y = g z + b per bin. Mass beyond the axis is dropped (not piled
    into the edge bins, which drew a false spike at +-6); at gamma 2.5 that is 1.6%."""
    c = Phi((np.asarray(edges) - b) / max(g, 1e-6))
    return np.diff(c)


def out_counts(edges, g, b):
    """Probability mass of tanh(g z + b) per bin (exact, via arctanh of the bin edges)."""
    e = np.clip(np.asarray(edges, float), -1 + 1e-12, 1 - 1e-12)
    a = np.arctanh(e)
    a[0], a[-1] = -np.inf, np.inf
    return np.diff(Phi((a - b) / max(g, 1e-6)))


def sat_pct(g, b):
    """% of y = g z + b with |tanh(y)| > 0.97, i.e. |y| > 2.092."""
    return 100.0 * float(Phi((-TANH_SAT_X - b) / g) + 1.0 - Phi((TANH_SAT_X - b) / g))


def tug(t):
    """Pull out (first 38%), then a damped spring back to exactly 0."""
    if t < 0.38:
        return smooth(t / 0.38)
    u = (t - 0.38) / 0.62
    end = np.exp(-4.5) * np.cos(2.6 * np.pi)
    return float(np.exp(-4.5 * u) * np.cos(2.6 * np.pi * u) - end * u)


def bump(t, c, w=0.09):
    return float(np.exp(-((t - c) / w) ** 2))


# ---------------------------------------------------------------------------------
# Chapter motifs (storyboard style.recurring_motifs): gamma_dial, beta_slider
# ---------------------------------------------------------------------------------
def gamma_dial(value=1.0, radius=0.6):
    """GainDial(vmin=0, vmax=3, label=None) with a GAMMA ring and a mathtext gamma label."""
    d = GainDial(value, vmin=0.0, vmax=3.0, radius=radius, label=None, fmt="{:.2f}")
    d.face.set_stroke(GAMMA, width=3.5)
    d.pointer.set_stroke(GAMMA)
    d.hub.set_fill(GAMMA)
    d.sym = math(r"\gamma", color=GAMMA, font_size=SIZE_H2).next_to(d.face, UP, buff=0.12)
    d.add(d.sym)
    return d


class BetaSlider(VGroup):
    """beta_slider: horizontal track -3..3, BETA knob and fill from 0, value readout."""

    def __init__(self, value=0.0, vmin=-3.0, vmax=3.0, width=2.2):
        super().__init__()
        self.vmin, self.vmax = vmin, vmax
        self.track = Line(LEFT * width / 2, RIGHT * width / 2, color=FAINT, stroke_width=7)
        self.ticks, self.tick_labels = VGroup(), VGroup()
        for t in range(int(vmin), int(vmax) + 1):
            major = t in (vmin, 0, vmax)
            p = self._x(t)
            self.ticks.add(Line(p + DOWN * 0.09, p + DOWN * (0.2 if major else 0.15),
                                color=DIM if major else FAINT, stroke_width=2))
            if major:
                self.tick_labels.add(txt(f"{t:g}".replace("-", "−"), size=SIZE_TINY, color=DIM)
                                     .next_to(p, DOWN, buff=0.24))
        self.fill = Line(self._x(0), self._x(0) + RIGHT * 1e-3, color=BETA, stroke_width=7)
        self.knob = Circle(radius=0.14, fill_color=BETA, fill_opacity=1, stroke_color=INK, stroke_width=2)
        self.sym = math(r"\beta", color=BETA, font_size=SIZE_H2).next_to(self.track, LEFT, buff=0.22)
        self.value_text = LiveNumber(value, fmt="{:.2f}", size=SIZE_LABEL, color=INK, font=SANS, align="left")
        self.value_text.next_to(self.track, RIGHT, buff=0.25)
        self.add(self.track, self.ticks, self.tick_labels, self.fill, self.knob, self.sym, self.value_text)
        self.value = None
        self.set_value(value)

    def _x(self, v):
        a, b = self.track.get_start(), self.track.get_end()
        return a + (b - a) * (np.clip(v, self.vmin, self.vmax) - self.vmin) / (self.vmax - self.vmin)

    def set_value(self, v):
        p0, p1 = self._x(0), self._x(v)
        if abs(p1[0] - p0[0]) < 1e-3:
            p1 = p0 + RIGHT * 1e-3
        self.fill.put_start_and_end_on(p0, p1)
        self.knob.move_to(self._x(v))
        self.value_text.set_value(v)
        self.value = float(v)
        return self

    def animate_to(self, v, **kw):
        v0 = self.value
        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, lambda m, a: m.set_value(v0 + (v - v0) * a), **kw)


def code_chip(s, size=SIZE_CODE, color=INK):
    t = mono(s, size=size, color=color)
    r = RoundedRectangle(width=t.width + 0.42, height=t.height + 0.3, corner_radius=0.12,
                         fill_color=PANEL, fill_opacity=1, stroke_color=GRID, stroke_width=1.5).move_to(t)
    return VGroup(r, t)


def grad_rain(owner, xs, y_tip, run_time, length=0.36, seed=0, life=0.28):
    """Small GRAD arrows rising into y_tip at the given x positions (one animation)."""
    rng = np.random.default_rng(seed)
    base = [Arrow(np.array([x, y_tip - length, 0]), np.array([x, y_tip, 0]), buff=0, color=GRAD,
                  stroke_width=4, tip_length=0.12, max_tip_length_to_length_ratio=0.4) for x in xs]
    starts = rng.uniform(0, 1 - life, len(xs))
    arrows = [b.copy().set_opacity(0) for b in base]

    def update(m, a):
        for ar, b0, s in zip(arrows, base, starts):
            t = (a - s) / life
            if t <= 0 or t >= 1:
                ar.set_opacity(0)
                continue
            ar.become(b0.copy().shift(DOWN * 0.25 * (1 - smooth(t))))
            ar.set_opacity(min(1.0, t / 0.25, (1 - t) / 0.25))

    return ComponentAnimation(owner, update, temps=arrows, run_time=run_time)


def _arrow_opacity(m, o):
    """Fade an arrow (line stroke + filled tip) without filling a curved arrow's body."""
    m.set_stroke(opacity=o)
    for s in m.submobjects:
        s.set_fill(opacity=o)
    return m


def nudge_arrow(base, centre, drift, life=0.38):
    """UpdateFromAlphaFunc callback: `base` shows around alpha = centre (slightly ahead
    of the nudge it causes) and drifts with drift(m, u), u in 0..1."""
    t0 = centre - 0.62 * life

    def f(m, a):
        t = (a - t0) / life
        if t <= 0 or t >= 1:
            _arrow_opacity(m, 0)
            return
        m.become(base.copy())
        drift(m, smooth(t))
        _arrow_opacity(m, min(1.0, t / 0.25, (1 - t) / 0.25))
    return f


# ---------------------------------------------------------------------------------
# Parameter vectors (b04-b05): 100 bars that can collapse into a strip histogram
# ---------------------------------------------------------------------------------
class ParamRow(VGroup):
    """100 bars for gamma (from a base line, height ~ value) or beta (signed, from 0)."""

    def __init__(self, values, kind="gamma", x0=-5.5, pitch=0.11, bar_w=0.075, y0=0.0, unit=0.62):
        super().__init__()
        self.kind, self.x0, self.pitch, self.bar_w, self.y0, self.unit = kind, x0, pitch, bar_w, y0, unit
        self.color = GAMMA if kind == "gamma" else BETA
        n = len(values)
        self.base = Line([x0 - 0.05, y0, 0], [x0 + (n - 1) * pitch + bar_w + 0.05, y0, 0],
                         color=FAINT, stroke_width=2)
        self.bars = VGroup(*[VMobject(stroke_width=0, fill_color=self.color, fill_opacity=0.9) for _ in range(n)])
        self.add(self.base, self.bars)
        self.set_values(values)

    def bar_corners(self, k, v):
        xl = self.x0 + k * self.pitch
        h = self.unit * v
        if abs(h) < 0.03:
            h = 0.03 if h >= 0 else -0.03
        y0, y1 = (self.y0, self.y0 + h) if h >= 0 else (self.y0 + h, self.y0)
        return np.array([[xl, y0, 0], [xl + self.bar_w, y0, 0], [xl + self.bar_w, y1, 0], [xl, y1, 0]])

    def set_values(self, values):
        self.values = np.asarray(values, float).copy()
        for k, (bar, v) in enumerate(zip(self.bars, self.values)):
            c = self.bar_corners(k, v)
            bar.set_points_as_corners([*c, c[0]])
        return self

    def morph_to(self, target):
        """f(alpha) morphing bar values from current to target."""
        v0, v1 = self.values.copy(), np.asarray(target, float)
        return lambda a: self.set_values(v0 + (v1 - v0) * a)


def strip_targets(values, lo, hi, x_left, x_right, y_axis, bw, side=0.1, pitch=0.116):
    """Corner sets (N, 4, 3) of squares stacked into a strip histogram (bin width bw)."""
    n_bins = int(np.ceil((hi - lo) / bw))
    counts = {}
    out = np.zeros((len(values), 4, 3))
    for k in np.argsort(values, kind="stable"):
        b = int(np.clip((values[k] - lo) // bw, 0, n_bins - 1))
        h = counts.get(b, 0)
        counts[b] = h + 1
        xc = x_left + (b + 0.5) * bw / (hi - lo) * (x_right - x_left)
        yb = y_axis + 0.05 + h * pitch
        out[k] = [[xc - side / 2, yb, 0], [xc + side / 2, yb, 0], [xc + side / 2, yb + side, 0],
                  [xc - side / 2, yb + side, 0]]
    return out


# ---------------------------------------------------------------------------------
# Output BN view (b07-b08): gamma_out bars -> logits -> softmax, 27 rows
# ---------------------------------------------------------------------------------
class OutPanel(VGroup):
    def __init__(self, z, g=1.0, row_h=0.092, show_gamma=True, gamma_len=1.05, logit_unit=0.52,
                 prob_unit=23.0, bar_frac=0.72, dim=False):
        super().__init__()
        self.z = np.asarray(z, float)
        self.row_h, self.gamma_len, self.logit_unit, self.prob_unit = row_h, gamma_len, logit_unit, prob_unit
        self.bh = row_h * bar_frac
        self.is_dim = dim
        n = len(self.z)
        H = n * row_h
        op = 0.42 if dim else 0.9
        top, bot = row_h / 2 + 0.06, -H + row_h / 2 - 0.06
        x = 0.0
        self.gamma_col = VGroup()
        self.has_gamma = show_gamma
        if show_gamma:
            box = RoundedRectangle(width=gamma_len + 0.36, height=H + 0.3, corner_radius=0.12,
                                   stroke_color=STAT, stroke_width=3, fill_color=STAT, fill_opacity=0.08)
            box.move_to([x + (gamma_len + 0.36) / 2, -H / 2 + row_h / 2, 0])
            self.gbars = VGroup(*[Rectangle(width=0.1, height=self.bh, stroke_width=0, fill_color=GAMMA,
                                            fill_opacity=op) for _ in range(n)])
            self.g_head_sym = math(r"\gamma_{\mathrm{out}} =", color=INK, font_size=SIZE_LABEL,
                                   tex_to_color={r"\gamma": GAMMA})
            self.g_head_num = LiveNumber(g, fmt="{:.2f}", size=SIZE_LABEL, color=INK, font=SANS)
            self.g_head_num.next_to(self.g_head_sym, RIGHT, buff=0.12)
            self.g_head_num.align_baseline(self.g_head_sym)
            self.g_head = VGroup(self.g_head_sym, self.g_head_num)
            self.g_head.next_to(box, UP, buff=0.16)
            self.bn_box = box
            self.gamma_col = VGroup(box, self.gbars, self.g_head)
            x += gamma_len + 0.36 + 0.75
        half = 1.25
        self.logit_axis = Line([x + half, top, 0], [x + half, bot, 0], color=AXIS, stroke_width=2)
        self.lbars = VGroup(*[Rectangle(width=0.1, height=self.bh, stroke_width=0, fill_color=ACT,
                                        fill_opacity=op) for _ in range(n)])
        self.l_head = txt("logits", size=SIZE_SMALL, color=MUTED if dim else DIM).move_to([x + half, top + 0.27, 0])
        self.logit_col = VGroup(self.logit_axis, self.lbars, self.l_head)
        x += 2 * half + 0.75
        self.prob_axis = Line([x, top, 0], [x, bot, 0], color=AXIS, stroke_width=2)
        self.pbars = VGroup(*[Rectangle(width=0.1, height=self.bh, stroke_width=0, fill_color=ACT,
                                        fill_opacity=op) for _ in range(n)])
        self.p_head = txt("softmax", size=SIZE_SMALL, color=MUTED if dim else DIM).move_to([x + 1.15, top + 0.27, 0])
        self.prob_col = VGroup(self.prob_axis, self.pbars, self.p_head)
        self.arrows = VGroup()
        if show_gamma:
            ym = -H / 2 + row_h / 2
            # ends just before the leftmost logit bar at gamma = 1 (the widest the bars get)
            x_end = self.logit_axis.get_start()[0] + min(0.0, logit_unit * float(self.z.min())) - 0.05
            self.arrows.add(arrow([box.get_right()[0] + 0.08, ym, 0], [x_end, ym, 0],
                                  color=DIM, width=3, tip=0.14, buff=0))
        self.add(self.gamma_col, self.logit_col, self.prob_col, self.arrows)
        self.g = None
        self.set_gamma(g)

    def make_uniform(self):
        """Dashed 1/27 line + label at the current geometry (not added)."""
        a, b = self.prob_axis.get_start(), self.prob_axis.get_end()
        xu = a[0] + self.prob_unit / 27.0
        col = MUTED if self.is_dim else INK
        line = DashedLine([xu, a[1] + 0.04, 0], [xu, b[1] - 0.04, 0], color=col, stroke_width=2, dash_length=0.07)
        lab = math(r"1/27", color=col, font_size=SIZE_SMALL).next_to(line, DOWN, buff=0.1)
        return line, lab

    def probs(self, g):
        l = g * self.z
        e = np.exp(l - l.max())
        return e / e.sum()

    def set_gamma(self, g):
        p = self.probs(g)
        y_top = self.logit_axis.get_start()[1] - 0.06 - self.row_h / 2
        lx, px = self.logit_axis.get_start()[0], self.prob_axis.get_start()[0]
        gx = self.bn_box.get_left()[0] + 0.18 if self.has_gamma else 0.0
        for k in range(len(self.z)):
            yk = y_top - k * self.row_h
            if self.has_gamma:
                w = max(self.gamma_len * g, 0.02)
                self.gbars[k].stretch_to_fit_width(w).stretch_to_fit_height(self.bh).move_to([gx + w / 2, yk, 0])
            v = self.logit_unit * g * self.z[k]
            w = max(abs(v), 0.012)
            self.lbars[k].stretch_to_fit_width(w).stretch_to_fit_height(self.bh)
            self.lbars[k].move_to([lx + (1 if v >= 0 else -1) * w / 2, yk, 0])
            w = max(self.prob_unit * p[k], 0.012)
            self.pbars[k].stretch_to_fit_width(w).stretch_to_fit_height(self.bh).move_to([px + w / 2, yk, 0])
        if self.has_gamma:
            self.g_head_num.set_value(g)
        self.g = g
        return self


# ---------------------------------------------------------------------------------
# The scene
# ---------------------------------------------------------------------------------
class Ch06GammaAndBeta(NarratedScene):
    chapter = "ch06"

    def go(self, b, when, *anims, run_time=1.0, **kw):
        """Wait until `when` (word or seconds from beat start), then play anims."""
        b.wait_until(when)
        if anims:
            self.play(*anims, run_time=run_time, **kw)

    def construct(self):
        self.title_card(hold=0.5)
        self.part_rail()
        self.part_params()
        self.part_undo()
        self.part_output()
        self.pad_audio_to_video()

    def pad_audio_to_video(self):
        """b08 runs ~2 s past its narration (hold + fade to BG), so the audio track would end
        early. Append silence so both streams have the same length; a stream-copy concat
        of chapters then cannot drift (same approach as ch07)."""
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
        logger.info(f"ch06 audio padded by {max(gap, 0):.3f}s to {target:.3f}s ({n_frames} frames)")

    # =============================================================================
    # b01-b03: the tanh rail with gamma and beta
    # =============================================================================
    def part_rail(self):
        rng = np.random.default_rng(6)
        rail = TanhPlot(x_max=6, width=7.2, height=3.0, inputs=rng.standard_normal(4000), in_color=XHAT,
                        out_color=ACT, in_height=1.25, out_width=1.5, in_y_max=0.85, out_y_max=1.6)
        DX0 = 1.6                     # b01: rail centred; b02 slides it left to make room
        rail.shift(RIGHT * (-6.0 + DX0 - rail.c2p(-6, 0)[0]) + UP * (0.8 - rail.c2p(0, 0)[1]))
        y_a = rail.c2p(0, -1.15)[1] - 1.4
        rail.in_hist.shift(UP * (y_a - rail.in_hist.axis_line.get_start()[1]))
        H_IN, H_OUT = rail.in_hist, rail.out_hist
        e_in, e_out = H_IN.edges, H_OUT.edges
        H_IN.set_data(counts=np.zeros(H_IN.nb))
        H_OUT.set_data(counts=np.zeros(H_OUT.nb))
        X = lambda v: float(H_IN.x_to_point(v)[0])     # data x -> scene x (rail and hist share it)
        clipx = lambda v: X(float(np.clip(v, -6, 6)))

        in_lab = txt("input (pre-activation)", size=SIZE_TINY, color=DIM)
        in_lab.move_to([X(-6), y_a + 1.15, 0], aligned_edge=LEFT)
        out_lab = txt("output", size=SIZE_TINY, color=DIM)
        out_lab.move_to([H_OUT.axis_line.get_center()[0] + 0.75, rail.c2p(0, 1.15)[1] + 0.2, 0])

        gt, bt, op = ValueTracker(1.0), ValueTracker(0.0), ValueTracker(0.9)

        def apply_rail(m):
            g, bb = gt.get_value(), bt.get_value()
            H_IN.fill_opacity = op.get_value()
            H_IN.set_data(counts=in_counts(e_in, g, bb))
            H_OUT.set_data(counts=out_counts(e_out, g, bb))

        # ---------------------------------------------------------------- b01
        with self.beat("b01", gap=0.3) as b:
            self.play(FadeIn(rail), FadeIn(in_lab), FadeIn(out_lab), run_time=0.6)
            self.play(H_IN.animate_data(counts=in_counts(e_in, 1.0, 0.0), run_time=0.5))
            H_OUT.set_data(counts=out_counts(e_out, 1.0, 0.0))
            self.play(rail.feed(rng.standard_normal(42), run_time=1.35))
            rail.add_updater(apply_rail)

            # clamps: pin at the mean, brackets at +-1 std
            cl_h, ser = 0.82, 0.15

            def clamp(side):
                x = X(side * 1.0)
                pts = [[x - side * ser, y_a + cl_h, 0], [x, y_a + cl_h, 0], [x, y_a - 0.06, 0],
                       [x - side * ser, y_a - 0.06, 0]]
                return VMobject(stroke_color=MUTED, stroke_width=5).set_points_as_corners(pts)

            clamps = VGroup(clamp(-1), clamp(1))
            pin = VGroup(Triangle(fill_color=MUTED, fill_opacity=1, stroke_width=0).scale(0.1)
                         .move_to([X(0), y_a - 0.14, 0]),
                         Line([X(0), y_a - 0.06, 0], [X(0), y_a + cl_h, 0], color=MUTED, stroke_width=2.5))
            lock_lab = txt("locked: mean 0, std 1", size=SIZE_SMALL, color=MUTED).move_to([X(0), y_a - 0.52, 0])
            self.go(b, "mean", GrowFromPoint(pin, [X(0), y_a, 0]), run_time=0.45)
            self.go(b, "spread", Create(clamps), FadeIn(lock_lab, shift=0.1 * UP), run_time=0.55)

            clamp_ref, pin_ref = clamps.copy(), pin.copy()

            def strain(sx, dx):
                def f(m, a):
                    for c, c0, sgn in zip(m, clamp_ref, (-1, 1)):
                        c.become(c0.copy().shift(RIGHT * (sgn * sx + dx) * a))
                return f

            ya_arr = y_a + 0.42
            tug_arrows = VGroup(
                Arrow([X(-1.3), ya_arr, 0], [X(-2.4), ya_arr, 0], buff=0, color=MUTED, stroke_width=4, tip_length=0.14),
                Arrow([X(1.3), ya_arr, 0], [X(2.4), ya_arr, 0], buff=0, color=MUTED, stroke_width=4, tip_length=0.14))
            side_arrow = tug_arrows[1].copy()

            def flash_in_out(m, a):       # fade in over the pull, out over the spring-back
                m.set_opacity(min(1.0, a / 0.2, max(0.0, (0.75 - a) / 0.25)))

            # tug 1: try to widen (gamma would grow) -> springs back
            b.wait_until("works")
            tug_arrows.set_opacity(0)
            self.add(tug_arrows)
            self.play(UpdateFromAlphaFunc(gt, lambda m, a: m.set_value(1 + 0.4 * tug(a))),
                      UpdateFromAlphaFunc(clamps, lambda m, a: strain(0.12, 0)(m, tug(a))),
                      UpdateFromAlphaFunc(tug_arrows, flash_in_out), run_time=1.45, rate_func=linear)
            self.remove(tug_arrows)
            # tug 2: try to move sideways (beta would grow) -> springs back
            b.wait_until("off")
            side_arrow.set_opacity(0)
            self.add(side_arrow)
            self.play(UpdateFromAlphaFunc(bt, lambda m, a: m.set_value(0.55 * tug(a))),
                      UpdateFromAlphaFunc(clamps, lambda m, a: strain(0, 0.1)(m, tug(a))),
                      UpdateFromAlphaFunc(pin, lambda m, a: m.become(pin_ref.copy().shift(RIGHT * 0.1 * tug(a)))),
                      UpdateFromAlphaFunc(side_arrow, flash_in_out),
                      run_time=min(1.3, b.remaining + 0.25), rate_func=linear)
            self.remove(side_arrow)
            gt.set_value(1.0)
            bt.set_value(0.0)

        # decorations that follow gamma/beta (opacity via trackers: updaters rebuild them)
        brk_op, bl_op, glow_op = ValueTracker(0.0), ValueTracker(0.0), ValueTracker(0.0)
        y_br = y_a - 0.22

        def make_bracket():
            g, bb = gt.get_value(), bt.get_value()
            xa, xb = clipx(bb - g), clipx(bb + g)
            return VMobject(stroke_color=GAMMA, stroke_width=4, stroke_opacity=brk_op.get_value()) \
                .set_points_as_corners([[xa, y_br + 0.1, 0], [xa, y_br, 0], [xb, y_br, 0], [xb, y_br + 0.1, 0]])

        bracket = make_bracket()
        bracket.add_updater(lambda m: m.become(make_bracket()))
        br_lab = math(r"\pm\gamma", color=GAMMA, font_size=SIZE_SMALL)
        br_lab.add_updater(lambda m: m.next_to([clipx(bt.get_value() + gt.get_value()), y_br, 0], RIGHT, buff=0.1)
                           .set_opacity(brk_op.get_value()))

        def make_bline():
            bb = float(np.clip(bt.get_value(), -6, 6))
            return DashedLine([X(bb), y_br - 0.12, 0], rail.point_on_curve(bb), color=BETA, stroke_width=2.5,
                              dash_length=0.07).set_stroke(opacity=0.85 * bl_op.get_value())

        bline = make_bline()
        bline.add_updater(lambda m: m.become(make_bline()))
        bdot = Dot(rail.point_on_curve(0), radius=0.1, color=BETA, stroke_color=INK, stroke_width=2)
        bdot.add_updater(lambda m: m.move_to(rail.point_on_curve(bt.get_value())))
        b_lab = math(r"\beta", color=BETA, font_size=SIZE_SMALL)
        b_lab.add_updater(lambda m: m.move_to([clipx(bt.get_value()), y_br - 0.33, 0]))

        def make_glow():
            g, bb = gt.get_value(), bt.get_value()
            xs = np.linspace(max(bb - g, -6), min(bb + g, 6), 50)
            return VMobject(stroke_color=XHAT, stroke_width=14, stroke_opacity=0.34 * glow_op.get_value()) \
                .set_points_smoothly([rail.c2p(x, np.tanh(x)) for x in xs])

        glow = make_glow()
        glow.add_updater(lambda m: m.become(make_glow()))
        self.add(bracket, br_lab, bline, glow)     # invisible until their trackers rise

        # right panel: equation, dial, slider, saturation counter
        eq = math(BN_Y, tex_to_color=BN_COLORS, font_size=SIZE_MATH).move_to([5.15, 2.45, 0])
        dial = gamma_dial(1.0, radius=0.6).move_to([5.15, 0.8, 0])
        slider = BetaSlider(0.0, width=2.1).move_to([4.85, -0.95, 0])
        sat_lab = txt("saturated", size=SIZE_SMALL, color=DIM).move_to([5.15, -1.95, 0])
        sat_num = LiveNumber(sat_pct(1, 0), fmt="{:.1f}%", size=SIZE_H2, color=DIM, font=SANS, align="center")
        sat_num.move_to([5.15, -2.5, 0])

        sat_red = [True]    # off during b03's tour of REAL trained neurons (analytic %, not a verdict)

        def upd_sat(m):
            s = sat_pct(gt.get_value(), bt.get_value())
            m.set_value(s)
            m.set_color(DANGER if (s >= 20 and sat_red[0]) else DIM)

        sat_num.add_updater(upd_sat)
        dial.add_updater(lambda m: m.set_value(gt.get_value()))
        slider.add_updater(lambda m: m.set_value(bt.get_value()))

        # ---------------------------------------------------------------- b02
        with self.beat("b02", gap=0.3) as b:
            self.go(b, 0.25, FadeOut(clamps, scale=1.25), FadeOut(pin, shift=0.2 * DOWN),
                    FadeOut(lock_lab, shift=0.15 * DOWN), run_time=0.75)
            self.play(rail.animate.shift(LEFT * DX0), in_lab.animate.shift(LEFT * DX0),
                      out_lab.animate.shift(LEFT * DX0), run_time=0.6)
            # the x-hat it used to be: a dashed N(0, 1) reference
            xs_ref = np.linspace(-4.2, 4.2, 140)
            ref = DashedVMobject(VMobject().set_points_smoothly([H_IN.x_to_point(x, gaussian_pdf(x)) for x in xs_ref]),
                                 num_dashes=46).set_stroke(XHAT, width=2.4, opacity=0.85)
            # on the left flank (x ~ -1.8), outlined in BG so it stays legible over the
            # same-colour histogram when beta shifts the bars underneath it
            ref_lab = math(r"\hat{x}", color=XHAT, font_size=SIZE_SMALL).move_to(H_IN.x_to_point(-1.05, 0.33) + LEFT * 0.45)
            ref_lab.set_stroke(BG, width=6, background=True)
            self.play(Create(ref), FadeIn(ref_lab), run_time=0.55)
            self.add(ref_lab)
            self.go(b, "two", Write(eq), run_time=1.0)
            self.go(b, "gamma", FadeIn(dial, scale=0.8),
                    Indicate(eq.get_part(r"\gamma"), color=GAMMA, scale_factor=1.6),
                    brk_op.animate.set_value(1.0), glow_op.animate.set_value(1.0), run_time=0.7)
            self.go(b, "beta", FadeIn(slider, shift=0.1 * UP),
                    Indicate(eq.get_part(r"\beta"), color=BETA, scale_factor=1.6),
                    bl_op.animate.set_value(1.0), FadeIn(bdot, scale=0.5), FadeIn(b_lab),
                    FadeIn(sat_lab), FadeIn(sat_num), run_time=0.7)

        # ---------------------------------------------------------------- b03
        # one INK outline per toured neuron: N(beta_j, gamma_j), only the active one is shown
        outs = VGroup()
        for j in TOUR:
            gj, bj = float(GAMMAS[j]), float(BETAS[j])
            xs = np.linspace(max(bj - 3.6 * gj, -6), min(bj + 3.6 * gj, 6), 120)
            outs.add(VMobject(stroke_color=INK, stroke_width=3, stroke_opacity=0).set_points_smoothly(
                [H_IN.x_to_point(x, gaussian_pdf(x, bj, gj)) for x in xs]))
        # caption BELOW the histogram (clear of the beta dashed line, which runs up to the curve)
        real_lab = txt("real neurons, layer 1, trained γ and β:", size=SIZE_TINY, color=DIM)
        n_word = txt("neuron", size=SIZE_SMALL, color=INK)
        n_nums = VGroup(*[txt(str(j), size=SIZE_SMALL, color=INK) for j in TOUR])
        n_word.next_to(real_lab, RIGHT, buff=0.2)
        for t in n_nums:
            t.next_to(n_word, RIGHT, buff=0.12)
        align_baselines(real_lab, n_word, *n_nums)
        real_grp = VGroup(real_lab, n_word, n_nums)
        real_grp.move_to([X(-6), y_a - 1.02, 0], aligned_edge=LEFT)

        def ramp(lo, hi):
            return lambda a: float(np.clip((a - lo) / (hi - lo), 0, 1))

        def fade_text(m, f):
            return UpdateFromAlphaFunc(m, lambda mm, a: mm.set_opacity(f(a)), rate_func=linear)

        def fade_outline(m, f):
            return UpdateFromAlphaFunc(m, lambda mm, a: mm.set_stroke(opacity=0.95 * f(a)), rate_func=linear)

        # caveat for the tour: the % assumes x-hat ~ N(0, 1) (true on average, not per batch)
        sat_tag = math(r"\mathrm{if}\ \hat{x} \sim \mathcal{N}(0,\,1)", color=MUTED, font_size=SIZE_SMALL)
        sat_tag.move_to([5.15, -3.02, 0])

        # b03 runs 0.5 s past its audio: the reset after the tour (min_dur ~ audio + 0.5)
        with self.beat("b03", min_dur=10.35) as b:
            # gamma: 1 -> 2.5 on "Turn up gamma", held through "stretches toward the tails",
            # eased back to 1 in the pause before "beta"; the beta sweep starts ON "beta"
            t_back, t_beta = b.at("tails", end=True), b.at("beta")
            self.go(b, 0.3, gt.animate.set_value(2.5), run_time=1.5, rate_func=smooth)
            self.go(b, t_back, gt.animate.set_value(1.0), run_time=max(0.3, t_beta - 0.04 - t_back),
                    rate_func=smooth)
            self.go(b, t_beta, bt.animate.set_value(1.5), run_time=0.85, rate_func=smooth)
            self.play(bt.animate.set_value(-1.0), run_time=0.85, rate_func=smooth)
            self.play(bt.animate.set_value(0.0), run_time=0.55, rate_func=smooth)
            # "each neuron learns where on tanh it wants to live": visit three real neurons,
            # all inside that sentence (~1 s each); visited outlines stay as faint ghosts
            b.wait_until("Each")
            sat_red[0] = False
            n_word.set_opacity(0)
            n_nums.set_opacity(0)
            self.add(n_word, n_nums, outs)
            GHOST = 0.32                   # outline opacity factor once the tour moves on
            step = max(0.8, (b.at("live", end=True) - b.elapsed) / len(TOUR))
            move = min(0.5, 0.5 * step)
            for k, j in enumerate(TOUR):
                anims = [gt.animate(rate_func=smooth).set_value(float(GAMMAS[j])),
                         bt.animate(rate_func=smooth).set_value(float(BETAS[j])),
                         fade_outline(outs[k], ramp(0.0, 0.35)),        # the target shape first
                         fade_text(n_nums[k], ramp(0.6, 1.0))]          # name it as it arrives
                if k == 0:
                    anims += [fade_text(n_word, ramp(0.6, 1.0)), FadeOut(ref), FadeOut(ref_lab),
                              FadeOut(in_lab), FadeIn(real_lab), FadeIn(sat_tag)]
                else:
                    anims += [fade_outline(outs[k - 1], lambda a: 1 - (1 - GHOST) * ramp(0.0, 0.35)(a)),
                              fade_text(n_nums[k - 1], lambda a: 1 - ramp(0.0, 0.4)(a))]
                self.play(*anims, run_time=move)
                self.wait(max(0.0, step - move))
            last = len(TOUR) - 1
            out_fade = lambda a: 1 - ramp(0.0, 0.5)(a)
            self.play(gt.animate(rate_func=smooth).set_value(1.0), bt.animate(rate_func=smooth).set_value(0.0),
                      fade_outline(outs[last], out_fade),
                      *[fade_outline(outs[k], lambda a: GHOST * out_fade(a)) for k in range(last)],
                      fade_text(n_nums[last], out_fade), fade_text(n_word, out_fade),
                      fade_text(real_lab, out_fade), fade_text(sat_tag, out_fade),
                      run_time=max(0.3, min(0.5, b.remaining - 0.02)))
            self.remove(n_word, n_nums, outs, sat_tag)
            sat_red[0] = True

        self.rail_parts = dict(rail=rail, eq=eq, dial=dial, slider=slider, sat=VGroup(sat_lab, sat_num),
                               extras=VGroup(out_lab, bracket, br_lab, bline, bdot, b_lab, glow, real_lab))

    # =============================================================================
    # b04-b05: gamma and beta are parameters: .weight and .bias, then trained values
    # =============================================================================
    def part_params(self):
        R = self.rail_parts
        dial, slider = R["dial"], R["slider"]
        for m in [dial, slider, R["rail"], *R["sat"], *R["extras"]]:
            m.clear_updaters()

        N = 100
        row_x0, pitch = -5.5, 0.11
        g_row = ParamRow(np.ones(N), "gamma", x0=row_x0, pitch=pitch, y0=0.35)
        b_row = ParamRow(np.zeros(N), "beta", x0=row_x0, pitch=pitch, y0=-1.75)
        row_right = row_x0 + (N - 1) * pitch + g_row.bar_w

        def vec_label(attr, sym, color, y):
            a = mono(attr, size=SIZE_LABEL, color=INK)
            m = math(rf"= {sym}", color=INK, font_size=SIZE_LABEL, tex_to_color={sym: color})
            m.next_to(a, RIGHT, buff=0.15)
            m.align_baseline(text_baseline(a))
            return VGroup(a, m).move_to([row_x0, y, 0], aligned_edge=LEFT)

        g_lab = vec_label(".weight", r"\gamma", GAMMA, 1.8)
        b_lab = vec_label(".bias", r"\beta", BETA, -0.35)
        g0 = math(r"\gamma_{0} = 1", font_size=SIZE_LABEL, tex_to_color=BN_COLORS)
        g0.move_to([row_right, 1.8, 0], aligned_edge=RIGHT).align_baseline(g_lab[1])
        b0 = math(r"\beta_{0} = 0", font_size=SIZE_LABEL, tex_to_color=BN_COLORS)
        b0.move_to([row_right, -0.35, 0], aligned_edge=RIGHT).align_baseline(b_lab[1])

        chip = code_chip("nn.BatchNorm1d(100)").move_to([-6.25, 2.75, 0], aligned_edge=LEFT)
        aff = code_chip("affine=True", color=DIM).next_to(chip, RIGHT, buff=0.22)
        caption = txt("at init: pure standardization", size=SIZE_SMALL, color=DIM).move_to([0, -3.05, 0])

        # ---------------------------------------------------------------- b04
        with self.beat("b04", gap=0.4) as b:
            self.play(*[FadeOut(m) for m in (R["rail"], R["eq"], R["sat"], R["extras"])],
                      dial.animate.move_to([-1.6, 0.75, 0]), slider.animate.move_to([1.9, -1.75, 0]),
                      run_time=0.8)
            # gradient descent nudges both knobs: each GRAD arrow points the way its knob moves
            # (curved along the dial's rim for gamma, horizontal above the knob for beta)
            cd = dial.face.get_center()
            rim = dial.face.width / 2 + 0.2

            def rim_arrow(a0, a1):
                ar = Arc(radius=rim, start_angle=a0 * DEGREES, angle=(a1 - a0) * DEGREES, arc_center=cd,
                         stroke_color=GRAD, stroke_width=5)
                ar.add_tip(tip_length=0.17, tip_width=0.17)
                return ar

            kp = slider.knob.get_center()
            ky = kp[1] + 0.42

            def knob_arrow(sgn):
                return Arrow([kp[0] - sgn * 0.27, ky, 0], [kp[0] + sgn * 0.27, ky, 0], buff=0, color=GRAD,
                             stroke_width=5, tip_length=0.17, max_tip_length_to_length_ratio=0.4)

            # dial value 1 points at 135 deg; larger gamma turns the needle clockwise
            spin = lambda sgn: (lambda m, u: m.rotate(-sgn * 8 * DEGREES * u, about_point=cd))
            slide = lambda sgn: (lambda m, u: m.shift(RIGHT * sgn * 0.12 * u))
            nudges = [(rim_arrow(182, 134), 0.35, spin(1)), (knob_arrow(1), 0.45, slide(1)),
                      (rim_arrow(126, 174), 0.72, spin(-1)), (knob_arrow(-1), 0.80, slide(-1))]
            arrs = [_arrow_opacity(base.copy(), 0) for base, _, _ in nudges]
            self.add(*arrs)
            self.play(ComponentAnimation(dial, lambda m, a: m.set_value(1 + 0.14 * bump(a, 0.35) - 0.1 * bump(a, 0.72))),
                      ComponentAnimation(slider, lambda m, a: m.set_value(0.35 * bump(a, 0.45) - 0.25 * bump(a, 0.8))),
                      *[UpdateFromAlphaFunc(ar, nudge_arrow(base, c, drift), rate_func=linear)
                        for ar, (base, c, drift) in zip(arrs, nudges)],
                      run_time=1.5)
            self.remove(*arrs)
            dial.set_value(1.0)
            slider.set_value(0.0)

            self.go(b, "In", FadeIn(chip, shift=0.15 * DOWN), run_time=0.6)
            # gamma: the one dial becomes 100 of them, the .weight vector (grows out from the dial)
            def centre_out(row, x):
                xs = np.array([row.x0 + k * row.pitch for k in range(len(row.bars))])
                return [row.bars[k] for k in np.argsort(np.abs(xs - x), kind="stable")]

            b.wait_until("gamma")
            dx = dial.get_center()[0]
            self.play(dial.animate.scale(0.12).set_opacity(0), FadeIn(g_lab, shift=0.1 * UP), run_time=0.45)
            self.play(Create(g_row.base),
                      LaggedStart(*[GrowFromEdge(bar, DOWN) for bar in centre_out(g_row, dx)], lag_ratio=0.012),
                      run_time=0.9)
            self.remove(dial)
            self.add(g_row)
            self.go(b, "weight", Indicate(g_lab[0], color=GAMMA, scale_factor=1.12), run_time=0.6)
            self.go(b, "one", FadeIn(g0, shift=0.1 * LEFT), run_time=0.5)
            # beta: the slider becomes the .bias vector
            b.wait_until("beta")
            sx0 = slider.knob.get_center()[0]
            self.play(slider.animate.scale(0.12).set_opacity(0), FadeIn(b_lab, shift=0.1 * UP), run_time=0.4)
            self.play(Create(b_row.base),
                      LaggedStart(*[GrowFromEdge(bar, DOWN) for bar in centre_out(b_row, sx0)], lag_ratio=0.012),
                      run_time=0.85)
            self.remove(slider)
            self.add(b_row)
            # gamma 1, beta 0 = pure standardization: the caption arrives with beta_0 = 0
            self.go(b, "zero", FadeIn(b0, shift=0.1 * LEFT), FadeIn(caption, shift=0.1 * UP), run_time=0.5)
            self.go(b, "affine", FadeIn(aff, shift=0.2 * LEFT), run_time=0.5)
            self.play(Circumscribe(VGroup(chip, aff), color=INK, buff=0.08),
                      run_time=min(0.9, max(0.3, b.remaining + 0.3)))

        # ---------------------------------------------------------------- b05
        step_num = LiveNumber(200000, fmt=lambda v: f"{int(round(v)):,}", size=SIZE_H2, color=INK, font=SANS,
                              align="right")
        step_num.move_to([6.35, 2.75, 0], aligned_edge=RIGHT)
        step_lab = txt("training step", size=SIZE_SMALL, color=DIM).next_to(step_num, LEFT, buff=0.25)
        align_baselines(step_num, step_lab)
        near = txt("step 5,000: still near 1 and 0", size=SIZE_TINY, color=DIM).next_to(step_num, DOWN, buff=0.2)
        near.align_to(step_num, RIGHT)
        step_num.set_value(0)
        layer_pill = pill("layer 1", color=DIM, size=SIZE_SMALL).next_to(aff, RIGHT, buff=0.22)

        RUN = 2.7                           # training run; ends before 'layer' (2.71 s)
        T_HOLD0, T_HOLD1 = 0.22, 0.60       # dwell at step 5,000 = 0.38 * 2.7 = 1.03 s

        def step_of(a):
            if a < T_HOLD0:
                return 5000 * smooth(a / T_HOLD0)
            if a < T_HOLD1:
                return 5000
            u = (a - T_HOLD1) / (1 - T_HOLD1)
            return 5000 + (200000 - 5000) * u ** 2.2

        def params_at(step):
            """(gamma[100], beta[100]) at a step: init -> real 5k ranges -> trained (interpolated)."""
            if step <= 5000:
                t = step / 5000.0
                return 1.0 + t * (G5K - 1.0), t * B5K
            s = math.sqrt((step - 5000) / 195000.0)
            return G5K + s * (GAMMAS - G5K), B5K + s * (BETAS - B5K)

        def near_opacity(step):    # fades in over steps 4,000-5,000, out over 5,000-6,500
            return float(np.clip((step - 4000) / 1000, 0, 1) * (1 - np.clip((step - 5000) / 1500, 0, 1)))

        interp_tag = txt("path between saved steps (0, 5k, 200k) interpolated", size=SIZE_TINY, color=MUTED)
        interp_tag.move_to([6.35, -3.62, 0], aligned_edge=RIGHT)
        strip_cap = txt("1 square = 1 of the 100 neurons, placed by its value", size=SIZE_TINY, color=DIM)
        strip_cap.move_to([0, -3.1, 0])

        # strip histograms (targets of the collapse)
        gl, gh, g_bw = 0.8, 1.85, 0.025
        bl, bh, b_bw = -1.0, 1.5, 0.05
        hx0, hx1 = -3.5, 3.5
        g_ax_y, b_ax_y = 0.35, -2.2
        g_tg = strip_targets(GAMMAS, gl, gh, hx0, hx1, g_ax_y, g_bw)
        b_tg = strip_targets(BETAS, bl, bh, hx0, hx1, b_ax_y, b_bw)
        GX = lambda v: hx0 + (v - gl) / (gh - gl) * (hx1 - hx0)
        BX = lambda v: hx0 + (v - bl) / (bh - bl) * (hx1 - hx0)

        def axis_with_ticks(y, ticks, fx, init_v):
            ax = Line([hx0 - 0.1, y, 0], [hx1 + 0.1, y, 0], color=AXIS, stroke_width=2)
            tk = VGroup(*[Line([fx(t), y, 0], [fx(t), y - 0.07, 0], color=AXIS, stroke_width=2) for t in ticks])
            tl = VGroup(*[txt(f"{t:g}".replace("-", "−"), size=SIZE_TINY, color=DIM).move_to([fx(t), y - 0.25, 0])
                          for t in ticks])
            init = DashedLine([fx(init_v), y, 0], [fx(init_v), y + 1.35, 0], color=MUTED, stroke_width=2,
                              dash_length=0.06)
            init_lab = txt("init", size=SIZE_TINY, color=MUTED).next_to(init, RIGHT, buff=0.08).align_to(init, UP)
            return VGroup(ax, tk, tl), VGroup(init, init_lab)

        g_axis, g_init = axis_with_ticks(g_ax_y, [1.0, 1.5], GX, 1.0)
        b_axis, b_init = axis_with_ticks(b_ax_y, [0, 1], BX, 0.0)
        # axis meaning: the value of gamma / beta (symbol at the right end of each axis)
        g_axis.add(math(r"\gamma", color=GAMMA, font_size=SIZE_LABEL).next_to([hx1 + 0.1, g_ax_y, 0], RIGHT, buff=0.14))
        b_axis.add(math(r"\beta", color=BETA, font_size=SIZE_LABEL).next_to([hx1 + 0.1, b_ax_y, 0], RIGHT, buff=0.14))

        def ext_label(v, fx, y, color, s):
            return txt(s, size=SIZE_SMALL, color=color, weight=SEMIBOLD).move_to([fx(v), y - 0.3, 0])

        g_min = ext_label(G_RANGE[0], GX, g_ax_y, GAMMA, f"{G_RANGE[0]:.2f}")
        g_max = ext_label(G_RANGE[1], GX, g_ax_y, GAMMA, f"{G_RANGE[1]:.2f}")
        b_min = ext_label(B_RANGE[0], BX, b_ax_y, BETA, f"{B_RANGE[0]:.2f}".replace("-", "−"))
        b_max = ext_label(B_RANGE[1], BX, b_ax_y, BETA, f"{B_RANGE[1]:.2f}")

        with self.beat("b05", gap=1.3) as b:
            # training: counter 0 -> 200,000 with a 1 s dwell at 5,000; bars drift from (1, 0)
            # to the trained values. Everything is driven by ONE linear alpha; the caption
            # fade-out and the counter fade-in are squeezed into the first 0.4 s.
            rain, rain_b = VGroup(), VGroup()
            self.add(rain, rain_b)
            rx = [row_x0 + k * pitch + 0.04 for k in range(4, 100, 8)]
            rx_b = [row_x0 + k * pitch + 0.04 for k in range(8, 100, 8)]
            near.set_opacity(0)
            step_num.set_value(0)
            step_num.set_opacity(0)
            self.add(near, step_num)
            early = lambda t: smooth(min(1.0, t * RUN / 0.4))

            def upd_step(m, a):
                m.set_value(step_of(a))
                m.set_opacity(early(a))

            self.play(ComponentAnimation(g_row, lambda m, a: m.set_values(params_at(step_of(a))[0])),
                      ComponentAnimation(b_row, lambda m, a: m.set_values(params_at(step_of(a))[1])),
                      UpdateFromAlphaFunc(step_num, upd_step, rate_func=linear),
                      UpdateFromAlphaFunc(near, lambda m, a: m.set_opacity(near_opacity(step_of(a))),
                                          rate_func=linear),
                      grad_rain(rain, rx + [x + 0.05 for x in rx], g_row.y0 - 0.05, run_time=RUN, seed=1),
                      grad_rain(rain_b, rx_b + [x + 0.05 for x in rx_b], b_row.y0 - 0.05, run_time=RUN, seed=2),
                      FadeOut(caption, rate_func=early), FadeOut(g0, rate_func=early),
                      FadeOut(b0, rate_func=early), FadeIn(step_lab, rate_func=early),
                      FadeIn(interp_tag, rate_func=lambda t: smooth(float(np.clip((t * RUN - 0.4) / 0.4, 0, 1)))),
                      run_time=RUN)
            step_num.set_value(200000).set_opacity(1)
            self.remove(rain, rain_b, near)
            self.go(b, "layer", FadeIn(layer_pill, shift=0.15 * LEFT), run_time=0.45)
            # collapse each vector into a strip histogram
            b.wait_until("the")
            g_src = np.array([bar.get_start_anchors()[:4] for bar in g_row.bars])
            b_src = np.array([bar.get_start_anchors()[:4] for bar in b_row.bars])

            def collapse(row, src, tgt):
                def f(m, a):
                    for k, bar in enumerate(row.bars):
                        t = smooth(float(np.clip((a - 0.45 * k / 99.0) / 0.55, 0, 1)))
                        c = src[k] + (tgt[k] - src[k]) * t
                        bar.set_points_as_corners([*c, c[0]])
                    row.base.set_stroke(opacity=1 - a)
                return f

            self.play(ComponentAnimation(g_row, collapse(g_row, g_src, g_tg)),
                      ComponentAnimation(b_row, collapse(b_row, b_src, b_tg)),
                      FadeIn(g_axis), FadeIn(b_axis), FadeIn(g_init), FadeIn(b_init),
                      FadeOut(interp_tag), FadeIn(strip_cap, shift=0.05 * UP), run_time=1.5)
            self.go(b, "zero", FadeIn(g_min, shift=0.1 * UP), FadeIn(b_min, shift=0.1 * UP),
                    Indicate(g_row.bars[int(np.argmin(GAMMAS))], color=INK, scale_factor=1.8), run_time=0.6)
            b.wait_until("one", nth=2)
            self.play(FadeIn(g_max, shift=0.1 * UP), FadeIn(b_max, shift=0.1 * UP),
                      Indicate(g_row.bars[int(np.argmax(GAMMAS))], color=INK, scale_factor=1.8), run_time=0.55)
            # neuron 28 in both strips, called out right after "one point eight" so the labels
            # hold ~1.5 s here and then travel into b06 (they are not faded with param_parts).
            # Labels sit ABOVE each strip on short vertical leaders: gamma's leader runs up the
            # empty gutter right of its column (6 squares sit above neuron 28), beta's goes
            # straight up (its square tops its column). Positions come from the strip geometry.
            cg, cb = g_tg[COL].mean(axis=0), b_tg[COL].mean(axis=0)
            g_top = max(c[:, 1].max() for c in g_tg if abs(c[:, 0].mean() - cg[0]) < 1e-6)   # column top
            ring_g = Square(side_length=0.2, color=INK, stroke_width=3).move_to(cg)
            ring_b = Square(side_length=0.2, color=INK, stroke_width=3).move_to(cb)
            bin_w = (hx1 - hx0) * g_bw / (gh - gl)          # scene width of one gamma bin
            x_gut = cg[0] + 0.5 * bin_w                     # gutter between this column and the next
            lab_g = math(rf"\gamma_{{28}} = {G28:.2f}", font_size=SIZE_LABEL, tex_to_color=BN_COLORS)
            lab_g.move_to([x_gut, g_top + 0.28, 0], aligned_edge=DOWN)
            lab_b = math(rf"\beta_{{28}} = {B28:.2f}", font_size=SIZE_LABEL, tex_to_color=BN_COLORS)
            lab_b.move_to([cb[0], -1.38, 0], aligned_edge=DOWN)
            lead_g = Line([x_gut, ring_g.get_top()[1], 0], [x_gut, lab_g.get_bottom()[1] - 0.06, 0],
                          color=INK, stroke_width=1.5)
            lead_b = Line(ring_b.get_top(), [cb[0], lab_b.get_bottom()[1] - 0.06, 0], color=INK, stroke_width=1.5)
            n28 = txt("neuron 28", size=SIZE_SMALL, color=DIM).next_to(lab_g, UP, buff=0.12)
            self.play(Create(ring_g), Create(ring_b), Create(lead_g), Create(lead_b),
                      FadeIn(lab_g, shift=0.08 * DOWN), FadeIn(lab_b, shift=0.08 * DOWN), FadeIn(n28, shift=0.08 * DOWN),
                      run_time=0.55)

        self.param_parts = VGroup(chip, aff, layer_pill, step_lab, step_num, g_row, b_row, g_lab, b_lab, g_axis,
                                  b_axis, g_init, b_init, g_min, g_max, b_min, b_max, ring_g, ring_b,
                                  lead_g, lead_b, strip_cap)
        self.n28_parts = (n28, lab_g, lab_b)        # carried into b06

    # =============================================================================
    # b06: gamma = sigma_B, beta = mu_B undoes the normalization (real neuron 28)
    # =============================================================================
    def part_undo(self):
        y_line = -0.75
        # range covers every real value at every stage (x-hat * sigma_B reaches -4.63, x 7.59),
        # so DotPlot.positions never clips a dot into a false column at the axis end
        lo = min(float((XHAT_COL * SIGMA_B).min()), float(X_COL.min()), float(XHAT_COL.min()))
        hi = max(float((XHAT_COL * SIGMA_B).max()), float(X_COL.max()), float(XHAT_COL.max()))
        x_rng = (-5.0, 9.0)
        assert x_rng[0] < lo - 0.3 and hi + 0.3 < x_rng[1]
        kw = dict(x_range=x_rng, width=10.8, dot_r=0.085, labels=False)
        ghost = DotPlot(X_COL, **kw).shift(UP * y_line)
        live = DotPlot(XHAT_COL, color=XHAT, **kw).shift(UP * y_line)
        for m in (ghost.line, ghost.tick_marks, ghost.tick_labels):
            m.set_opacity(0)
        ghost.dots.set_fill(opacity=0).set_stroke(ACT, width=2.5, opacity=0.9)
        for d in live.dots:               # a little smaller than the ghost rings, so they land INSIDE them
            d.scale(0.68)
        live.mean_marker[0].set_fill(BETA)
        live.mean_marker[1].set_stroke(BETA)
        live.sigma_bracket[0].set_stroke(GAMMA, width=3)
        ghost.sigma_bracket[0].set_stroke(STAT, width=3)

        mu_lab = math(rf"\mu_{{\mathcal{{B}}}} = {MU_B:.2f}", font_size=SIZE_SMALL, color=STAT)
        b_mk_h = math(r"\beta", font_size=SIZE_LABEL).height
        mu_lab.next_to(ghost.mean_marker[0], DOWN, buff=0.06 + b_mk_h + 0.14)
        # the bracket spans mu_B +- sigma_B, so it is labelled like the live '+-gamma' one
        sg_lab = math(rf"\pm\sigma_{{\mathcal{{B}}}},\ \sigma_{{\mathcal{{B}}}} = {SIGMA_B:.2f}",
                      font_size=SIZE_SMALL, color=STAT)
        sg_lab.next_to(ghost.sigma_bracket[0].get_corner(UR), RIGHT, buff=0.1).shift(DOWN * 0.05)
        b_mk = math(r"\beta", font_size=SIZE_LABEL, color=BETA)
        # directly under its triangle, one row above the mu_B label: clear of the tick labels and
        # of mu_B; when beta lands on mu_B the two labels stack ('beta' over 'mu_B = 2.84')
        b_mk.add_updater(lambda m: m.next_to(live.mean_marker[0], DOWN, buff=0.06))
        g_mk = math(r"\pm\gamma", font_size=SIZE_LABEL, color=GAMMA)
        g_mk.add_updater(lambda m: m.next_to(live.sigma_bracket[0].get_corner(UL), LEFT, buff=0.1)
                         .shift(DOWN * 0.05))

        lg0 = VGroup(Dot(radius=0.085, fill_opacity=0).set_stroke(ACT, width=2.5),
                     txt("x, before batch norm", size=SIZE_SMALL, color=DIM)).arrange(RIGHT, buff=0.18)
        lg1_m = math(r"\gamma\,\hat{x} + \beta", font_size=SIZE_LABEL, tex_to_color=BN_COLORS)
        lg1 = VGroup(Dot(radius=0.085, color=XHAT), lg1_m).arrange(RIGHT, buff=0.18)
        legend = VGroup(lg0, lg1).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([3.55, 1.5, 0], aligned_edge=LEFT)
        # b05's neuron-28 callout carries over: "neuron 28" becomes the start of the tag, and
        # its learned gamma / beta settle under it (the dial and slider below are a what-if)
        n28, lab_g, lab_b = self.n28_parts
        n28_t = n28.copy().move_to([-6.3, 1.5, 0], aligned_edge=LEFT)
        tag_rest = txt(", one real batch of 32", size=SIZE_SMALL, color=DIM).next_to(n28_t, RIGHT, buff=0.03)
        align_baselines(n28_t, tag_rest)
        learned = txt("learned:", size=SIZE_SMALL, color=MUTED)
        lg_t, lb_t = lab_g.copy().scale(0.85), lab_b.copy().scale(0.85)
        VGroup(learned, lg_t, lb_t).arrange(RIGHT, buff=0.22)
        align_baselines(learned, lg_t, lb_t)
        lb_t.shift(RIGHT * 0.08)
        VGroup(learned, lg_t, lb_t).move_to([-6.3, 1.0, 0], aligned_edge=LEFT)

        EQ = (r"\gamma = \sigma_{\mathcal{B}},\ \beta = \mu_{\mathcal{B}} \;\Rightarrow\; y_i = \sigma_{\mathcal{B}}\,"
              r"\dfrac{x_i - \mu_{\mathcal{B}}}{\sigma_{\mathcal{B}}} + \mu_{\mathcal{B}} = x_i")
        eq = math(EQ, tex_to_color=BN_COLORS, font_size=SIZE_MATH).move_to([0, 2.75, 0])
        P = lambda idx: VGroup(*[eq.submobjects[i] for i in idx])
        part_g = P([0, 1, 2, 3, 4])
        part_b = P([5, 6, 7, 8])
        part_imp = P(list(range(9, 26)))
        part_x = P([26, 27, 28])
        x_i = P([27, 28])              # boxed alone; nudged right so the box clears the '='
        x_i.shift(RIGHT * 0.1)
        sig_hits, mu_hits = eq.part_indices(r"\sigma_{\mathcal{B}}"), eq.part_indices(r"\mu_{\mathcal{B}}")
        sig_1, sig_2, mu_1, mu_2 = P(sig_hits[1]), P(sig_hits[2]), P(mu_hits[1]), P(mu_hits[2])

        def strike(m):
            return Line(m.get_corner(DL) + LEFT * 0.04, m.get_corner(UR) + RIGHT * 0.04, color=INK, stroke_width=3)

        dial = gamma_dial(1.0, radius=0.55).move_to([-4.7, -2.65, 0])
        slider = BetaSlider(0.0, width=2.4).move_to([3.3, -2.6, 0])   # right of the mu_B label
        note = txt("learned γ and β are constants, so across batches it is approximate",
                   size=SIZE_SMALL, color=DIM).move_to([1.3, -3.45, 0])
        # the dial and slider are a what-if (set by hand), not neuron 28's learned values
        y_wi = dial.face.get_center()[1]
        wi = txt("what-if, set by hand", size=SIZE_SMALL, color=MUTED).move_to([-1.35, y_wi, 0])
        wi_l = arrow([wi.get_left()[0] - 0.14, y_wi, 0], [dial.face.get_right()[0] + 0.18, y_wi, 0],
                     color=MUTED, width=2.5, tip=0.13, buff=0)
        wi_r = arrow([wi.get_right()[0] + 0.14, y_wi, 0], [slider.sym.get_left()[0] - 0.18, y_wi, 0],
                     color=MUTED, width=2.5, tip=0.13, buff=0)
        what_if = VGroup(wi, wi_l, wi_r)

        with self.beat("b06", min_dur=13) as b:
            self.play(FadeOut(self.param_parts), n28.animate.move_to(n28_t), Transform(lab_g, lg_t),
                      Transform(lab_b, lb_t), FadeIn(learned, rate_func=lambda t: smooth(max(0.0, 2 * t - 1))),
                      run_time=0.6)
            self.play(FadeIn(live.line), FadeIn(live.tick_marks), FadeIn(live.tick_labels), FadeIn(tag_rest),
                      FadeIn(ghost.dots, lag_ratio=0.02), FadeIn(ghost.mean_marker), FadeIn(ghost.sigma_bracket),
                      FadeIn(mu_lab), FadeIn(sg_lab), FadeIn(lg0), run_time=0.6)
            self.add(ghost)
            self.play(FadeIn(live.dots, lag_ratio=0.02), FadeIn(live.mean_marker), FadeIn(live.sigma_bracket),
                      FadeIn(b_mk), FadeIn(g_mk), FadeIn(lg1), FadeIn(dial), FadeIn(slider), run_time=0.5)
            self.add(live)
            # gamma -> sigma_B: stretch about 0
            b.wait_until("gamma")
            self.play(live.animate_values(XHAT_COL * SIGMA_B), dial.animate_to(SIGMA_B),
                      FadeIn(what_if, rate_func=lambda t: smooth(min(1.0, t * 1.7 / 0.5))), run_time=1.7)
            self.go(b, "deviation", FadeIn(part_g, shift=0.1 * DOWN), Indicate(sg_lab, color=STAT), run_time=0.6)
            # beta -> mu_B: slide into the ghosts
            b.wait_until("beta")
            self.play(live.animate_values(X_COL), slider.animate_to(MU_B), run_time=1.3)
            rings = VGroup(*[d.copy().set_fill(opacity=0).set_stroke(INK, width=3, opacity=1) for d in ghost.dots])
            self.play(FadeIn(part_b, shift=0.1 * DOWN), Indicate(mu_lab, color=STAT),
                      LaggedStart(*[r.animate.scale(2.4).set_stroke(opacity=0) for r in rings], lag_ratio=0.015),
                      run_time=0.75)
            self.remove(rings)
            self.go(b, "normalization", FadeIn(part_imp, lag_ratio=0.05), run_time=0.9)
            s1, s2, m1, m2 = strike(sig_1), strike(sig_2), strike(mu_1), strike(mu_2)
            self.play(Create(s1), Create(s2), run_time=0.4)
            self.play(Create(m1), Create(m2), FadeIn(part_x, shift=0.1 * LEFT), run_time=0.45)
            box = focus_box(x_i, buff=0.08)
            self.go(b, "So", Create(box), Indicate(x_i, color=ACT, scale_factor=1.2), run_time=0.7)
            self.go(b, "never", FadeIn(note, shift=0.1 * UP), run_time=0.6)
            # a left-to-right glow along the matched pairs (no group scaling: dots stay on their ghosts)
            order = np.argsort(np.argsort(X_COL))
            hot = ManimColor(INK)

            def ripple(m, a):
                for k, d in enumerate(live.dots):
                    t = float(np.clip((a - 0.6 * order[k] / 31.0) / 0.4, 0, 1))
                    d.set_fill(interpolate_color(ManimColor(XHAT), hot, np.sin(np.pi * t)), opacity=1)
            self.go(b, "express", ComponentAnimation(live, ripple), run_time=1.1)

        for m in (b_mk, g_mk):
            m.clear_updaters()
        self.undo_parts = VGroup(ghost, live, mu_lab, sg_lab, b_mk, g_mk, legend, n28, tag_rest, learned, lab_g,
                                 lab_b, eq, s1, s2, m1, m2, box, dial, slider, what_if, note)

    # =============================================================================
    # b07-b08: the output BN's gamma = 0.1 in David's notebook; first loss
    # =============================================================================
    def part_output(self):
        net = NetworkStrip()
        net.scale_to_fit_width(10.6).move_to([0, 2.2, 0])
        for k in (0, 5):          # slot 1 filled since ch4; slot 6 drawn as a BN block
            net.bns[k].move_to(net.slots[k])
            net.slots[k].set_stroke(opacity=0)
            net.add(net.bns[k])
        bn_out = net.bns[5]

        code = code_block("nn.init.constant_(self.net[-1].weight, 0.1)", size=18).move_to([0, -3.42, 0])
        chars = code.code_lines[0]
        n_ch = len(chars)
        val_chars = VGroup(*chars[n_ch - 4:n_ch - 1])           # "0.1"
        w_chars = VGroup(*chars[n_ch - 11:n_ch - 5])            # "weight"

        gtr = ValueTracker(1.0)
        panel = OutPanel(Z27, g=1.0, row_h=0.08)
        panel.move_to([0.0, -0.55, 0], aligned_edge=UP).shift(UP * 1.25)
        uni, uni_lab = panel.make_uniform()
        frame = RoundedRectangle(width=panel.width + 0.8, height=panel.height + 0.8, corner_radius=0.18,
                                 fill_color=PANEL, fill_opacity=1, stroke_color=GRID, stroke_width=1.5)
        frame.move_to(panel, aligned_edge=UP).shift(UP * 0.22)
        tag = txt("illustration", size=SIZE_TINY, color=MUTED).move_to(frame.get_corner(DR) + [-0.18, 0.2, 0],
                                                                       aligned_edge=DR)
        spread = txt("real init spread: std 0.10", size=SIZE_TINY, color=MUTED)
        spread.move_to([panel.logit_axis.get_center()[0], tag.get_center()[1], 0])
        zoom_box = focus_box(bn_out, buff=0.08)
        zl = VGroup(Line(zoom_box.get_corner(DL), frame.get_corner(UL), color=FAINT, stroke_width=1.5),
                    Line(zoom_box.get_corner(DR), frame.get_corner(UR), color=FAINT, stroke_width=1.5))

        with self.beat("b07", gap=0.4) as b:
            self.play(FadeOut(self.undo_parts), run_time=0.5)
            self.play(FadeIn(net, lag_ratio=0.01), run_time=0.8)
            self.go(b, "this", FadeIn(code, shift=0.15 * UP), run_time=0.55)
            self.go(b, "last", Create(zoom_box), run_time=0.4)
            self.add(zl)
            self.bring_to_back(zl)
            zl.set_stroke(opacity=0)
            self.play(zl.animate.set_stroke(opacity=1), FadeIn(frame), FadeIn(panel), FadeIn(tag), run_time=0.7)
            self.go(b, "gamma", Indicate(panel.g_head, color=GAMMA, scale_factor=1.15),
                    w_chars.animate.set_color(GAMMA), run_time=0.6)
            panel.add_updater(lambda m: m.set_gamma(gtr.get_value()))
            hl = SurroundingRectangle(val_chars, color=GAMMA, buff=0.06, stroke_width=2.5, corner_radius=0.05)
            b.wait_until("zero")
            self.play(gtr.animate.set_value(0.1), Create(hl), val_chars.animate.set_color(GAMMA),
                      run_time=2.3, rate_func=smooth)
            panel.clear_updaters()
            self.go(b, "small", Indicate(panel.l_head, color=ACT), FadeIn(spread), run_time=0.6)
            self.go(b, "soft", Create(uni), FadeIn(uni_lab), run_time=0.6)
            self.go(b, "uniform", panel.pbars.animate(rate_func=there_and_back).set_fill(INK), run_time=0.7)

        # ---------------------------------------------------------------- b08
        left = OutPanel(Z27, g=0.1, show_gamma=False, prob_unit=20.0)
        right = OutPanel(Z27, g=1.0, show_gamma=False, prob_unit=20.0, dim=True)
        left.move_to([-3.4, -0.3, 0])
        right.move_to([3.4, -0.3, 0])
        l_uni, l_uni_lab = left.make_uniform()
        r_uni, r_uni_lab = right.make_uniform()
        head_l = math(r"\gamma_{\mathrm{out}} = 0.1", font_size=SIZE_LABEL, tex_to_color=BN_COLORS)
        head_l.next_to(left, UP, buff=0.32)
        head_r = math(r"\gamma_{\mathrm{out}} = 1", font_size=SIZE_LABEL, color=DIM).next_to(right, UP, buff=0.32)
        head_r.get_part(r"\gamma").set_fill(GAMMA, opacity=0.6)

        def loss_row(color, lab_color, value):
            n = LiveNumber(value, fmt="{:.2f}", size=SIZE_H2, color=color, font=SANS)   # shown at its real value
            lab = txt("first loss", size=SIZE_SMALL, color=lab_color)
            n.next_to(lab, RIGHT, buff=0.22)
            align_baselines(lab, n)
            return VGroup(lab, n)

        loss_l = loss_row(INK, DIM, LOSS0).next_to(l_uni_lab, DOWN, buff=0.45).set_x(left.get_center()[0])
        loss_r = loss_row(DIM, MUTED, LOSS_G1).set_x(right.get_center()[0]).align_to(loss_l, UP)
        nb_chip = txt(f"your notebook printed {NOTEBOOK_LOSS} (first batch)", size=SIZE_TINY, color=MUTED)
        nb_chip.next_to(loss_l, DOWN, buff=0.22)
        ill = txt("illustration", size=SIZE_TINY, color=MUTED)
        ill.move_to([right.get_right()[0], nb_chip.get_center()[1], 0], aligned_edge=RIGHT)
        # the gamma = 0.1 side starts centred and slides left when the gamma = 1 ghost arrives
        C = RIGHT * (0.0 - left.get_center()[0])
        left_side = [left, l_uni, l_uni_lab, head_l, loss_l, nb_chip]
        for m in left_side:
            m.shift(C)
        eqL = math(r"L_{0} \approx -\ln\dfrac{1}{27} = \ln 27 \approx 3.30", font_size=SIZE_MATH).move_to([0, 2.85, 0])
        x_eq = eqL.get_part("=")[0].get_center()[0]
        eqL_1 = VGroup(*[m for m in eqL.submobjects if m.get_center()[0] < x_eq - 1e-3])
        eqL_2 = VGroup(*[m for m in eqL.submobjects if m.get_center()[0] >= x_eq - 1e-3])

        with self.beat("b08", gap=2.0) as b:
            self.play(FadeOut(net), FadeOut(code), FadeOut(hl), FadeOut(zoom_box), FadeOut(zl), FadeOut(frame),
                      FadeOut(tag), FadeOut(spread), FadeOut(panel.gamma_col), FadeOut(panel.arrows),
                      ReplacementTransform(panel.logit_col, left.logit_col),
                      ReplacementTransform(panel.prob_col, left.prob_col),
                      ReplacementTransform(uni, l_uni), ReplacementTransform(uni_lab, l_uni_lab),
                      FadeIn(head_l, shift=0.1 * DOWN), run_time=0.9)
            self.add(left, l_uni, l_uni_lab)
            # the readout simply appears at the real value 3.29 (no count-up from 0.00)
            self.go(b, "loss", FadeIn(loss_l, shift=0.08 * UP), run_time=0.45)
            self.go(b, "three", Indicate(loss_l[1], color=INK, scale_factor=1.12), run_time=0.6)
            self.go(b, "natural", FadeIn(eqL_1, lag_ratio=0.05), Indicate(l_uni, color=INK), run_time=0.7)
            self.go(b, "twenty-seven", FadeIn(eqL_2, lag_ratio=0.05), run_time=0.7)
            self.play(FadeIn(nb_chip, shift=0.05 * UP), run_time=0.45)
            # the gamma = 1 ghost arrives at 'With' (with its tag); its loss readout appears
            # directly at 3.67 on "three point seven" (a different start, not a loss rising)
            self.go(b, "With", *[m.animate.shift(-C) for m in left_side],
                    FadeIn(right, shift=0.4 * LEFT), FadeIn(r_uni, shift=0.4 * LEFT), FadeIn(r_uni_lab, shift=0.4 * LEFT),
                    FadeIn(head_r, shift=0.4 * LEFT), FadeIn(ill), run_time=0.9)
            self.go(b, b.at("three", nth=3) - 0.08, FadeIn(loss_r, shift=0.08 * UP), run_time=0.5)
            # hold the finished comparison (>= 1.5 s), then fade to BG inside the 2 s gap
            self.wait(max(0.0, b.dur + 0.8 - b.elapsed))
            self.play(*[FadeOut(m) for m in list(self.mobjects)], run_time=0.9)
