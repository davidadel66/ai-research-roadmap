"""Chapter 14 - Recap: everything in one picture, plus the interview vocabulary.

b01  The network strip builds (BN slots still empty); a forward pulse shows the real activation std
     shrinking layer by layer at gain 1 (no BN); the tanh rail shows that same net's layer-1
     pre-activations, then 'too narrow' (gain 0.5, layer 2) and 'too wide' (gain 3, layer 1) real
     distributions. A DIM tag under the readouts names the net / layer of every rail state.
b02  BN blocks snap into the strip; the std bars even out (held, with a level line) and the rail returns
     to the Goldilocks band ('with BN · layer 1').
     Insets arrive on their phrases: batch matrix (real 32x100, column 28 normalised), the BN equation,
     gamma dial / beta slider (column 28's trained values), the struck-out bias ('b cancels in x - mu_B'), the jitter cloud
     (50 real batches), the train/eval switch flipping to eval, and the buffers drawer with a real EMA.
b03  The composite dims; Ioffe & Szegedy 2015 -> Santurkar et al. 2018 paper cards; 'still debated'.
b04  Vocabulary chips, each tied to the part it names (scale invariance turns the gain dial 1.67 -> 3 over
     the real BN configs, whose distribution does not move, and holds ~1.1 s against an INK ghost of the
     no-BN gain-3 input, sigma 3.40); BN / LN / RMS axis thumbnails (norm_axes.json), LN / RMS names
     underlined. Every element keeps the SAFE action-safe margin. The finished cheat sheet holds 1.5 s.
b05  The BN compute graph, centred and large, with empty dashed GRAD backward outlines revealed from
     x-hat back to x ('your turn'; no formulas), then the end card with sources; fade to BG.
     A silent pad makes the audio stream as long as the video.

Data (VD/precomputed): init_stats.json, bn_mechanics.json, jitter.json, running_stats.json,
norm_axes.json. Render (from VD):
  uv run manim render -qm --media_dir media/ch14 chapters/ch14_recap.py Ch14Recap
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

# =================================================================================================
# Real data
# =================================================================================================
INIT = load_precomputed("init_stats")
BM = load_precomputed("bn_mechanics")
J = load_precomputed("jitter")
RS = load_precomputed("running_stats")
NA = load_precomputed("norm_axes")


def _layer(cfg, k):
    return INIT["configs"][cfg]["batches"]["1024"]["layers"][k]


def _rail_state(cfg, k):
    """Input (pre-activation) counts on [-6, 6] (60 bins of hist_common) + tanh output counts (50 bins)."""
    L = _layer(cfg, k)
    hc = L["preact"]["hist_common"]
    e = np.asarray(hc["edges"], float)
    i0, i1 = int(np.argmin(np.abs(e + 6))), int(np.argmin(np.abs(e - 6)))
    assert abs(e[i0] + 6) < 1e-9 and abs(e[i1] - 6) < 1e-9 and i1 - i0 == 60
    a = L["act"]["hist"]
    assert len(a["counts"]) == 50 and abs(a["edges"][0] + 1) < 1e-9 and abs(a["edges"][-1] - 1) < 1e-9
    return dict(inc=np.asarray(hc["counts"], float)[i0:i1], outc=np.asarray(a["counts"], float),
                std=float(L["preact"]["std"]), sat=float(L["act"]["sat_pct"]))


RAIL = {
    "g1": _rail_state("nobn_tanh_gain1", 0),          # no BN, gain 1, layer 1: std 1.13, 6.4% (the strip's net)
    "bn": _rail_state("bn_tanh_gain1.667", 0),        # BN layer 1: std 1.00, 2.6% saturated
    "narrow": _rail_state("nobn_tanh_gain0.5", 1),    # no BN, gain 0.5, layer 2: std 0.23
    "wide": _rail_state("nobn_tanh_gain3", 0),        # no BN, gain 3, layer 1: std 3.40, 52.8%
    "bn0.2": _rail_state("bn_tanh_gain0.2", 0),       # BN is scale invariant: same picture
    "bn1": _rail_state("bn_tanh_gain1", 0),
    "bn3": _rail_state("bn_tanh_gain3", 0),
}
# which net / layer each rail state comes from (small DIM tag under the readouts)
RAIL_TAG = {"g1": "gain 1 · layer 1", "narrow": "gain 0.5 · layer 2", "wide": "gain 3 · layer 1",
            "bn": "with BN · layer 1", "bn0.2": "with BN · layer 1", "bn1": "with BN · layer 1",
            "bn3": "with BN · layer 1"}
STD_GAIN1 = [float(l["act"]["std"]) for l in INIT["configs"]["nobn_tanh_gain1"]["batches"]["1024"]["layers"]]
STD_BN = [float(l["act"]["std"]) for l in INIT["configs"]["bn_tanh_gain1"]["batches"]["1024"]["layers"]]  # same gain, with BN

X_MAT = np.asarray(BM["x"], float)            # (32, 100) pre-BN Linear-1 output, trained model
XH_MAT = np.asarray(BM["x_hat"], float)
Y_MAT = np.asarray(BM["y"], float)
COL = int(BM["highlight"]["col"])              # 28
G28, B28 = float(BM["highlight"]["gamma"]), float(BM["highlight"]["beta"])   # 1.553, -0.4741

P_B = np.asarray(J["p_true_train_mode"], float)    # p('l' | 'abe') in 50 train-mode batches
P_EVAL = float(J["p_true_eval"])                   # 0.6909
assert J["example"]["context"] == "abe" and J["example"]["target"] == "l" and len(P_B) == 50

_S = RS["series"]
EMA_STEPS = np.asarray(_S["steps"][:201], float)
assert EMA_STEPS[-1] == 200 and np.all(np.diff(EMA_STEPS) == 1)
EMA_BATCH = np.array([np.nan if r[0] is None else r[0] for r in _S["batch_mean"][:201]], float)
EMA_RUN = np.array([r[0] for r in _S["running_mean_m0.1"][:201]], float)
EMA_NEURON = int(RS["neurons"][0])                 # 49

NA_X = np.asarray(NA["x"], float)                  # (8, 12)
NA_BN = np.asarray(NA["batchnorm"]["out"], float)
NA_LN = np.asarray(NA["layernorm"]["out"], float)
NA_RMS = np.asarray(NA["rmsnorm"]["out"], float)

EQ_FULL = r"y = \gamma\,\dfrac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^{2} + \epsilon}} + \beta"

CHIP = 20          # vocabulary chip text size (>= SIZE_TINY)

# =================================================================================================
# Layout (14.2 x 8 frame). One fixed grid; every inset has its own slot, chips have reserved slots.
# =================================================================================================
STRIP_W, STRIP_C = 6.9, np.array([0.45, 2.65, 0])       # raised 0.1: the b04 thumbnails clear its bottom
RAIL_AX_C = np.array([-4.95, 0.68, 0])
MAT_C = np.array([0.15, 1.0, 0])
EQ_C = np.array([0.15, -0.48, 0])
PAR_C = np.array([-0.05, -2.12, 0])
STRUCK_C = np.array([5.6, 3.12, 0])
JIT_Y = 1.1
SW_X = 4.65
DRAW_C = np.array([4.55, -2.21, 0])
DRAW_W = 4.15
DIAL_C = np.array([-6.35, 2.71, 0])
RAIL_BIG, RAIL_BIG_AX_X, RAIL_BIG_TOP = 1.36, -0.14, 0.75   # b01: the rail is shown larger (axes centre x, top y)
THUMB_Y = 1.58                                             # b04 BN / LN / RMS thumbnails (replace the jitter cloud)
THUMB_CELL = 0.07
THUMB_XS = [3.25, 4.68, 6.08]
GRAPH_C = np.array([0.0, -1.0, 0])                         # b05 compute graph, centred over the dimmed composite
EMA_CHIP_Y = -1.2                                          # b04 'batch vs running stats (EMA)' chip
CHIP_ROW_Y = -3.22                                         # b04 bottom chip row (affine / params vs buffers)
SAFE = 0.45                                                # action-safe margin (units) every element keeps


# =================================================================================================
# Small helpers
# =================================================================================================
def ramp(t, a, b):
    """0 before a, 1 after b, smoothstep between."""
    if b <= a:
        return float(t >= a)
    u = float(np.clip((t - a) / (b - a), 0, 1))
    return u * u * (3 - 2 * u)


def vchip(lines, accent=INK, size=CHIP, row_buff=0.1, pad_y=0.24):
    """Vocabulary chip: PANEL card, thin INK outline, accent dot, INK text (1-2 lines)."""
    rows = VGroup(*[txt(s, size=size, color=INK) if isinstance(s, str) else s for s in lines])
    rows.arrange(DOWN, aligned_edge=LEFT, buff=row_buff)
    dot = Dot(radius=0.065, color=accent).next_to(rows[0], LEFT, buff=0.16)
    dot.set_y(rows[0].get_center()[1])
    body = VGroup(dot, rows)
    box = RoundedRectangle(width=body.width + 0.36, height=body.height + pad_y,
                           corner_radius=min(0.16, (body.height + pad_y) / 2), fill_color=PANEL, fill_opacity=1,
                           stroke_color=INK, stroke_width=1.6).move_to(body)
    g = VGroup(box, dot, rows)
    g.box, g.dot, g.rows = box, dot, rows
    return g


def leader(a, b, color=INK, opacity=0.65):
    """Thin line from point a to point b with a small dot at b."""
    ln = Line(a, b, color=color, stroke_width=1.6, stroke_opacity=opacity)
    d = Dot(b, radius=0.035, color=color, fill_opacity=opacity)
    return VGroup(ln, d)


def tether(a, b):
    """Thin INK line joining an inset to the strip (b02)."""
    return DashedLine(a, b, color=INK, stroke_width=1.3, stroke_opacity=0.35, dash_length=0.06)


def fin(*mobs, **kw):
    return [FadeIn(m, **kw) for m in mobs]


def fout(*mobs, **kw):
    return [FadeOut(m, **kw) for m in mobs]


# =================================================================================================
# Components built for this chapter (storyboard motifs that are not in common.py)
# =================================================================================================
class Rail(TanhPlot):
    """tanh_rail fed with real histogram counts (input hist_common bins, tanh-output act bins),
    plus live readouts (input std, % saturated) that morph with the data."""

    def __init__(self, start="g1"):
        seed = np.random.default_rng(0).standard_normal(4000)   # construction only; replaced below
        dens_in = RAIL["bn"]["inc"] / RAIL["bn"]["inc"].sum() / 0.2      # y scale fixed by the BN state
        dens_out = RAIL["bn"]["outc"] / RAIL["bn"]["outc"].sum() / 0.04
        super().__init__(x_max=6, width=3.1, height=1.4, inputs=seed, in_bins=60, out_bins=50,
                         in_height=0.5, out_width=0.62, zone_label=False,
                         in_y_max=1.25 * dens_in.max(), out_y_max=1.25 * dens_out.max())
        self.shift(RAIL_AX_C - self.ax.get_center())
        s = RAIL[start]
        self.in_hist.set_data(counts=s["inc"])
        self.out_hist.set_data(counts=s["outc"])
        self.curve_label.set_opacity(0)    # small plot: the axes speak for themselves
        # readouts under the input histogram
        self.sig_lab = math(r"\sigma =", font_size=SIZE_SMALL, color=DIM)
        self.sig_num = LiveNumber(s["std"], "{:.2f}", size=SIZE_SMALL, color=INK)
        self.sat_num = LiveNumber(88.8, "{:.1f}%", size=SIZE_SMALL, color=DIM, font=SANS, align="right")
        self.sat_lab = txt("saturated", size=SIZE_SMALL, color=DIM)
        self.sig_num.next_to(self.sig_lab, RIGHT, buff=0.1).align_baseline(self.sig_lab)
        self.sat_num.next_to(self.sig_num, RIGHT, buff=0.6)
        align_baselines(self.sig_lab, self.sat_num)
        self.sat_lab.next_to(self.sat_num, RIGHT, buff=0.12)
        align_baselines(self.sig_lab, self.sat_lab)
        self.readouts = VGroup(self.sig_lab, self.sig_num, self.sat_num, self.sat_lab)
        self.readouts.next_to(self.in_hist, DOWN, buff=0.22).align_to(self.ax, LEFT).shift(RIGHT * 0.1)
        self._set_readouts(s["std"], s["sat"])
        self.in_label = txt("pre-activation", size=SIZE_TINY, color=DIM).next_to(self.in_hist.axis_line, RIGHT,
                                                                                 buff=0.15)
        self.in_label.align_to(self.in_hist.axis_line, DOWN).shift(UP * 0.04)
        self.out_label = txt("output", size=SIZE_TINY, color=DIM).next_to(self.out_hist, DOWN, buff=0.12)
        self.add(self.readouts, self.in_label, self.out_label)
        # state tags: which net / layer the histograms come from. All are built now (one per distinct
        # text, same spot under the readouts) and crossfaded by opacity inside morph(), so the rail's
        # family never changes (no re-parenting while it is on screen).
        self.tags = {}
        for text in dict.fromkeys(RAIL_TAG.values()):
            t = txt(text, size=SIZE_TINY, color=DIM)
            t.next_to(self.readouts, DOWN, buff=0.08).align_to(self.readouts, LEFT)
            t.set_fill(opacity=1.0 if text == RAIL_TAG[start] else 0.0)
            self.tags[text] = t
            self.add(t)
        align_baselines(*self.tags.values())
        self.state = dict(std=s["std"], sat=s["sat"], tag=RAIL_TAG[start])

    def _set_readouts(self, std, sat):
        self.sig_num.set_value(std)
        self.sat_num.set_value(sat)
        c = DANGER if sat >= 20 else DIM
        self.sat_num.set_color(c)
        self.sat_lab.set_color(c)

    def morph(self, key, **kw):
        """Morph input + output histograms and readouts to RAIL[key] (one ComponentAnimation)."""
        s = RAIL[key]
        fi = self.in_hist.morph_fn(counts=s["inc"])
        fo = self.out_hist.morph_fn(counts=s["outc"])
        s0, t0, g0 = self.state["std"], self.state["sat"], self.state["tag"]
        s1, t1, g1 = s["std"], s["sat"], RAIL_TAG[key]
        self.state = dict(std=s1, sat=t1, tag=g1)
        tag0, tag1 = self.tags[g0], self.tags[g1]

        def upd(m, a):
            fi(a)
            fo(a)
            self._set_readouts(s0 + (s1 - s0) * a, t0 + (t1 - t0) * a)
            if tag0 is not tag1:   # out, then in: the two lines never share pixels
                tag0.set_fill(opacity=1 - ramp(a, 0.0, 0.45))
                tag1.set_fill(opacity=ramp(a, 0.55, 1.0))

        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, upd, **kw)

    def zones_flash(self, peak=0.62, **kw):
        def upd(m, a):
            o = 0.25 + (peak - 0.25) * np.sin(np.pi * a) ** 2
            for z in self.zones:
                z.set_fill(opacity=o)
        return ComponentAnimation(self, upd, **kw)


class StdBars(VGroup):
    """Small activation-std bars hanging under the strip's tanh glyphs (b01-b02)."""

    def __init__(self, xs, base_y, values, unit=0.72, w=0.2):
        super().__init__()
        self.xs, self.base_y, self.unit, self.w = list(xs), base_y, unit, w
        self.vals = list(values)
        self.bars = VGroup(*[Rectangle(width=w, height=0.01, stroke_width=0, fill_color=ACT, fill_opacity=0)
                             for _ in xs])
        self.nums = VGroup()
        for x, v in zip(xs, values):
            n = LiveNumber(v, "{:.2f}", size=SIZE_TINY, color=DIM, font=SANS, align="center")
            n.move_to([x, base_y - 0.2, 0])
            n.set_fill(opacity=0)
            self.nums.add(n)
        self.add(self.bars, self.nums)
        self.grow = [0.0] * len(xs)
        self._draw()

    def _draw(self):
        for k, (b, x, v, g) in enumerate(zip(self.bars, self.xs, self.vals, self.grow)):
            h = max(v * self.unit * g, 0.004)
            y0 = self.base_y
            b.set_points_as_corners([[x - self.w / 2, y0, 0], [x + self.w / 2, y0, 0], [x + self.w / 2, y0 + h, 0],
                                     [x - self.w / 2, y0 + h, 0], [x - self.w / 2, y0, 0]])
            b.set_fill(ACT, opacity=0.9 * min(1.0, g * 3))
            self.nums[k].set_value(v)
            self.nums[k].set_fill(opacity=min(1.0, g * 2))

    def grow_at(self, fracs, **kw):
        """Bar k grows when the pulse alpha passes fracs[k]."""
        def upd(m, a):
            self.grow = [ramp(a, f - 0.02, f + 0.12) for f in fracs]
            self._draw()
        return ComponentAnimation(self, upd, **kw)

    def morph_to(self, values, **kw):
        v0, v1 = list(self.vals), list(values)

        def upd(m, a):
            self.vals = [p + (q - p) * a for p, q in zip(v0, v1)]
            self._draw()
        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, upd, **kw)


def gamma_dial(value=1.0, radius=0.3):
    """gamma_dial motif: GainDial(vmin=0, vmax=3, label=None) with a GAMMA ring and a gamma label."""
    d = GainDial(value, vmin=0.0, vmax=3.0, radius=radius, label=None, fmt="{:.2f}")
    d.face.set_stroke(GAMMA, width=3)
    d.pointer.set_stroke(GAMMA, width=4)
    d.hub.set_fill(GAMMA)
    d.value_text.set_color(INK)
    d.sym = math(r"\gamma", color=GAMMA, font_size=SIZE_LABEL).next_to(d.face, LEFT, buff=0.14)
    d.add(d.sym)
    return d


class BetaSlider(VGroup):
    """beta_slider motif: horizontal track -3..3, BETA knob and fill from 0, value readout."""

    def __init__(self, value=0.0, vmin=-3.0, vmax=3.0, width=1.15):
        super().__init__()
        self.vmin, self.vmax = vmin, vmax
        self.track = Line(LEFT * width / 2, RIGHT * width / 2, color=FAINT, stroke_width=6)
        self.ticks, self.tick_labels = VGroup(), VGroup()
        for t in (vmin, 0, vmax):
            p = self._x(t)
            self.ticks.add(Line(p + DOWN * 0.08, p + DOWN * 0.17, color=DIM, stroke_width=2))
            self.tick_labels.add(txt(f"{t:g}".replace("-", "−"), size=SIZE_TINY, color=DIM).next_to(p, DOWN, buff=0.21))
        self.fill = Line(self._x(0), self._x(0) + RIGHT * 1e-3, color=BETA, stroke_width=6)
        self.knob = Circle(radius=0.11, fill_color=BETA, fill_opacity=1, stroke_color=INK, stroke_width=1.5)
        self.sym = math(r"\beta", color=BETA, font_size=SIZE_LABEL).next_to(self.track, LEFT, buff=0.18)
        self.value_text = LiveNumber(value, fmt="{:.2f}", size=SIZE_SMALL, color=INK, font=SANS, align="right")
        self.value_text.next_to(self.track, UP, buff=0.16).align_to(self.track, RIGHT)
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


class MiniSwitch(VGroup):
    """Compact train_eval_switch (same parts and colours as common.TrainEvalSwitch, sized so every
    label stays >= SIZE_TINY inside a 4.5-wide inset): STAT batch stats / RUN running stats ->
    lever -> gold BN block."""

    def __init__(self, center_x=SW_X, y_train=0.0, y_eval=-0.62, mode="train"):
        super().__init__()
        bw, bh = 1.55, 0.44
        x_src = center_x - 1.5
        self.src_train = VGroup(RoundedRectangle(width=bw, height=bh, corner_radius=0.12, stroke_color=STAT, stroke_width=2.2,
                                                 fill_color=STAT, fill_opacity=0.1),
                                math(r"\mu_{\mathcal{B}},\ \sigma^{2}_{\mathcal{B}}", font_size=SIZE_SMALL, color=STAT))
        self.src_eval = VGroup(RoundedRectangle(width=bw, height=bh, corner_radius=0.12, stroke_color=RUN, stroke_width=2.2,
                                                fill_color=RUN, fill_opacity=0.1),
                               math(r"\mu_{\mathrm{run}},\ \sigma^{2}_{\mathrm{run}}", font_size=SIZE_SMALL, color=RUN))
        for g, y in ((self.src_train, y_train), (self.src_eval, y_eval)):
            g[0].move_to([x_src, y, 0])
            g[1].move_to(g[0])
        self.c_train = Dot([center_x - 0.35, y_train, 0], radius=0.06, color=STAT)
        self.c_eval = Dot([center_x - 0.35, y_eval, 0], radius=0.06, color=RUN)
        ym = 0.5 * (y_train + y_eval)
        self.pivot = Dot([center_x + 0.3, ym, 0], radius=0.075, color=INK)
        self.bn = bn_block(0.46, 0.82).move_to([center_x + 1.3, ym, 0])
        self.w_train = Line(self.src_train[0].get_right(), self.c_train.get_center(), stroke_width=3)
        self.w_eval = Line(self.src_eval[0].get_right(), self.c_eval.get_center(), stroke_width=3)
        self.w_out = Line(self.pivot.get_center(), self.bn.get_left(), stroke_width=3, color=INK)
        self.lever = Line(self.pivot.get_center(), self.c_train.get_center(), color=INK, stroke_width=4.5)
        self.l_train = txt("train", size=SIZE_TINY, color=STAT).next_to(self.c_train, RIGHT, buff=0.1).shift(UP * 0.14)
        self.l_eval = txt("eval", size=SIZE_TINY, color=RUN).next_to(self.c_eval, RIGHT, buff=0.1).shift(DOWN * 0.14)
        self.add(self.w_train, self.w_eval, self.w_out, self.src_train, self.src_eval, self.c_train, self.c_eval,
                 self.lever, self.pivot, self.bn, self.l_train, self.l_eval)
        self.mode = "train"
        self._lever(1.0)
        self._style(1.0)
        if mode == "eval":
            self._lever(0.0)
            self._style(0.0)
            self.mode = "eval"

    def _lever(self, t):
        p = self.pivot.get_center()
        a_tr = np.arctan2(*(self.c_train.get_center() - p)[[1, 0]])
        a_ev = np.arctan2(*(self.c_eval.get_center() - p)[[1, 0]])
        ang = a_ev + (a_tr - a_ev) * t
        L = np.linalg.norm(self.c_train.get_center() - p)
        self.lever.put_start_and_end_on(p, p + L * np.array([np.cos(ang), np.sin(ang), 0]))

    def _style(self, t):
        self.w_train.set_stroke(interpolate_color(ManimColor(FAINT), ManimColor(STAT), t), width=2 + 1.5 * t)
        self.w_eval.set_stroke(interpolate_color(ManimColor(FAINT), ManimColor(RUN), 1 - t), width=2 + 1.5 * (1 - t))
        self.w_out.set_stroke(interpolate_color(ManimColor(RUN), ManimColor(STAT), t))
        self.l_train.set_opacity(0.4 + 0.6 * t)
        self.l_eval.set_opacity(0.4 + 0.6 * (1 - t))
        for g, e in ((self.src_train, t), (self.src_eval, 1 - t)):
            g[0].set_stroke(opacity=0.45 + 0.55 * e)
            g[0].set_fill(opacity=0.04 + 0.1 * e)
            g[1].set_fill(opacity=0.5 + 0.5 * e)

    def flip(self, to=None, **kw):
        to = to or ("eval" if self.mode == "train" else "train")
        t0, t1 = (1.0, 0.0) if to == "eval" else (0.0, 1.0)
        self.mode = to

        def upd(m, a):
            t = t0 + (t1 - t0) * a
            self._lever(t)
            self._style(t)

        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, upd, **kw)


class Drawer(VGroup):
    """buffers drawer (storyboard 'drawers'): panel titled in mono, RUN pills, and the real EMA of
    BN-1 neuron 49 over the first 200 steps (running_stats.json): STAT batch means, RUN running mean."""

    def __init__(self, center=DRAW_C, w=DRAW_W, h=1.3):
        super().__init__()
        self.bg = RoundedRectangle(width=w, height=h, corner_radius=0.16, fill_color=PANEL, fill_opacity=1,
                                   stroke_color=GRID, stroke_width=1.5).move_to(center)
        self.title = mono("model.buffers()", size=SIZE_TINY, color=INK)   # parallel to model.parameters()
        self.title.move_to(self.bg.get_corner(UL) + np.array([0.2 + self.title.width / 2, -0.22, 0]))

        def rpill(s):
            t = mono(s, size=SIZE_TINY, color=RUN)
            r = RoundedRectangle(width=t.width + 0.24, height=t.height + 0.13, corner_radius=(t.height + 0.13) / 2,
                                 fill_color=RUN, fill_opacity=0.14, stroke_color=RUN, stroke_width=1.4).move_to(t)
            return VGroup(r, t)

        self.pills = VGroup(rpill("running_mean"), rpill("running_var")).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        self.pills.next_to(self.title, DOWN, buff=0.12).align_to(self.title, LEFT)
        # EMA sparkline area (right part of the drawer)
        x0, x1 = self.pills.get_right()[0] + 0.3, self.bg.get_right()[0] - 0.2
        y0, y1 = self.bg.get_bottom()[1] + 0.16, self.title.get_bottom()[1] - 0.06
        lo, hi = -3.05, 0.1
        X = lambda s: x0 + (x1 - x0) * s / 200.0
        Y = lambda v: y0 + (y1 - y0) * (v - lo) / (hi - lo)
        self.zero = DashedLine([x0, Y(0), 0], [x1, Y(0), 0], color=FAINT, stroke_width=1.2, dash_length=0.05)
        self.bdots = VGroup(*[Dot([X(s), Y(v), 0], radius=0.022, color=STAT, fill_opacity=0.85)
                              for s, v in zip(EMA_STEPS, EMA_BATCH) if not np.isnan(v) and int(s) % 2 == 0])
        self.ema_xy = [np.array([X(s), Y(v), 0]) for s, v in zip(EMA_STEPS, EMA_RUN)]
        self.ema = VMobject(stroke_color=RUN, stroke_width=2.6).set_points_as_corners(self.ema_xy)
        lab = txt("EMA", size=SIZE_TINY, color=RUN, weight=SEMIBOLD)
        lab.next_to(self.ema.get_end(), UP, buff=0.1).align_to(self.ema, RIGHT)
        # PANEL backing so the batch-mean dots behind the label do not cut through it
        back = BackgroundRectangle(lab, color=PANEL, fill_opacity=0.92, buff=0.04)
        self.ema_lab = VGroup(back, lab)
        self.add(self.bg, self.title, self.pills, self.zero, self.bdots, self.ema, self.ema_lab)

    def ema_point(self, step):
        """Point on the running-mean curve at training step `step` (0..200)."""
        return self.ema_xy[int(np.clip(step, 0, len(self.ema_xy) - 1))]


class JitterCloud(VGroup):
    """jitter_traces as a compact cloud: p('l' | 'abe') in each of 50 train-mode batches (jitter.json),
    one dot per batch (beeswarm stacking), dashed RUN line at the eval-mode value."""

    def __init__(self, y=JIT_Y, x0=2.75, x1=6.6, lo=0.3, hi=0.9):
        super().__init__()
        X = lambda p: x0 + (x1 - x0) * (p - lo) / (hi - lo)
        self.axis = Line([x0, y, 0], [x1, y, 0], color=AXIS, stroke_width=2)
        self.ticks, self.tick_labels = VGroup(), VGroup()
        for t in (0.4, 0.6, 0.8):
            self.ticks.add(Line([X(t), y, 0], [X(t), y - 0.06, 0], color=AXIS, stroke_width=2))
            self.tick_labels.add(txt(f"{t:.1f}", size=SIZE_TINY, color=DIM).next_to([X(t), y - 0.06, 0], DOWN, buff=0.06))
        r = 0.04
        placed = []
        self.dots = VGroup()
        for p in P_B:
            x = X(p)
            lvl = 0
            while any(abs(x - px) < 2.0 * r and l == lvl for px, l in placed):
                lvl += 1
            placed.append((x, lvl))
            self.dots.add(Dot([x, y + r + 0.03 + lvl * 1.75 * r, 0], radius=r, color=ACT, fill_opacity=0.95))
        top = max(d.get_top()[1] for d in self.dots)
        self.eval_line = DashedLine([X(P_EVAL), y, 0], [X(P_EVAL), top + 0.12, 0], color=RUN, stroke_width=2.2,
                                    dash_length=0.05)
        self.eval_lab = txt(f"eval {P_EVAL:.2f}", size=SIZE_TINY, color=RUN).next_to(self.eval_line, RIGHT, buff=0.08)
        self.eval_lab.align_to(self.eval_line, UP)
        self.label = VGroup(txt("p(", size=SIZE_TINY, color=DIM), mono("'l'", size=SIZE_TINY, color=INK),
                            txt("|", size=SIZE_TINY, color=DIM), mono("'abe'", size=SIZE_TINY, color=INK),
                            txt("), 50 batches", size=SIZE_TINY, color=DIM)).arrange(RIGHT, buff=0.05)
        self.label.move_to([0, top + 0.3, 0]).align_to(self.axis, RIGHT)
        self.add(self.axis, self.ticks, self.tick_labels, self.eval_line, self.eval_lab, self.label, self.dots)
        for d in self.dots:
            d.set_fill(opacity=0)
        self.eval_line.set_stroke(opacity=0)
        self.eval_lab.set_fill(opacity=0)
        self.cursor = Circle(radius=0.08, color=INK, stroke_width=2).move_to(self.dots[0]).set_stroke(opacity=0)
        self.add(self.cursor)

    def drop_in(self, **kw):
        n = len(self.dots)
        ends = [d.get_center() for d in self.dots]

        def upd(m, a):
            for k, (d, e) in enumerate(zip(self.dots, ends)):
                t = (a * 1.15 - 0.85 * k / (n - 1)) / 0.3
                t = float(np.clip(t, 0, 1))
                d.move_to(e + UP * 0.25 * (1 - smooth(t)))
                d.set_fill(opacity=0.95 * min(1, t * 2))
            k = int(np.clip(a * 1.15 / 0.85 * (n - 1), 0, n - 1))
            self.cursor.move_to(ends[k]).set_stroke(opacity=0.9 if 0 < a < 0.97 else 0)
            e = ramp(a, 0.75, 1.0)
            self.eval_line.set_stroke(opacity=e)
            self.eval_lab.set_fill(opacity=e)

        return ComponentAnimation(self, upd, **kw)


def paper_card(authors, lines, width=5.3, hl_last=False):
    """paper_card motif: PANEL card, authors + year in DIM SMALL, title in INK LABEL."""
    a = txt(authors, size=SIZE_SMALL, color=DIM)
    ts = [txt(s, size=SIZE_LABEL, color=INK, weight=MEDIUM) for s in lines]
    body = VGroup(a, *ts).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
    if body.width > width - 0.6:
        body.scale_to_fit_width(width - 0.6)
    bg = RoundedRectangle(width=width, height=body.height + 0.6, corner_radius=0.18, fill_color=PANEL, fill_opacity=1,
                          stroke_color=GRID, stroke_width=1.5).move_to(body)
    body.align_to(bg, LEFT).shift(RIGHT * 0.3)
    g = VGroup(bg, body)
    g.bg, g.body, g.authors, g.title_lines = bg, body, a, VGroup(*ts)
    return g


def thumb(values, kind):
    """8x12 axis thumbnail (norm_axes.json x): STAT bar shows the statistics axis."""
    M = BatchMatrix(values, cell=THUMB_CELL, row_label=None, col_label=None, vmax=3.0, radius=0.012)
    if kind == "bn":
        bar = M.highlight_column(3, buff=0.025)
    else:
        bar = M.highlight_row(0, buff=0.025)
    bar.set_stroke(STAT, width=2.4)
    if kind == "rms":
        bar = DashedVMobject(bar, num_dashes=26, dashed_ratio=0.6).set_stroke(STAT, width=2.4)
    name = {"bn": "BatchNorm", "ln": "LayerNorm", "rms": "RMSNorm"}[kind]
    lab = txt(name, size=SIZE_TINY, color=INK if kind != "bn" else DIM)
    return M, bar, lab


def backward_outlines(g, off=0.11):
    """Empty dashed GRAD arrows for the backward pass, one per edge (dst -> src), offset to the side."""
    out = VGroup()
    for a, b in g.edges_list:
        na, nb = g.node(a)[0], g.node(b)[0]
        from common import _box_exit
        p_b = _box_exit(nb, na.get_center())
        p_a = _box_exit(na, nb.get_center())
        d = p_a - p_b
        L = float(np.linalg.norm(d))
        u = d / max(L, 1e-9)
        nrm = np.array([u[1], -u[0], 0])
        if nrm[1] > 0 or (abs(nrm[1]) < 1e-6 and nrm[0] < 0):
            nrm = -nrm
        s, e = p_b + nrm * off + u * 0.06, p_a + nrm * off - u * 0.12
        line = DashedLine(s, e, color=GRAD, stroke_width=2.0, dash_length=0.07, dashed_ratio=0.55)
        tip_len, tip_w = 0.16, 0.075
        base = e - u * tip_len
        tri = Polygon(e + u * 0.0, base + nrm * tip_w, base - nrm * tip_w, stroke_color=GRAD, stroke_width=2.0,
                      fill_opacity=0)
        out.add(VGroup(line, tri))
    return out


# =================================================================================================
# The scene
# =================================================================================================
class Ch14Recap(NarratedScene):
    chapter = "ch14"

    # ------------------------------------------------------------------------------------------
    def build(self):
        """Every part of the composite at its final position (nothing added to the scene)."""
        P = {}
        # network strip: built empty, BN blocks snap in at b02
        net = NetworkStrip(bn=False, labels=False)
        w0 = net.width
        net.scale_to_fit_width(STRIP_W).move_to(STRIP_C)
        k = STRIP_W / w0
        for b, sl in zip(net.bns, net.slots):   # BN blocks are not in the strip's family yet: scale + place them
            b.scale(k).move_to(sl)
        P["net"] = net
        # std bars under the tanh glyphs (b01-b02)
        blocks = list(net.blocks)
        pts = [b.get_center() for b in blocks]
        seg = np.r_[0, np.cumsum([np.linalg.norm(q - p) for p, q in zip(pts[:-1], pts[1:])])]
        fr = [float(seg[3 + 3 * j] / seg[-1]) for j in range(5)]
        xs = [t.get_center()[0] for t in net.tanhs]
        base_y = net.get_bottom()[1] - 0.68
        bars = StdBars(xs, base_y, STD_GAIN1)
        P["bars"], P["bar_fracs"] = bars, fr
        cap1 = VGroup(txt("tanh output std", size=SIZE_TINY, color=DIM),
                      txt("gain 1, no batch norm", size=SIZE_TINY, color=DIM)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        cap1.next_to([xs[-1] + 0.35, base_y + 0.25, 0], RIGHT, buff=0.15)
        cap2 = VGroup(txt("tanh output std", size=SIZE_TINY, color=DIM),
                      txt("with batch norm", size=SIZE_TINY, color=INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        cap2.move_to(cap1, aligned_edge=LEFT)
        P["bar_cap1"], P["bar_cap2"] = cap1, cap2
        # tanh rail (left)
        rail = Rail()
        P["rail"] = rail
        cap_pos = np.array([rail.ax.get_left()[0] - 0.25, rail.ax.get_top()[1] + 0.2, 0])
        P["rail_cap_pos"] = cap_pos
        # batch matrix (centre)
        M = BatchMatrix(X_MAT, width=3.6, row_label=None, col_label=None)
        M.move_to(MAT_C)
        P["M"] = M
        P["M_rows"] = txt("batch", size=SIZE_TINY, color=DIM).rotate(PI / 2).next_to(M.frame, LEFT, buff=0.12)
        P["M_cols"] = txt("100 features", size=SIZE_TINY, color=DIM).next_to(M.frame, UP, buff=0.1).align_to(M.frame, RIGHT)
        colbar = M.highlight_column(COL, buff=0.04)
        colbar.set_stroke(STAT, width=2.6)
        P["colbar"] = colbar
        P["colbar_lab"] = math(r"\mu_{\mathcal{B}},\ \sigma^{2}_{\mathcal{B}}", font_size=SIZE_SMALL, color=STAT).next_to(
            colbar, UP, buff=0.08)
        # the equation, in pieces
        eq = math(EQ_FULL, font_size=32, tex_to_color=BN_COLORS).move_to(EQ_C)
        g_ = eq.get_part(r"\gamma")
        b_ = eq.get_part(r"\beta")
        pl = max(eq.get_part("+"), key=lambda m: m.get_center()[0])
        y_ = eq.get_part("y")
        e_ = eq.get_part("=")
        used = set(id(m) for m in [*g_, *b_, pl, *y_, *e_])
        frac = VGroup(*[m for m in eq.submobjects if id(m) not in used])
        P["eq"], P["eq_frac"], P["eq_g"], P["eq_b"], P["eq_plus"], P["eq_lhs"] = eq, frac, g_, b_, pl, VGroup(*y_, *e_)
        # parameters panel (gamma dial + beta slider + Linear weights)
        gd = gamma_dial(1.0)
        bs = BetaSlider(0.0)
        wpill = pill("W", WEIGHT, size=SIZE_SMALL)
        wcap = txt("weights", size=SIZE_TINY, color=DIM).next_to(wpill, DOWN, buff=0.1)
        wg = VGroup(wpill, wcap)
        row = VGroup(wg, gd, bs).arrange(RIGHT, buff=0.3)
        row.move_to(PAR_C + DOWN * 0.14)
        pbg = RoundedRectangle(width=4.55, height=1.45, corner_radius=0.16, fill_color=PANEL, fill_opacity=1,
                               stroke_color=GRID, stroke_width=1.5).move_to(PAR_C)
        ptitle = mono("model.parameters()", size=SIZE_TINY, color=INK)
        ptitle.move_to(pbg.get_corner(UL) + np.array([0.2 + ptitle.width / 2, -0.2, 0]))
        # gamma and beta are 100-dim vectors: the dial and slider show one entry (the highlighted column)
        pfeat = txt(f"feature {COL}", size=SIZE_TINY, color=DIM)
        pfeat.move_to(pbg.get_corner(UR) + np.array([-0.2 - pfeat.width / 2, 0, 0]))
        align_baselines(ptitle, pfeat)
        P["par_bg"], P["par_title"], P["gdial"], P["bslider"], P["wgrp"] = pbg, ptitle, gd, bs, wg
        P["par_feat"] = pfeat
        # struck-out bias (top right)
        sb = math(r"x = W h + b", font_size=27, tex_to_color={"x": ACT, "W": WEIGHT, "b": WEIGHT}).move_to(STRUCK_C)
        bb = VGroup(sb.get_part("+"), sb.get_part("b"))
        strike = Line(bb.get_left() + LEFT * 0.06 + DOWN * 0.02, bb.get_right() + RIGHT * 0.06 + UP * 0.1,
                      color=DANGER, stroke_width=4)
        code = mono("bias=False", size=SIZE_TINY, color=INK).next_to(sb, DOWN, buff=0.16)
        P["struck"], P["strike"], P["bias_code"] = sb, strike, code
        # why the bias is redundant: BN subtracts the batch mean, so any constant b cancels
        note = math_row(txt("b cancels in", size=SIZE_TINY, color=DIM),
                        math(r"x - \mu_{\mathcal{B}}", font_size=SIZE_SMALL, color=DIM), buff=0.1)
        note.next_to(code, DOWN, buff=0.12)
        note.shift(LEFT * max(0.0, note.get_right()[0] - (config.frame_width / 2 - SAFE - 0.04)))   # action-safe
        P["struck_note"] = note
        # jitter cloud (right, top)
        P["jit"] = JitterCloud()
        # switch + drawer (right)
        P["sw"] = MiniSwitch(mode="train")
        P["drawer"] = Drawer()
        sw, dr = P["sw"], P["drawer"]
        P["sw_link"] = Line(sw.src_eval[0].get_bottom() + LEFT * 0.45, [sw.src_eval[0].get_bottom()[0] - 0.45,
                                                                       dr.bg.get_top()[1], 0],
                            color=RUN, stroke_width=2, stroke_opacity=0.7)
        # gain dial (top left, b04)
        gain = GainDial(5 / 3, vmin=0, vmax=3, radius=0.3, label=None, fmt="{:.2f}")
        gain.shift(DIAL_C - gain.face.get_center())
        P["gain"] = gain
        # tethers to the strip (b02): every inset is a zoom into a BN layer
        bn1 = net.bns[0]
        P["teth_M"] = tether(P["colbar_lab"].get_top() + UP * 0.04, net.bns[1].get_bottom() + DOWN * 0.04)
        P["teth_rail"] = tether(rail.out_hist.get_top() + UP * 0.05 + LEFT * 0.0,
                                net.tanhs[0].get_bottom() + DOWN * 0.3)
        P["teth_struck"] = tether(sb.get_left() + LEFT * 0.08, net.linears[5].get_top() + UP * 0.05)
        P["teth_jit"] = tether(P["jit"].label.get_left() + LEFT * 0.06, net.bns[4].get_bottom() + DOWN * 0.04)
        # papers (b03) and their parked form (b04)
        c1 = paper_card("Ioffe & Szegedy, 2015", ["Batch Normalization: Accelerating Deep", "Network Training by Reducing",
                                                   "Internal Covariate Shift"])
        c2 = paper_card("Santurkar, Tsipras, Ilyas & Madry, 2018", ["How Does Batch Normalization", "Help Optimization?"])
        # schematic landscape inside card 2: a jagged ravine profile that smooths into a bowl
        xsl = np.linspace(-0.75, 0.75, 120)
        L0 = VMobject(stroke_color=MUTED, stroke_width=3.5).set_points_smoothly(
            [[x, 0.6 * x * x + 0.08 * np.sin(15 * x) + 0.045 * np.sin(31 * x + 1), 0] for x in xsl])
        L1 = VMobject(stroke_color=ACT, stroke_width=3.5).set_points_smoothly([[x, 0.6 * x * x, 0] for x in xsl])
        lab = txt("smoother loss landscape", size=SIZE_SMALL, color=ACT)
        y_l = c2.title_lines[-1].get_bottom()[1] - 0.42
        for L_ in (L0, L1):
            L_.move_to([c2.body.get_left()[0] + 0.78, y_l, 0])
        L1.align_to(L0, DOWN)
        lab.next_to(L0, RIGHT, buff=0.2).set_y(y_l)
        room = c2.bg.get_right()[0] - 0.3 - lab.get_left()[0]      # keep the label inside the card
        if lab.width > room:
            lab.scale_to_fit_width(room)
            lab.align_to(L0, LEFT).shift(RIGHT * (L0.width + 0.2))
        assert lab.font_size >= SIZE_TINY, lab.font_size
        P["land0"], P["land1"], P["land_lab"] = L0, L1, lab
        H = max(c1.body.height, c2.body.get_top()[1] - L0.get_bottom()[1]) + 0.62
        top = max(c1.body.get_top()[1], c2.body.get_top()[1]) + 0.3
        for c, extra in ((c1, ()), (c2, (L0, L1, lab))):
            c.bg.stretch_to_fit_height(H)
            c.bg.set_y(top - H / 2)
            dyb = top - 0.3 - c.body.get_top()[1]
            if c is c1:      # card 1 has no landscape: centre its text in the shared height
                dyb = c.bg.get_center()[1] - c.body.get_center()[1]
            for m in (c.body, *extra):
                m.shift(UP * dyb)
        tag = txt("schematic", size=SIZE_TINY, color=MUTED)      # inside the card's bottom-right corner
        tag.move_to(c2.bg.get_corner(DR) + np.array([-0.25, 0.12, 0]), aligned_edge=DR)
        P["land_tag"] = tag
        cards = VGroup(c1, c2)
        dy = 0.62 - cards.get_center()[1]
        for m in (c1, c2, L0, L1, lab, P["land_tag"]):
            m.shift(UP * dy)
        c1.shift(LEFT * (3.35 + c1.get_center()[0]))
        c2_dx = 3.35 - c2.get_center()[0]
        for m in (c2, L0, L1, lab, P["land_tag"]):
            m.shift(RIGHT * c2_dx)
        P["card1"], P["card2"] = c1, c2
        P["card_arrow"] = Arrow(c1.bg.get_right() + RIGHT * 0.08, c2.bg.get_left() + LEFT * 0.08, buff=0, color=INK,
                                stroke_width=3, tip_length=0.18, max_tip_length_to_length_ratio=0.4)
        P["card_q"] = txt("?", size=SIZE_H2, color=MUTED, weight=SEMIBOLD).next_to(P["card_arrow"], UP, buff=0.12)
        # 'still debated' sits in the empty band between the cards and the parameters panel
        band_y = 0.5 * (c1.bg.get_bottom()[1] + pbg.get_top()[1])
        deb = txt("still debated", size=SIZE_H2, color=MUTED, weight=MEDIUM).move_to([0, band_y, 0])
        # the backing fills the whole band (card bottoms -> just above the parameters panel) and the
        # equation's width, so no dimmed glyph (the sqrt stroke, sigma^2) pokes out around the label
        deb_bg = BackgroundRectangle(deb, color=BG, fill_opacity=0.9, buff=0.1)
        band_top, band_bot = c1.bg.get_bottom()[1] - 0.01, pbg.get_top()[1] + 0.05
        deb_bg.stretch_to_fit_height(band_top - band_bot).set_y(0.5 * (band_top + band_bot))
        x0 = max(rail.in_label.get_right()[0] + 0.04, deb.get_left()[0] - 0.1)
        x1 = eq.get_right()[0] + 0.15
        deb_bg.stretch_to_fit_width(x1 - x0).set_x(0.5 * (x0 + x1))
        P["debated"] = VGroup(deb_bg, deb)
        P["why"] = txt("Why does it work?", size=SIZE_H2, color=INK, weight=SEMIBOLD).move_to([0, STRIP_C[1], 0])
        why_bg = BackgroundRectangle(P["why"], color=BG, fill_opacity=0.85, buff=0.25)
        why_bg.stretch_to_fit_width(net.width + 0.4).set_x(net.get_center()[0])   # cover the whole strip
        why_bg.stretch_to_fit_height(net.height + 0.2).set_y(net.get_center()[1])
        P["why_bg"] = why_bg
        P["ics_hl"] = underline(c1.title_lines[2], color=HILITE, buff=0.06, width=2.5)
        mini = VGroup(txt("Ioffe & Szegedy, 2015", size=SIZE_TINY, color=DIM),
                      txt("Santurkar et al., 2018", size=SIZE_TINY, color=DIM)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        mbg = RoundedRectangle(width=mini.width + 0.4, height=mini.height + 0.16, corner_radius=0.14, fill_color=PANEL,
                               fill_opacity=1, stroke_color=GRID, stroke_width=1.5).move_to(mini)
        papers = VGroup(mbg, mini).move_to([-4.85, 0, 0])
        tag_bottom = min(t.get_bottom()[1] for t in rail.tags.values())
        papers.shift(UP * (tag_bottom - 0.08 - papers.get_top()[1]))      # parked under the rail's state tag
        P["papers"] = papers
        # thumbnails (b04, replace the jitter cloud)
        th = []
        for kind, vals in (("bn", NA_X), ("ln", NA_X), ("rms", NA_X)):
            th.append(thumb(vals, kind))
        xs_t = THUMB_XS
        for (Mt, bar, lab), x in zip(th, xs_t):
            Mt.move_to([x, THUMB_Y, 0])
            bar.move_to(bar.get_center())  # bars were built at the matrix's old position
        P["thumbs"] = th
        # compute graph (b05): the rest of the frame is dimmed, so it is centred and large (labels >= SIZE_TINY)
        g = bn_compute_graph(scale=0.85)
        # storyboard math_convention: the batch statistics carry a calligraphic B (as in the BN equation,
        # the column label and the switch). common.bn_compute_graph tags them with a plain B, so swap the
        # three tags here (same size, colour and baseline) instead of editing common.py.
        for name, expr in (("mean", r"\mu_{\mathcal{B}}"), ("var", r"\sigma^{2}_{\mathcal{B}}"),
                           ("sqrt", r"\sigma_{\mathcal{B}}")):
            node = g.node(name)
            old = node[2]
            new = math(expr, font_size=SIZE_SMALL, color=STAT).scale(0.85)
            new.set_x(old.get_center()[0]).align_baseline(old.baseline)
            node.remove(old)
            node.add(new)
            g.tags.remove(old)
            g.tags.add(new)
        g.move_to(GRAPH_C)
        P["graph"] = g
        P["graph_back"] = backward_outlines(g, off=0.14)
        pad_x, pad_b, pad_t = 0.45, 0.4, 0.95        # top padding holds the title row
        gbg = RoundedRectangle(width=g.width + 2 * pad_x, height=g.height + pad_b + pad_t, corner_radius=0.2,
                               fill_color=PANEL, fill_opacity=1, stroke_color=GRID, stroke_width=1.5)
        gbg.move_to(g).shift(UP * (pad_t - pad_b) / 2)
        fw, fh = config.frame_width / 2, config.frame_height / 2
        assert gbg.get_left()[0] > -fw + 0.3 and gbg.get_right()[0] < fw - 0.3, gbg.width
        assert gbg.get_bottom()[1] > -fh + 0.3 and gbg.get_top()[1] < fh - 0.7, gbg.height
        P["graph_bg"] = gbg
        gt = txt("backward pass", size=SIZE_SMALL, color=DIM)
        gt.move_to(gbg.get_corner(UL) + np.array([0.35 + gt.width / 2, -0.42, 0]))
        yt = txt("your turn", size=SIZE_BODY, color=GRAD, weight=SEMIBOLD)
        yt.move_to(gbg.get_corner(UR) + np.array([-0.35 - yt.width / 2, -0.42, 0]))
        align_baselines(gt, yt)
        P["graph_title"], P["your_turn"] = gt, yt
        return P

    # ------------------------------------------------------------------------------------------
    def build_thumbs_fixed(self, P):
        """Thumbnails: rebuild bars at the moved matrices (BatchMatrix highlight geometry is live)."""
        out = []
        for (Mt, _, _), kind in zip(P["thumbs"], ("bn", "ln", "rms")):
            bar = Mt.highlight_column(3, buff=0.025) if kind == "bn" else Mt.highlight_row(0, buff=0.025)
            bar.set_stroke(STAT, width=2.4)
            if kind == "rms":
                bar = DashedVMobject(bar, num_dashes=28, dashed_ratio=0.6).set_stroke(STAT, width=2.4)
            name = {"bn": "BatchNorm", "ln": "LayerNorm", "rms": "RMSNorm"}[kind]
            lab = txt(name, size=SIZE_TINY, color=INK if kind != "bn" else DIM).next_to(Mt.frame, DOWN, buff=0.06)
            out.append((Mt, bar, lab))
        labs = VGroup(*[o[2] for o in out])
        align_baselines(*labs)
        return out

    def chips(self, P):
        """The nine vocabulary chips at their reserved slots, with leader targets."""
        rail, net, sw, dr = P["rail"], P["net"], P["sw"], P["drawer"]
        C = {}
        c = vchip(["saturation · dead neurons"], DANGER)
        c.move_to(P["rail_cap_pos"], aligned_edge=LEFT).set_y(rail.ax.get_top()[1] + 0.28)
        c.shift(RIGHT * max(0.0, -config.frame_width / 2 + SAFE + 0.04 - c.get_left()[0]))   # action-safe
        C["sat"] = (c, [c.box.get_bottom() + RIGHT * 1.1, rail.zones[1].get_top() + DOWN * 0.04])
        g = P["gain"]
        c = vchip(["Kaiming gain"], WEIGHT)
        c.next_to(g.face, RIGHT, buff=0.3).set_y(g.face.get_center()[1] + 0.3)
        C["kaiming"] = (c, [c.box.get_left(), g.face.get_right() + RIGHT * 0.03])
        c = vchip(["scale invariance"], INK)
        c.next_to(g.face, RIGHT, buff=0.3).set_y(g.face.get_center()[1] - 0.36)
        C["scale"] = (c, [c.box.get_left(), g.face.get_right() + RIGHT * 0.03])
        c = vchip(["batch vs running stats (EMA)"], RUN)
        c.move_to([SW_X + 0.05, EMA_CHIP_Y, 0])     # clear of the drawer's top border
        c.shift(LEFT * max(0.0, c.get_right()[0] - (config.frame_width / 2 - SAFE - 0.04)))   # action-safe
        # leader drops right of the drawer title and lands on the running-mean curve itself
        tgt = dr.ema_point(120)
        C["ema"] = (c, [np.array([tgt[0], c.box.get_bottom()[1], 0]), tgt])
        c = vchip(["affine parameters"], GAMMA)
        c.move_to([-0.85, CHIP_ROW_Y, 0])
        C["affine"] = (c, [c.box.get_top(), P["par_bg"].get_bottom() + LEFT * 0.85])
        c = vchip(["parameters vs buffers"], INK)
        c.move_to([2.45, CHIP_ROW_Y, 0])
        C["pvb"] = (c, [c.box.get_top() + LEFT * 1.0, P["par_bg"].get_corner(DR) + LEFT * 0.35])
        C["pvb2"] = (VGroup(), [c.box.get_top() + RIGHT * 1.0, dr.bg.get_bottom() + LEFT * 1.25])
        c = vchip(["train / eval mode"], RUN)
        c.move_to([SW_X + 0.75, 0.56, 0])
        c.shift(LEFT * max(0.0, c.get_right()[0] - (config.frame_width / 2 - SAFE - 0.04)))   # action-safe
        pv = sw.pivot.get_center()
        C["traineval"] = (c, [np.array([pv[0] + 0.13, c.box.get_bottom()[1], 0]), pv + UP * 0.08 + RIGHT * 0.03])
        # two-line chip at the minimum size, so it fits the left column inside the action-safe margin
        c = vchip(["internal covariate shift", "vs loss-landscape smoothness"], INK, size=SIZE_TINY, row_buff=0.07,
                  pad_y=0.22)
        c.move_to([-4.6, 0, 0])
        c.shift(UP * (P["papers"].get_bottom()[1] - 0.11 - c.get_top()[1]))
        c.shift(RIGHT * max(0.0, -config.frame_width / 2 + SAFE + 0.04 - c.get_left()[0]))
        C["ics"] = (c, [c.box.get_top() + LEFT * 0.25, P["papers"][0].get_bottom()])
        # every chip stays inside the action-safe area
        fw, fh = config.frame_width / 2 - SAFE, config.frame_height / 2 - SAFE
        for k, (m, _) in C.items():
            if len(m):
                assert m.get_left()[0] >= -fw and m.get_right()[0] <= fw, (k, m.get_left(), m.get_right())
                assert m.get_bottom()[1] >= -fh and m.get_top()[1] <= fh, (k, m.get_bottom(), m.get_top())
        return C

    # ------------------------------------------------------------------------------------------
    # animation helpers
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def sweep_in(mob, run_time=1.5, soft=0.22):
        """Reveal a VMobject group left to right (each leaf fades in as the wipe passes it)."""
        leaves = [m for m in mob.family_members_with_points() if isinstance(m, VMobject)]
        xs = np.array([m.get_center()[0] for m in leaves])
        u = (xs - xs.min()) / max(np.ptp(xs), 1e-6)
        fo = [m.get_fill_opacity() for m in leaves]
        so = [m.get_stroke_opacity() for m in leaves]

        def upd(m, a):
            pos = a * (1 + soft)
            for leaf, ui, f, s_ in zip(leaves, u, fo, so):
                e = ramp(pos, ui, ui + soft)
                leaf.set_fill(opacity=f * e)
                leaf.set_stroke(opacity=s_ * e)

        return ComponentAnimation(mob, upd, run_time=run_time)

    def go(self, b, when, *anims, run_time=1.0, **kw):
        """Wait until `when` (phrase or seconds) in beat b, then play."""
        b.wait_until(when)
        if anims:
            self.play(*anims, run_time=run_time, **kw)

    @staticmethod
    def ghost_outline(rail, key):
        """Step outline of RAIL[key]'s input histogram drawn in the rail's current geometry (+ small label)."""
        h = rail.in_hist
        hts = h._heights(counts=RAIL[key]["inc"])
        pts = [h.x_to_point(h.edges[0], 0.0)]
        for i, hv in enumerate(hts):
            pts += [h.x_to_point(h.edges[i], hv), h.x_to_point(h.edges[i + 1], hv)]
        pts.append(h.x_to_point(h.edges[-1], 0.0))
        ghost = VMobject(stroke_color=INK, stroke_width=3, stroke_opacity=0.7).set_points_as_corners(pts)
        lab = math_row(txt("no BN, gain 3:", size=SIZE_TINY, color=INK),
                       math(r"\sigma =", font_size=SIZE_TINY + 2, color=INK),
                       txt(f"{RAIL[key]['std']:.2f}", size=SIZE_TINY, color=INK), buff=0.09)
        k = h._frame()[3]
        lab.next_to(h.x_to_point(h.edges[0], 0.0), UP, buff=0.0).shift(UP * (h.h * k * 0.95)).align_to(ghost, LEFT)   # above the BN peak
        return ghost, lab

    def pad_audio(self, seconds):
        """Overlay `seconds` of silence from now, so the audio track lasts as long as the video
        (narration ends before the end card; some concat pipelines drift A/V otherwise)."""
        import wave
        path = Path(config.media_dir) / f"{self.chapter}_silence_{seconds:.2f}.wav"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24000)
                w.writeframes(b"\x00\x00" * int(round(seconds * 24000)))
        self.add_narration(str(path))

    def pop_chip(self, c, ld, run_time=0.5):
        anims = [FadeIn(c, scale=0.92)]
        L = None
        if ld:
            L = leader(*ld)
            anims.append(Create(L))
        self.play(*anims, run_time=run_time)
        return L

    # ------------------------------------------------------------------------------------------
    def construct(self):
        P = self.P = self.build()
        self.title_card(hold=0.5)
        self.b01(P)
        self.b02(P)
        self.b03(P)
        self.b04(P)
        self.b05(P)

    # ------------------------------------------------------------------------------------------
    def b01(self, P):
        net, bars, rail = P["net"], P["bars"], P["rail"]
        with self.beat("b01") as b:
            # "Let's put it all in one picture": the strip draws on, left to right
            self.add(net)
            self.play(self.sweep_in(net, run_time=1.9))
            # "Deep networks compound small scale errors": forward pulse; real std per layer (gain 1, no BN)
            b.wait_until("Deep")
            self.add(bars)
            self.play(net.pulse(run_time=2.4), bars.grow_at(P["bar_fracs"], run_time=2.4),
                      FadeIn(P["bar_cap1"], shift=0.1 * LEFT, run_time=0.8))
            # "and tanh punishes them": the rail, fed with the real layer-1 pre-activations of the same
            # gain-1, no-BN net as the bars above (tag 'gain 1 · layer 1')
            b.wait_until("tanh")
            rail.scale(RAIL_BIG)
            rail.shift(np.array([RAIL_BIG_AX_X - rail.ax.get_center()[0], RAIL_BIG_TOP - rail.get_top()[1], 0]))
            self.add(rail)
            self.play(self.sweep_in(rail, run_time=1.0))
            # "too narrow is linear"
            cap_n = VGroup(txt("too narrow:", size=SIZE_BODY, color=INK, weight=SEMIBOLD),
                           txt("tanh is just linear", size=SIZE_LABEL, color=DIM)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
            cap_w = VGroup(txt("too wide:", size=SIZE_BODY, color=INK, weight=SEMIBOLD),
                           txt("flat tails kill gradients", size=SIZE_LABEL, color=DANGER)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
            for c in (cap_n, cap_w):
                c.move_to([-6.75, rail.ax.get_center()[1], 0], aligned_edge=LEFT)
            self.cap_w = cap_w
            b.wait_until("too")
            self.play(rail.morph("narrow", run_time=0.9), FadeIn(cap_n, shift=0.1 * UP, run_time=0.5))
            b.wait_until("too", nth=2)
            self.play(rail.morph("wide", run_time=0.9), FadeOut(cap_n, run_time=0.35), FadeIn(cap_w, run_time=0.5))
            b.wait_until("kills")
            self.play(rail.zones_flash(run_time=min(1.0, max(0.5, b.remaining - 0.05))))

    # ------------------------------------------------------------------------------------------
    def b02(self, P):
        net, bars, rail, M = P["net"], P["bars"], P["rail"], P["M"]
        gd, bs, sw, dr, jit = P["gdial"], P["bslider"], P["sw"], P["drawer"], P["jit"]
        with self.beat("b02") as b:
            # "Batch norm standardizes": BN snaps in, the std bars even out, the rail returns to the band
            cap2 = P["bar_cap2"]
            # caption swap: the old line leaves before the new one arrives (never on the same pixels)
            out_first = lambda t: smooth(float(np.clip(t / 0.4, 0, 1)))
            in_late = lambda t: smooth(float(np.clip((t - 0.5) / 0.5, 0, 1)))
            # payoff: with BN every layer's tanh output has the same std (a level line across the tops),
            # drawn in the tail of the snap-in so the batch matrix can arrive on "each"
            top = bars.base_y + max(STD_BN) * bars.unit + 0.05
            level = DashedLine([bars.xs[0] - 0.3, top, 0], [bars.xs[-1] + 0.3, top, 0], color=XHAT, stroke_width=1.8,
                               dash_length=0.07)
            level_tail = lambda t: smooth(float(np.clip((t - 0.6) / 0.4, 0, 1)))
            self.play(net.fill_bn(), bars.morph_to(STD_BN), rail.morph("bn"), FadeOut(self.cap_w),
                      FadeOut(P["bar_cap1"][1], shift=0.15 * UP, rate_func=out_first),
                      FadeIn(cap2[1], shift=0.15 * UP, rate_func=in_late), Create(level, rate_func=level_tail),
                      run_time=1.25)
            self.remove(P["bar_cap1"][1])
            # "each feature across the batch": the real 32 x 100 layer-1 batch, one column = one feature.
            # One play: the rail parks left while the bars leave and the matrix fades in behind it.
            rail.generate_target()
            rail.target.scale(1 / RAIL_BIG)
            rail.target.shift(RAIL_AX_C - rail.target.ax.get_center())
            late = lambda t: smooth(float(np.clip((t - 0.35) / 0.65, 0, 1)))
            last = lambda t: smooth(float(np.clip((t - 0.6) / 0.4, 0, 1)))   # after the histogram has passed
            b.wait_until(b.at("each") - 0.15)
            self.play(MoveToTarget(rail), FadeOut(bars), FadeOut(level), FadeOut(P["bar_cap1"][0]), FadeOut(cap2[1]),
                      FadeIn(M, rate_func=late), FadeIn(P["M_rows"], rate_func=last),
                      FadeIn(P["M_cols"], rate_func=late), Create(P["teth_rail"], rate_func=last), run_time=0.55)
            b.wait_until("across")
            self.play(Create(P["colbar"]), FadeIn(P["colbar_lab"], shift=0.08 * DOWN), Create(P["teth_M"]),
                      run_time=0.4)
            anim, _ = M.normalize_columns(target=XH_MAT)
            self.play(anim, Write(P["eq_frac"]), run_time=0.8)
            # "gamma and beta give back control": column 28's trained gamma and beta
            b.wait_until("gamma")
            self.play(*fin(P["par_bg"], P["par_title"], P["par_feat"], P["wgrp"], gd, bs), run_time=0.4)
            self.play(gd.animate_to(G28), bs.animate_to(B28), M.recolor(Y_MAT),
                      TransformFromCopy(gd.sym, P["eq_g"]), TransformFromCopy(bs.sym, P["eq_b"]),
                      FadeIn(P["eq_plus"]), FadeIn(P["eq_lhs"], shift=0.1 * RIGHT),
                      run_time=0.95)     # lands as "control" is spoken
            # "It makes the preceding bias redundant"
            b.wait_until("makes")
            self.play(FadeIn(P["struck"], shift=0.1 * LEFT), Create(P["teth_struck"]), run_time=0.55)
            b.wait_until("redundant")
            bb = VGroup(P["struck"].get_part("+"), P["struck"].get_part("b"))
            self.play(Create(P["strike"]), bb.animate.set_opacity(0.35), run_time=0.4)
            # bias=False, and why: BN subtracts the batch mean, so a constant b cancels
            self.play(FadeIn(P["bias_code"], shift=0.08 * UP), FadeIn(P["struck_note"], shift=0.08 * UP), run_time=0.4)
            # "adds regularizing noise": the same example in 50 batches
            b.wait_until("adds")
            self.play(FadeIn(jit), Create(P["teth_jit"]), run_time=0.4)
            self.play(jit.drop_in(run_time=1.5))
            # "and at inference uses running averages stored as buffers"
            b.wait_until("inference")
            self.play(FadeIn(sw, shift=0.1 * LEFT), run_time=0.45)
            b.wait_until("uses")
            self.play(sw.flip("eval"), run_time=0.55)
            self.play(FadeIn(dr.bg), FadeIn(dr.zero), Create(P["sw_link"]), run_time=0.35)
            self.play(Create(dr.ema, rate_func=linear), FadeIn(dr.bdots, lag_ratio=0.03),
                      FadeIn(dr.ema_lab, run_time=0.4), run_time=0.85)
            b.wait_until("buffers")
            self.play(FadeIn(dr.title), FadeIn(dr.pills, shift=0.1 * DOWN), run_time=min(0.6, max(0.3, b.remaining)))

    # ------------------------------------------------------------------------------------------
    def b03(self, P):
        dimmer = Rectangle(width=16, height=9.5, fill_color=BG, fill_opacity=0.0, stroke_width=0)
        self.dimmer = dimmer
        with self.beat("b03") as b:
            # "If an interviewer asks why it works": the composite dims to 20%
            self.add(dimmer)
            self.bring_to_front(self.chapter_label)
            self.play(dimmer.animate.set_fill(opacity=0.8), run_time=0.9)
            self.play(FadeIn(P["why_bg"]), FadeIn(P["why"], shift=0.1 * DOWN), run_time=0.5)
            b.wait_until("original")
            self.play(FadeIn(P["card1"], shift=0.3 * RIGHT), run_time=0.7)
            b.wait_until("internal")
            self.play(Create(P["ics_hl"]), run_time=0.7)
            b.wait_until("later")
            self.play(GrowArrow(P["card_arrow"]), run_time=0.45)
            self.play(FadeIn(P["card2"], shift=0.3 * LEFT), run_time=0.6)
            b.wait_until("smoother")
            self.play(Create(P["land0"]), run_time=0.45)
            self.play(ReplacementTransform(P["land0"], P["land1"]), FadeIn(P["land_lab"], shift=0.1 * LEFT),
                      FadeIn(P["land_tag"]), run_time=1.0)
            b.wait_until("honestly")
            self.play(FadeIn(P["card_q"], scale=0.7), FadeIn(P["debated"], shift=0.1 * UP), run_time=0.6)
            self.play(Indicate(P["debated"][1], color=DIM, scale_factor=1.06), run_time=min(0.8, max(0.3, b.remaining)))

    # ------------------------------------------------------------------------------------------
    def b04(self, P):
        rail, sw, dr, gain, jit = P["rail"], P["sw"], P["drawer"], P["gain"], P["jit"]
        C = self.chips(P)
        papers = P["papers"]
        with self.beat("b04", gap=1.5) as b:     # gap: the finished cheat sheet holds before b05 dims it
            # the overlay fades out in place (nothing slides over the composite), then the composite
            # returns and the two papers appear parked bottom-left
            self.play(*fout(P["card1"], P["card2"], P["land1"], P["land_lab"], P["land_tag"], P["ics_hl"],
                            P["why"], P["why_bg"], P["card_arrow"], P["card_q"], P["debated"]), run_time=0.45)
            self.play(self.dimmer.animate.set_fill(opacity=0), FadeIn(papers, scale=1.1), run_time=0.6)
            self.remove(self.dimmer)
            # saturation / dead neurons -> the DANGER bands
            b.wait_until("saturation")
            self.pop_chip(*C["sat"])
            self.play(rail.zones_flash(peak=0.7, run_time=1.2))
            # Kaiming gain -> the gain dial
            b.wait_until("Kaiming")
            gain.set_value(0.0)
            self.play(FadeIn(gain), run_time=0.3)
            self.play(gain.animate_to(5 / 3), FadeIn(C["kaiming"][0], scale=0.92), Create(leader(*C["kaiming"][1])),
                      run_time=0.8)
            # batch vs running statistics (EMA) -> switch sources + drawer sparkline
            b.wait_until("Batch")
            self.pop_chip(*C["ema"])
            self.play(Indicate(sw.src_train, color=STAT, scale_factor=1.08), run_time=0.7)
            self.play(Indicate(sw.src_eval, color=RUN, scale_factor=1.08), run_time=0.7)
            b.wait_until("exponential")
            self.play(ShowPassingFlash(dr.ema.copy().set_stroke(INK, width=5), time_width=0.5), run_time=1.2)
            # affine parameters -> gamma dial, beta slider, gamma/beta in the equation
            b.wait_until("Affine")
            self.pop_chip(*C["affine"], run_time=0.4)
            self.play(Indicate(P["gdial"].face, color=GAMMA, scale_factor=1.15),
                      Indicate(P["bslider"].knob, color=BETA, scale_factor=1.4),
                      Indicate(P["eq_g"], color=GAMMA, scale_factor=1.3), Indicate(P["eq_b"], color=BETA, scale_factor=1.3),
                      run_time=0.9)
            # parameters vs buffers -> both drawers
            b.wait_until("Parameters", nth=2)
            L1 = leader(*C["pvb2"][1])
            self.play(FadeIn(C["pvb"][0], scale=0.92), Create(leader(*C["pvb"][1])), Create(L1), run_time=0.5)
            self.play(Circumscribe(VGroup(P["par_bg"]), color=INK, fade_out=True, stroke_width=2.5, buff=0.04),
                      Circumscribe(VGroup(dr.bg), color=INK, fade_out=True, stroke_width=2.5, buff=0.04), run_time=1.1)
            # train and eval mode -> the lever flips both ways
            b.wait_until("Train")
            self.pop_chip(*C["traineval"], run_time=0.4)
            self.play(sw.flip("train"), run_time=0.45)
            b.wait_until("eval")
            self.play(sw.flip("eval"), run_time=0.45)
            # scale invariance -> spin the gain; BN's output distribution does not move (real configs)
            # The chip pops and the dial turns 1.67 -> 3 in one play; the real BN-with-gain-3 histogram does
            # not move (sigma stays 1.00, boxed) while the no-BN gain-3 input (RAIL['wide'], sigma 3.40)
            # fades in as a ghost behind it. Both hold until "Internal" (~1.1 s).
            b.wait_until("Scale")
            box = focus_box(VGroup(rail.sig_lab, rail.sig_num), buff=0.06)   # clear of the state tag below
            ghost, ghost_lab = self.ghost_outline(rail, "wide")
            late = lambda t: smooth(float(np.clip((t - 0.3) / 0.7, 0, 1)))
            self.play(FadeIn(C["scale"][0], scale=0.92), Create(leader(*C["scale"][1])),
                      gain.animate_to(3.0), rail.morph("bn3"), Create(box),
                      FadeIn(ghost, rate_func=late), FadeIn(ghost_lab, rate_func=late), run_time=0.55)
            # internal covariate shift vs loss-landscape smoothness -> the parked papers; the dial returns
            # and the ghost leaves in the same play
            b.wait_until("Internal")
            c = C["ics"][0]
            Lics = leader(*C["ics"][1])
            self.play(FadeIn(c.box, scale=0.95), FadeIn(c.dot), FadeIn(c.rows[0]), Create(Lics),
                      gain.animate_to(5 / 3), rail.morph("bn"), FadeOut(box), FadeOut(ghost), FadeOut(ghost_lab),
                      run_time=0.5)
            self.play(Indicate(papers[1][0], color=INK, scale_factor=1.08), run_time=0.8)
            b.wait_until("versus", nth=3)
            self.play(FadeIn(c.rows[1], shift=0.06 * UP), run_time=0.4)
            self.play(Indicate(papers[1][1], color=INK, scale_factor=1.08), run_time=0.8)
            # layer norm and RMS norm -> the axis thumbnails replace the batch-dependent jitter cloud
            b.wait_until("Layer")
            th = self.build_thumbs_fixed(P)
            self.play(FadeOut(jit), FadeOut(P["teth_jit"]), run_time=0.35)
            self.play(*[FadeIn(Mt) for Mt, _, _ in th], *[FadeIn(lab) for _, _, lab in th], run_time=0.4)
            outs = (NA_BN, NA_LN, NA_RMS)
            self.play(*[Create(bar) for _, bar, _ in th], *[Mt.recolor(o) for (Mt, _, _), o in zip(th, outs)],
                      run_time=0.8)
            # the two batch-independent norms: underline their names (a ring would crowd the chip below)
            unds = VGroup(*[underline(th[k][2], color=INK, buff=0.04, width=2) for k in (1, 2)])
            for u in unds:
                u.set_y(min(x.get_y() for x in unds))
            self.thumbs = th
            self.play(*[Create(u) for u in unds], run_time=min(0.5, max(0.25, b.remaining - 0.05)))

    # ------------------------------------------------------------------------------------------
    def b05(self, P):
        g, back = P["graph"], P["graph_back"]
        with self.beat("b05", min_dur=11.2) as b:     # ~2 s end-card hold
            self.pad_audio(b.dur)   # silent samples so the audio stream covers the end card too
            dim2 = Rectangle(width=16, height=9.5, fill_color=BG, fill_opacity=0.0, stroke_width=0)
            self.add(dim2)
            self.bring_to_front(self.chapter_label)
            self.play(dim2.animate.set_fill(opacity=0.8), run_time=0.6)
            self.play(FadeIn(P["graph_bg"]), FadeIn(g, shift=0.15 * UP), run_time=0.6)
            self.play(g.pulse(backward=False, color=ACT, run_time=1.0))
            # "the backward pass through batch norm": empty dashed outlines, no formulas
            b.wait_until("backward")
            # outlines spread from x-hat back toward x (the direction gradients flow)
            self.play(FadeIn(P["graph_title"]), Create(VGroup(*reversed(back.submobjects)), lag_ratio=0.12),
                      run_time=1.3)
            # "That one's yours to derive"
            b.wait_until("yours")
            self.play(Write(P["your_turn"]), run_time=0.6)

            def shimmer(m, a):
                for k, arrow_ in enumerate(m):
                    ph = np.clip(a * 1.6 - 0.6 * k / max(len(m) - 1, 1), 0, 1)
                    w = 1.8 + 1.6 * np.sin(np.pi * ph)
                    arrow_.set_stroke(width=w)

            self.play(ComponentAnimation(back, shimmer, run_time=1.0))
            # "Have fun, backprop ninja": end card
            b.wait_until("Have")
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.7)
            title = txt("Batch Normalization", size=SIZE_TITLE, color=INK, weight=BOLD)
            rule = Line(LEFT, RIGHT, color=STAT, stroke_width=3).set_width(1.4)
            src = VGroup(txt("Ioffe & Szegedy 2015   |   He et al. 2015, 2016   |   Ba, Kiros & Hinton 2016",
                             size=SIZE_SMALL, color=DIM),
                         txt("Santurkar et al. 2018   |   Zhang & Sennrich 2019   |   Karpathy, makemore part 3",
                             size=SIZE_SMALL, color=DIM)).arrange(DOWN, buff=0.18)
            card = VGroup(title, rule, src).arrange(DOWN, buff=0.45).move_to(UP * 0.2)
            self.play(FadeIn(title, shift=0.15 * UP), run_time=0.7)
            self.play(Create(rule), FadeIn(src, shift=0.1 * UP), run_time=0.7)
            b.wait_until(max(b.elapsed, b.dur - 0.7))
            self.play(FadeOut(card), run_time=max(0.3, b.remaining - 0.02))
