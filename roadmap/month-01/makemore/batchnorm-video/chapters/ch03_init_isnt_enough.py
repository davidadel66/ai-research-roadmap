"""Chapter 3: Why careful init isn't enough.

Kaiming init sets the weight spread per layer (gain / sqrt(fan_in)); tanh squashes
the spread and the gain pushes it back up; the gain has to be right for every layer,
activation and architecture; and training moves the weights, so the distributions
drift anyway (real no-BN training, gain 5/3, steps 0 -> 2000).

Render (from VD):
    uv run manim render -qm --media_dir media/ch03 chapters/ch03_init_isnt_enough.py Ch03InitIsntEnough

Data: precomputed/init_stats.json (configs nobn_tanh_gain1.667 and nobn_tanh_gain1,
batch 1024) and precomputed/depth_drift.json (nobn_tanh_gain1.667). Every number on
screen comes from those files, from PyTorch's documented gains (calculate_gain), or
from the Kaiming formula itself. The b06 "force it into shape" target is analytic and
the same for every layer: the tanh output of a unit-Gaussian pre-activation (3.6 %
saturated, the saturation table's std-1 row). It previews ch04 (standardise the
pre-activations) instead of pulling each layer back to its own step-0 histogram.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *  # noqa: E402,F403

# =============================================================================
# Data
# =============================================================================
_INIT = load_precomputed("init_stats")
_DRIFT = load_precomputed("depth_drift")


class _Cfg:
    """One init_stats config at batch 1024 (tanh layers 1..5)."""

    def __init__(self, key: str):
        b = _INIT["configs"][key]["batches"]["1024"]
        self.w_std = [w["data_std"] for w in b["weights"][1:]]      # lin1..lin5, lin_out
        self.emb_std = b["weights"][0]["data_std"]                   # embedding table
        self.pre = [l["preact"]["std"] for l in b["layers"]]         # tanh input std
        self.act = [l["act"]["std"] for l in b["layers"]]            # tanh output std
        self.sat = [l["act"]["sat_pct"] for l in b["layers"]]
        self.hist = [np.asarray(l["act"]["hist"]["counts"], float) for l in b["layers"]]
        self.bins = len(self.hist[0])


G53 = _Cfg("nobn_tanh_gain1.667")
G1 = _Cfg("nobn_tanh_gain1")

_DC = _DRIFT["configs"]["nobn_tanh_gain1.667"]
DRIFT_STEPS = np.asarray(_DRIFT["steps"], float)                  # 0, 50, ..., 2000
DRIFT_SAT = np.asarray(_DC["sat_pct"], float)                     # [41][5]
SNAP_STEPS = [int(s) for s in _DRIFT["snapshot_steps"]]           # 0, 100, 500, 1000, 2000
SNAPS = {s: [np.asarray(h["counts"], float) for h in _DC["hist_snapshots"][str(s)]] for s in SNAP_STEPS}
SNAP_BINS = len(SNAPS[0][0])

# sanity: the numbers the narration speaks
assert abs(G53.w_std[0] - 0.304) < 2e-3 and abs(G53.w_std[1] - 0.1656) < 2e-3
assert abs(G53.pre[0] - 1.886) < 2e-3 and abs(G1.act[4] - 0.3349) < 2e-3
assert DRIFT_SAT[-1][3] / DRIFT_SAT[0][3] > 2.0          # layer 4 "more than doubles"


def sat_at(step: float) -> np.ndarray:
    """% saturated per layer at a (fractional) training step, from the 50-step checkpoints."""
    return np.array([np.interp(step, DRIFT_STEPS, DRIFT_SAT[:, k]) for k in range(5)])


def snap_counts_at(step: float) -> list:
    """Histogram counts at `step`, interpolated between the stored snapshots."""
    s = float(np.clip(step, 0, SNAP_STEPS[-1]))
    for a, b_ in zip(SNAP_STEPS[:-1], SNAP_STEPS[1:]):
        if s <= b_:
            f = (s - a) / (b_ - a)
            return [ca + (cb - ca) * f for ca, cb in zip(SNAPS[a], SNAPS[b_])]
    return SNAPS[SNAP_STEPS[-1]]


# b06 target (analytic, one shape for every layer): tanh of a unit-Gaussian pre-activation,
# i.e. what a standardised pre-activation gives at gamma = 1, beta = 0 (sets up ch04).
def _std_normal_cdf(z: float) -> float:
    import math as _m
    return 0.5 * (1.0 + _m.erf(z / np.sqrt(2)))


def _unit_gauss_tanh_probs(edges) -> np.ndarray:
    """P(tanh(z) in each bin), z ~ N(0, 1): Phi(atanh(b)) - Phi(atanh(a))."""
    def F(y):
        if y <= -1:
            return 0.0
        if y >= 1:
            return 1.0
        return _std_normal_cdf(float(np.arctanh(y)))
    return np.array([F(b_) - F(a) for a, b_ in zip(edges[:-1], edges[1:])])


TARGET_P = _unit_gauss_tanh_probs(np.linspace(-1, 1, SNAP_BINS + 1))
TARGET_SAT = 100 * 2 * (1 - _std_normal_cdf(TANH_SAT_X))           # 3.64 %: |x| > 2.09 at std 1
assert abs(TARGET_SAT - 3.6) < 0.1                                   # saturation table: std 1 -> 3.6 %


# =============================================================================
# Look
# =============================================================================
W_LIGHT = interpolate_color(ManimColor(WEIGHT), ManimColor(INK), 0.4)
LIN_FILL = interpolate_color(ManimColor(BG), ManimColor(WEIGHT), 0.16)
EXCESS_FILL = interpolate_color(ManimColor(BG), ManimColor(DANGER), 0.42)   # "translucent" DANGER, drawn opaque


def ramp(k: int):
    """ACT lightness ramp across layers (layer 1 darkest)."""
    t = [-0.42, -0.2, 0.0, 0.32, 0.62][k]
    return (interpolate_color(ManimColor(ACT), ManimColor(BG), -t) if t < 0
            else interpolate_color(ManimColor(ACT), ManimColor(INK), t))


def sat_color(v: float):
    return DANGER if v >= 20 else DIM


STRIP_Y = 0.0
DIAL_Y = 1.74
FORMULA_POS = np.array([0.55, 2.86, 0])
BAND_Y = -1.08           # chips just under the strip
IN_Y = -1.04             # b03 "in sigma" pills, just under each Linear
HIST_TOP = -1.70         # top of the histogram row (bars): leaves room for the pills above the readouts
HIST_H = 1.1
HIST_W = 1.72
HIST_YMAX = 3.9          # shared density scale (layer 1 at gain 5/3 peaks at 3.79: no clipping)

# inline form (a stacked \dfrac under the sqrt bar read as a double rule); same notation as b05's note
G_OVER_ROOT = r"g\,/\sqrt{n_{\mathrm{in}}}"
KAIMING = r"W \sim \mathcal{N}\left(0,\ \left(" + G_OVER_ROOT + r"\right)^{2}\right)"


# =============================================================================
# Small animation helpers (one ComponentAnimation per owner: no re-parenting)
# =============================================================================
def windowed(owner, f, t0: float, t1: float, run_time: float, rate=smooth) -> Animation:
    """Drive f(rate(u)) while the play's alpha moves through [t0, t1]."""
    def upd(m, a):
        u = float(np.clip((a - t0) / max(t1 - t0, 1e-6), 0, 1))
        f(rate(u))
    return ComponentAnimation(owner, upd, run_time=run_time)


def stagger(pairs, run_time: float, lag: float = 0.3, rate=smooth, span=(0.0, 1.0)) -> list:
    """[(owner, f), ...] -> list of animations whose windows start one after another."""
    n = len(pairs)
    a0, a1 = span
    d = (a1 - a0) / (1 + (n - 1) * lag)
    return [windowed(o, f, a0 + i * lag * d, a0 + i * lag * d + d, run_time, rate) for i, (o, f) in enumerate(pairs)]


def ring_pulse(owner, target, color=HILITE, run_time: float = 0.7, grow: float = 0.45,
               width: float = 3.0, shape: str = "circle", t0: float = 0.0, t1: float = 1.0) -> Animation:
    """Expanding, fading ring around `target` (a temp attached to owner)."""
    c = target.get_center()
    if shape == "circle":
        r0 = 0.5 * max(target.width, target.height) + 0.07
        base = Circle(radius=r0, stroke_color=color, stroke_width=width).move_to(c)
    else:
        base = RoundedRectangle(width=target.width + 0.16, height=target.height + 0.16, corner_radius=0.08,
                                stroke_color=color, stroke_width=width).move_to(c)
    ring = base.copy().set_stroke(opacity=0)

    def upd(m, a):
        u = float(np.clip((a - t0) / max(t1 - t0, 1e-6), 0, 1))
        ring.become(base.copy().scale(1 + grow * u)).set_stroke(opacity=(1 - u) * (u > 0))

    return ComponentAnimation(owner, upd, temps=[ring], run_time=run_time)


def in_pill(value: float, color) -> VGroup:
    """Compact 'in 0.78' tag (input spread of a Linear): slimmer than common.pill, so it
    fits between the strip and the readout row. [0] = box, [1] = 'in', [2] = number (LiveNumber)."""
    lab = txt("in", size=SIZE_TINY, color=color, weight=MEDIUM)
    # the number uses the readouts' equation font, so a readout copy can fly into it glyph for glyph
    num = LiveNumber(value, fmt="{:.2f}", size=20, color=color)
    row = VGroup(lab, num).arrange(RIGHT, buff=0.09)
    align_baselines(lab, num)
    h = lab.height + 0.15
    box = RoundedRectangle(width=row.width + 0.24, height=h, corner_radius=0.5 * h, fill_color=color,
                           fill_opacity=0.14, stroke_color=color, stroke_width=1.5).move_to(row)
    return VGroup(box, lab, num)


def zigzag(p_top, p_bot, n: int = 7, w: float = 0.07) -> list:
    """Points of a little spring between two points (vertical)."""
    p_top, p_bot = np.asarray(p_top, float), np.asarray(p_bot, float)
    pts = [p_top]
    for i in range(1, 2 * n):
        f = i / (2 * n)
        p = p_top + (p_bot - p_top) * f
        pts.append(p + RIGHT * (w if i % 2 else -w))
    pts.append(p_bot)
    return pts


def spring_ease(u: float) -> float:
    """Spring snap: eases in (the stretched spring stays visible while it starts to pull),
    overshoots the target by 22 % at u = 0.5, rebounds once and settles at 1."""
    u = float(np.clip(u, 0, 1))
    if u < 0.5:
        return 1.22 * np.sin(0.5 * PI * u / 0.5) ** 2
    v = (u - 0.5) / 0.5
    return 1.0 + 0.22 * (1 - v) * np.cos(2 * PI * v)


def draw_excess(h, overlay: VGroup, cur, tgt, mask=None) -> None:
    """Shade, per bin, the part of the bar that sits above the target height (only bins in
    `mask`, i.e. the ones that started above it: the spring overshoot of the low bins is not
    'excess')."""
    a, u, n, k = h._frame()
    bw = h.w * k / h.nb
    for i, r in enumerate(overlay):
        p0 = a + u * (i * bw + bw * h.bar_gap / 2)
        p1 = a + u * ((i + 1) * bw - bw * h.bar_gap / 2)
        y0 = min(tgt[i] / h.y_max, 1.06) * h.h * k
        y1 = min(cur[i] / h.y_max, 1.06) * h.h * k
        if y1 - y0 > 0.006 and (mask is None or mask[i]):
            r.set_points_as_corners([p0 + n * y0, p1 + n * y0, p1 + n * y1, p0 + n * y1, p0 + n * y0])
            r.set_fill(EXCESS_FILL, opacity=1).set_stroke(DANGER, width=1.4, opacity=1)
        else:
            r.set_points_as_corners([p0 + n * y0, p0 + n * y0 + u * 1e-3])
            r.set_fill(opacity=0).set_stroke(opacity=0)


def pinned_label_ys(ys, pinned, gap: float = 0.24) -> np.ndarray:
    """Label y positions >= gap apart, pinned labels exactly on their line, the rest as
    close to their lines as possible (best vertical order, chosen once: no per-frame
    re-sorting, so nothing swaps places)."""
    import itertools
    ys = np.asarray(ys, float)
    best = None
    for perm in itertools.permutations(range(len(ys))):
        pos = ys.copy()
        ok = True
        for _ in range(80):
            moved = False
            for i, j in zip(perm[:-1], perm[1:]):        # i sits above j
                d = gap - (pos[i] - pos[j])
                if d > 1e-9:
                    if i in pinned and j in pinned:
                        ok = False
                        break
                    if i in pinned:
                        pos[j] -= d
                    elif j in pinned:
                        pos[i] += d
                    else:
                        pos[i] += d / 2
                        pos[j] -= d / 2
                    moved = True
            if not ok or not moved:
                break
        if not ok or any(pos[i] - pos[j] < gap - 1e-6 for i, j in zip(perm[:-1], perm[1:])):
            continue
        cost = float(np.abs(pos - ys).sum())
        if best is None or cost < best[0]:
            best = (cost, pos)
    return best[1]


# =============================================================================
# Chapter components
# =============================================================================
class Violin(VMobject):
    """Weight distribution drawn inside a Linear column: vertical axis = weight value
    (column half-height = |w| of 1.0), width = density (analytic Gaussian, +-3 sigma)."""

    def __init__(self, col: Mobject, sigma: float, half_w: float = 0.17, w_unit: float = 1.0):
        super().__init__(fill_color=W_LIGHT, fill_opacity=0.9, stroke_color=W_LIGHT, stroke_width=1)
        self.col, self.half_w0, self.w_unit = col, half_w, w_unit
        self.w0 = col.width
        self.sigma = sigma
        self.set_sigma(sigma)

    def set_sigma(self, s: float) -> "Violin":
        c = self.col.get_center()
        k = self.col.width / self.w0
        H = 0.5 * self.col.height
        hw = self.half_w0 * k
        sy = max(s / self.w_unit * H, 0.012 * k)
        ys = np.linspace(-3, 3, 49)
        right = [c + np.array([max(hw * np.exp(-0.5 * y * y), 0.004), y * sy, 0]) for y in ys]
        left = [np.array([2 * c[0] - p[0], p[1], 0]) for p in reversed(right)]
        self.set_points_as_corners(right + left + [right[0]])
        self.sigma = s
        return self


class Ribbon(VGroup):
    """ACT band through the strip whose half-height is the activation spread (std):
    constant between blocks, rising through each Linear (hidden behind the opaque column)
    and falling through each tanh. Real per-layer stds from init_stats."""

    def __init__(self, strip: NetworkStrip, prof: dict, k: float = 0.4, n: int = 420):
        super().__init__()
        self.strip, self.k, self.n = strip, k, n
        self.h0 = strip.linears[0].height
        self.fill = VMobject(fill_color=ACT, fill_opacity=0.17, stroke_width=0)
        self.top = VMobject(stroke_color=ACT, stroke_width=2.4)
        self.bot = VMobject(stroke_color=ACT, stroke_width=2.4)
        self.add(self.fill, self.top, self.bot)
        self.vals = self.values_of(prof)
        self.reveal = 1.0
        self.alpha = 1.0
        self.redraw()

    @staticmethod
    def values_of(prof: dict) -> np.ndarray:
        v = [prof["in"], prof["in"]]
        for p, a in zip(prof["pre"], prof["act"]):
            v += [p, p, a, a]
        return np.asarray(v, float)

    def knots_x(self) -> np.ndarray:
        s = self.strip
        xs = [s.emb.get_right()[0], s.linears[0].get_left()[0]]
        for i in range(5):
            xs += [s.linears[i].get_right()[0], s.tanhs[i].get_left()[0],
                   s.tanhs[i].get_right()[0], s.linears[i + 1].get_left()[0]]
        return np.asarray(xs, float)

    def x_range(self):
        kx = self.knots_x()
        return kx[0], kx[-1]

    def x_of(self, reveal: float) -> float:
        x0, x1 = self.x_range()
        return x0 + (x1 - x0) * reveal

    def profile(self, xs, vals):
        kx = self.knots_x()
        out = np.empty_like(xs)
        for j, x in enumerate(xs):
            i = int(np.clip(np.searchsorted(kx, x) - 1, 0, len(kx) - 2))
            t = float(np.clip((x - kx[i]) / max(kx[i + 1] - kx[i], 1e-9), 0, 1))
            out[j] = vals[i] + (vals[i + 1] - vals[i]) * smooth(t)
        return out

    def redraw(self, vals=None, reveal=None):
        if vals is not None:
            self.vals = np.asarray(vals, float)
        if reveal is not None:
            self.reveal = reveal
        x0, x1 = self.x_range()
        xe = x0 + (x1 - x0) * self.reveal
        sc = self.strip.linears[0].height / self.h0
        yc = self.strip.linears[0].get_center()[1]
        if xe - x0 < 1e-3:
            for m in (self.fill, self.top, self.bot):
                m.set_points_as_corners([[x0, yc, 0], [x0 + 1e-3, yc, 0]])
            self.fill.set_fill(opacity=0)
            return self
        kx = self.knots_x()
        xs = np.unique(np.concatenate([np.linspace(x0, xe, self.n), kx[(kx > x0) & (kx < xe)]]))
        hh = self.k * sc * self.profile(xs, self.vals)
        top = [np.array([x, yc + h, 0]) for x, h in zip(xs, hh)]
        bot = [np.array([x, yc - h, 0]) for x, h in zip(xs, hh)]
        self.top.set_points_as_corners(top)
        self.bot.set_points_as_corners(bot)
        self.fill.set_points_as_corners(top + bot[::-1] + [top[0]])
        self.set_alpha(self.alpha)
        return self

    def set_alpha(self, e: float):
        self.alpha = e
        self.fill.set_fill(ACT, opacity=0.17 * e)
        self.top.set_stroke(ACT, opacity=e)
        self.bot.set_stroke(ACT, opacity=e)
        return self

    def morph_wave(self, vals_to, width: float = 0.35):
        """f(alpha): morph to new values with a left-to-right wave."""
        v0, v1 = self.vals.copy(), np.asarray(vals_to, float)
        kx = self.knots_x()
        u = (kx - kx[0]) / (kx[-1] - kx[0])

        def f(a):
            loc = np.clip((a * (1 + width) - u) / width, 0, 1)
            loc = np.array([smooth(t) for t in loc])
            self.redraw(vals=v0 + (v1 - v0) * loc)

        return f


class LayerHists(VGroup):
    """Five tanh-output histograms (real counts, 50 bins on [-1, 1]) under the strip,
    with sigma readouts on top and 'layer k' labels underneath."""

    def __init__(self, strip: NetworkStrip, cfg: _Cfg):
        super().__init__()
        self.hists = VGroup()
        for k in range(5):
            h = Histogram(counts=cfg.hist[k], x_range=(-1, 1), bins=cfg.bins, width=HIST_W, height=HIST_H,
                          sat_x=TANH_SAT, y_max=HIST_YMAX, x_ticks=[-1, 0, 1], bar_gap=0.16)
            x = strip.anchor_xs()[k]
            # axis_line is at the bottom of the bars: put the bar area top at HIST_TOP
            h.shift(UP * ((HIST_TOP - HIST_H) - h.axis_line.get_center()[1]))
            h.shift(RIGHT * (x - h.axis_line.get_center()[0]))
            self.hists.add(h)
        self.readouts = VGroup()
        for k, h in enumerate(self.hists):
            r = Readout(r"\sigma", cfg.act[k], fmt="{:.2f}", color=DIM, size=SIZE_SMALL)
            r.move_to([h.axis_line.get_center()[0], HIST_TOP + 0.3, 0])   # clear of the b03 focus box
            self.readouts.add(r)
        # what the readouts are (mirrors the "σ into tanh" caption of the chips above the strip)
        r0 = self.readouts[0]
        self.cap = txt("σ out of tanh", size=SIZE_TINY, color=DIM)
        self.cap.next_to(r0, LEFT, buff=0.16)
        align_baselines(self.cap, y=r0.baseline)
        self.labels = VGroup()
        base_y = min(h.tick_labels.get_bottom()[1] for h in self.hists) - 0.27   # room for b04's footnote
        for k, h in enumerate(self.hists):
            lab = txt(f"layer {k + 1}", size=SIZE_SMALL, color=DIM).set_x(h.axis_line.get_center()[0])
            self.labels.add(align_baselines(lab, y=base_y)[0])
        self.add(self.hists, self.readouts, self.cap, self.labels)


def mini_net(rng, width: float = 3.1) -> tuple:
    """A small schematic architecture (conv grids, pooling, linear columns, residual arcs),
    each weighted block with its own tiny gain dial. Returns (group, dials)."""
    kinds = ["conv", "conv", "pool", "lin", "act", "conv", "lin", "act", "pool", "norm"]
    n = int(rng.integers(5, 8))
    seq = [kinds[int(rng.integers(0, len(kinds)))] for _ in range(n)]
    blocks = VGroup()
    for kd in seq:
        if kd == "conv":
            g = VGroup(*[Square(0.11, stroke_color=WEIGHT, stroke_width=1.5, fill_color=WEIGHT, fill_opacity=0.15)
                         for _ in range(9)]).arrange_in_grid(3, 3, buff=0.025)
        elif kd == "pool":
            g = Polygon([-0.14, 0.22, 0], [0.14, 0.11, 0], [0.14, -0.11, 0], [-0.14, -0.22, 0],
                        stroke_color=WEIGHT, stroke_width=1.5, fill_color=WEIGHT, fill_opacity=0.12)
        elif kd == "lin":
            g = RoundedRectangle(width=0.12, height=0.5, corner_radius=0.04, stroke_color=WEIGHT, stroke_width=1.5,
                                 fill_color=WEIGHT, fill_opacity=0.15)
        elif kd == "norm":
            g = RoundedRectangle(width=0.14, height=0.3, corner_radius=0.04, stroke_color=FAINT, stroke_width=1.5)
        else:
            f = rng.choice(["tanh", "relu"])
            if f == "tanh":
                g = FunctionGraph(lambda x: 0.08 * np.tanh(14 * x), x_range=[-0.11, 0.11], color=INK, stroke_width=2)
            else:
                g = VMobject(stroke_color=INK, stroke_width=2).set_points_as_corners(
                    [[-0.11, -0.06, 0], [0, -0.06, 0], [0.11, 0.08, 0]])
        g.kind = kd
        blocks.add(g)
    blocks.arrange(RIGHT, buff=0.2)
    if blocks.width > width:
        blocks.scale_to_fit_width(width)
    wires = VGroup(*[Line(a.get_right(), b.get_left(), stroke_color=FAINT, stroke_width=1.5)
                     for a, b in zip(blocks[:-1], blocks[1:]) if b.get_left()[0] - a.get_right()[0] > 0.03])
    dials = VGroup()
    for g in blocks:
        if g.kind in ("conv", "lin"):
            face = Circle(radius=0.075, stroke_color=MUTED, stroke_width=1.5, fill_color=PANEL, fill_opacity=1)
            face.next_to(g, UP, buff=0.07)
            ptr = Line(face.get_center(), face.get_center() + UP * 0.06, stroke_color=STAT, stroke_width=2)
            d = VGroup(face, ptr)
            d.base = float(rng.uniform(0.2, 2.9))
            d.phase = float(rng.uniform(0, TAU))
            d.freq = float(rng.uniform(1.4, 2.6))
            dials.add(d)
    arcs = VGroup()
    if rng.random() < 0.6 and len(blocks) >= 4:
        i = int(rng.integers(0, len(blocks) - 3))
        a, b_ = blocks[i].get_bottom(), blocks[i + 2].get_bottom()
        arcs.add(ArcBetweenPoints(a + DOWN * 0.05, b_ + DOWN * 0.05, angle=PI * 0.8, stroke_color=DIM,
                                  stroke_width=1.5).add_tip(tip_length=0.07, tip_width=0.07))
    return VGroup(wires, blocks, arcs, dials), dials


def set_dial_jitter(dials, t: float):
    for d in dials:
        face, ptr = d[0], d[1]
        c = face.get_center()
        r = 0.8 * face.width / 2
        v = d.base + 0.45 * np.sin(d.freq * TAU * t + d.phase) + 0.2 * np.sin(2.3 * d.freq * TAU * t)
        ang = 225 * DEGREES + (-270 * DEGREES) * float(np.clip(v / 3, 0, 1))
        ptr.put_start_and_end_on(c, c + r * np.array([np.cos(ang), np.sin(ang), 0]))


# =============================================================================
# Scene
# =============================================================================
class Ch03InitIsntEnough(NarratedScene):
    chapter = "ch03"
    beat_gap = 0.3

    def construct(self):
        self.title_card(hold=0.5)
        self.build()
        self.beat_01()
        self.beat_02()
        self.beat_03()
        self.beat_04()
        self.beat_05()
        self.beat_06()

    # -------------------------------------------------------------------------
    def build(self):
        s = NetworkStrip(bn=False, col_w=0.5, col_h=1.6)
        s.shift(UP * (STRIP_Y - s.linears[0].get_center()[1]))
        for lin in s.linears:  # opaque columns: the spread ribbon passes behind them
            lin[0].set_fill(LIN_FILL, opacity=1)
        self.strip = s
        self.lin_x = [l.get_center()[0] for l in s.linears]
        self.violins = VGroup(*[Violin(s.linears[k], 0.0) for k in range(6)])
        self.dials = VGroup()
        for k in range(5):
            d = GainDial(1.0, radius=0.27, label=None)
            d.move_to([self.lin_x[k], DIAL_Y, 0], coor_mask=np.array([1, 1, 0]))
            d.shift(np.array([self.lin_x[k], DIAL_Y, 0]) - d.face.get_center())
            d.value_text.next_to(d.face, RIGHT, buff=0.25)   # room for the ring pulses
            self.dials.add(d)
        # row label above the first dial (inside the safe margin, clear of the ring pulses)
        d0 = self.dials[0].face
        self.gain_label = txt("gain", size=SIZE_TINY, color=MUTED)
        self.gain_label.next_to(d0, UP, buff=0.24).set_x(d0.get_center()[0])
        self.formula = math(KAIMING, font_size=38, tex_to_color={"W": W_LIGHT}).move_to(FORMULA_POS)

    # -------------------------------------------------------------------------
    def beat_01(self):
        s, F = self.strip, self.formula
        with self.beat("b01") as b:
            self.play(FadeIn(s, lag_ratio=0.015), run_time=1.1)
            self.play(s.pulse(run_time=max(0.8, b.at("classic") - b.elapsed - 0.1)))
            # Kaiming init: the formula writes on
            self.play(Write(F), run_time=min(1.3, b.at("scale") - b.elapsed - 0.15))
            foot = txt("He, Zhang, Ren & Sun (2015) derived it for ReLU (gain √2); "
                       "PyTorch generalises it with a gain per nonlinearity",
                       size=SIZE_TINY, color=MUTED).move_to([0, -3.72, 0])
            self.foot1 = foot
            b.wait_until("scale")
            # scale each weight matrix: a weight distribution grows inside every Linear
            self.add(self.violins)
            wpart = F.get_part("W")
            pairs = [(v, (lambda a, v=v, sd=sd: v.set_sigma(sd * a))) for v, sd in zip(self.violins, G1.w_std)]
            self.play(*stagger(pairs, run_time=1.3, lag=0.25), Indicate(wpart, color=INK, scale_factor=1.2),
                      FadeIn(foot), run_time=1.3)
            b.wait_until("by")
            # by a gain: one dial per hidden Linear
            gbox = focus_box(F.get_part("g"), buff=0.07)
            self.play(*[FadeIn(d, scale=0.6) for d in self.dials], FadeIn(self.gain_label),
                      Create(gbox), run_time=0.7)
            b.wait_until("square")
            # over the square root of fan in: n_in in the formula, fan-in on the strip
            rbox = underline(F.get_part(r"\sqrt{n_{\mathrm{in}}}"), buff=0.1, width=3)
            fan = VGroup(*[lab[: len(str(NetworkStrip.DIMS[k]))] for k, lab in enumerate(s.dim_labels)])
            ul = VGroup(*[underline(f, buff=0.05, width=2) for f in fan])
            self.play(FadeOut(gbox, scale=0.9), Create(rbox), fan.animate.set_color(INK), Create(ul), run_time=0.8)
            self.fan, self.fan_ul, self.rbox = fan, ul, rbox

    # -------------------------------------------------------------------------
    def beat_02(self):
        s, F = self.strip, self.formula
        with self.beat("b02") as b:
            self.play(FadeOut(self.foot1), FadeOut(self.rbox), FadeOut(self.fan_ul),
                      self.fan.animate.set_color(DIM), run_time=0.6)
            code = code_block("nn.init.kaiming_normal_(m.weight, nonlinearity='tanh')", size=18)
            code.move_to([0, -3.25, 0])
            self.code = code
            b.wait_until("torch")
            self.play(FadeIn(code, shift=0.15 * UP), run_time=0.6)
            gt = math(r"g_{\tanh} = \dfrac{5}{3}", font_size=36).move_to([5.35, FORMULA_POS[1], 0])
            self.gt = gt
            self.play(Write(gt), run_time=min(0.8, b.at("five") - b.elapsed - 0.05))
            b.wait_until("five")
            # gain of five thirds: dials turn, every weight spread stretches
            pairs = []
            for k in range(5):
                d, v, s1 = self.dials[k], self.violins[k], G53.w_std[k]
                v0, d0 = v.sigma, d.value

                def f(a, d=d, v=v, s0=v0, s1=s1, d0=d0):
                    d.set_value(d0 + (5 / 3 - d0) * a)
                    v.set_sigma(s0 + (s1 - s0) * a)
                pairs.append((d, f))
            self.play(*stagger(pairs, run_time=1.3, lag=0.18), run_time=1.3)
            # chips: the measured weight std of every Linear
            self.wchips = VGroup()
            for k in range(6):
                r = Readout(r"\sigma_W", G53.w_std[k], fmt="{:.2f}", color=W_LIGHT, size=SIZE_SMALL)
                r.move_to([self.lin_x[k], BAND_Y, 0])
                self.wchips.add(r)
            eq1 = math(r"\dfrac{5/3}{\sqrt{30}} \approx 0.30", font_size=32)
            eq1.move_to([-6.75, -2.02, 0], aligned_edge=LEFT)
            eq2 = math(r"\dfrac{5/3}{\sqrt{100}} \approx 0.167", font_size=32)
            eq2.move_to([(self.lin_x[1] + self.lin_x[4]) / 2, -2.02, 0])
            br = VGroup(Line([self.lin_x[1], BAND_Y - 0.3, 0], [self.lin_x[4], BAND_Y - 0.3, 0], stroke_color=MUTED,
                             stroke_width=2),
                        *[Line([x, BAND_Y - 0.3, 0], [x, BAND_Y - 0.22, 0], stroke_color=MUTED, stroke_width=2)
                          for x in self.lin_x[1:5]])
            self.eqs = VGroup(eq1, eq2, br)
            b.wait_until("zero")
            self.play(FadeIn(self.wchips[0], scale=0.7), ring_pulse(self.violins[0], s.linears[0], color=W_LIGHT,
                                                                    shape="rect", run_time=0.8),
                      run_time=0.5)
            self.play(Write(eq1), run_time=0.9)
            b.wait_until("zero", nth=2)
            self.play(*[FadeIn(c, scale=0.7) for c in self.wchips[1:5]], Create(br), run_time=0.5)
            # the output layer (no tanh after it) is scaled by 0.1
            note = VGroup(txt("×0.1 at the output", size=SIZE_TINY, color=DIM),
                          txt("keeps logits small", size=SIZE_TINY, color=DIM)).arrange(DOWN, buff=0.08)
            note.next_to(self.wchips[5], DOWN, buff=0.18)
            self.l6note = note
            self.play(Write(eq2), FadeIn(self.wchips[5], scale=0.7), FadeIn(note, shift=0.1 * UP), run_time=0.8)

    # -------------------------------------------------------------------------
    def beat_03(self):
        s = self.strip
        with self.beat("b03") as b:
            hr = LayerHists(s, G53)
            self.hr = hr
            # Why more than one? (5/3 > 1). Sequenced: the b02 annotations leave first (0.35 s),
            # then the histograms rise in (0.55 s); the dial pulses run across both. The 5/3 itself
            # is indicated, with a brief DIM "> 1" under it (gone once "pushes it back up" is said).
            early = lambda t: smooth(min(1.0, t / 0.39))
            late = lambda t: smooth(max(0.0, (t - 0.39) / 0.61))
            gt1 = math(r"> 1", font_size=30, color=DIM)
            gt1.next_to(self.gt, DOWN, buff=0.14).align_to(self.gt, RIGHT)
            self.gt1 = gt1
            self.play(*[FadeOut(m, rate_func=early) for m in (self.code, self.eqs, self.wchips, self.l6note)],
                      s.dim_labels.animate(rate_func=early).set_opacity(0),
                      self.formula.animate.set_opacity(0.4),
                      FadeIn(hr, shift=0.25 * UP, rate_func=late),
                      Indicate(self.gt, color=INK, scale_factor=1.12),
                      FadeIn(gt1, shift=0.1 * DOWN, rate_func=late),
                      *[ring_pulse(d, d.face, run_time=0.9, grow=0.35, t0=0.25 + 0.1 * k, t1=0.75 + 0.1 * k)
                        for k, d in enumerate(self.dials)],
                      run_time=0.9)
            # the spread ribbon flows through the strip: up at each Linear, down at each tanh
            prof = dict(**{"in": G53.emb_std}, pre=G53.pre, act=G53.act)
            rib = Ribbon(s, prof)
            rib.redraw(reveal=0.0)
            self.ribbon = rib
            self.add(rib)
            self.bring_to_back(rib)
            chips = VGroup()
            for k in range(5):
                c = pill(f"{G53.pre[k]:.2f}", color=DANGER if k == 0 else DIM, size=SIZE_SMALL)
                c.move_to([s.slots[k].get_center()[0], s.linears[0].get_top()[1] + 0.26, 0])
                chips.add(c)
            # the chips are the pre-activation spread: "σ into tanh" (two lines: stays inside the margin)
            cap = VGroup(txt("σ into", size=SIZE_TINY, color=DIM), txt("tanh", size=SIZE_TINY, color=DIM))
            cap.arrange(DOWN, buff=0.06, aligned_edge=RIGHT)
            cap.next_to(chips[0], LEFT, buff=0.12).shift(UP * 0.08)   # clear of Linear 1's top
            self.pchips, self.pcap = chips, cap
            # what the ribbon is: its thickness is the activation spread (an I-beam across the
            # ribbon's left end, in the gap between the embeddings and Linear 1)
            gx = 0.5 * (s.emb.get_right()[0] + s.linears[0].get_left()[0])
            yc0 = s.linears[0].get_center()[1]
            hh0 = rib.k * G53.emb_std
            ibeam = VGroup(Line([gx, yc0 - hh0, 0], [gx, yc0 + hh0, 0], stroke_color=DIM, stroke_width=2),
                           Line([gx - 0.06, yc0 + hh0, 0], [gx + 0.06, yc0 + hh0, 0], stroke_color=DIM, stroke_width=2),
                           Line([gx - 0.06, yc0 - hh0, 0], [gx + 0.06, yc0 - hh0, 0], stroke_color=DIM, stroke_width=2))
            stag = txt("spread (σ)", size=SIZE_TINY, color=DIM).move_to([-6.68, BAND_Y + 0.05, 0], aligned_edge=LEFT)
            lead = DashedLine([gx, stag.get_top()[1] + 0.05, 0], [gx, yc0 - hh0, 0], dash_length=0.05,
                              stroke_color=DIM, stroke_width=1.5)
            spread_tag = VGroup(ibeam, lead, stag)
            self.spread_tag = spread_tag
            b.wait_until("tanh")
            T = max(2.5, b.at("pushes", end=True) + 0.5 - b.elapsed)
            x0, x1 = rib.x_range()
            au = lambda x: (x - x0) / (x1 - x0)
            head = Dot(radius=0.07, color=ACT)
            glow = Dot(radius=0.2, color=ACT, fill_opacity=0.25)

            def flow(m, a):
                rib.redraw(reveal=a)
                x = rib.x_of(a)
                yc = s.linears[0].get_center()[1]
                head.move_to([x, yc, 0]).set_opacity(min(1, a / 0.03, (1 - a) / 0.03) if 0 < a < 1 else 0)
                glow.move_to([x, yc, 0]).set_fill(opacity=0.25 * head.get_fill_opacity())

            anims = [ComponentAnimation(rib, flow, temps=[glow, head], run_time=T)]
            for k in range(5):
                anims.append(ring_pulse(s.tanhs[k], s.tanhs[k], color=ACT, run_time=T, grow=0.6,
                                        t0=au(s.tanhs[k].get_center()[0]) - 0.01,
                                        t1=au(s.tanhs[k].get_center()[0]) + 0.12))
                lx = s.linears[k].get_center()[0]
                anims.append(ring_pulse(self.dials[k], self.dials[k].face, color=INK, run_time=T, grow=0.35,
                                        t0=au(lx) - 0.01, t1=au(lx) + 0.14))
            self.add(chips)
            for c in chips:
                c.set_opacity(0)
            for k in range(5):
                a_slot = au(s.slots[k].get_center()[0])
                anims.append(windowed(chips[k], lambda a, c=chips[k]: (c.set_opacity(a), c[0].set_fill(opacity=0.14 * a)),
                                      a_slot, a_slot + 0.06, T))
            anims.append(windowed(cap, lambda a: cap.set_opacity(a), au(s.slots[0].get_center()[0]),
                                  au(s.slots[0].get_center()[0]) + 0.08, T))
            cap.set_opacity(0)
            self.add(cap)
            spread_tag.set_opacity(0)
            self.add(spread_tag)
            anims.append(windowed(spread_tag, lambda a: spread_tag.set_opacity(a), 0.0, 0.07, T))
            anims.append(windowed(self.gt1, lambda a: self.gt1.set_opacity(1 - a), 0.86, 1.0, T))
            self.play(*anims, run_time=T)
            self.remove(self.gt1)
            # Layer one runs hot ("Layer one", not the earlier "at every layer")
            assert b.at("Layer one") > b.elapsed, "b03: the 'Layer one' cue is already in the past"
            b.wait_until("Layer one")
            fb = focus_box(VGroup(hr.hists[0].bars, hr.hists[0].axis_line), buff=0.08)
            self.hot_box = fb
            self.play(Create(fb), Indicate(chips[0], color=DANGER, scale_factor=1.25),
                      ring_pulse(hr.hists[0], hr.hists[0].bars, color=DANGER, shape="rect", run_time=0.9),
                      run_time=0.9)
            # because its input is raw embeddings (std 1.0) -- the others get tanh outputs (~0.7).
            # Starts at "because"; the spread tag leaves first (it sits where the layer-1 pill goes).
            assert b.at("because") > b.elapsed, "b03: the 'because' cue is already in the past"
            b.wait_until("because")
            self.play(FadeOut(self.spread_tag), run_time=0.3)
            self.remove(self.spread_tag)
            emb_box = SurroundingRectangle(s.emb, buff=0.06, color=ACT, stroke_width=3, corner_radius=0.05)
            self.emb_box = emb_box
            # one input-spread pill under each Linear: 'in 1.00' (ACT, raw embeddings) for Linear 1,
            # 'in 0.78 / 0.71 / 0.67 / 0.66' (DIM, the tanh output before it) for Linears 2-5
            ins = VGroup(in_pill(G53.emb_std, ACT), *[in_pill(G53.act[k], DIM) for k in range(4)])
            for k, p in enumerate(ins):
                p.move_to([self.lin_x[k], IN_Y, 0])
            self.in_pills = ins
            # each tanh-output readout hands its number to the next Linear's pill (a copy flies up)
            fly = [TransformFromCopy(hr.readouts[k].number, ins[k + 1][2]) for k in range(4)]
            bodies = [VGroup(p[0], p[1]) for p in ins[1:]]
            box_in = lambda t: smooth(min(1.0, t / 0.55))
            self.play(Create(emb_box), FadeIn(ins[0], shift=0.15 * RIGHT),
                      *[r.animate.set_color(INK) for r in hr.readouts[:4]],
                      *[FadeIn(bd, rate_func=box_in) for bd in bodies],
                      *fly, run_time=0.8)
            # the play added the pill parts as separate top-level mobjects: regroup them
            self.remove(*bodies, *[p[2] for p in ins[1:]], ins[0])
            self.add(ins)
            # "raw embeddings": the one input that is not a squashed tanh output
            b.wait_until("raw")
            self.play(ring_pulse(emb_box, emb_box, color=ACT, shape="rect", run_time=0.9, grow=0.25),
                      ring_pulse(emb_box, ins[0][0], color=ACT, shape="rect", run_time=0.9, grow=0.3),
                      Indicate(ins[0], color=ACT, scale_factor=1.15), run_time=0.9)

    # -------------------------------------------------------------------------
    def beat_04(self):
        s, hr, rib = self.strip, self.hr, self.ribbon
        with self.beat("b04", min_dur=13.6) as b:   # footnote (in at "plain") held ~4 s
            # what that asks of you: every dial is a decision. The b03 "in" pills stay up until
            # "asks" (>= 1.5 s after "embeddings"); then the chapter-3 annotations clear, the
            # ribbon fades to a ghost and the dial rings draw on, in one play.
            rings = VGroup(*[Circle(radius=d.face.width / 2 + 0.08, stroke_color=HILITE, stroke_width=2.5)
                             .move_to(d.face) for d in self.dials])
            self.dial_rings = rings
            b.wait_until("asks")
            early = lambda t: smooth(min(1.0, t / 0.6))
            late = lambda t: smooth(float(np.clip((t - 0.3) / 0.7, 0, 1)))
            self.play(*[FadeOut(m, rate_func=early) for m in (self.pchips, self.pcap, self.in_pills,
                                                               self.emb_box, self.hot_box)],
                      *[r.animate(rate_func=early).set_color(DIM) for r in hr.readouts[:4]],
                      ComponentAnimation(rib, lambda m, a: rib.set_alpha(1 - 0.75 * early(a)), run_time=1.0),
                      Create(rings, lag_ratio=0.15, rate_func=late), run_time=1.0)
            # the right gain for every layer: each dial wobbles, one after another
            b.wait_until("right")
            pairs = []
            for k, d in enumerate(self.dials):
                amp = [0.5, -0.4, 0.45, -0.5, 0.4][k]
                pairs.append((d, lambda a, d=d, amp=amp: d.set_value(5 / 3 + amp * np.sin(TAU * a) * (1 - a))))
            T = b.at("activation") - b.elapsed
            self.play(*stagger(pairs, run_time=T, lag=0.35, rate=linear),
                      *[ring_pulse(rings[k], rings[k], run_time=T, grow=0.2, t0=0.12 * k, t1=0.12 * k + 0.35)
                        for k in range(5)],   # small grow: clear of the dial values
                      run_time=T)
            # every activation: the gain depends on the nonlinearity (torch.nn.init.calculate_gain)
            rows = VGroup(
                math(r"g_{\tanh} = 5/3", font_size=27),
                math(r"g_{\mathrm{ReLU}} = \sqrt{2}", font_size=27, color=DIM),
                math(r"g_{\mathrm{sigmoid}} = 1", font_size=27, color=DIM),
                math(r"g_{\mathrm{SELU}} = 3/4", font_size=27, color=DIM),
            )
            for i, r in enumerate(rows):
                eq = r.get_part("=")
                r.shift(np.array([5.35, 3.02 - 0.46 * i, 0]) - eq.get_center())
            cg = mono("calculate_gain", size=SIZE_TINY, color=MUTED).next_to(rows, UP, buff=0.14)
            cg.align_to(rows, LEFT)
            self.gains = VGroup(rows, cg)
            # the tanh row is the same expression: move-and-resize (no glyph shuffle), finished in
            # the first 0.45 s; only then do the other rows come in, so nothing crosses
            first = lambda t: smooth(min(1.0, t / 0.45))
            after = lambda t: smooth(float(np.clip((t - 0.45) / 0.55, 0, 1)))
            self.play(ReplacementTransform(self.gt, rows[0], rate_func=first),
                      FadeIn(rows[1:], shift=0.1 * DOWN, lag_ratio=0.25, rate_func=after),
                      FadeIn(cg, rate_func=after), run_time=1.0)
            # every architecture: zoom out onto many networks, every block with its own dial
            b.wait_until("every", nth=3)
            rng = np.random.default_rng(11)
            extras, jd = VGroup(), VGroup()
            cells = [(-4.6, 2.2), (0.0, 2.45), (4.6, 2.45), (-4.6, 0.75), (4.6, 0.75),
                     (-4.6, -0.95), (4.6, -0.95), (-4.6, -2.75), (0.0, -2.6), (4.6, -2.75)]
            for (x, y) in cells:
                net, dl = mini_net(rng, width=2.7)
                net.move_to([x + rng.uniform(-0.25, 0.25), y + rng.uniform(-0.1, 0.1), 0])
                extras.add(net)
                jd.add(*dl)
            stag_ = txt("schematic", size=SIZE_TINY, color=MUTED).move_to([6.65, -3.6, 0], aligned_edge=RIGHT)
            extras.add(stag_)
            Z = 0.3
            world = [m for m in self.mobjects if m is not self.chapter_label]
            big = Group(*world, extras)
            strokers = [m for m in big.get_family() if isinstance(m, VMobject) and m.get_stroke_width() > 0]

            def scale_all(r):
                big.scale(r, about_point=ORIGIN)
                for m in strokers:
                    m.set_stroke(width=m.get_stroke_width() * r, family=False)

            # extras start "outside the camera": everything is one world seen from closer up
            ex_strokers = [m for m in extras.get_family() if isinstance(m, VMobject) and m.get_stroke_width() > 0]
            extras.scale(1 / Z, about_point=ORIGIN)
            for m in ex_strokers:
                m.set_stroke(width=m.get_stroke_width() / Z, family=False)
            Tz = b.at("Forget") + 0.7 - b.elapsed
            state = {"s": 1.0}

            def zfun(a):
                if a < 0.33:
                    return 1 + (Z - 1) * smooth(a / 0.33)
                if a < 0.62:
                    return Z
                return Z + (1 - Z) * smooth((a - 0.62) / 0.38)

            def zoom(m, a):
                sc = zfun(a)
                scale_all(sc / state["s"])
                state["s"] = sc
                set_dial_jitter(jd, a * Tz)

            set_dial_jitter(jd, 0)
            self.add(big)
            self.bring_to_front(self.chapter_label)   # nets fly in underneath it
            self.play(ComponentAnimation(big, zoom, run_time=Tz), run_time=Tz)
            if abs(state["s"] - 1) > 1e-9:
                scale_all(1 / state["s"])
            self.remove(big)
            self.add(*world)
            # Forget the five thirds ...
            five = rows[0].get_part("5/3")
            strike = Line(five.get_left() + LEFT * 0.05, five.get_right() + RIGHT * 0.05, stroke_color=INK,
                          stroke_width=3)
            self.strike = strike
            self.play(Create(strike), five.animate.set_opacity(0.45), run_time=0.4)
            # ... and use plain one: dials -> 1, weight spreads shrink. The footnote comes in here
            # (not with the histogram morph), so it is readable for ~4 s without a silent hold.
            foot = txt("too-cold errors compound; a single too-hot layer partly heals, because tanh squashes it back",
                       size=SIZE_TINY, color=MUTED).move_to([0, -3.77, 0])
            self.foot4 = foot
            b.wait_until("plain")
            pairs = []
            for k in range(5):
                d, v, s1 = self.dials[k], self.violins[k], G1.w_std[k]
                s0, d0 = v.sigma, d.value

                def f(a, d=d, v=v, s0=s0, s1=s1, d0=d0):
                    d.set_value(d0 + (1.0 - d0) * a)
                    v.set_sigma(s0 + (s1 - s0) * a)
                pairs.append((d, f))
            self.play(*stagger(pairs, run_time=1.0, lag=0.18), FadeOut(rings), FadeIn(foot, shift=0.08 * UP),
                      run_time=1.0)
            # each layer comes out quieter than the one before (real gain-1 stats), left to right
            b.wait_until("each")
            T = max(2.4, b.at("before", end=True) - b.elapsed)
            # one window per histogram and per readout (separate owners: both get redrawn)
            n = 5
            d_ = 1 / (1 + (n - 1) * 0.42)
            anims = []
            for k in range(5):
                h, r = hr.hists[k], hr.readouts[k]
                fh = h.morph_fn(counts=G1.hist[k])
                v0, v1 = G53.act[k], G1.act[k]
                t0 = k * 0.42 * d_
                anims.append(windowed(h, fh, t0, t0 + d_, T))
                anims.append(windowed(r, lambda a, r=r, v0=v0, v1=v1: r.set_value(v0 + (v1 - v0) * a), t0, t0 + d_, T))
            prof1 = Ribbon.values_of(dict(**{"in": G1.emb_std}, pre=G1.pre, act=G1.act))
            wave = rib.morph_wave(prof1, width=0.3)
            anims.append(ComponentAnimation(rib, lambda m, a: (rib.set_alpha(0.25 + 0.75 * min(1, a * 3)), wave(a)),
                                            run_time=T))
            self.play(*anims, run_time=T)
            # the short hold before b05: a slow pulse on the quietest end (layer 5's readout)
            if b.remaining > 0.4:
                r5 = hr.readouts[4]
                self.play(ring_pulse(r5, r5, color=DIM, shape="rect", run_time=b.remaining, grow=0.18, width=2),
                          run_time=b.remaining)

    # -------------------------------------------------------------------------
    def beat_05(self):
        s, hr, rib, F = self.strip, self.hr, self.ribbon, self.formula
        with self.beat("b05", gap=0.5) as b:
            # new layout: ridgeline histograms (left) + % saturated vs step (right). The ridges are
            # the gain-5/3 run's own step-0 snapshots (caption: "gain 5/3"), so no visible revert.
            RX0, RW, RH, PITCH, RY0 = -5.55, 4.25, 0.84, 1.1, 1.3
            self.RH = RH
            ridges = VGroup()
            for k in range(5):
                h = Histogram(counts=SNAPS[0][k], x_range=(-1, 1), bins=SNAP_BINS, width=RW, height=RH,
                              sat_x=TANH_SAT, y_max=3.5, x_ticks=[-1, 0, 1] if k == 4 else [], bar_gap=0.16)
                h.shift(np.array([RX0 + RW / 2, RY0 - k * PITCH, 0]) - h.axis_line.get_center())
                ridges.add(h)
            ghosts = VGroup()
            for k, h in enumerate(ridges):
                pts = self.staircase(h, h.heights)
                g = DashedVMobject(VMobject().set_points_as_corners(pts), num_dashes=120, dashed_ratio=0.55)
                g.set_stroke(INK, width=1.8, opacity=0.85)
                ghosts.add(g)
            rlabels = VGroup(*[txt(f"layer {k + 1}", size=SIZE_SMALL, color=ramp(k), weight=MEDIUM)
                               .next_to(ridges[k].axis_line, LEFT, buff=0.25).shift(UP * 0.18) for k in range(5)])
            s0 = sat_at(0)
            rreads = VGroup()
            for k in range(5):
                n = LiveNumber(s0[k], fmt="{:.1f}%", size=SIZE_SMALL, font=SANS, color=sat_color(s0[k]))
                n.next_to(ridges[k].axis_line, RIGHT, buff=0.22).shift(UP * 0.18)
                rreads.add(n)
            satcap = txt("% saturated", size=SIZE_TINY, color=DIM).next_to(rreads[0], UP, buff=0.2)
            satcap.align_to(rreads[0], LEFT)
            self.ridges, self.ghosts, self.rlabels, self.rreads = ridges, ghosts, rlabels, rreads
            # plot (shifted 0.25 left of the old layout: labels stay inside the safe margin)
            ax = make_axes(x_range=(0, 2000, 500), y_range=(0, 30, 10), width=4.1, height=4.0,
                           x_labels=[0, 1000, 2000], y_labels=[0, 10, 20, 30], x_title="training step",
                           y_title="% saturated", grid=True)
            ax.move_to([3.3, -0.55, 0])
            self.ax = ax
            base = VGroup(*[DashedLine(ax.c2p(0, s0[k]), ax.c2p(2000, s0[k]), dash_length=0.07, dashed_ratio=0.5,
                                       stroke_color=ramp(k), stroke_width=1.6, stroke_opacity=0.6) for k in range(5)])
            lines = VGroup(*[VMobject(stroke_color=ramp(k), stroke_width=5 if k == 3 else 3) for k in range(5)])
            for k, ln in enumerate(lines):
                ln.set_points_as_corners([ax.c2p(0, s0[k]), ax.c2p(0.5, s0[k])])
            heads = VGroup(*[Dot(ax.c2p(0, s0[k]), radius=0.06 if k == 3 else 0.045, color=ramp(k)) for k in range(5)])
            llabels = VGroup(*[txt(f"layer {k + 1}", size=SIZE_TINY, color=ramp(k)) for k in range(5)])
            for lab in llabels:  # readable over the dashed baselines
                lab.set_stroke(BG, width=6, background=True)
            self.base, self.lines, self.heads, self.llabels = base, lines, heads, llabels
            caption = txt("no BN · gain 5/3 · lr 0.1 · batch 32", size=SIZE_TINY, color=MUTED)
            caption.next_to(ax, DOWN, buff=0.2).align_to(ax, RIGHT).shift(DOWN * 0.42)
            self.caption = caption
            # strip and friends go (0.5 s), then ridges + empty plot come in (0.8 s)
            gone = [s, self.violins, self.dials, self.gain_label, self.gains, self.strike, rib, hr, self.foot4]
            self.play(*[FadeOut(m) for m in gone], run_time=0.5)
            self.play(FadeIn(ridges, lag_ratio=0.1), FadeIn(rlabels, shift=0.1 * RIGHT, lag_ratio=0.1),
                      FadeIn(rreads, lag_ratio=0.1), FadeIn(satcap), FadeIn(caption),
                      Create(ax), FadeIn(base), FadeIn(heads), run_time=0.8)   # F stays dimmed
            # initialization only sets step zero
            upd = math(r"W_{t+1} = W_{t} - \eta\,\nabla_{W} L", font_size=34,
                       tex_to_color={"W": W_LIGHT, r"\nabla_{W} L": GRAD})
            note = math(G_OVER_ROOT + r"\ \mathrm{only\ fixes}\ t = 0", font_size=34)
            top = VGroup(upd, note).arrange(RIGHT, buff=1.0)
            align_baselines(upd, note)
            top.move_to([0.3, 3.0, 0])
            self.top_row = top
            # only the meaningful link morphs: F's g/sqrt(n_in) slides into the note; the rest of
            # F fades out first, then the update rule writes on and the rest of the note fades in
            src, dst = F.get_part(G_OVER_ROOT), note.get_part(G_OVER_ROOT)
            assert len(src) == len(dst) == 7
            mover, landing = src.copy(), dst.copy()
            src.set_fill(opacity=0)
            dst.set_fill(opacity=0)
            b.wait_until("initialization")
            first = lambda t: smooth(min(1.0, t / 0.4))
            then = lambda t: smooth(float(np.clip((t - 0.35) / 0.65, 0, 1)))
            self.add(mover)
            self.play(FadeOut(F, rate_func=first), Transform(mover, landing),
                      Write(upd, rate_func=then), FadeIn(note, rate_func=then), FadeIn(ghosts), run_time=1.1)
            self.remove(mover)
            dst.set_fill(opacity=1)
            # line labels: only the two the eye follows ride their heads during the sweep (no re-sorting,
            # nothing swaps); layers 2, 3 and 5 are labelled once, at step 2,000
            FOLLOW = (0, 3)
            for k in FOLLOW:
                self.ride_label(k)
            # step counter
            counter = VGroup(txt("step", size=SIZE_LABEL, color=DIM),
                             LiveNumber(2000, fmt=lambda v: f"{int(round(v)):,}", size=SIZE_H2, font=SANS, color=INK,
                                        align="left"))
            counter.arrange(RIGHT, buff=0.18)
            align_baselines(*counter)
            counter.next_to(ax.x_axis, UP, buff=4.25).set_x(ax.x_axis.get_center()[0])
            counter[1].set_value(0)
            self.counter = counter
            tz = focus_box(note.get_part("t = 0"), buff=0.07)
            b.wait_until("step")          # the t = 0 box lands while "step zero" is spoken
            self.play(Create(tz), FadeIn(counter, shift=0.1 * UP), *[FadeIn(llabels[k]) for k in FOLLOW],
                      run_time=0.6)
            # In two thousand training steps: real training, gain 5/3, no BN
            b.wait_until("In")
            T = max(3.2, b.at("doubles") - 0.15 - b.elapsed)
            a_l4 = (b.at("saturation") - b.elapsed) / T
            num = counter[1]

            def sweep_ridges(m, a):
                stp = 2000 * a
                for h, c in zip(ridges, snap_counts_at(stp)):
                    h.set_data(counts=c)

            def sweep_reads(m, a):
                sv = sat_at(2000 * a)
                for k, n in enumerate(rreads):
                    n.set_value(sv[k])
                    n.set_color(INK if (k == 3 and a > a_l4) else sat_color(sv[k]))

            def sweep_plot(m, a):
                stp = 2000 * a
                sv = sat_at(stp)
                mask = DRIFT_STEPS < stp
                for k in range(5):
                    pts = [ax.c2p(x, y) for x, y in zip(DRIFT_STEPS[mask], DRIFT_SAT[mask, k])]
                    pts.append(ax.c2p(max(stp, 0.5), sv[k]))
                    if len(pts) < 2:
                        pts = [ax.c2p(0, sv[k]), ax.c2p(0.5, sv[k])]
                    lines[k].set_points_as_corners(pts)
                    heads[k].move_to(pts[-1])
                    e = 1.0 if (k == 3 or a < a_l4) else max(0.3, 1 - (a - a_l4) / 0.12 * 0.7)
                    lines[k].set_stroke(opacity=e)
                    heads[k].set_opacity(e)
                    if k in FOLLOW:
                        llabels[k].set_fill(opacity=max(e, 0.55))
                for k in FOLLOW:
                    self.ride_label(k)

            followed = VGroup(*[llabels[k] for k in FOLLOW])
            self.play(ComponentAnimation(ridges, sweep_ridges, run_time=T),
                      ComponentAnimation(rreads, sweep_reads, run_time=T),
                      ComponentAnimation(VGroup(lines, heads, followed), sweep_plot, run_time=T),
                      ComponentAnimation(num, lambda m, a: num.set_value(2000 * a), run_time=T),
                      windowed(tz, lambda a: tz.set_stroke(opacity=1 - a), 0, 0.15, T),
                      run_time=T)
            # the other three labels, once, at the right end (pinned solver: layers 1 and 4 stay on their heads)
            s_end = sat_at(2000)
            ys = pinned_label_ys([ax.c2p(0, v)[1] for v in s_end], pinned=FOLLOW, gap=0.24)
            rest_labels = []
            for k in range(5):
                if k in FOLLOW:
                    continue
                lab = llabels[k]
                lab.move_to([heads[k].get_center()[0] + 0.14, ys[k], 0], aligned_edge=LEFT)
                lab.set_fill(opacity=0.55)
                rest_labels.append(lab)
            # saturation in layer four more than doubles
            r4 = rreads[3]
            was = txt(f"from {DRIFT_SAT[0][3]:.1f}%", size=SIZE_TINY, color=DIM).next_to(r4, DOWN, buff=0.1)
            was.align_to(r4, LEFT)
            ratio = DRIFT_SAT[-1][3] / DRIFT_SAT[0][3]
            x2 = pill(f"×{ratio:.1f}", color=INK, size=SIZE_SMALL).next_to(r4, RIGHT, buff=0.18)
            box4 = focus_box(VGroup(ridges[3].bars, ridges[3].axis_line), buff=0.08)
            self.l4marks = VGroup(was, x2, box4)
            self.satcap = satcap
            self.play(FadeIn(was, shift=0.05 * UP), FadeIn(x2, scale=0.7), Create(box4),
                      ring_pulse(heads[3], heads[3], color=INK, run_time=0.8, grow=1.5),
                      *[FadeIn(lab) for lab in rest_labels], run_time=0.7)

    def staircase(self, h: Histogram, heights) -> list:
        pts = [h.x_to_point(h.x0, 0)]
        for i, hv in enumerate(heights):
            pts += [h.x_to_point(h.edges[i], hv), h.x_to_point(h.edges[i + 1], hv)]
        pts.append(h.x_to_point(h.x1, 0))
        return pts

    def ride_label(self, k: int):
        """Line label k sits just right of its line head, at the head's height."""
        hd = self.heads[k].get_center()
        self.llabels[k].move_to([hd[0] + 0.14, hd[1], 0], aligned_edge=LEFT)

    # -------------------------------------------------------------------------
    def beat_06(self):
        ridges, ghosts, rreads = self.ridges, self.ghosts, self.rreads
        with self.beat("b06", gap=0.6) as b:
            plot = VGroup(self.ax, self.base, self.lines, self.heads, self.llabels, self.caption)
            # the layer-4 marks and the step-0 ghosts leave in place first ...
            self.play(FadeOut(self.l4marks), FadeOut(ghosts), run_time=0.3)
            # ... then the ridges slide to the centre and grow taller (the correction gets room)
            left = VGroup(ridges, self.rlabels, rreads, self.satcap)
            shift = np.array([-left.get_center()[0], 0.25, 0])
            GROW = 1.3
            H0 = [h.h for h in ridges]
            st = {"p": 0.0}

            def slide(m, a):
                e = smooth(a)
                left.shift(shift * (e - st["p"]))
                st["p"] = e
                for h, h0 in zip(ridges, H0):
                    h.h = h0 * (1 + (GROW - 1) * e)
                    h._apply(h.heights, h.mu, h.sigma, h.sat)

            cnt_target = self.counter.copy().next_to(left, RIGHT, buff=0.6).align_to(left, UP).shift(DOWN * 0.1)
            gone_early = lambda t: smooth(min(1.0, t / 0.4))      # plot gone before the ridges reach it
            self.play(ComponentAnimation(left, slide, run_time=1.0), FadeOut(plot, rate_func=gone_early),
                      FadeOut(self.top_row, rate_func=gone_early),
                      self.counter.animate.move_to(cnt_target.get_center() + shift), run_time=1.0)
            # the one target shape: tanh of a unit-Gaussian pre-activation, identical on every ridge
            tgt = [h._heights(None, TARGET_P) for h in ridges]
            solid = VGroup(*[VMobject(stroke_color=INK, stroke_width=3).set_points_as_corners(self.staircase(h, t))
                             for h, t in zip(ridges, tgt)])
            overlays = VGroup()
            for h, t in zip(ridges, tgt):
                ov = VGroup(*[VMobject(fill_color=EXCESS_FILL, fill_opacity=1, stroke_color=DANGER, stroke_width=1.4)
                              for _ in range(h.nb)])
                ov.mask = h.heights > t
                draw_excess(h, ov, h.heights, t, ov.mask)
                overlays.add(ov)
            r1 = ridges[0]
            sample = Line(ORIGIN, RIGHT * 0.36, stroke_color=INK, stroke_width=3)
            # the legend says what the target is, with the "illustration" tag right next to the claim
            legend = VGroup(sample, txt("same target at every layer: tanh of a unit Gaussian", size=SIZE_TINY,
                                        color=DIM),
                            txt("(illustration)", size=SIZE_TINY, color=MUTED))
            legend.arrange(RIGHT, buff=0.14)
            align_baselines(legend[1], legend[2])
            legend.move_to([r1.axis_line.get_center()[0], r1.axis_line.get_center()[1] + 1.32, 0])
            # the readouts land on the analytic target, not a measured value: they say so
            ttags = VGroup()
            for k, n in enumerate(rreads):
                land = n.copy().set_value(TARGET_SAT)
                t_ = txt("target", size=SIZE_TINY, color=DIM, slant=ITALIC).next_to(land, RIGHT, buff=0.12)
                align_baselines(t_, y=land.baseline)
                t_.set_opacity(0)
                ttags.add(t_)
            self.ttags = ttags
            b.wait_until("why")
            # why not force the distribution into shape: the target draws on, the excess lights up
            self.play(Create(solid, lag_ratio=0.08), FadeIn(overlays), FadeIn(legend), run_time=0.45)
            self.add(ttags)
            # ... and springs pull every layer onto it, one after another
            b.wait_until("force")
            T = max(2.2, b.at("on", end=False) - b.elapsed)
            s2000 = sat_at(2000)
            anims = []
            nlag = 0.45
            d_ = 1 / (1 + 4 * nlag)
            all_springs = VGroup()
            HOOK = 0.35
            for k in range(5):
                h, ov = ridges[k], overlays[k]
                h0 = h.heights.copy()
                h1 = tgt[k]
                unit = h.h / h.y_max                         # scene units per density unit
                diff = (h0 - h1) * unit
                chosen = []
                for i in np.argsort(-np.abs(diff)):
                    if abs(diff[i]) < 0.25:
                        break
                    if all(abs(int(i) - j) > 1 for j in chosen):
                        chosen.append(int(i))
                springs = VGroup(*[VMobject(stroke_color=INK, stroke_width=3) for _ in chosen])
                for sp in springs:
                    sp.set_stroke(BG, width=7, background=True)
                all_springs.add(springs)
                t0 = k * nlag * d_

                def f(a, h=h, h0=h0, h1=h1, ov=ov, sp=springs, ch=chosen, diff=diff):
                    # 0-HOOK: the springs reach down from each bar top to the target; then the bars snap
                    hook = smooth(min(1.0, a / HOOK))
                    u = float(np.clip((a - HOOK) / (1 - HOOK), 0, 1))
                    e = spring_ease(u) if u > 0 else 0.0
                    hts = np.maximum(h0 + (h1 - h0) * e, 0)
                    h._apply(hts, h.mu, h.sigma, h.sat)
                    draw_excess(h, ov, hts, h1, ov.mask)
                    op = float(np.clip((1 - u) / 0.35, 0, 1)) if a > 0 else 0.0
                    for s_, bi in zip(sp, ch):
                        xc = h.centers[bi]
                        pg = h.x_to_point(xc, h1[bi])
                        pc = h.x_to_point(xc, max(hts[bi], 1e-6))
                        pe = pc + (pg - pc) * hook
                        L = abs(pe[1] - pc[1])
                        L0 = abs(diff[bi])
                        # a spring is drawn only while it is long: it fades as it shortens (never a blob)
                        o = op * float(np.clip((L / L0 - 0.2) / 0.3, 0, 1))
                        if o > 0:
                            coils = int(np.clip(L / 0.12, 2, 6))
                            w = 0.1 * float(np.clip(L / 0.3, 0.5, 1))
                            s_.set_points_as_corners(zigzag(pc, pe, n=coils, w=w))
                            s_.set_stroke(INK, width=3, opacity=o).set_stroke(BG, width=7, opacity=o, background=True)
                        else:
                            s_.set_points_as_corners([pg, pg + RIGHT * 1e-3])
                            s_.set_stroke(opacity=0).set_stroke(opacity=0, background=True)

                f(0.0)
                anims.append(ComponentAnimation(h, lambda m, a, f=f, t0=t0: f(float(np.clip((a - t0) / d_, 0, 1))),
                                                run_time=T))
                anims.append(ring_pulse(solid[k], solid[k], color=INK, shape="rect", run_time=T, grow=0.06,
                                        t0=t0 + 0.6 * d_, t1=t0 + d_))
                # the % readout drops to the target's 3.6 %, with a pulse
                n = rreads[k]
                sc = {"s": 1.0}

                def g(a, n=n, v0=s2000[k], sc=sc):
                    v = v0 + (TARGET_SAT - v0) * a
                    n.set_value(v)
                    s_new = 1 + 0.3 * np.sin(PI * a)
                    n.scale(s_new / sc["s"], about_edge=LEFT)
                    sc["s"] = s_new
                    n.set_color(DANGER if v >= 20 else interpolate_color(ManimColor(INK), ManimColor(DIM), a))

                anims.append(windowed(n, g, t0 + HOOK * d_, t0 + d_, T))
                anims.append(windowed(ttags[k], lambda a, t_=ttags[k]: t_.set_opacity(a), t0 + 0.8 * d_, t0 + d_, T))
            self.add(all_springs)                            # on top of bars, excess and target
            self.play(*anims, run_time=T)
            self.remove(overlays)
            # ... on every step
            num = self.counter[1]
            b.wait_until("every", nth=2)
            for i in range(3):
                self.play(ComponentAnimation(num, lambda m, a, i=i: num.set_value(2001 + i) if a > 0.05 else None,
                                             run_time=0.22),
                          *[ring_pulse(solid[k], solid[k], color=INK, shape="rect", run_time=0.22, grow=0.04)
                            for k in range(5)], run_time=0.22)
            rest = max(0.5, b.remaining + 0.45)
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=min(0.9, rest))
