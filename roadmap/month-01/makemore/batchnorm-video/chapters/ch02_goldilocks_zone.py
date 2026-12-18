"""Chapter 2: The Goldilocks zone.

A distribution of pre-activations rides the tanh curve. Too narrow and tanh is
almost linear (depth wasted); too wide and values pile up in the flat tails where
the slope 1 - tanh^2 is ~0, so gradients die. The sweet spot is a spread around 1.

Render (from VD):
    uv run manim render -qm --media_dir media/ch02 chapters/ch02_goldilocks_zone.py Ch02GoldilocksZone

Data: tanh_saturation_table.json (threshold, table rows, mean local gradient) and
init_stats.json (no-BN gain-3 layer-1 saturation). The input/output histograms are
exact analytic bin probabilities of N(0, std^2) and tanh of it, each drawn on one
fixed mass scale for the whole chapter (overflow marked by chevrons); the riding dots are
the storyboard's 2,000 seeded N(0, 1) samples (default_rng(0)) rescaled to the
current std. The one-neuron picture in b06 is tagged 'illustration'.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *
from decimal import Decimal, ROUND_HALF_UP

# =============================================================================
# Real numbers
# =============================================================================
TAB = load_precomputed("tanh_saturation_table")
INIT = load_precomputed("init_stats")
SAT_X = float(TAB["saturation_threshold_x"])            # 2.0923: |x| beyond this -> |tanh| > 0.97
GRAD_AT_SAT = float(TAB["local_grad_at_threshold"])     # 0.0591
ROWS = {float(r["preact_std"]): r for r in TAB["rows"]}
TABLE_STDS = [0.5, 1.0, 1.67, 3.0, 5.5]                  # storyboard: skip the 1.6667 row
PREFILLED = {0.5, 1.67}
GAIN3_L1_SAT = float(INIT["configs"]["nobn_tanh_gain3"]["batches"]["1024"]["layers"][0]["act"]["sat_pct"])


def half_up(v: float, nd: int) -> str:
    return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def sat_pct(s: float) -> float:
    """Analytic % of N(0, s^2) beyond +-SAT_X (the JSON's pct_saturated is this erf)."""
    return 100.0 * (1.0 - math.erf(SAT_X / (s * math.sqrt(2.0))))


def within_pct(s: float) -> float:
    return 100.0 * math.erf(2.0 / (s * math.sqrt(2.0)))


for _s in TABLE_STDS:  # the analytic values used for display must agree with the JSON
    assert abs(sat_pct(_s) - ROWS[_s]["pct_saturated"]) < 0.02 * max(1.0, ROWS[_s]["pct_saturated"]), _s
    assert abs(within_pct(_s) - ROWS[_s]["pct_within_pm2"]) < 0.02, _s


def fmt_pct(v: float) -> str:
    if v >= 99.95:
        return f"{v:.2f}%"
    if v < 0.05:
        return f"{v:.3f}%"
    return f"{half_up(v, 1)}%"


def std_label(s: float) -> str:
    return f"{s:g}"


# =============================================================================
# Layout
# =============================================================================
X_MAX = 6.0
RAIL_W, RAIL_H = 7.6, 2.7
RAIL_O = np.array([-2.7, 1.72, 0.0])        # screen point of (x=0, y=0) on the rail
IN_H = 0.75                                 # input histogram height
IN_Y = -0.62                                # input histogram axis line y
OUT_W = 1.1
RIGHT_X = 3.85                              # left edge of the readouts (right of the input label)
VERDICT_C = np.array([4.95, 2.55, 0.0])
D_O = np.array([-2.7, -3.12, 0.0])          # derivative plot origin
D_H = 1.35
EQ_X = 1.55                                 # left edge of the b04 equations
DY = 0.75                                   # the rail sits this much lower in b01-b03 and b07

Z_CTL, Z_BAND, Z_ZONE, Z_GLOW, Z_AX, Z_CURVE, Z_HIST, Z_STREAM, Z_PROBE = -100, -6, -5, -4, -3, -2, 0, 5, 6

IN_BINS, OUT_BINS = 96, 60
IN_EDGES = np.linspace(-X_MAX, X_MAX, IN_BINS + 1)
OUT_EDGES = np.linspace(-1.0, 1.0, OUT_BINS + 1)
_erf = np.vectorize(math.erf)


def Phi(z):
    return 0.5 * (1.0 + _erf(np.asarray(z, float) / np.sqrt(2.0)))


# One fixed mass scale per histogram, shared by every beat (no per-state rescaling),
# so bar length = share of samples in that bin and states compare honestly:
#   output: a full-length bar (OUT_W) holds 5% of the samples (std 0.3 peaks at 0.89,
#           std 1 is a low bowl ~0.3-0.5, std 5.5's end bins hold 35% and clip);
#   input:  a full-height bar (IN_H) holds 6% (std 1 peaks at 0.83, std 5.5 is a low
#           strip at 0.15, std 0.3's centre clips).
# Bars above full scale are drawn at full scale with a DANGER overflow chevron.
OUT_P = 0.05
IN_P = 0.06
RAW_CAP = 1.5      # stored "raw" heights are capped here (only full/overflow matters above 1)


def in_mass(s: float) -> np.ndarray:
    """Exact bin probabilities of N(0, s^2) on the visible range, / IN_P."""
    return np.diff(Phi(IN_EDGES / s)) / IN_P


def out_mass(s: float) -> np.ndarray:
    """Exact bin probabilities of tanh(N(0, s^2)), / OUT_P."""
    z = np.arctanh(np.clip(OUT_EDGES, -1 + 1e-15, 1 - 1e-15)) / s
    z[0], z[-1] = -np.inf, np.inf
    return np.diff(Phi(z)) / OUT_P


def beyond_pct(s: float) -> float:
    """% of N(0, s^2) beyond +X_MAX (one side): mass off the drawn input axis."""
    return 100.0 * (1.0 - float(Phi(X_MAX / max(s, 1e-6))))


def set_bars(h: "Histogram", raw) -> None:
    """Draw mass-scaled heights: clipped at full scale; h.raw keeps the (capped) value."""
    h.raw = np.minimum(np.asarray(raw, float), RAW_CAP)
    h._apply(np.minimum(h.raw, 1.0), h.mu, h.sigma, h.sat)


def settle(a: float) -> float:
    """0 -> 1 with a small damped overshoot (a distribution settling)."""
    return 1.0 - np.exp(-6.0 * a) * np.cos(3.0 * PI * a) * (1.0 - a)


def delayed(t0: float, t1: float = 1.0, f=smooth):
    return lambda a: f(float(np.clip((a - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)))


# =============================================================================
# Rail state: one controller drives both histograms + the spread bracket
# =============================================================================
def chevron(direction, size: float = 0.075, width: float = 3.0, color=DANGER) -> VMobject:
    """Open chevron with its tip at the origin, pointing along `direction` (overflow mark)."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    p = np.array([-d[1], d[0], 0.0])
    m = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=0.0, fill_opacity=0.0)
    m.set_points_as_corners([-d * size + p * size, ORIGIN, -d * size - p * size])
    m.joint_type = LineJointType.MITER
    return m


class OverflowMarks(VGroup):
    """Honest-scale furniture, positioned every frame from the live histograms:
    a chevron past each clipped output end bar, a chevron over a clipped input
    centre, and '14% beyond' tags under each end of the input axis (the mass of
    N(0, std^2) that lies off the drawn +-6 range)."""

    def __init__(self, in_hist, out_hist):
        super().__init__()
        self.in_hist, self.out_hist = in_hist, out_hist
        self.out_chev = VGroup(chevron(RIGHT), chevron(RIGHT))          # top (+1) bar, bottom (-1) bar
        self.in_chev = chevron(UP)
        self.edge_chev = VGroup(chevron(LEFT, size=0.07), chevron(RIGHT, size=0.07))
        self.nums, self.words, self.tags = [], [], VGroup()
        for side in (-1, 1):
            n = LiveNumber(14.0, fmt="{:.0f}%", size=SIZE_TINY, color=DANGER, font=SANS,
                           align="left" if side < 0 else "right")
            w = txt("beyond", size=SIZE_TINY, color=DANGER)
            self.nums.append(n)
            self.words.append(w)
            self.tags.add(VGroup(n, w))
        self.add(self.out_chev, self.in_chev, self.edge_chev, self.tags)
        self.set_z_index(Z_HIST + 1)

    def update_marks(self, s: float, fin: float):
        ih, oh = self.in_hist, self.out_hist
        # output: chevron just past each end bar while it is over full scale
        for chev, i in ((self.out_chev[0], -1), (self.out_chev[1], 0)):
            raw = float(getattr(oh, "raw", np.zeros(oh.nb))[i])
            chev.move_to(oh.x_to_point(float(oh.centers[i]), 1.0) + RIGHT * 0.085)
            chev.set_stroke(opacity=float(np.clip((raw - 1.0) / 0.15, 0, 1)))
        # input: chevron over the clipped centre (narrow distribution)
        raw_in = getattr(ih, "raw", np.zeros(ih.nb))
        self.in_chev.move_to(ih.x_to_point(0.0, 1.0) + UP * 0.1)
        self.in_chev.set_stroke(opacity=float(np.clip((raw_in.max() - 1.0) / 0.15, 0, 1)))
        # mass beyond the drawn axis, per side
        b = beyond_pct(s)
        op = float(np.clip((b - 0.5) / 1.0, 0, 1)) * float(np.clip(fin, 0, 1))
        a0, a1 = ih.axis_line.get_start(), ih.axis_line.get_end()
        self.edge_chev[0].move_to(a0 + LEFT * 0.09)
        self.edge_chev[1].move_to(a1 + RIGHT * 0.09)
        base = a0[1] - 0.48          # below the spread bracket (which sits 0.17 under the axis)
        for k, (n, w) in enumerate(zip(self.nums, self.words)):
            n.set_value(round(b))
            if k == 0:   # left: "14% beyond", left edge on the axis start
                n.move_to(np.array([a0[0], base, 0]), aligned_edge=LEFT)
                w.next_to(n, RIGHT, buff=0.08)
            else:        # right: "14% beyond", right edge on the axis end
                w.move_to(np.array([a1[0], base, 0]), aligned_edge=RIGHT)
                n.move_to(w.get_left() + LEFT * 0.08, aligned_edge=RIGHT)
            n.align_baseline(base)
            align_baselines(n, w)
            n.set_fill(opacity=op)
            w.set_fill(opacity=op)
        self.edge_chev.set_stroke(opacity=op)


class RailState:
    def __init__(self, rail, in_hist, out_hist, bracket):
        self.rail, self.in_hist, self.out_hist, self.bracket = rail, in_hist, out_hist, bracket
        self.std = ValueTracker(1.0)
        self.fin = ValueTracker(0.0)     # input bars grow 0 -> 1
        self.fout = ValueTracker(0.0)    # output bars grow 0 -> 1
        self.mode = "gauss"              # "frozen": histograms are animated by hand
        self._key = None
        self._bkey = None
        self.marks = OverflowMarks(in_hist, out_hist)

    def apply(self):
        s = max(float(self.std.get_value()), 0.05)
        if self.mode == "gauss":
            key = (round(s, 6), round(self.fin.get_value(), 5), round(self.fout.get_value(), 5))
            if key != self._key:
                self._key = key
                set_bars(self.in_hist, in_mass(s) * self.fin.get_value())
                set_bars(self.out_hist, out_mass(s) * self.fout.get_value())
        self.marks.update_marks(s, self.fin.get_value())
        if round(s, 6) != self._bkey:
            self._bkey = round(s, 6)
            line, tl, tr = self.bracket
            y = DOWN * 0.17
            a = self.in_hist.x_to_point(-min(s, X_MAX)) + y
            b = self.in_hist.x_to_point(min(s, X_MAX)) + y
            line.set_points_as_corners([a, b])
            tl.set_points_as_corners([a + UP * 0.07, a + DOWN * 0.07])
            tr.set_points_as_corners([b + UP * 0.07, b + DOWN * 0.07])


def fade_live(mob: Mobject, show: bool = True, **kw) -> Animation:
    """Opacity fade for mobjects whose glyph count changes while fading (LiveNumber):
    FadeIn/FadeOut zip point families and fail when a digit appears or disappears."""
    if show:
        mob.set_opacity(0)
    return UpdateFromAlphaFunc(mob, lambda m, a: m.set_opacity(a if show else 1 - a), **kw)


def hist_to(h: Histogram, target: np.ndarray, **kw) -> Animation:
    """Morph a mass-scaled histogram to new (raw, unclipped) bar heights. The capped raw
    values are interpolated, so an over-scale bar loses its chevron before it shrinks."""
    h0 = np.asarray(getattr(h, "raw", h.heights), float).copy()
    target = np.minimum(np.asarray(target, float), RAW_CAP)

    def upd(m, a):
        set_bars(h, h0 + (target - h0) * a)

    kw.setdefault("rate_func", smooth)
    return ComponentAnimation(h, upd, **kw)


# =============================================================================
# Particle stream: dots ride the rail forward (ACT -> DANGER in the tails) or
# carry gradient backward (GRAD, opacity = local slope 1 - tanh^2).
# State is a function of an accumulated clock, so frames are deterministic.
#
# No dot ever travels horizontally across the plot: the DANGER bands mean "x is in
# this range", so a dot inside a band must be a saturated pre-activation. Forward
# dots land on the curve and fade there; a matching dot then appears at the output
# histogram. Backward dots leave the output, reappear on the curve, and are scaled
# by the local slope right there (fizzling in the tails); survivors descend.
# =============================================================================
LIFE = {"fwd": 1.0, "bwd": 1.54, "bwd_die": 0.8, "nrn": 0.85}
FIZZLE_S = GRAD_AT_SAT   # 0.059 = slope at |tanh| = 0.97: gradient dots die exactly inside the bands
N_SPARKS = 3
_GRAD_C, _DANGER_C = ManimColor(GRAD), ManimColor(DANGER)


def _dies(x: float) -> bool:
    return 1.0 - np.tanh(x) ** 2 < FIZZLE_S


class Stream(VGroup):
    """Particle pool. Each particle owns one or more dots; a per-dot state is
    (pos, fill colour, fill opacity, radius[, ring opacity[, ring colour[, ring width]]]),
    where the ring is the dot's stroke (BG outline by default, DANGER for a pop)."""

    def __init__(self, geo, n: int = 180, radius: float = 0.046):
        super().__init__()
        self.geo, self.r = geo, radius
        self.dots = [Dot(radius=radius, fill_opacity=0.0, stroke_width=0) for _ in range(n)]
        self.add(*self.dots)
        self.clock = 0.0
        self.gain = 1.0                  # global opacity multiplier (driven by the closing fade)
        self.parts: list = []
        self.free = list(range(n))[::-1]
        self.emitters: dict = {}
        self.set_z_index(Z_STREAM)
        self.add_updater(lambda m, dt: m.tick(dt))

    def start(self, kind: str, rate: float, source: Callable[[], float | None], key: str | None = None):
        self.emitters[key or kind] = dict(kind=kind, rate=float(rate), t0=self.clock, n=0, source=source)

    def stop(self, key: str):
        self.emitters.pop(key, None)

    def stop_all(self):
        self.emitters.clear()

    @staticmethod
    def _ndots(kind: str, x: float) -> int:
        if kind == "fwd":
            return 2                                     # curve dot + output dot
        if kind == "bwd" and _dies(x):
            return 2 + N_SPARKS                          # gradient dot + pop ring + sparks
        return 1

    @staticmethod
    def _life(kind: str, x: float) -> float:
        return LIFE["bwd_die"] if kind == "bwd" and _dies(x) else LIFE[kind]

    def tick(self, dt: float):
        self.clock += dt
        for e in self.emitters.values():
            guard = 0
            while guard < 400:
                guard += 1
                ts = e["t0"] + e["n"] / e["rate"]
                if ts > self.clock:
                    break
                e["n"] += 1
                x = e["source"]()
                if x is None:
                    continue
                k = self._ndots(e["kind"], x)
                if len(self.free) < k:
                    continue
                self.parts.append([ts, float(x), e["kind"], [self.free.pop() for _ in range(k)]])
        alive = []
        for p in self.parts:
            age = self.clock - p[0]
            if age >= self._life(p[2], p[1]):
                for i in p[3]:
                    self.dots[i].set_fill(opacity=0.0).set_stroke(opacity=0.0)
                    self.free.append(i)
                continue
            states = getattr(self, "_" + p[2])(p[1], age)
            for i, st in zip(p[3], states):
                pos, col, op, rad = st[:4]
                ring = st[4] if len(st) > 4 else 0.0
                ring_col = st[5] if len(st) > 5 else BG
                ring_w = st[6] if len(st) > 6 else 2.2
                d = self.dots[i]
                d.width = 2 * max(rad, 0.004)
                d.move_to(pos)
                d.set_fill(col, opacity=float(np.clip(op, 0, 1)) * self.gain)
                d.set_stroke(ring_col, width=ring_w, opacity=float(np.clip(ring, 0, 1)) * self.gain)
            alive.append(p)
        self.parts = alive

    # forward: rise from the input axis to the curve and fade there (DANGER pulse if
    # saturated); a matching dot appears at the output histogram 0.15 s later
    def _fwd(self, x, age):
        g = self.geo
        T1, TF, TD, TO = 0.45, 0.25, 0.15, 0.40
        p0, p1, p2 = g.in_pt(x), g.curve_pt(x), g.out_pt(np.tanh(x))
        sat = abs(x) > SAT_X
        col = DANGER if sat else ACT
        r = self.r
        if age < T1:
            q = smooth(age / T1)
            a = (p0 + (p1 - p0) * q, ACT, min(1.0, age / 0.08), r)
        else:
            k = min(1.0, (age - T1) / TF)
            bump = np.exp(-((age - T1) / 0.07) ** 2) if sat else 0.0
            a = (p1, col, 1.0 - smooth(k), r * (1 + 0.7 * bump))
        tb = age - (T1 + TD)
        if tb < 0:
            b = (p2, col, 0.0, r)
        else:
            q = min(1.0, tb / TO)
            op = min(1.0, tb / 0.08) * (1.0 - smooth(float(np.clip((q - 0.35) / 0.65, 0, 1))))
            # in the gap between the plot and the output axis, drifting into the histogram
            b = (p2 + LEFT * 0.16 + RIGHT * 0.2 * smooth(q), col, 0.9 * op, r * 0.9)
        return a, b

    # backward: leaves the output, reappears on the curve at full strength, and is
    # multiplied there by the local slope s = 1 - tanh^2. In the tails (s < FIZZLE_S)
    # it pops: shrinks, turns DANGER, a ring bursts and sparks fly, nothing descends.
    # Survivors dim to opacity s and descend to the input with a BG outline.
    def _bwd(self, x, age):
        g = self.geo
        TA, TB = 0.26, 0.30                    # output leg; appears on the curve
        TH, TS, TD, TE = 0.44, 0.66, 1.34, 1.54  # survivors: hold, scale, descend, fade
        KH, KD, KP = 0.37, 0.55, 0.75            # dying: hold until, collapse until, pop until
        po, p1, p2 = g.out_pt(np.tanh(x)), g.curve_pt(x), g.in_top(x)
        s = float(1.0 - np.tanh(x) ** 2)
        r0 = self.r * 1.15
        rr = r0 * (0.45 + 0.55 * s)
        ring = 0.3 + 0.7 * s           # GRAD outline: a weak survivor stays a visible dot, not a hole
        if age < TA:
            q = age / TA
            op = min(1.0, age / 0.06) * (1.0 - smooth(float(np.clip((q - 0.5) / 0.5, 0, 1))))
            main = (po + RIGHT * 0.28 + LEFT * 0.34 * smooth(q), GRAD, op, r0)
        elif age < TB:
            main = (p1, GRAD, 0.0, r0)
        elif not _dies(x):
            if age < TH:
                main = (p1, GRAD, min(1.0, (age - TB) / 0.05), r0)
            elif age < TS:
                k = smooth((age - TH) / (TS - TH))
                main = (p1, GRAD, 1.0 + (s - 1.0) * k, r0 + (rr - r0) * k, ring * k, GRAD, 1.6)
            elif age < TD:
                q = smooth((age - TS) / (TD - TS))
                main = (p1 + (p2 - p1) * q, GRAD, s, rr, ring, GRAD, 1.6)
            else:
                q = (age - TD) / (TE - TD)
                main = (p2, GRAD, s * (1 - q), rr, ring * (1 - q), GRAD, 1.6)
            return (main,)
        # ---- dies in the tail
        if age < KH:
            main = (p1, GRAD, min(1.0, (age - TB) / 0.04), r0)
        elif age < KD:
            k = smooth((age - KH) / (KD - KH))
            main = (p1, interpolate_color(_GRAD_C, _DANGER_C, min(1.0, 2 * k)), 1.0 - k, r0 * (1 - 0.75 * k))
        else:
            main = (p1, DANGER, 0.0, r0 * 0.25)
        t = age - KH
        if 0 <= t < KP - KH:
            q = t / (KP - KH)
            pop = (p1, DANGER, 0.0, r0 * (1.0 + 2.4 * (1 - (1 - q) ** 2)), min(1.0, 1.1 * (1 - q) ** 0.7),
                   DANGER, 3.4)
        else:
            pop = (p1, DANGER, 0.0, r0, 0.0, DANGER, 3.4)
        sparks = []
        ang0 = (x * 7.31) % TAU
        for j in range(N_SPARKS):
            if t < 0 or t >= KP - KH:
                sparks.append((p1, DANGER, 0.0, r0 * 0.5))
                continue
            q = t / (KP - KH)
            v = np.array([np.cos(ang0 + j * TAU / N_SPARKS), np.sin(ang0 + j * TAU / N_SPARKS), 0.0])
            sparks.append((p1 + v * 0.32 * (1 - (1 - q) ** 2), DANGER, 1.0 - q ** 2, r0 * 0.6 * (1 - 0.5 * q)))
        return (main, pop, *sparks)

    # neuron picture: gradient travels back along the output wire and dies in the neuron
    def _nrn(self, x, age):
        g = self.geo
        T1, T2 = 0.55, 0.85
        p0, p1 = g.nrn_a, g.nrn_b
        s = 1.0 - np.tanh(x) ** 2
        if age < T1:
            q = smooth(age / T1)
            return ((p0 + (p1 - p0) * q, GRAD, min(1.0, age / 0.08), self.r * 1.2),)
        k = smooth((age - T1) / (T2 - T1))
        return ((p1 + LEFT * 0.12 * k, GRAD, 1.0 + (s - 1.0) * k, self.r * 1.2 * (1 - 0.6 * k)),)


class Geo:
    def __init__(self, rail, in_hist, out_hist):
        self.rail, self.in_hist, self.out_hist = rail, in_hist, out_hist
        self.nrn_a = ORIGIN
        self.nrn_b = ORIGIN

    def in_pt(self, x):
        return self.in_hist.x_to_point(float(np.clip(x, -5.95, 5.95))) + UP * 0.03

    def in_top(self, x):
        """Just above the input bar under x (where surviving gradient dots come to rest)."""
        h = self.in_hist
        xc = float(np.clip(x, -5.95, 5.95))
        i = int(np.clip((xc - h.x0) / (h.x1 - h.x0) * h.nb, 0, h.nb - 1))
        return h.x_to_point(xc, float(min(h.heights[i], 1.0))) + UP * 0.08

    def curve_pt(self, x):
        return self.rail.point_on_curve(float(np.clip(x, -5.95, 5.95)))

    def out_pt(self, y):
        return self.out_hist.x_to_point(float(np.clip(y, -0.995, 0.995))) + RIGHT * 0.06


# =============================================================================
# Small builders
# =============================================================================
def verdict(text: str, kind: str, center=VERDICT_C) -> VGroup:
    col = {"cold": DIM, "hot": DANGER, "right": INK}[kind]
    t = txt(text, size=SIZE_BODY, color=col, weight=SEMIBOLD)
    w, h = t.width + 0.62, t.height + 0.4
    fill = RoundedRectangle(width=w, height=h, corner_radius=0.2, stroke_width=0,
                            fill_color={"cold": INK, "hot": DANGER, "right": INK}[kind],
                            fill_opacity={"cold": 0.07, "hot": 0.14, "right": 0.08}[kind])
    edge = RoundedRectangle(width=w, height=h, corner_radius=0.2, stroke_color=col, stroke_width=2.5,
                            fill_opacity=0)
    if kind == "cold":
        edge = DashedVMobject(edge, num_dashes=34, dashed_ratio=0.55)
    g = VGroup(fill, edge, t.move_to(fill))
    return g.move_to(center)


def chip(head: str, body: str, t2c: dict, dot_color) -> VGroup:
    """Real-data chip: a DIM context line over the INK fact, with a colour dot."""
    h = txt(head, size=SIZE_TINY, color=DIM)
    t = txt(body, size=SIZE_SMALL, color=INK, t2c=t2c)
    lines = VGroup(h, t).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
    d = Dot(radius=0.06, color=dot_color).next_to(t, LEFT, buff=0.18)
    d.set_y(t.get_center()[1])
    row = VGroup(d, lines)
    bg = panel(row, buff=0.17)
    return VGroup(bg, row)


class SansReadout(VGroup):
    """'label = value' in the sans face, so it matches the other live numbers here."""

    def __init__(self, label: str, value: float, fmt: str, color, size: float):
        super().__init__()
        self.label = txt(label, size=size, color=color)
        self.number = LiveNumber(value, fmt=fmt, size=size, color=color, font=SANS)
        self.number.next_to(self.label, RIGHT, buff=0.16)
        align_baselines(self.label, self.number)
        self.add(self.label, self.number)

    @property
    def baseline(self) -> float:
        return text_baseline(self.label)

    def align_baseline(self, y: float):
        return self.shift(UP * (y - self.baseline))

    def track(self, getter):
        self.number.track(getter)
        return self


def lin_block(i: int) -> VGroup:
    box = RoundedRectangle(width=0.74, height=0.92, corner_radius=0.1, stroke_color=WEIGHT, stroke_width=2.5,
                           fill_color=PANEL, fill_opacity=1)
    # straight diagonal: tanh in its linear regime (these layers are "nearly linear")
    glyph = Line(LEFT * 0.22 + DOWN * 0.15, RIGHT * 0.22 + UP * 0.15, color=INK, stroke_width=3)
    glyph.move_to(box.get_center() + UP * 0.16)
    lab = math(f"W_{i}" if i else "W", font_size=26, color=WEIGHT).move_to(box.get_center() + DOWN * 0.22)
    return VGroup(box, glyph, lab)


# =============================================================================
# Scene
# =============================================================================
class Ch02GoldilocksZone(NarratedScene):
    chapter = "ch02"

    def construct(self):
        ctl = Mobject().set_z_index(Z_CTL)
        self.add(ctl)
        self.build()
        ctl.add_updater(lambda m, dt: self.state.apply())
        self.state.apply()

        self.title_card(hold=0.5)
        self.beat01()
        self.beat02()
        self.beat03()
        self.beat04()
        self.beat05()
        self.beat06()
        self.beat07()

    # ------------------------------------------------------------------ build
    def build(self):
        rail = TanhPlot(x_max=X_MAX, width=RAIL_W, height=RAIL_H)
        rail.shift(RAIL_O - rail.c2p(0, 0))
        self.rail = rail
        ax = rail.ax
        self.xu = RAIL_W / (2 * X_MAX)               # screen units per x unit
        self.yu = RAIL_H / 2.3                       # screen units per y unit
        # one notation for 'saturated' everywhere in this chapter: |tanh(x)| > 0.97
        zl = txt("saturated: |tanh(x)| > 0.97", size=SIZE_TINY, color=DANGER)
        zl.next_to(ax.c2p(X_MAX, 1.15), UP, buff=0.12).align_to(rail.zones[1], RIGHT)
        rail.remove(rail.zone_label)
        rail.zone_label = zl
        rail.add(zl)
        for m, z in ((rail.zones, Z_ZONE), (rail.thresh_lines, Z_AX), (rail.guides, Z_AX), (ax, Z_AX),
                     (rail.curve, Z_CURVE), (rail.curve_label, Z_CURVE), (rail.zone_label, Z_CURVE)):
            m.set_z_index(z)
        rail.curve_label.move_to(rail.c2p(0.16, -0.62), aligned_edge=LEFT)   # clear of the band edge
        # the -2 / 2 tick labels sit on the dashed thresholds at +-2.09: break each dashed
        # line around its label (a BG plate would cut a dark notch into the band).
        # ax.tick_labels: x labels -6 -4 -2 2 4 6, then the y labels.
        gapped = VGroup()
        for sx, lab in ((-SAT_X, ax.tick_labels[2]), (SAT_X, ax.tick_labels[3])):
            xs = rail.c2p(sx, 0)[0]
            lo, hi = lab.get_bottom()[1] - 0.05, lab.get_top()[1] + 0.05
            kw = dict(color=DANGER, stroke_width=1.5, stroke_opacity=0.8, dash_length=0.07)
            gapped.add(VGroup(DashedLine(rail.c2p(sx, -1.15), np.array([xs, lo, 0]), **kw),
                              DashedLine(np.array([xs, hi, 0]), rail.c2p(sx, 1.15), **kw)))
        rail.thresh_lines = gapped.set_z_index(Z_AX)
        rail.zones.set_fill(opacity=0)
        rail.thresh_lines.set_stroke(opacity=0)
        rail.zone_label.set_opacity(0.8)
        self.add(rail.zones, rail.thresh_lines)

        # input (pre-activation) histogram under the axis; output histogram on the right
        in_hist = Histogram(None, x_range=(-X_MAX, X_MAX), bins=IN_BINS, width=RAIL_W, height=IN_H, color=ACT,
                            sat_x=SAT_X, x_ticks=[], bar_gap=0.14, clip=False, y_max=1.0)
        in_hist.shift(np.array([ax.c2p(-X_MAX, 0)[0], IN_Y, 0]) - in_hist.axis_line.get_start())
        out_len = rail.c2p(0, 1)[1] - rail.c2p(0, -1)[1]
        out_hist = Histogram(None, x_range=(-1, 1), bins=OUT_BINS, width=out_len, height=OUT_W, color=ACT,
                             sat_x=TANH_SAT, x_ticks=[], vertical=True, bar_gap=0.14, y_max=1.0)
        out_hist.shift(rail.c2p(X_MAX, -1) + RIGHT * 0.4 - out_hist.axis_line.get_start())
        in_hist.set_z_index(Z_HIST)
        out_hist.set_z_index(Z_HIST)
        rail.in_hist, rail.out_hist = in_hist, out_hist
        self.in_hist, self.out_hist = in_hist, out_hist

        bracket = VGroup(Line(LEFT, RIGHT, color=ACT, stroke_width=3),
                         Line(UP, DOWN, color=ACT, stroke_width=3), Line(UP, DOWN, color=ACT, stroke_width=3))
        self.bracket = bracket
        self.state = RailState(rail, in_hist, out_hist, bracket)
        self.add(self.state.marks)      # positioned + faded every frame by the controller

        # labels for the two distributions
        lab_in = VGroup(txt("input", size=SIZE_SMALL, color=DIM),
                        txt("(pre-activation)", size=SIZE_TINY, color=DIM)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        lab_in.move_to(np.array([rail.c2p(X_MAX, 0)[0] + 0.4, IN_Y + 0.36, 0]), aligned_edge=LEFT)
        self.lab_in = lab_in
        oc = out_hist.axis_line.get_center()
        self.lab_out = txt("output", size=SIZE_SMALL, color=DIM)
        self.lab_out.move_to(np.array([oc[0] + OUT_W / 2, 0, 0]))
        align_baselines(self.lab_out, y=text_baseline(rail.zone_label))

        # readouts
        self.std_ro = SansReadout("std =", 1.0, fmt="{:.2f}", color=ACT, size=32)
        self.std_ro.move_to(np.array([RIGHT_X, 0, 0]), aligned_edge=LEFT).align_baseline(IN_Y + 0.12)
        self.std_ro.track(self.state.std)

        # Goldilocks band (b07) and curve glow, pre-added under everything
        x0, x1 = rail.c2p(-2, 0)[0], rail.c2p(2, 0)[0]
        y_top = rail.c2p(0, -1.15)[1] - 0.02
        y_bot = IN_Y - 0.32
        self.gold_band = RoundedRectangle(width=x1 - x0, height=y_top - y_bot, corner_radius=0.12, stroke_width=0,
                                          fill_color=INK, fill_opacity=0).move_to(np.array([(x0 + x1) / 2, (y_top + y_bot) / 2, 0]))
        self.gold_band.set_z_index(Z_BAND)
        self.glow = ax.plot(np.tanh, x_range=[-2, 2, 0.02], color=ACT, stroke_width=16)
        self.glow.set_stroke(opacity=0).set_z_index(Z_GLOW)
        self.add(self.gold_band, self.glow)

        # everything that belongs to the rail moves together (slide_rail); built in the
        # upper position used by b04-b06, then parked lower for the opening beats
        self.rail_parts = [rail.zones, rail.thresh_lines, rail.guides, ax, rail.curve, rail.curve_label,
                           rail.zone_label, in_hist, out_hist, bracket, self.lab_in, self.lab_out, self.std_ro,
                           self.glow, self.gold_band]
        for m in self.rail_parts:
            m.shift(DOWN * DY)
        self.dy = -DY
        self.geo = Geo(rail, in_hist, out_hist)
        self.stream = Stream(self.geo)
        base = np.random.default_rng(0).standard_normal(2000)   # storyboard samples
        self._base, self._bk = base, 0

    def slide_rail(self, to_dy: float, **kw) -> Animation:
        """Shift every rail part (axes, curve, bands, histograms, labels) together. Parts are
        shifted in place each frame, so don't combine with Transform-based animations of
        those parts; the particle stream follows the geometry by itself."""
        d = to_dy - self.dy
        self.dy = to_dy
        parts = list(self.rail_parts)
        acc = {"y": 0.0}

        def upd(m, a):
            step = d * a - acc["y"]
            acc["y"] += step
            for q in parts:
                q.shift(UP * step)

        dummy = Mobject().set_z_index(Z_CTL)
        kw.setdefault("rate_func", smooth)
        return UpdateFromAlphaFunc(dummy, upd, **kw)

    # sources of x for the stream
    def gauss_source(self):
        # samples beyond the drawn axis are clipped to its ends (not resampled), so the
        # dots show the full saturated share, including the mass off-screen
        def f():
            z = self._base[self._bk % len(self._base)]
            self._bk += 1
            return float(np.clip(z * self.state.std.get_value(), -5.95, 5.95))
        return f

    def list_source(self, vals):
        it = {"k": 0}

        def f():
            v = vals[it["k"] % len(vals)]
            it["k"] += 1
            return v
        return f

    # ------------------------------------------------------------------ b01
    def beat01(self):
        rail, st = self.rail, self.state
        ax = rail.ax
        with self.beat("b01", gap=1.5) as b:
            self.play(Create(ax.x_axis), Create(ax.y_axis), FadeIn(ax.tick_labels), FadeIn(rail.guides),
                      run_time=0.9)
            self.play(Create(rail.curve), run_time=1.0, rate_func=smooth)
            self.play(FadeIn(rail.curve_label, shift=0.1 * UP), run_time=0.3)
            # "Call the inputs to tanh ..."
            b.wait_until("inputs")
            xglow = Line(rail.c2p(-X_MAX, 0), rail.c2p(X_MAX, 0), color=ACT, stroke_width=7,
                         stroke_opacity=0).set_z_index(Z_CURVE)
            self.add(xglow)
            self.play(xglow.animate.set_stroke(opacity=0.85), run_time=0.45)
            b.wait_until("pre-activations")
            self.play(FadeIn(self.in_hist), FadeIn(self.out_hist), FadeIn(self.lab_in, shift=0.1 * RIGHT),
                      FadeIn(self.lab_out), xglow.animate.set_stroke(opacity=0), run_time=0.7)
            self.remove(xglow)
            self.add(self.stream)
            # "batch norm works on these"
            b.wait_until("batch")
            cx = self.in_hist.axis_line.get_center()[0]
            blk = bn_block(0.62, 0.34).move_to(np.array([cx, IN_Y + self.dy - 0.82, 0]))
            tag_t = txt("ch1 showed tanh outputs; batch norm acts on the inputs", size=SIZE_SMALL, color=DIM)
            tag_t.next_to(blk, DOWN, buff=0.2)
            self.bn_tag = VGroup(blk, tag_t)
            self.bn_arrow = Arrow(blk.get_top() + UP * 0.03, np.array([cx, IN_Y + self.dy - 0.25, 0]), buff=0, color=STAT,
                                  stroke_width=3, tip_length=0.12, max_tip_length_to_length_ratio=0.5)
            self.play(FadeIn(self.bn_tag, shift=0.12 * UP), GrowArrow(self.bn_arrow), run_time=0.7)
            # "Put a distribution of them on the curve"
            b.wait_until("distribution")
            self.add(self.bracket.set_z_index(Z_HIST))
            self.bracket.set_stroke(opacity=0)
            self.play(st.fin.animate.set_value(1.0), FadeIn(self.std_ro, shift=0.1 * LEFT),
                      self.bracket.animate.set_stroke(opacity=1), run_time=1.0)
            # "and let it ride": the danger bands come in faintly as context for the red
            # landings; they are named (and brightened) in b03 at "saturated"
            b.wait_until("ride")
            self.stream.start("fwd", 22, self.gauss_source())
            # (play-level kwargs override every animation's rate_func, so set them per animation)
            self.play(st.fout.animate(rate_func=delayed(0.32, 1.0)).set_value(1.0),
                      rail.zones.animate(rate_func=delayed(0.0, 0.4)).set_fill(opacity=0.12),
                      rail.thresh_lines.animate(rate_func=delayed(0.0, 0.4)).set_stroke(opacity=0.45),
                      run_time=b.remaining + 1.4)

    # ------------------------------------------------------------------ b02
    def beat02(self):
        rail, st = self.rail, self.state
        with self.beat("b02", gap=0.25) as b:
            # "Too narrow"
            self.play(st.std.animate.set_value(0.3), FadeOut(self.bn_tag), FadeOut(self.bn_arrow),
                      run_time=1.5, rate_func=smooth)
            # "... lands on tanh's straight middle"
            b.wait_until("straight", )
            self.yx = DashedLine(rail.c2p(-1.15, -1.15), rail.c2p(1.15, 1.15), color=MUTED, stroke_width=3,
                                 dash_length=0.09).set_z_index(Z_CURVE)
            # two lines, right-aligned just left of the y-axis: clear of the band edge at -2.09
            self.yx_lab = VGroup(txt("almost", size=SIZE_SMALL, color=DIM), txt("linear", size=SIZE_SMALL, color=DIM))
            self.yx_lab.arrange(DOWN, aligned_edge=RIGHT, buff=0.08).set_z_index(Z_CURVE)
            self.yx_lab.move_to(rail.c2p(-0.36, 0.6), aligned_edge=RIGHT)
            self.play(Create(self.yx), FadeIn(self.yx_lab, shift=0.08 * RIGHT, rate_func=delayed(0.35, 1.0)),
                      run_time=0.6)
            # "Nearly linear layers collapse into one linear layer": build ~0.45 s early so
            # the product W3 W2 W1 x can be read for ~0.8 s before it collapses
            b.wait_until(b.at("Nearly") - 0.45)
            y = -2.33
            xs = [-4.0, -2.7, -1.4]
            blocks = [lin_block(i + 1).move_to(np.array([x, y, 0])) for i, x in enumerate(xs)]
            xin = Dot(np.array([-5.0, y, 0]), radius=0.07, color=ACT)
            pts = [xin.get_right()] + [p for bl in blocks for p in (bl[0].get_left(), bl[0].get_right())] + \
                  [np.array([-0.4, y, 0])]
            arrows = [Arrow(pts[2 * k] + RIGHT * 0.03, pts[2 * k + 1] + LEFT * 0.03, buff=0, color=DIM,
                            stroke_width=2.5, tip_length=0.11, max_tip_length_to_length_ratio=0.5)
                      for k in range(4)]
            eq_a = math(r"W_3\,W_2\,W_1\,x", font_size=32, color=INK).move_to(np.array([-2.7, y - 0.9, 0]))
            eq_a.set_color_by_tex({"x": ACT})
            seq = [FadeIn(xin)]
            for k in range(3):
                seq += [GrowArrow(arrows[k]), FadeIn(blocks[k], shift=0.1 * RIGHT)]
            seq.append(GrowArrow(arrows[3]))
            self.play(LaggedStart(*seq, lag_ratio=0.3), FadeIn(eq_a, shift=0.1 * UP, rate_func=delayed(0.5, 1.0)),
                      run_time=0.9)
            b.wait_until("collapse")
            ghosts = VGroup(*[DashedVMobject(bl[0].copy().set_fill(opacity=0).set_stroke(FAINT, 2), num_dashes=22)
                              for bl in blocks[1:]])
            merged = lin_block(0).move_to(blocks[0])
            eq_b = math(r"W\,x", font_size=32, color=INK)
            eq_b.set_color_by_tex({"x": ACT})
            cap = txt("= one linear layer", size=SIZE_SMALL, color=DIM)
            cap.next_to(eq_b, RIGHT, buff=0.25)
            align_baselines(eq_b, cap)
            VGroup(eq_b, cap).move_to(eq_a)
            new_out = Arrow(blocks[0][0].get_right() + RIGHT * 0.03, pts[-1] + LEFT * 0.03, buff=0, color=DIM,
                            stroke_width=2.5, tip_length=0.11, max_tip_length_to_length_ratio=0.1)
            # the three W's slide together into one W, the subscripts drop away, x follows
            ws = [eq_a.get_part("W", occurrence=k) for k in range(3)]
            xa = eq_a.get_part("x")
            used = {id(m) for g in ws + [xa] for m in g}
            subs = VGroup(*[m for m in eq_a.submobjects if id(m) not in used])
            wb, xb = eq_b.get_part("W"), eq_b.get_part("x")
            w_copies = [wb.copy().set_opacity(1 if k == 0 else 0) for k in range(len(ws))]
            x_copy = xb.copy()
            # subscripts drop away first, so they never drift loose from their W's
            # (.animate, not FadeOut: FadeOut restores opacity on cleanup and they are
            # still part of eq_a during the next play)
            self.play(subs.animate.set_opacity(0).shift(0.06 * DOWN), run_time=0.25)
            self.play(blocks[1].animate.move_to(blocks[0]).set_opacity(0),
                      blocks[2].animate.move_to(blocks[0]).set_opacity(0),
                      FadeOut(arrows[1]), FadeOut(arrows[2]), ReplacementTransform(arrows[3], new_out),
                      ReplacementTransform(blocks[0], merged),
                      *[ReplacementTransform(w, c) for w, c in zip(ws, w_copies)],
                      ReplacementTransform(xa, x_copy), run_time=0.7)
            self.remove(blocks[1], blocks[2], eq_a, subs, x_copy, *w_copies)
            self.add(eq_b)
            grp = VGroup(eq_b, cap)
            self.play(FadeIn(cap, shift=0.1 * RIGHT), run_time=0.4)
            # "so the depth is wasted"
            b.wait_until("depth")
            self.play(Create(ghosts), run_time=0.6)
            # beside the caption (not under it): stays inside the title-safe margin
            sch = txt("schematic", size=SIZE_TINY, color=MUTED).next_to(cap, RIGHT, buff=0.35)
            align_baselines(cap, sch)
            self.play(FadeIn(sch), run_time=0.3)
            self.inset = VGroup(xin, arrows[0], merged, new_out, ghosts, eq_b, cap, sch)
            # "Too cold."
            b.wait_until("Too", nth=2)
            self.cold = verdict("too cold", "cold", VERDICT_C + UP * self.dy * 0.67)
            self.play(FadeIn(self.cold, scale=0.92), run_time=0.45)

    # ------------------------------------------------------------------ b03
    def beat03(self):
        rail, st = self.rail, self.state
        with self.beat("b03", gap=0.85) as b:   # 'too hot' holds ~1.5 s before it fades
            # "Too wide"
            self.play(FadeOut(self.inset), FadeOut(self.yx), FadeOut(self.yx_lab), FadeOut(self.cold),
                      st.std.animate.set_value(5.5), rail.zones.animate.set_fill(opacity=0.25),
                      rail.thresh_lines.animate.set_stroke(opacity=0.8), run_time=1.9, rate_func=smooth)
            # "pinned at plus or minus one"
            b.wait_until("pinned")
            # each end bar is clipped at full scale (chevron); ring bar + chevron together
            mk = self.state.marks
            top = VGroup(self.out_hist.bars[-1], mk.out_chev[0])
            bot = VGroup(self.out_hist.bars[0], mk.out_chev[1])
            rings = VGroup(*[SurroundingRectangle(m, color=INK, buff=0.07, stroke_width=2.5, corner_radius=0.05)
                             for m in (top, bot)])
            # each one-bin spike is only ~3 px thick: say how much it holds (half the saturated share)
            share = half_up(sat_pct(5.5) / 2, 0)
            self.spike_labs = VGroup(*[txt(f"{share}%", size=SIZE_SMALL, color=DANGER, weight=SEMIBOLD)
                                       .next_to(r, RIGHT, buff=0.14) for r in rings])
            ylabs = list(rail.ax.tick_labels.submobjects[-2:])
            self.play(rail.guides.animate.set_stroke(INK, opacity=0.9, width=2.5), Create(rings),
                      FadeIn(self.spike_labs, shift=0.08 * LEFT),
                      *[m.animate.set_color(INK).scale(1.3) for m in ylabs], run_time=0.6)
            self.play(rail.guides.animate.set_stroke(GRID, opacity=1, width=1.5), FadeOut(rings),
                      *[m.animate.set_color(DIM).scale(1 / 1.3) for m in ylabs], run_time=0.6)
            # "We call that saturated": the bands get their name here
            b.wait_until("saturated")
            rail.zone_label.set_opacity(0)
            self.add(rail.zone_label)
            self.play(rail.zone_label.animate.set_opacity(1).scale(1.22, about_edge=DR),
                      rail.zones.animate.set_fill(opacity=0.48), run_time=0.4)
            self.play(rail.zones.animate.set_fill(opacity=0.28), run_time=0.5)
            # "Too hot."
            b.wait_until("hot")
            self.hot = verdict("too hot", "hot", VERDICT_C + UP * self.dy * 0.67)
            self.play(FadeIn(self.hot, scale=0.92), run_time=0.35)

    # ------------------------------------------------------------------ b04
    def beat04(self):
        rail, st = self.rail, self.state
        ax = rail.ax
        with self.beat("b04", gap=0.3) as b:
            # "And the tails are where gradients die"
            self.stream.stop("fwd")
            note = VGroup(Arrow(RIGHT * 0.5, LEFT * 0.5, buff=0, color=GRAD, stroke_width=3, tip_length=0.13),
                          txt("gradient flows back", size=SIZE_SMALL, color=GRAD)).arrange(RIGHT, buff=0.2)
            note.move_to(VERDICT_C + DOWN * 0.8)
            self.play(FadeOut(self.spike_labs), rail.zone_label.animate.scale(1 / 1.22, about_edge=DR),
                      rail.zones.animate.set_fill(opacity=0.25), run_time=0.45)
            # 'too hot' fades while the rail slides; the note takes its place afterwards
            self.play(self.slide_rail(0.0), FadeOut(self.hot, rate_func=delayed(0.0, 0.5)),
                      FadeIn(note, shift=0.1 * LEFT, rate_func=delayed(0.45, 1.0)), run_time=0.85)
            # gradient stream starts once the rail has settled, so every pop is readable
            self.stream.start("bwd", 16, self.gauss_source())
            # derivative plot beneath, on the same x-axis
            d_ax = make_axes((-X_MAX, X_MAX, 1), (0, 1.1, 0.5), RAIL_W, D_H, x_labels=[-4, -2, 2, 4])
            d_ax.shift(D_O - d_ax.c2p(0, 0))
            ylab = VGroup(*[txt(t, size=SIZE_TINY, color=DIM).next_to(d_ax.c2p(-X_MAX, v), LEFT, buff=0.15)
                            for t, v in (("0", 0), ("1", 1))])
            d_zones = VGroup(*[Polygon(d_ax.c2p(a, 0), d_ax.c2p(c, 0), d_ax.c2p(c, 1.1), d_ax.c2p(a, 1.1),
                                       stroke_width=0, fill_color=DANGER, fill_opacity=0.16)
                               for a, c in ((-X_MAX, -SAT_X), (SAT_X, X_MAX))])
            d_th = VGroup(*[DashedLine(d_ax.c2p(sx, 0), d_ax.c2p(sx, 1.1), color=DANGER, stroke_width=1.5,
                                       stroke_opacity=0.8, dash_length=0.07) for sx in (-SAT_X, SAT_X)])
            d_cap = txt("slope of tanh", size=SIZE_SMALL, color=DIM).move_to(d_ax.c2p(-5.85, 0.95), aligned_edge=UL)
            d_curve = d_ax.plot(lambda x: 1 - np.tanh(x) ** 2, x_range=[-X_MAX, X_MAX, 0.02], color=GRAD,
                                stroke_width=4)
            d_static = VGroup(d_zones, d_th, d_ax, ylab, d_cap)
            for m in (d_zones, d_th, d_ax, ylab, d_cap, d_curve):
                m.set_z_index(Z_HIST)
            eq1 = math(r"\dfrac{d}{dx}\tanh(x) = 1 - \mathrm{tanh}^{2}(x)", font_size=30)
            eq1.move_to(np.array([EQ_X, D_O[1] + 1.3, 0]), aligned_edge=LEFT)
            eqx = eq1.get_part("=")[0].get_center()[0]
            lhs = VGroup(*[g for g in eq1.submobjects if g.get_center()[0] < eqx - 0.02])
            rhs_all = [g for g in eq1.submobjects if g.get_center()[0] >= eqx - 0.02]
            eqsign = VGroup(*[g for g in rhs_all if abs(g.get_center()[0] - eqx) < 0.02])
            rhs = VGroup(*[g for g in rhs_all if abs(g.get_center()[0] - eqx) >= 0.02]).set_fill(GRAD)
            b.wait_until("slope")
            self.play(FadeIn(d_static), Write(lhs), run_time=0.7)
            # "is one minus tanh squared"
            b.wait_until("one")
            self.play(Create(d_curve), FadeIn(eqsign), Write(rhs), run_time=1.0)
            # probe: tangent on tanh, matching point on the slope curve
            p = ValueTracker(0.0)
            xu, yu = self.xu, self.yu
            d_yu = D_H / 1.1

            def tan_upd(m):
                x = p.get_value()
                g = 1 - np.tanh(x) ** 2
                v = np.array([xu, yu * g, 0.0])
                v /= np.linalg.norm(v)
                c = rail.point_on_curve(x)
                m.set_points_as_corners([c - v * 0.7, c + v * 0.7])

            tangent = Line(LEFT, RIGHT, color=GRAD, stroke_width=4).set_z_index(Z_PROBE)
            tangent.add_updater(tan_upd)
            top_dot = Dot(radius=0.075, color=INK).set_z_index(Z_PROBE + 1)
            top_dot.add_updater(lambda m: m.move_to(rail.point_on_curve(p.get_value())))
            bot_dot = Dot(radius=0.075, color=GRAD).set_z_index(Z_PROBE + 1)
            bot_dot.add_updater(lambda m: m.move_to(d_ax.c2p(p.get_value(), 1 - np.tanh(p.get_value()) ** 2)))
            link = Line(UP, DOWN, color=GRAD, stroke_width=1.5, stroke_opacity=0.45).set_z_index(Z_PROBE)
            link.add_updater(lambda m: m.set_points_as_corners([top_dot.get_center() + DOWN * 0.08,
                                                                bot_dot.get_center() + UP * 0.08]))
            slope_n = LiveNumber(1.0, fmt="{:.2f}", size=SIZE_LABEL, color=GRAD, font=SANS).set_z_index(Z_PROBE + 1)
            slope_n.add_updater(lambda m: m.set_value(1 - np.tanh(p.get_value()) ** 2).next_to(
                bot_dot, UR, buff=0.06))
            for m in (tangent, top_dot, bot_dot, link, slope_n):
                m.update()
            self.play(FadeIn(tangent), FadeIn(top_dot, scale=0.5), FadeIn(bot_dot, scale=0.5), FadeIn(link),
                      FadeIn(slope_n), run_time=0.4)
            # "Past an output of zero point nine seven"
            b.wait_until("Past")
            self.stream.stop("bwd")
            guide = Line(LEFT, RIGHT, color=INK, stroke_width=1.5, stroke_opacity=0.55).set_z_index(Z_PROBE)
            guide.add_updater(lambda m: m.set_points_as_corners([rail.c2p(0, np.tanh(p.get_value())),
                                                                 top_dot.get_center() + LEFT * 0.07]))
            out_n = LiveNumber(0.0, fmt="{:.2f}", size=SIZE_LABEL, color=INK, align="right",
                               font=SANS).set_z_index(Z_PROBE + 1)

            def out_upd(m):
                v = p.get_value()
                m.set_value(np.tanh(v)).move_to(rail.c2p(0, np.tanh(v)) + LEFT * 0.12 + DOWN * 0.2,
                                                aligned_edge=RIGHT)
                # only once the probe has left the origin (no '0.00' on top of the axis ticks)
                m.set_opacity(float(np.clip((v - 0.3) / 0.3, 0.0, 1.0)))

            out_n.add_updater(out_upd)
            guide.update()
            out_n.update()
            self.add(out_n)
            self.play(FadeIn(guide), FadeOut(note), run_time=0.3)
            self.play(p.animate.set_value(SAT_X), run_time=max(0.8, b.at("seven", end=True) - b.elapsed - 0.1),
                      rate_func=smooth)
            # "under six percent of the gradient gets through"
            b.wait_until("under")
            eq2a = math(r"|\tanh(x)| > 0.97", font_size=28)
            eq2b = math(r"\Rightarrow\; 1 - \mathrm{tanh}^{2}(x) < 0.06", font_size=28)
            eq2b.set_color_by_tex({r"1 - \mathrm{tanh}^{2}(x)": GRAD, "0.06": GRAD})
            eq2a.move_to(np.array([EQ_X, D_O[1] + 0.4, 0]), aligned_edge=LEFT)
            eq2b.next_to(eq2a, DOWN, buff=0.18, aligned_edge=LEFT).shift(RIGHT * 0.45)
            ring = Circle(radius=0.2, color=GRAD, stroke_width=3).move_to(bot_dot).set_z_index(Z_PROBE)
            self.play(Write(eq2a), Write(eq2b), Create(ring), run_time=0.9)
            self.play(FadeOut(ring), p.animate.set_value(4.0), run_time=min(1.2, max(0.5, b.remaining - 0.05)),
                      rate_func=smooth)
            self.b04_mobs = [d_static, d_curve, lhs, eqsign, rhs, tangent, top_dot, bot_dot, link, slope_n,
                             guide, out_n, eq2a, eq2b]

    # ------------------------------------------------------------------ b05
    def beat05(self):
        rail, st = self.rail, self.state
        with self.beat("b05", min_dur=11) as b:
            for m in self.b04_mobs:
                m.clear_updaters()
            # ('saturated' is already defined by the band label and b04's equations)
            # table
            table = self.make_table()
            self.stream.start("fwd", 18, self.gauss_source())
            # live % saturated, coloured DIM < 20% <= DANGER
            sat_t = txt("saturated", size=SIZE_LABEL, color=DIM)
            sat_n = LiveNumber(sat_pct(5.5), fmt="{:.1f}%", size=SIZE_LABEL, color=DIM, font=SANS)
            sat_n.next_to(sat_t, RIGHT, buff=0.16)
            align_baselines(sat_t, sat_n)
            sat_ro = VGroup(sat_t, sat_n).move_to(np.array([RIGHT_X, 0, 0]), aligned_edge=LEFT)
            sat_ro.shift(UP * ((IN_Y - 0.48) - text_baseline(sat_t)))

            def sat_upd(m):
                v = sat_pct(max(st.std.get_value(), 0.05))
                sat_n.set_value(v)
                c = DANGER if v >= 20 else DIM
                sat_t.set_color(c)
                sat_n.set_color(c)
            sat_ro.add_updater(sat_upd)
            sat_ro.update()
            self.sat_ro = sat_ro
            follow = ValueTracker(0.0)

            def zone_upd(m):
                k = follow.get_value()
                op = 0.25 + k * ((0.1 + 0.45 * sat_pct(max(st.std.get_value(), 0.05)) / 100) - 0.25)
                for z in rail.zones:
                    z.set_fill(opacity=op)
            self.zone_ctl = Mobject()
            self.zone_ctl.add_updater(lambda m, dt: zone_upd(m))
            self.zone_ctl.set_z_index(Z_CTL)
            self.add(self.zone_ctl)
            self.follow = follow
            self.play(*[FadeOut(m) for m in self.b04_mobs], run_time=0.6)
            # "at a standard deviation of one"
            self.play(LaggedStart(*[FadeIn(r, shift=0.12 * UP) for r in table["rows_all"]], lag_ratio=0.1),
                      fade_live(sat_ro), follow.animate.set_value(1.0),
                      st.std.animate.set_value(1.0), run_time=max(1.0, b.at("one") - b.elapsed - 0.05),
                      rate_func=smooth)
            self.light_row(table, 1.0)
            b.wait_until(b.at("three") - 1.05)
            self.play(st.std.animate.set_value(3.0), run_time=1.0, rate_func=smooth)
            self.light_row(table, 3.0)
            b.wait_until(b.at("five") - 0.95)
            self.play(st.std.animate.set_value(5.5), run_time=0.9, rate_func=smooth)
            self.light_row(table, 5.5)
            self.table = table
            # real number from David's own net, after "seventy percent" (held into b06)
            pct = f"{round(GAIN3_L1_SAT)}%"
            c1 = chip("your no-BN net at init, gain 3", f"layer-1 tanh: {pct} saturated", {pct: DANGER}, DANGER)
            c1.move_to(np.array([table["right"] + 0.55, -2.8, 0]), aligned_edge=LEFT)
            self.chip1 = c1
            b.wait_until(b.at("percent", nth=2))
            self.play(FadeIn(c1, shift=0.12 * UP), run_time=0.5)

    def make_table(self) -> dict:
        heads = ["pre-activation std", "within ±2", "saturated", "avg. gradient"]
        col_w = [2.4, 1.45, 1.45, 1.95]
        gap = 0.35
        left = -6.5
        centers, x = [], left
        for w in col_w:
            centers.append(x + w / 2)
            x += w + gap
        right = x - gap
        y_head = -1.5          # low enough to clear the '14% beyond' tags under the input axis
        hrow = VGroup()
        for c, h in zip(centers, heads):
            t = txt(h, size=SIZE_SMALL, color=DIM).move_to(np.array([c, 0, 0]))
            align_baselines(t, y=y_head)
            hrow.add(t)
        # sub-headers: the two % columns use different cut-offs, so they don't sum to 100
        for j, s in ((1, "|x| < 2"), (2, "|x| > 2.09"), (3, "through tanh")):
            sub = txt(s, size=SIZE_TINY, color=DIM).move_to(np.array([centers[j], 0, 0]))
            align_baselines(sub, y=y_head - 0.27)
            hrow.add(sub)
        rule = Line(np.array([left, y_head - 0.42, 0]), np.array([right, y_head - 0.42, 0]), color=GRID,
                    stroke_width=1.5)
        head = VGroup(hrow, rule)
        rows, cells, rows_all = {}, {}, [head]
        pitch = 0.345
        for k, s in enumerate(TABLE_STDS):
            yb = y_head - 0.7 - k * pitch
            vals = [std_label(s), fmt_pct(within_pct(s)), fmt_pct(sat_pct(s)),
                    half_up(ROWS[s]["mc_mean_local_grad"], 2)]
            pre = s in PREFILLED
            row = VGroup()
            lit = VGroup()
            for j, (c, v) in enumerate(zip(centers, vals)):
                if pre:
                    t = txt(v, size=SIZE_LABEL, color=DIM)
                elif j == 0:
                    t = txt(v, size=SIZE_LABEL, color=DIM)
                else:
                    t = txt("—", size=SIZE_LABEL, color=MUTED)
                t.move_to(np.array([c, 0, 0]))
                if pre or j == 0:
                    align_baselines(t, y=yb)
                else:
                    t.set_y(yb + 0.1)
                row.add(t)
                if not pre:
                    col = [ACT, INK, DANGER if sat_pct(s) >= 20 else INK, GRAD][j]
                    lt = txt(v, size=SIZE_LABEL, color=col).move_to(np.array([c, 0, 0]))
                    align_baselines(lt, y=yb)
                    lit.add(lt)
            rows[s] = row
            cells[s] = lit
            rows_all.append(row)
        bar_w = right - left + 0.3
        return dict(head=head, rows=rows, cells=cells, rows_all=rows_all, centers=centers, left=left, right=right,
                    bar=None, bar_w=bar_w, pitch=pitch, y_head=y_head, live={s: rows[s] for s in TABLE_STDS})

    def light_row(self, table, s):
        row, lit = table["rows"][s], table["cells"][s]
        yc = row[1].get_center()[1]
        bar = RoundedRectangle(width=table["bar_w"], height=0.36, corner_radius=0.08, stroke_width=0,
                               fill_color=INK, fill_opacity=0.08)
        bar.move_to(np.array([(table["left"] + table["right"]) / 2, row[0].get_center()[1], 0]))
        bar.set_z_index(-1)
        # the std label keeps its glyphs (transform); the '—' placeholders are swapped
        # for the numbers by a cross-fade, so no cell ever morphs through garbled shapes
        anims = [ReplacementTransform(row[0], lit[0])]
        anims += [FadeOut(row[j]) for j in range(1, 4)]
        anims += [FadeIn(lit[j], shift=0.05 * UP) for j in range(1, 4)]
        if table["bar"] is None:
            anims.append(FadeIn(bar))
            table["bar"] = bar
        else:
            anims.append(table["bar"].animate.move_to(bar))
        self.play(*anims, run_time=0.4)
        table["live"][s] = lit

    # ------------------------------------------------------------------ b06
    def beat06(self):
        rail, st = self.rail, self.state
        with self.beat("b06", gap=1.0) as b:
            self.stream.stop("fwd")
            t = self.table
            tab_mobs = [t["head"], t["bar"]] + [t["live"][s] for s in TABLE_STDS]
            # one neuron: 32 pre-activations, all beyond +2.09 (illustration)
            vals = np.clip(np.random.default_rng(32).normal(3.2, 0.5, 32), 2.2, None)
            w = 0.18
            cols: dict = {}
            dots = VGroup()
            for v in sorted(vals):
                c = int(round(v / w))
                k = cols.get(c, 0)
                cols[c] = k + 1
                dots.add(Dot(self.in_hist.x_to_point(c * w) + UP * (0.06 + 0.1 * k), radius=0.046, color=DANGER))
            dots.set_z_index(Z_HIST + 1)
            ill_in = schematic_tag(dots, "illustration")
            ill_in.next_to(dots, DOWN, buff=0.14)
            cap32 = txt("one neuron, 32 examples", size=SIZE_SMALL, color=DIM).next_to(dots, LEFT, buff=0.35)
            ill_in = VGroup(ill_in, cap32)
            # (the input label goes too: the 32 dots have their own caption, and the
            # connector to the neuron runs where it sat)
            self.play(*[FadeOut(m) for m in tab_mobs], FadeOut(self.sat_ro), FadeOut(self.std_ro),
                      FadeOut(self.bracket), FadeOut(self.lab_in),
                      self.follow.animate.set_value(0.0), st.fin.animate.set_value(0.0), run_time=0.8)
            self.remove(self.zone_ctl)
            st.mode = "frozen"
            # same mass scale as every other beat: all 32 outputs land in the top bin
            # (100% -> far over full scale, so the bar clips and shows its chevron)
            idx = np.clip(((np.tanh(vals) + 1) / 2 * OUT_BINS).astype(int), 0, OUT_BINS - 1)
            spike = np.bincount(idx, minlength=OUT_BINS) / len(vals) / OUT_P
            self.stream.start("fwd", 26, self.list_source(list(vals)), key="fwd32")
            self.play(LaggedStart(*[FadeIn(d, scale=0.4) for d in dots], lag_ratio=0.04),
                      FadeIn(ill_in), hist_to(self.out_hist, spike, run_time=1.4, rate_func=delayed(0.3, 1.0)),
                      run_time=1.4)
            self.stream.stop("fwd32")
            # "a neuron"
            b.wait_until("neuron")
            # kept inside the 5% title-safe margin (everything at x <= 6.4), with a clear
            # gap below/right of the output histogram's +1 spike
            c = np.array([4.25, 1.2, 0])
            body = Circle(radius=0.42, stroke_color=INK, stroke_width=3, fill_color=PANEL, fill_opacity=1).move_to(c)
            glyph = tanh_glyph(0.5).move_to(c)
            ins = VGroup(*[Dot(np.array([c[0] - 1.42, c[1] + d, 0]), radius=0.08, color=ACT) for d in (0.8, 0.0, -0.8)])
            wires = VGroup()
            for d in ins:
                v = c - d.get_center()
                v /= np.linalg.norm(v)
                wires.add(Line(d.get_center() + v * 0.1, c - v * 0.44, color=WEIGHT, stroke_width=4))
            out_end = c + RIGHT * 0.95
            out_wire = Line(c + RIGHT * 0.44, out_end, color=INK, stroke_width=2.5)
            out_lab = math(r"\approx +1", font_size=26, color=INK).next_to(out_end, RIGHT, buff=0.12)
            w_lab = math("w", font_size=26, color=WEIGHT).move_to(wires[0].point_from_proportion(0.5) + UP * 0.22)
            neuron = VGroup(wires, ins, body, glyph, out_wire, out_lab, w_lab)
            self.geo.nrn_a = out_end + LEFT * 0.05
            self.geo.nrn_b = c + RIGHT * 0.3
            # dashed link: the 32 red dots are this neuron's pre-activations; it runs
            # under the output histogram and rises into the body from below
            p0 = np.array([dots.get_right()[0] + 0.16, IN_Y + 0.22, 0])
            p3 = c + DOWN * 0.47
            link = DashedVMobject(CubicBezier(p0, p0 + RIGHT * 2.5, p3 + DOWN * 1.05, p3), num_dashes=30,
                                  dashed_ratio=0.55)
            link.set_stroke(DIM, width=2, opacity=0.7)
            link_lab = txt("its pre-activations", size=SIZE_TINY, color=DIM)
            link_lab.next_to(np.array([p0[0] + 1.05, p0[1], 0]), UP, buff=0.1).align_to(p0 + RIGHT * 0.35, LEFT)
            link_grp = VGroup(link, link_lab)
            self.play(LaggedStart(FadeIn(ins), Create(wires), FadeIn(body), Create(glyph), Create(out_wire),
                                  FadeIn(out_lab), FadeIn(w_lab), lag_ratio=0.12),
                      Create(link, rate_func=delayed(0.25, 1.0)), FadeIn(link_lab, rate_func=delayed(0.55, 1.0)),
                      FadeOut(self.chip1), run_time=0.9)
            # "gets almost no gradient to its weights"
            b.wait_until("gets")
            src = self.list_source(list(vals[::-1]))
            self.stream.start("bwd", 14, src, key="bwd32")
            self.stream.start("nrn", 7, self.list_source(list(vals)), key="nrn")
            b.wait_until(b.at("weights") - 0.5)
            g_lab = math(r"\mathrm{grad} \approx 0", font_size=26, color=GRAD).move_to(np.array([c[0] - 0.75, c[1] + 1.17, 0]))
            self.play(wires.animate.set_stroke(MUTED, opacity=0.45), w_lab.animate.set_fill(MUTED, opacity=0.6),
                      ins.animate.set_fill(MUTED), FadeIn(g_lab, shift=0.1 * DOWN), run_time=0.9)
            # "It's effectively dead" (label above the output wire, clear of the rising link)
            b.wait_until("dead")
            dead = txt("dead neuron", size=SIZE_LABEL, color=DANGER, weight=SEMIBOLD)
            dead.move_to(np.array([6.4, c[1] + 0.76, 0]), aligned_edge=RIGHT)
            ill_n = schematic_tag(VGroup(neuron, dead), "illustration")
            self.play(FadeIn(dead, shift=0.08 * UP), body.animate.set_stroke(DANGER), glyph.animate.set_stroke(MUTED),
                      FadeIn(ill_n), run_time=0.5)
            # keep gradient visibly dying through the pause; the last particles finish
            # (dying ones within 0.8 s, so motion runs until ~0.4 s before b07 begins)
            b.wait_until(b.dur - 0.25)
            self.stream.stop_all()
            self.b06_mobs = [dots, ill_in, neuron, dead, ill_n, g_lab, link_grp]

    # ------------------------------------------------------------------ b07
    def beat07(self):
        rail, st = self.rail, self.state
        with self.beat("b07", gap=1.75) as b:
            # back to a Gaussian, settling at std 1
            self.play(*[FadeOut(m) for m in self.b06_mobs], FadeIn(self.lab_in),
                      hist_to(self.out_hist, out_mass(2.2), run_time=0.5), run_time=0.5)
            st.std.set_value(2.2)
            st.fout.set_value(1.0)
            st.fin.set_value(0.0)
            st.mode = "gauss"
            st._key = None
            st.apply()
            self.stream.start("fwd", 20, self.gauss_source())
            self.bracket.set_stroke(opacity=1)
            self.add(self.bracket, self.std_ro)
            self.play(self.slide_rail(-DY), st.std.animate(rate_func=settle).set_value(1.0),
                      st.fin.animate(rate_func=smooth).set_value(1.0),
                      fade_live(self.std_ro), fade_live(self.bracket), run_time=1.45)
            # "a spread around one"
            b.wait_until(b.at("one") - 0.1)
            right = verdict("just right", "right", VERDICT_C + UP * self.dy * 0.67)
            self.play(FadeIn(right, scale=0.92), run_time=0.45)
            # "enough to use the curve"
            b.wait_until(b.at("use") - 0.15)
            self.play(self.glow.animate.set_stroke(opacity=0.3), run_time=0.6)
            # "not enough to live in the tails": on the shared mass scale the std-1 output is
            # a low, broad bowl; its red end bins hold ~2% each, so say how little that is
            b.wait_until(b.at("not") - 0.1)
            tb, bb = self.out_hist.bars[-1], self.out_hist.bars[0]
            yc = self.out_hist.axis_line.get_center()[1]
            # on the honest scale the end bins' neighbours are a little longer: clear them all
            bars = self.out_hist.bars
            x_end = max(m.get_right()[0] for m in list(bars[:3]) + list(bars[-3:]))
            call_t = txt(f"{fmt_pct(sat_pct(1.0))} saturated", size=SIZE_SMALL, color=DANGER)
            call_t.move_to(np.array([x_end + 0.62, yc, 0]), aligned_edge=LEFT)
            tip = call_t.get_left() + LEFT * 0.1
            leads = VGroup(*[Line(np.array([x_end + 0.08, bar.get_center()[1], 0]), tip + UP * sgn * 0.07,
                                  color=DANGER, stroke_width=1.6, stroke_opacity=0.85)
                             for bar, sgn in ((tb, 1), (bb, -1))])
            self.play(rail.zones.animate.set_fill(opacity=0.12), rail.thresh_lines.animate.set_stroke(opacity=0.45),
                      Create(leads), FadeIn(call_t, shift=0.08 * LEFT), run_time=0.6)
            # "The Goldilocks zone." (a spread, std ~ 1; the band is only a soft guide)
            b.wait_until(b.at("Goldilocks") - 0.15)
            gl = txt("Goldilocks zone: std ≈ 1", size=SIZE_LABEL, color=INK, weight=SEMIBOLD)
            gl.next_to(self.gold_band, DOWN, buff=0.14)
            self.play(self.gold_band.animate.set_fill(opacity=0.15), FadeIn(gl, shift=0.08 * UP), run_time=0.7)
            b.wait_until(b.dur + 0.55)
            # in-flight particles fade with the scene (the stream's updater owns their opacity)
            self.stream.stop_all()
            mobs = [m for m in self.mobjects if m.z_index != Z_CTL and m is not self.stream]
            fade = UpdateFromAlphaFunc(Mobject().set_z_index(Z_CTL),
                                       lambda m, a: setattr(self.stream, "gain", 1.0 - a))
            self.play(*[FadeOut(m) for m in mobs], fade, run_time=1.0)
            self.remove(self.stream)
        self.pad_audio_to_end()

    def pad_audio_to_end(self):
        """Extend the audio track with silence to the last frame, so audio and video
        streams end together (Manim's audio stops where the last wav ends)."""
        r = self.renderer
        try:
            fw = r.file_writer
            if not fw.includes_sound or r._original_skipping_status or fw.output_spec.is_still:
                return
            from pydub import AudioSegment
            end = fw.audio_segment.duration_seconds
            pad = self.time - end
            if pad > 1e-3:
                # rounded up to the ms; AAC framing adds <= ~20 ms
                fw.add_audio_segment(AudioSegment.silent(duration=int(np.ceil(pad * 1000))), time=end)
        except AttributeError:
            pass
