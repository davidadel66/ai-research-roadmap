"""Chapter 1 - Deep nets break (cold open).

Render (from VD):
    uv run manim render -qm --media_dir media/ch01 chapters/ch01_cold_open.py Ch01ColdOpen

Data (all real, VD/precomputed):
  init_stats.json  nobn_tanh_gain{0.5,1,1.667,3} / bn_tanh_gain3 / nobn_linear_gain3, batch '1024'
                   -> tanh-output histograms, std, % saturated, layer-output spreads (b04)
  jitter.json      the running example 'abe' -> 'l' (from 'isabella')
Seeded N(0,1) samples stand in for the embedding table C (it is N(0,1) at init,
data_std 1.001) and seeded N(0, logits_std) samples for the near-uniform logits.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

INIT = load_precomputed("init_stats")
JIT = load_precomputed("jitter")


def _layers(key):
    return INIT["configs"][key]["batches"]["1024"]["layers"]


def _pack(key):
    """(density[5][50], std[5], sat%[5]) of the five tanh outputs for one config."""
    dens, std, sat = [], [], []
    for l in _layers(key):
        h = l["act"]["hist"]
        c = np.asarray(h["counts"], float)
        bw = h["edges"][1] - h["edges"][0]
        dens.append(c / h["n"] / bw)
        std.append(l["act"]["std"])
        sat.append(l["act"]["sat_pct"] or 0.0)
    return np.array(dens), np.array(std), np.array(sat)


GAIN_STOPS = [0.5, 1.0, 5 / 3, 3.0]
GAIN_KEYS = ["nobn_tanh_gain0.5", "nobn_tanh_gain1", "nobn_tanh_gain1.667", "nobn_tanh_gain3"]
PACKS = [_pack(k) for k in GAIN_KEYS]
BN_PACK = _pack("bn_tanh_gain3")           # identical for every BN gain
N_PER_LAYER = _layers(GAIN_KEYS[2])[0]["act"]["hist"]["n"]   # 102,400 = 1024 x 100

# b04 plots each layer's OUTPUT spread, the same quantity as b03's std readouts:
# tanh outputs at gain 0.5 (0.450 ... 0.029, the numbers b03 just showed), the linear-only
# net at gain 3, and the tanh outputs at gain 3 (capped).
SHRINK = [l["act"]["std"] for l in _layers("nobn_tanh_gain0.5")]      # 0.450 ... 0.029
GROW = [l["act"]["std"] for l in _layers("nobn_linear_gain3")]        # 3.40 ... 300
CAPPED = [l["act"]["std"] for l in _layers("nobn_tanh_gain3")]        # 0.876 ... 0.843
LOGIT_STD = INIT["configs"]["nobn_tanh_gain1.667"]["batches"]["1024"]["logits_std"]

EX = JIT["example"]                     # {'word': 'isabella', 'context': 'abe', 'target': 'l', ...}
CHARS = "." + "abcdefghijklmnopqrstuvwxyz"

SAT_DANGER = 20.0                       # storyboard: DIM below 20 %, DANGER at 20 % or more
DIAL_HOME = np.array([5.8, -1.25, 0])
FOOT_Y = -3.4                           # footnotes: inside the title-safe area (|y| <= 3.55)


def danger_k(sat):
    """0 below ~15 % saturated, 1 above ~25 %: how red a layer's outer bins are."""
    u = float(np.clip((sat - 15.0) / 10.0, 0.0, 1.0))
    return u * u * (3 - 2 * u)


def gain_state(g):
    """Piecewise-linear interpolation between the four real gain stops."""
    g = float(np.clip(g, GAIN_STOPS[0], GAIN_STOPS[-1]))
    i = 0
    while i < 2 and g > GAIN_STOPS[i + 1]:
        i += 1
    f = (g - GAIN_STOPS[i]) / (GAIN_STOPS[i + 1] - GAIN_STOPS[i])
    return tuple(a + (b - a) * f for a, b in zip(PACKS[i], PACKS[i + 1]))


def gain_fmt(v):
    """Real stops as the narration and lane titles say them (1/2, 1, 5/3, 3)."""
    if abs(v - 5 / 3) < 6e-3:
        return "5/3"
    if abs(v - 0.5) < 6e-3:
        return "1/2"
    for s in (1.0, 2.0, 3.0):
        if abs(v - s) < 6e-3:
            return f"{s:g}"
    return f"{v:.2f}"


def spread_fmt(v):
    if v >= 9.95:
        return f"{v:.0f}"
    return f"{v:.2g}"


def std_fmt(v):
    """Histogram std readouts: 2 decimals, but 2 significant figures below 0.1, so b03
    shows layer 4/5 at gain 1/2 the way b04's spread plot labels them (0.057, 0.029)."""
    return f"{v:#.2g}" if v < 0.0995 else f"{v:.2f}"


# -----------------------------------------------------------------------------
# small chapter-local animation helpers (never re-parent component parts)
# -----------------------------------------------------------------------------
def _leaves(mob):
    return [m for m in mob.get_family() if isinstance(m, VMobject) and m.has_points()]


class Fader:
    """Multiplies every fill/stroke opacity of `mob` by a factor (relative to now)."""

    def __init__(self, mob):
        self.mob = mob
        self.members = _leaves(mob)
        self.orig = [(m.get_fill_opacity(), m.get_stroke_opacity()) for m in self.members]
        self.f = 1.0

    def set(self, f):
        self.f = f
        for m, (fo, so) in zip(self.members, self.orig):
            m.set_fill(opacity=fo * f, family=False)
            m.set_stroke(opacity=so * f, family=False)

    def to(self, f1, **kw):
        f0 = self.f
        return ComponentAnimation(self.mob, lambda m, a: self.set(f0 + (f1 - f0) * a),
                                  rate_func=kw.pop("rate_func", smooth), **kw)


def sweep_reveal(mob, soft=0.12, **kw):
    """Reveal `mob` left to right (per-leaf opacity ramp by x position)."""
    mem = _leaves(mob)
    orig = [(m.get_fill_opacity(), m.get_stroke_opacity()) for m in mem]
    xs = np.array([m.get_center()[0] for m in mem])
    u = (xs - xs.min()) / max(xs.max() - xs.min(), 1e-9)

    def set_(a):
        for m, (fo, so), uk in zip(mem, orig, u):
            e = smooth(float(np.clip((a * (1 + soft) - uk) / soft, 0, 1)))
            m.set_fill(opacity=fo * e, family=False)
            m.set_stroke(opacity=so * e, family=False)

    set_(0.0)
    return ComponentAnimation(mob, lambda m, a: set_(a), **kw)


def reveal_parts(owner, parts, soft=0.25, **kw):
    """Fade `parts` (members of `owner`) in left to right as one ComponentAnimation."""
    mem = [m for p in parts for m in _leaves(p)]
    orig = [(m.get_fill_opacity(), m.get_stroke_opacity()) for m in mem]
    xs = np.array([m.get_center()[0] for m in mem])
    u = (xs - xs.min()) / max(xs.max() - xs.min(), 1e-9)

    def set_(a):
        for m, (fo, so), uk in zip(mem, orig, u):
            e = smooth(float(np.clip((a * (1 + soft) - uk) / soft, 0, 1)))
            m.set_fill(opacity=fo * e, family=False)
            m.set_stroke(opacity=so * e, family=False)

    set_(0.0)
    return ComponentAnimation(owner, lambda m, a: set_(a), **kw)


def strip_pulse(strip, run_time=2.5, on_alpha=None, color=ACT, radius=0.09):
    """NetworkStrip pulse that also lights the tanh glyphs; on_alpha(a) is called every
    frame (used to grow each layer's histogram as the pulse passes its tanh)."""
    blocks = list(strip.blocks)
    pts = np.array([b.get_center() for b in blocks])
    n = len(blocks)
    dot = Dot(pts[0], radius=radius, color=color, fill_opacity=0)
    glow = Dot(pts[0], radius=radius * 2.6, color=color, fill_opacity=0)
    hl = ManimColor(color)
    parts = []
    for b in blocks:
        kind = getattr(b, "kind", "")
        if kind in ("linear", "bn"):
            o = b[0]
            parts.append([(o, o.get_stroke_color(), o.get_stroke_width())])
        elif kind == "slot":            # removed BN layer: data passes, nothing lights up
            parts.append(None)
        elif kind == "tanh":
            o = b[0]
            parts.append([(o, o.get_stroke_color(), o.get_stroke_width())])
        else:
            parts.append(None)

    def update(m, a):
        idx = a * (n - 1)
        k = min(int(idx), n - 2)
        f = idx - k
        p = pts[k] + (pts[k + 1] - pts[k]) * f
        fade = min(1.0, a / 0.04, (1 - a) / 0.05) if 0 < a < 1 else 0.0
        dot.move_to(p).set_fill(opacity=fade)
        glow.move_to(p).set_fill(opacity=0.28 * fade)
        for j, pl in enumerate(parts):
            if pl is None:
                continue
            t = max(0.0, 1 - abs(idx - j) / 1.1) * (1 if 0 < a < 1 else 0)
            for s, c0, w0 in pl:
                s.set_stroke(interpolate_color(ManimColor(c0), hl, t), width=w0 + 2.5 * t)
        if on_alpha:
            on_alpha(a)

    def restore(m):
        for pl in parts:
            if pl:
                for s, c0, w0 in pl:
                    s.set_stroke(c0, width=w0)
        if on_alpha:
            on_alpha(1.0)

    return ComponentAnimation(strip, update, temps=[glow, dot], on_finish=restore,
                              run_time=run_time, rate_func=linear)


def tanh_alphas(strip):
    """Pulse alpha at which the dot sits on each tanh glyph."""
    blocks = list(strip.blocks)
    n = len(blocks)
    return [blocks.index(t) / (n - 1) for t in strip.tanhs]


def slot_glow(strip, color=DIM, width=3.5, cycles=1, **kw):
    """Dashed BN slots brighten and dim (there and back, `cycles` times)."""
    dashes = [d for s in strip.slots for d in s[0].submobjects]
    c0, c1 = ManimColor(FAINT), ManimColor(color)

    def upd(m, a):
        t = there_and_back((a * cycles) % 1.0) if a < 1 else 0.0
        for d in dashes:
            d.set_stroke(interpolate_color(c0, c1, t), width=2 + (width - 2) * t)

    return ComponentAnimation(strip, upd, **kw)


def tanh_flash(strip, color=ACT, **kw):
    gl = [(t[0], t[0].get_stroke_color(), t[0].get_stroke_width()) for t in strip.tanhs]

    def upd(m, a):
        t = there_and_back(a)
        for g, c0, w0 in gl:
            g.set_stroke(interpolate_color(ManimColor(c0), ManimColor(color), t), width=w0 + 2.5 * t)

    return ComponentAnimation(strip, upd, **kw)


# -----------------------------------------------------------------------------
# per-layer histograms driven by trackers (gain, BN mix, reveal, mute, horn pulse)
# -----------------------------------------------------------------------------
class LayerHists:
    """HistogramRow of the five tanh outputs + std / % saturated readouts.

    Everything is a function of scene trackers, evaluated in updaters:
      g     gain (interpolated between the real stops)
      bn    0 -> 1 mix toward the BatchNorm state
      grow  pulse alpha; layer l is revealed as the pulse passes its tanh
      mute  0 -> 1: very narrow layers fade toward MUTED ('barely say anything')
      horn  0 -> 1: saturated outer bins pulse
      alpha 1 -> 0: fades the whole view (bars, glows, readouts, axes, labels, connectors).
            Fade this, never FadeOut/FadeIn the row: the updaters re-set the bar and
            readout opacities every frame, so a FadeOut would leave them at full opacity
            and they would pop.
    flash[l] (array, set by animations) brightens layer l's bars toward INK.
    """

    Y_MAX = 3.3     # sqrt(density) at the panel top (shared by all layers and states);
                    # the tallest real bar (layer 5 centre at gain 0.5) is 3.25, so nothing clamps

    PAD = 3          # empty 0.04-wide bins on each side of [-1, 1]

    def __init__(self, strip, height=2.15, width=1.62, axis_y=-2.3):
        self.strip = strip
        self.g = ValueTracker(5 / 3)
        self.bn = ValueTracker(0.0)
        self.grow = ValueTracker(0.0)
        self.mute = ValueTracker(0.0)
        self.horn = ValueTracker(0.0)
        self.alpha = ValueTracker(1.0)
        self.horn_w = np.ones(5)
        self.flash = np.zeros(5)
        self._static, self._static_orig, self._a_applied = None, None, 1.0
        self.clock = 0.0
        self.alphas = tanh_alphas(strip)
        xr = 1 + 0.04 * self.PAD
        self.row = HistogramRow([None] * 5, x_range=(-xr, xr), bins=50 + 2 * self.PAD, width=width, height=height,
                                readout=None, y_max=self.Y_MAX, x_ticks=[-1, 0, 1], sat_x=TANH_SAT)
        self.row.align_under(strip, buff=1.15)
        self.row.shift(UP * (axis_y - self.row.hists[0].axis_line.get_center()[1]))
        self.hists = self.row.hists
        for h in self.hists:
            h.bar_gap = 0.12
        # readouts above each panel: std (upper) and % saturated (lower)
        self.std_nums, self.sat_nums = VGroup(), VGroup()
        for h in self.hists:
            cx = h.axis_line.get_center()[0]
            top = h.x_to_point(0, self.Y_MAX)[1]
            s = LiveNumber(0.0, fmt=std_fmt, size=SIZE_SMALL, color=DIM, font=SANS, align="center")
            p = LiveNumber(0.0, fmt="{:.1f}%", size=SIZE_SMALL, color=DIM, font=SANS, align="center")
            p.move_to([cx, top + 0.29, 0])
            s.move_to([cx, top + 0.75, 0])
            self.std_nums.add(s)
            self.sat_nums.add(p)
        x_head = self.hists[0].axis_line.get_left()[0] - 0.45
        self.x_head = x_head
        h_std = txt("std", size=SIZE_TINY, color=MUTED)
        h_sat = txt("saturated", size=SIZE_TINY, color=MUTED)
        h_std.move_to(self.std_nums[0], coor_mask=[0, 1, 0]).align_to([x_head, 0, 0], RIGHT)
        h_sat.move_to(self.sat_nums[0], coor_mask=[0, 1, 0]).align_to([x_head, 0, 0], RIGHT)
        self.headers = VGroup(h_std, h_sat)
        self.readouts = VGroup(self.headers, self.std_nums, self.sat_nums)
        # dashed connectors tanh glyph -> readouts
        self.connectors = VGroup()
        for t, s in zip(strip.tanhs, self.std_nums):
            x = t.get_center()[0]
            self.connectors.add(DashedLine([x, t.get_bottom()[1] - 0.12, 0], [x, s.get_top()[1] + 0.16, 0],
                                           color=FAINT, stroke_width=2, dash_length=0.06))
        nb = 50 + 2 * self.PAD
        self.bin_d = np.abs(np.arange(nb) - (nb - 1) / 2) / 25.0     # 0 centre .. ~1 at +-1
        self.glows = []
        for h in self.hists:
            g = VGroup(*[Rectangle(width=0.1, height=0.1, stroke_width=0, fill_color=DANGER, fill_opacity=0)
                         for _ in range(2)])
            h.add_to_back(g)
            self.glows.append(g)
        self.row.add_updater(self._update_row)
        self.readouts.add_updater(self._update_readouts)
        self.apply()

    # ---- state ------------------------------------------------------------------
    def reveal(self, l):
        return float(np.clip((self.grow.get_value() - self.alphas[l]) / 0.15, 0, 1))

    def state(self):
        dens, std, sat = gain_state(self.g.get_value())
        m = self.bn.get_value()
        if m > 0:
            dens = dens + (BN_PACK[0] - dens) * m
            std = std + (BN_PACK[1] - std) * m
            sat = sat + (BN_PACK[2] - sat) * m
        return dens, std, sat

    def _apply_static_alpha(self, A):
        """Axes, ticks, layer labels and connectors follow `alpha` too. Only pushed when
        alpha changes, so reveal / Create animations at alpha = 1 are left alone."""
        if abs(A - self._a_applied) < 1e-9:
            return
        if self._static is None:     # first fade: remember the fully visible opacities
            parts = [self.row.labels, self.connectors]
            parts += [VGroup(h.axis_line, h.tick_marks, h.tick_labels) for h in self.hists]
            self._static = [m for p in parts for m in _leaves(p)]
            self._static_orig = [(m.get_fill_opacity(), m.get_stroke_opacity()) for m in self._static]
        for m, (fo, so) in zip(self._static, self._static_orig):
            m.set_fill(opacity=fo * A, family=False)
            m.set_stroke(opacity=so * A, family=False)
        self._a_applied = A

    def _update_row(self, row, dt=0.0):
        self.clock += dt
        dens, std, sat = self.state()
        mute = self.mute.get_value()
        horn = self.horn.get_value()
        A = self.alpha.get_value()
        self._apply_static_alpha(A)
        wave = 0.5 + 0.5 * np.cos(2 * PI * self.clock / 0.9)
        for l, h in enumerate(self.hists):
            e = self.reveal(l)
            s = 0.35
            ba = np.clip((e * (1 + s) - self.bin_d) / s, 0, 1)
            ba = ba * ba * (3 - 2 * ba)
            h._apply(np.pad(np.sqrt(dens[l]), self.PAD) * ba, 0.0, std[l], sat[l])
            mu = mute * float(np.clip((0.2 - std[l]) / 0.15, 0, 1))
            body = interpolate_color(ManimColor(ACT), ManimColor(MUTED), mu)
            # outer bins turn DANGER only as the layer passes ~20 % saturated (colour rule)
            k = danger_k(sat[l])
            red = interpolate_color(body, ManimColor(DANGER), k)
            pulse = horn * self.horn_w[l] * wave * k
            hot = interpolate_color(red, ManimColor(INK), 0.45 * pulse)
            fl = float(self.flash[l])
            if fl > 0:
                body = interpolate_color(body, ManimColor(INK), 0.55 * fl)
                hot = interpolate_color(hot, ManimColor(INK), 0.55 * fl)
            for i, bar in enumerate(h.bars):
                bar.set_fill(hot if h.sat_mask[i] else body, opacity=0.9 * A)
            for g, i in zip(self.glows[l], (self.PAD, self.PAD + 49)):
                bar = h.bars[i]
                bh = bar.height
                w = bar.width * 3.2
                c = bar.get_bottom()
                g.set_points_as_corners([c + LEFT * w / 2, c + RIGHT * w / 2, c + RIGHT * w / 2 + UP * bh,
                                         c + LEFT * w / 2 + UP * bh, c + LEFT * w / 2])
                strength = float(np.clip((bh - 0.05) / (0.5 * h.h), 0, 1))
                g.set_fill(DANGER, opacity=k * strength * (0.16 + 0.2 * pulse) * A)

    def _update_readouts(self, ro, dt=0.0):
        _, std, sat = self.state()
        A = self.alpha.get_value()
        for l in range(5):
            e = smooth(self.reveal(l))
            s, p = self.std_nums[l], self.sat_nums[l]
            s.set_value(std[l] * e)
            p.set_value(sat[l] * e)
            s.set_fill(DIM, opacity=min(1, 3 * e) * A)
            p.set_fill(DANGER if sat[l] * e >= SAT_DANGER else DIM, opacity=min(1, 3 * e) * A)
        self.headers.set_fill(opacity=min(1, 3 * self.reveal(0)) * A)

    def apply(self):
        self._update_row(self.row, 0.0)
        self._update_readouts(self.readouts, 0.0)

    def panel(self, l):
        return VGroup(self.hists[l], self.row.labels[l], self.std_nums[l], self.sat_nums[l])


def layer_sweep(H, color=ACT, **kw):
    """'layer after layer': connectors and layer labels light up one after another."""
    cons = [(c, [d for d in c.submobjects]) for c in H.connectors]
    labs = list(H.row.labels)
    c0, c1 = ManimColor(FAINT), ManimColor(color)

    def upd(m, a):
        for l in range(5):
            t = float(np.clip((a - 0.15 * l) / 0.4, 0, 1))
            t = there_and_back(t) if 0 < t < 1 else 0.0
            for d in cons[l][1]:
                d.set_stroke(interpolate_color(c0, c1, t), width=2 + 2 * t)
            labs[l].set_fill(interpolate_color(ManimColor(DIM), ManimColor(INK), t))

    return ComponentAnimation(H.connectors, upd, **kw)


def halving_chips(H):
    """Four DIM '×½' chips between neighbouring std readouts (under the Linear layer that
    does the halving). Real ratios at gain 1/2: 0.49, 0.50, 0.50, 0.51."""
    chips = VGroup()
    for k in range(4):
        a, c = H.std_nums[k], H.std_nums[k + 1]
        chip = txt("×½", size=SIZE_TINY, color=DIM)
        chip.move_to([(a.get_center()[0] + c.get_center()[0]) / 2, a.get_center()[1], 0])
        chips.add(chip.set_fill(opacity=0))
    return chips


def halving_pop(H, chips, **kw):
    """Chip k pops in (scale overshoot) as layer_sweep lights layer k+1; that layer's bars
    flash as it lands. Run alongside layer_sweep with the same run_time."""
    base_w = [c.width for c in chips]
    land = [0.32 + 0.15 * k for k in range(4)]     # layer_sweep peaks at 0.2 + 0.15 l

    def upd(m, a):
        for k, c in enumerate(chips):
            u = float(np.clip((a - land[k] + 0.09) / 0.09, 0, 1))
            c.set_fill(opacity=u)
            c.scale_to_fit_width(base_w[k] * (0.55 + 0.45 * smooth(u) + 0.3 * np.sin(PI * u)))
            H.flash[k + 1] = max(0.0, 1 - abs(a - land[k]) / 0.13) if a < 1 else 0.0

    def done(m):
        H.flash[:] = 0.0
        for k, c in enumerate(chips):
            c.scale_to_fit_width(base_w[k]).set_fill(opacity=1)

    return ComponentAnimation(chips, upd, on_finish=done, **kw)


def chip_flip(num, v, **kw):
    """LiveNumber jumps to the next real stop: fades out, swaps at the midpoint, fades in
    (no meaningless in-between multipliers)."""
    v0 = num.get_value()

    def upd(m, a):
        m.set_value(v0 if a < 0.5 else v)
        m.set_fill(opacity=abs(2 * a - 1))

    return ComponentAnimation(num, upd, on_finish=lambda m: m.set_value(v).set_fill(opacity=1), **kw)


def dial_flash(dial, color=STAT, **kw):
    """The dial's rim and value glow once (there and back): 'the gain did not change'."""
    face, val = dial.face, dial.value_text
    c0, w0, v0 = face.get_stroke_color(), face.get_stroke_width(), ManimColor(INK)

    def upd(m, a):
        t = there_and_back(a)
        face.set_stroke(interpolate_color(ManimColor(c0), ManimColor(color), t), width=w0 + 3 * t)
        val.set_fill(interpolate_color(v0, ManimColor(color), t))

    return ComponentAnimation(dial, upd, **kw)


# -----------------------------------------------------------------------------
# b04: spread through depth on a log axis (two lanes, five layer gates each)
# -----------------------------------------------------------------------------
class SpreadPlot(VGroup):
    LO, HI = -2, 3

    def __init__(self, xa=0.75, xr=6.3, y0=-2.45, y1=0.2):
        super().__init__()
        self.xa, self.xr, self.y0, self.y1 = xa, xr, y0, y1
        self.axis = Line([xa, y0, 0], [xa, y1, 0], color=AXIS, stroke_width=2)
        self.base = Line([xa, y0, 0], [xr, y0, 0], color=AXIS, stroke_width=2)
        self.ticks, self.tick_labels = VGroup(), VGroup()
        for k, s in zip(range(self.LO, self.HI + 1), ["0.01", "0.1", "1", "10", "100", "1000"]):
            y = self.Y(10.0 ** k)
            self.ticks.add(Line([xa - 0.07, y, 0], [xa, y, 0], color=AXIS, stroke_width=2))
            self.tick_labels.add(txt(s, size=SIZE_TINY, color=DIM).next_to([xa - 0.07, y, 0], LEFT, buff=0.1))
        self.one_line = DashedLine([xa, self.Y(1), 0], [xr, self.Y(1), 0], color=FAINT, stroke_width=1.5,
                                   dash_length=0.08)
        self.title = txt("spread (std), log scale", size=SIZE_SMALL, color=DIM)
        self.title.next_to([xa, y1, 0], UP, buff=0.18).align_to([xa - 0.45, 0, 0], LEFT)
        # lane 1 hugs the axis, lane 2 ends 0.25 inside xr: the gap between them holds the cap tag
        pitch = 0.38
        self.lane_x = [[xa + 0.45 + pitch * k for k in range(5)],
                       [xr - 0.25 - pitch * (4 - k) for k in range(5)]]
        self.gates, self.layer_nums = VGroup(), VGroup()
        for xs in self.lane_x:
            for k, x in enumerate(xs):
                self.gates.add(DashedLine([x, y0, 0], [x, y1, 0], color=FAINT, stroke_width=1.5,
                                          dash_length=0.06))
                self.layer_nums.add(txt(str(k + 1), size=SIZE_TINY, color=DIM).next_to([x, y0, 0], DOWN, buff=0.1))
        lt0 = txt("gain 1/2", size=SIZE_SMALL, color=ACT)
        lt1 = txt("gain 3", size=SIZE_SMALL, color=INK)
        lab_y = y0 - 0.55
        lt0.move_to([np.mean(self.lane_x[0]), lab_y, 0])
        lt1.move_to([np.mean(self.lane_x[1]), lab_y, 0])
        align_baselines(lt0, lt1)
        self.sub_y = text_baseline(lt1) - 0.3          # baseline of the line under the lane titles
        self.sub1 = txt("no tanh", size=SIZE_TINY, color=DIM)
        self.sub1.move_to([np.mean(self.lane_x[1]), 0, 0])
        align_baselines(self.sub1, y=self.sub_y)
        self.lane_titles = VGroup(lt0, lt1, self.sub1)
        self.frame = VGroup(self.gates, self.one_line, self.axis, self.base, self.ticks, self.tick_labels,
                            self.layer_nums, self.lane_titles, self.title)
        self.add(self.frame)
        # bars: 5 per lane (left = shrinking gain 1/2, right = growing linear gain 3)
        self.vals = [SHRINK, GROW]
        self.bw = 0.27
        self.bars = [VGroup(), VGroup()]
        self.outlines = VGroup()
        for lane in range(2):
            for k in range(5):
                r = Polygon(*self._corners(self.lane_x[lane][k], self.vals[lane][k]), stroke_width=0)
                r.set_fill(ACT, opacity=0)
                self.bars[lane].add(r)
        for k in range(5):
            o = DashedVMobject(Polygon(*self._corners(self.lane_x[1][k], GROW[k]), color=MUTED, stroke_width=2),
                               num_dashes=24)
            o.set_stroke(opacity=0)
            self.outlines.add(o)
        self.movers = VGroup(*[Polygon(*self._corners(self.lane_x[l][0], self.vals[l][0]), stroke_width=0)
                               .set_fill(ACT, opacity=0) for l in range(2)])
        self.readouts = VGroup(*[LiveNumber(self.vals[l][0], fmt=spread_fmt, size=SIZE_SMALL,
                                            color=ACT if l == 0 else INK, font=SANS, align="center")
                                 .set_fill(opacity=0) for l in range(2)])
        self.add(self.outlines, self.bars[0], self.bars[1], self.movers, self.readouts)
        self.pos = [ValueTracker(-1.0), ValueTracker(-1.0)]
        self.cap = ValueTracker(0.0)
        self.settle = ValueTracker(0.0)
        # the tanh ceiling spans lane 2 only (the lane it changes), tagged at its left end
        self.cx0 = self.lane_x[1][0] - 0.35
        self.ceiling = Line([self.cx0, self.Y(10 ** self.HI), 0], [xr, self.Y(10 ** self.HI), 0], color=INK,
                            stroke_width=4).set_stroke(opacity=0)
        self.ceil_tag = txt("tanh cap ±1", size=SIZE_TINY, color=INK).set_fill(opacity=0)
        self.add(self.ceiling, self.ceil_tag)

    def legend(self):
        """Lane 2's 'no tanh' subtitle becomes this legend once the capped bars settle.
        Returns (target for self.sub1, new parts to fade in)."""
        red_sw = Square(0.16, stroke_width=0, fill_color=DANGER, fill_opacity=0.9)
        red_t = txt("with tanh: saturated", size=SIZE_TINY, color=DANGER)
        dash_sw = DashedVMobject(Square(0.16, color=MUTED, stroke_width=2), num_dashes=8)
        no_t = txt("no tanh", size=SIZE_TINY, color=DIM)
        row = VGroup(red_sw, red_t, dash_sw, no_t).arrange(RIGHT, buff=0.08)
        VGroup(dash_sw, no_t).shift(RIGHT * 0.22)
        align_baselines(red_t, no_t, y=self.sub_y)
        for sw, t in ((red_sw, red_t), (dash_sw, no_t)):
            sw.set_y(self.sub_y + 0.065)
        row.align_to([self.xr, 0, 0], RIGHT)
        return no_t, VGroup(red_sw, red_t, dash_sw)

    def Y(self, v):
        lv = np.log10(max(v, 10.0 ** self.LO))
        return self.y0 + (lv - self.LO) / (self.HI - self.LO) * (self.y1 - self.y0)

    def _corners(self, x, v, top=None):
        w = self.bw / 2
        yt = self.Y(v) if top is None else top
        yt = max(yt, self.y0 + 0.004)
        return [[x - w, self.y0, 0], [x + w, self.y0, 0], [x + w, yt, 0], [x - w, yt, 0]]

    def _set_rect(self, r, x, top):
        r.set_points_as_corners(self._corners(x, 1, top) + [self._corners(x, 1, top)[0]])

    def lane_state(self, lane):
        """(x, log10 value, mover opacity) for the travelling bar of `lane`."""
        p = self.pos[lane].get_value()
        xs, lv = self.lane_x[lane], np.log10(self.vals[lane])
        if p <= 0:
            e = p + 1
            return xs[0], self.LO + (lv[0] - self.LO) * e, min(1, 4 * e)
        k = min(int(p), 3)
        f = p - k
        return xs[k] + (xs[k + 1] - xs[k]) * f, lv[k] + (lv[k + 1] - lv[k]) * f, 1.0

    def update_plot(self, m=None, dt=0.0):
        cap, settle = self.cap.get_value(), self.settle.get_value()
        ceil_y = self.Y(10 ** self.HI) + 0.12 + (self.Y(1) - self.Y(10 ** self.HI) - 0.12) * smooth(cap)
        self.ceiling.put_start_and_end_on([self.cx0, ceil_y, 0], [self.xr, ceil_y, 0])
        # tag rides on the ceiling's left end, centred in the gap between lane 1's last gate
        # and lane 2's first bar (fades in once clear of the plot title)
        gap_x = 0.5 * (self.lane_x[0][-1] + self.lane_x[1][0] - self.bw / 2)
        self.ceil_tag.move_to([gap_x, ceil_y + 0.07, 0], aligned_edge=DOWN)
        self.ceil_tag.set_fill(interpolate_color(ManimColor(INK), ManimColor(DANGER), settle),
                               opacity=float(np.clip((cap - 0.45) / 0.35, 0, 1)))
        for lane in range(2):
            x, lv, op = self.lane_state(lane)
            p = self.pos[lane].get_value()
            top = self.Y(10 ** lv)
            if lane == 1 and cap > 0:
                top = min(top, ceil_y)
            self._set_rect(self.movers[lane], x, top)
            mover_op = op if (p < 4 - 1e-6) else 0.0
            self.movers[lane].set_fill(ACT, opacity=0.9 * mover_op)
            ro = self.readouts[lane]
            ro.set_value(10 ** lv)
            ro.move_to([x, top + (0.34 if lane == 0 else 0.22), 0])
            ro.set_fill(opacity=op if p > -1 else 0.0)
            for k in range(5):
                bar = self.bars[lane][k]
                v = self.vals[lane][k]
                t = self.Y(v)
                if lane == 1:
                    if cap > 0:
                        t = min(t, ceil_y)
                    if settle > 0:
                        t = t + (self.Y(CAPPED[k]) - t) * settle
                self._set_rect(bar, self.lane_x[lane][k], t)
                if k < 4:
                    vis = float(np.clip((p - k) / 0.25, 0, 1))
                    op_k = vis * (0.45 + 0.45 * float(np.clip((p - 3.55) / 0.45, 0, 1)))
                else:
                    op_k = 0.9 if p >= 4 - 1e-6 else 0.0
                col = ACT
                if lane == 1 and settle > 0:
                    col = interpolate_color(ManimColor(ACT), ManimColor(DANGER), settle)
                bar.set_fill(col, opacity=op_k)
            if lane == 1:
                ro_col = interpolate_color(ManimColor(INK), ManimColor(MUTED), min(1, 2 * cap))
                ro.set_fill(ro_col)
                if p >= 4 - 1e-6:   # final readout sits on the uncapped outline top
                    ro.move_to([self.lane_x[1][4], self.Y(GROW[4]) + 0.22, 0])
        for k, o in enumerate(self.outlines):
            t = self.Y(GROW[k])
            show = float(np.clip((t - ceil_y) / 0.25, 0, 1)) if cap > 0 else 0.0
            o.set_stroke(opacity=0.9 * show)

    def trend(self, lane):
        if lane == 0:
            pts = [[x, self.Y(v), 0] for x, v in zip(self.lane_x[0], SHRINK)]
        else:
            pts = [[x, self.Y(v), 0] for x, v in zip(self.lane_x[1], GROW)]
        line = VMobject(stroke_color=INK, stroke_width=3.5).set_points_as_corners(pts)
        return DashedVMobject(line, num_dashes=18).set_stroke(INK, width=3.5, opacity=1)

    def gate_tags(self):
        """'×½' (lane 1) / '×3' (lane 2) between neighbouring gates, above the step; tag k
        appears as the lane's mover lands on gate k+1. Two top-level VGroups (one per lane),
        driven by self.pos. Real per-layer ratios: 0.49-0.51 and 3.04-3.09."""
        lanes = []
        for lane, (lab, col) in enumerate((("×½", ACT), ("×3", INK))):
            xs, vals = self.lane_x[lane], self.vals[lane]
            g = VGroup()
            for k in range(4):
                t = txt(lab, size=SIZE_TINY, color=col)
                y = self.Y(vals[k]) + 0.78 if lane == 0 else self.Y(vals[k + 1]) + 0.55
                g.add(t.move_to([0.5 * (xs[k] + xs[k + 1]), y, 0]).set_fill(opacity=0))

            def upd(m, lane=lane):
                p = self.pos[lane].get_value()
                for k, t in enumerate(m):
                    t.set_fill(opacity=float(np.clip((p - k - 0.7) / 0.3, 0, 1)))

            g.add_updater(upd)
            lanes.append(g)
        return lanes

    def tallies(self):
        """'compound': each lane's four factors multiplied out, with the real end-to-end
        change under it. Returns (formula lines, data lines), one entry per lane."""
        f0 = math(r"(1/2)^{4} = 1/16", font_size=22, color=ACT)
        f1 = math(r"3^{4} = 81", font_size=22, color=INK)
        d0 = txt(f"{spread_fmt(SHRINK[0])} → {spread_fmt(SHRINK[4])}  (÷{SHRINK[0] / SHRINK[4]:.0f})",
                 size=SIZE_TINY, color=DIM)
        d1 = txt(f"{spread_fmt(GROW[0])} → {spread_fmt(GROW[4])}  (×{GROW[4] / GROW[0]:.0f})",
                 size=SIZE_TINY, color=DIM)
        # lane 1: above its bars, left-aligned just inside the axis
        f0.move_to([0, -0.4, 0]).align_to([self.xa + 0.2, 0, 0], LEFT)
        d0.next_to(f0, DOWN, buff=0.1).align_to(f0, LEFT)
        # lane 2: up-left of its rising outlines, right-aligned over its third bar
        x_r = self.lane_x[1][2] + 0.1
        f1.move_to([0, 0.17, 0]).align_to([x_r, 0, 0], RIGHT)
        d1.next_to(f1, DOWN, buff=0.1).align_to([x_r, 0, 0], RIGHT)
        return [f0, f1], [d0, d1]


def hop_rate(n):
    """Rate function for a tracker that moves n units with an ease-in/out per unit."""
    def r(t):
        s = t * n
        k = min(int(s), n - 1)
        return (k + smooth(s - k)) / n
    return r


# -----------------------------------------------------------------------------
# the scene
# -----------------------------------------------------------------------------
class Ch01ColdOpen(NarratedScene):
    chapter = "ch01"

    # ---- helpers -------------------------------------------------------------------
    def at(self, b, word, nth=1, lead=0.0):
        """Wait until `lead` seconds before `word`."""
        dt = b.at(word, nth) - lead - b.elapsed
        if dt > 1 / 30:
            self.wait(dt)

    def construct(self):
        self.build()
        self.b01()
        self.b02()
        self.b03()
        self.b04()
        self.b05()
        self.pad_audio_to_end()

    def pad_audio_to_end(self, secs=0.5):
        """End the audio track exactly at the last frame (a silent clip), so the chapter's
        audio and video streams have the same length when chapters are concatenated."""
        import wave
        path = MEDIA_DIR / self.chapter / "pad_silence.wav"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24000)
                w.writeframes(b"\x00\x00" * int(24000 * secs))
        self.add_narration(str(path), time_offset=-secs)

    # ---- objects ---------------------------------------------------------------------
    def build(self):
        rng = np.random.default_rng(27)
        logits = rng.normal(0.0, LOGIT_STD, 27)
        self.probs = np.exp(logits) / np.exp(logits).sum()
        strip = NetworkStrip(logits=self.probs).shift(UP * 2.0)
        self.strip = strip
        # the embedding table C (27 x 10), N(0,1) at init
        self.C = np.random.default_rng(10).standard_normal((27, 10))
        self.emb_vals = np.concatenate([self.C[CHARS.index(c)] for c in EX["context"]])
        for cell in strip.emb:          # empty until the lookups land
            cell.set_fill(PANEL_2, opacity=1)
        self.H = LayerHists(strip)

    # ---- b01: the network ------------------------------------------------------------
    def b01(self):
        strip = self.strip
        with self.beat("b01") as b:
            # the strip draws left to right; the corner chapter label comes with it
            # (no chapter card in the cold open: ch02 opens with its own card)
            lab = ChapterLabel(1, "Deep nets break")
            self.chapter_label = lab
            self.wait(0.1)
            self.play(sweep_reveal(strip, soft=0.1, run_time=1.5, rate_func=linear),
                      FadeIn(lab, shift=0.1 * RIGHT, run_time=0.8))
            # BN slots: removed for now
            y_br = strip.linears[0].get_bottom()[1] - 0.22
            sx = [s.get_center()[0] for s in strip.slots]
            prongs = VGroup(*[Line([x, s.get_bottom()[1] - 0.06, 0], [x, y_br, 0], color=MUTED, stroke_width=2)
                              for x, s in zip(sx, strip.slots)])
            bar = Line([sx[0], y_br, 0], [sx[-1], y_br, 0], color=MUTED, stroke_width=2)
            tag = txt("batch norm: removed for now", size=SIZE_SMALL, color=MUTED)
            tag.next_to(bar, DOWN, buff=0.14)
            removed = VGroup(prongs, bar, tag)
            # the example word and the embedding table (right of the word, so the rows stay legible)
            word = mono(EX["word"], size=30, color=DIM)
            word.move_to([-5.15, 0.3, 0])
            ctx = VGroup(*word[2:5])
            cw = 0.125
            grid = VGroup()
            for i in range(27):
                for j in range(10):
                    v = self.C[i, j]
                    sq = Square(cw * 0.86, stroke_width=0)
                    sq.set_fill(WEIGHT, opacity=float(0.12 + 0.62 * min(abs(v) / 2.5, 1)))
                    sq.move_to([j * cw, -i * cw, 0])
                    grid.add(sq)
            grid.move_to([-3.6, 0.25, 0], aligned_edge=UL)
            c_lab = txt("C (27×10)", size=SIZE_TINY, color=DIM).next_to(grid, RIGHT, buff=0.2).align_to(grid, DOWN)
            self.at(b, "batch", lead=0.1)
            self.play(slot_glow(strip, color=INK, run_time=1.1), FadeIn(removed, shift=0.08 * UP, run_time=0.6),
                      Succession(Wait(0.5), FadeIn(word, shift=0.1 * DOWN, run_time=0.45)))
            self.at(b, "Three", lead=0.5)
            # tiles lift out of the context letters
            tiles = VGroup()
            for k, letter in enumerate(ctx):
                box = RoundedRectangle(width=0.42, height=0.5, corner_radius=0.08, stroke_color=INK,
                                       stroke_width=2.5, fill_color=PANEL, fill_opacity=1)
                lt = letter.copy().set_color(INK)
                box.move_to(lt)
                tile = VGroup(box, lt)
                tile.move_to([ctx.get_center()[0] + (k - 1) * 0.62, word.get_bottom()[1] - 0.48, 0])
                tiles.add(tile)
            self.play(LaggedStart(*[FadeIn(t, target_position=l.get_center(), scale=0.5)
                                    for t, l in zip(tiles, ctx)], lag_ratio=0.2),
                      *[l.animate.set_color(INK) for l in ctx], FadeIn(grid, lag_ratio=0.002), FadeIn(c_lab),
                      run_time=0.7)
            rows = [CHARS.index(c) for c in EX["context"]]
            row_boxes = VGroup()
            row_labs = VGroup()
            # rows a=1 and b=2 are adjacent: fan their labels apart slightly so they don't touch
            fan = {0: 0.06, 1: -0.06, 2: 0.0}
            for k, r in enumerate(rows):
                cells = VGroup(*grid[r * 10:(r + 1) * 10])
                row_boxes.add(SurroundingRectangle(cells, color=INK, stroke_width=2, buff=0.02,
                                                   corner_radius=0.02))
                rl = mono(EX["context"][k], size=SIZE_TINY, color=INK)
                rl.move_to([grid.get_left()[0] - 0.2, 0, 0])
                align_baselines(rl, y=cells.get_center()[1] - 0.05 + fan[k])
                row_labs.add(rl)
            # each tile drops into its row: the box becomes the row box, the letter its label
            self.play(LaggedStart(*[AnimationGroup(ReplacementTransform(t[0], rb), ReplacementTransform(t[1], rl))
                                    for t, rb, rl in zip(tiles, row_boxes, row_labs)], lag_ratio=0.18),
                      FadeOut(removed, run_time=0.5), run_time=0.85)
            self.remove(*row_boxes, *row_labs)
            self.add(row_boxes, row_labs)
            # rows pull out as ACT vectors
            self.at(b, "embedded", lead=0.1)
            vecs = VGroup()
            for k, r in enumerate(rows):
                v = VGroup()
                for j in range(10):
                    val = self.C[r, j]
                    sq = grid[r * 10 + j].copy()
                    sq.set_fill(ACT, opacity=float(0.3 + 0.65 * min(abs(val) / 2.5, 1)))
                    v.add(sq)
                vecs.add(v)
            targets = []
            for k, v in enumerate(vecs):
                tv = v.copy().scale(1.25).move_to([-1.15, -0.25 - 0.42 * k, 0])
                targets.append(tv)
            self.play(*[Transform(v, t) for v, t in zip(vecs, targets)],
                      row_boxes.animate.set_stroke(opacity=0.0), run_time=0.7)
            # ... rotate and fly into the 30-cell emb column
            emb_targets = []
            for k, v in enumerate(vecs):
                cells = VGroup()
                for j in range(10):
                    c = strip.emb[k * 10 + j].copy()
                    c.set_fill(ACT, opacity=float(0.3 + 0.65 * min(abs(self.emb_vals[k * 10 + j]) / 2.5, 1)))
                    cells.add(c)
                emb_targets.append(cells)
            self.play(LaggedStart(*[Transform(v, t, path_arc=-0.6) for v, t in zip(vecs, emb_targets)],
                                  lag_ratio=0.12), run_time=0.95)
            for k, cell in enumerate(strip.emb):
                cell.set_fill(ACT, opacity=float(0.3 + 0.65 * min(abs(self.emb_vals[k]) / 2.5, 1)))
            self.remove(*vecs)
            # forward pass through six Linear layers with tanh between
            self.play(strip_pulse(strip, run_time=2.75),
                      Succession(Wait(0.3), AnimationGroup(FadeOut(grid), FadeOut(c_lab), FadeOut(row_boxes), FadeOut(row_labs),
                                                           run_time=0.6)))
            # 27 scores: the logit column unfolds into a labelled row
            n = 27
            pitch, bw = 0.3, 0.16
            x0 = -1.95
            base_y = -2.55
            pm = self.probs.max()
            zoom = VGroup()
            for k in range(n):
                hgt = 1.45 * self.probs[k] / pm
                r = Rectangle(width=bw, height=hgt, stroke_width=0, fill_color=ACT, fill_opacity=0.85)
                r.move_to([x0 + k * pitch, base_y + hgt / 2, 0])
                zoom.add(r)
            letters = mono(CHARS, size=SIZE_SMALL, color=DIM)      # one Text: one shared baseline
            letters.shift(UP * (base_y - 0.3 - text_baseline(letters)))
            for k, g in enumerate(letters):
                g.set_x(x0 + k * pitch)
            src = strip.logits.copy()
            lz = strip.logits
            lines = VGroup(
                Line(lz.get_corner(DL) + DOWN * 0.05, zoom.get_corner(UL) + UP * 0.12 + LEFT * 0.1, color=FAINT,
                     stroke_width=1.5),
                Line(lz.get_corner(DR) + DOWN * 0.05, zoom.get_corner(UR) + UP * 0.12 + RIGHT * 0.1, color=FAINT,
                     stroke_width=1.5))
            cap = txt("scores → softmax: each ≈ 1/27", size=SIZE_SMALL, color=DIM)
            cap.next_to(zoom, UP, buff=0.3)
            self.at(b, "Out", lead=0.05)
            self.play(Transform(src, zoom, lag_ratio=0.015, path_arc=-0.5), Create(lines), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(l, shift=0.06 * UP) for l in letters], lag_ratio=0.03),
                      FadeIn(cap), run_time=0.7)
            # the target letter for this context
            ti = EX["target_index"]
            ring = RoundedRectangle(width=0.27, height=0.4, corner_radius=0.08, color=HILITE, stroke_width=2.5)
            ring.move_to([letters[ti].get_center()[0], base_y - 0.24, 0])
            t1 = txt("target:", size=SIZE_TINY, color=INK)
            t2 = mono(EX["target"], size=SIZE_SMALL, color=INK).next_to(t1, RIGHT, buff=0.1)
            align_baselines(t1, t2)
            tlab = VGroup(t1, t2).next_to(ring, DOWN, buff=0.12)
            nxt = word[5]
            # ring on 'one (per next letter)', so the target holds ~1 s (b02 waits 0.3 s too)
            self.at(b, "one", lead=0.15)
            self.play(Create(ring), FadeIn(tlab, shift=0.05 * UP), src[ti].animate.set_fill(INK, opacity=1),
                      nxt.animate.set_color(INK), letters[ti].animate.set_color(INK), run_time=0.6)
            self.b01_out = VGroup(src, lines, letters, cap, ring, tlab, word)
            self.zoom_src = src

    # ---- b02: histograms under each tanh -------------------------------------------
    def b02(self):
        strip, H = self.strip, self.H
        with self.beat("b02") as b:
            back = strip.logits.copy()
            self.wait(0.3)                      # hold the 'target: l' strip a moment longer
            # the zoom folds back while the tanh glyphs flash on 'Under each tanh'
            self.play(Transform(self.zoom_src, back),
                      FadeOut(VGroup(*[m for m in self.b01_out if m is not self.zoom_src])),
                      tanh_flash(strip), Create(H.connectors, lag_ratio=0.15), run_time=0.8)
            self.remove(self.zoom_src)
            # histograms grow as a pulse passes each tanh
            self.at(b, "histogram", lead=0.1)

            def grow(a):
                H.grow.set_value(-0.02 + 1.2 * a)

            self.play(reveal_parts(H.row, [H.row.labels] + [VGroup(h.axis_line, h.tick_marks, h.tick_labels)
                                                             for h in H.hists], run_time=0.45))
            self.add(H.readouts)
            foot = txt(f"each histogram: 100 neurons × {N_PER_LAYER // 100:,} real contexts, at init"
                       " · saturated = |tanh| > 0.97", size=SIZE_TINY, color=DIM)
            foot.move_to([H.hists[2].axis_line.get_center()[0], FOOT_Y, 0])
            self.foot = foot
            # y-scale note beside the first panel, like an axis label
            sq = VGroup(txt("bar height", size=SIZE_TINY, color=DIM), txt("∝ √count", size=SIZE_TINY, color=DIM))
            sq.arrange(DOWN, aligned_edge=RIGHT, buff=0.08)
            h0 = H.hists[0]
            sq.move_to([0, (h0.axis_line.get_center()[1] + h0.x_to_point(0, H.Y_MAX)[1]) / 2, 0])
            sq.align_to([H.x_head, 0, 0], RIGHT)
            self.sqrt_tag = sq
            self.play(strip_pulse(strip, run_time=2.6, on_alpha=grow),
                      Succession(Wait(1.0), FadeIn(VGroup(foot, sq), run_time=0.6)))
            H.grow.set_value(1.5)
            # the gain dial: 5/3, the recommended gain for tanh; the gain IS the weight scale
            dial = GainDial(5 / 3, fmt=gain_fmt)
            dial.move_to(DIAL_HOME)
            dial.set_value(0.0)
            self.dial = dial
            self.dial_sub = txt("weight scale", size=SIZE_TINY, color=DIM).next_to(dial, DOWN, buff=0.1)
            self.at(b, "recommended", lead=0.2)
            self.play(FadeIn(dial, scale=0.9), FadeIn(self.dial_sub), run_time=0.4)
            self.play(dial.animate_to(5 / 3, run_time=0.9))
            dial.add_updater(lambda d: d.set_value(H.g.get_value()))
            # layer one runs hot
            self.at(b, "layer", lead=0.05)
            box = focus_box(VGroup(H.hists[0], H.row.labels[0], H.sat_nums[0]), buff=0.1)
            why = VGroup(txt("why?", size=SIZE_TINY, color=DIM), txt("chapter 3", size=SIZE_TINY, color=DIM))
            why.arrange(DOWN, buff=0.08)
            # inside the box, in the empty space between layer 1's horns
            why.move_to([h0.axis_line.get_center()[0], h0.x_to_point(0, H.Y_MAX)[1] - 0.18, 0], aligned_edge=UP)
            H.horn_w = np.array([1.0, 0, 0, 0, 0])
            self.play(Create(box), FadeIn(why), H.horn.animate.set_value(1.0), run_time=0.6)
            self.b02_box = VGroup(box, why)

    # ---- b03: turn the gain down, then up ------------------------------------------
    def b03(self):
        H, dial = self.H, self.dial
        # 13.2 s: 1 s of the pad after the narration carries the exit to b04's formula view
        with self.beat("b03", min_dur=13.2) as b:
            foot2 = txt("real data at gains 1/2, 1, 5/3, 3; in-between frames interpolate",
                        size=SIZE_TINY, color=DIM).move_to(self.foot)
            self.play(FadeOut(self.b02_box), H.horn.animate.set_value(0.0), FadeOut(self.foot),
                      FadeIn(foot2), run_time=0.45)
            self.foot = foot2
            H.horn_w = np.ones(5)
            self.at(b, "scale", lead=0.15)
            self.play(H.g.animate.set_value(1.0), run_time=1.1, rate_func=smooth)
            self.wait(0.25)
            self.play(H.g.animate.set_value(0.5), run_time=1.5, rate_func=smooth)
            # layer after layer: each deeper layer is narrower. A '×½' chip pops under each
            # Linear layer in turn and the next panel's bars flash as it lands
            self.at(b, "layer", lead=0.1)
            chips = halving_chips(H)
            self.add(chips)
            self.play(layer_sweep(H), halving_pop(H, chips), run_time=1.6)
            # deepest layers barely say anything
            self.at(b, "deepest", lead=0.2)
            box5 = focus_box(VGroup(H.std_nums[3], H.std_nums[4]), buff=0.1, color=MUTED, width=2)
            self.play(H.mute.animate.set_value(1.0), Create(box5), run_time=1.4)
            # turn it up: 1/2 -> 1 -> 5/3 -> 3
            self.at(b, "Turn", nth=2, lead=0.05)
            self.play(H.mute.animate.set_value(0.0), FadeOut(box5), FadeOut(chips), H.g.animate.set_value(1.0),
                      run_time=0.65, rate_func=smooth)
            self.wait(0.12)
            self.play(H.g.animate.set_value(5 / 3), run_time=0.55, rate_func=smooth)
            self.wait(0.12)
            self.play(H.g.animate.set_value(3.0), run_time=0.75, rate_func=smooth)
            self.at(b, "plus", lead=0.25)
            self.play(H.horn.animate.set_value(1.0), run_time=0.4)
            # the pause after 'plus and minus one': exit to the formula view. The whole
            # histogram view (bars, readouts, axes, labels) fades together through H.alpha;
            # the dial fades out here and back in at its b04 spot (it never crosses the panels)
            self.wait(max(0.0, b.dur - 1.0 - b.elapsed))
            self.strip_fader = Fader(self.strip)
            self.play(self.strip_fader.to(0.2), H.alpha.animate.set_value(0.0),
                      FadeOut(VGroup(self.foot, self.sqrt_tag)), FadeOut(VGroup(self.dial_sub, dial)),
                      run_time=1.0, rate_func=smooth)
            H.horn.set_value(0.0)

    # ---- b04: why depth is unforgiving ----------------------------------------------
    DIAL_SMALL = 0.85                   # the dial is a little smaller in b04's left column

    def b04(self):
        strip, H, dial = self.strip, self.H, self.dial
        with self.beat("b04") as b:
            dial_spot = np.array([-6.05, -2.70, 0])
            P = SpreadPlot()
            P.add_updater(P.update_plot)
            P.update_plot()
            self.P = P
            self.add(P)
            self.tags = P.gate_tags()
            self.add(*self.tags)
            dial.scale(self.DIAL_SMALL).move_to(dial_spot)
            self.play(Create(P.axis), Create(P.base), FadeIn(P.ticks), FadeIn(P.tick_labels), FadeIn(P.title),
                      Create(P.gates, lag_ratio=0.05), FadeIn(P.layer_nums), FadeIn(P.lane_titles),
                      FadeIn(P.one_line), FadeIn(dial, scale=0.9), run_time=1.0)
            # Var(y) = n_in Var(w) Var(x)
            eq1 = math(r"\mathrm{Var}(y) = n_{\mathrm{in}}\,\mathrm{Var}(w)\,\mathrm{Var}(x)", font_size=34,
                       tex_to_color={"y": ACT, "x": ACT, "w": WEIGHT})
            eq1.move_to([-6.5, 0.23, 0], aligned_edge=LEFT)
            eq2 = math(r"n_{\mathrm{in}}\,\mathrm{Var}(w) = g^{2}", font_size=34, tex_to_color={"w": WEIGHT})
            eq2.shift(eq1[7].get_left() - eq2[0].get_left()).shift(DOWN * 0.88)
            self.at(b, "multiplies", lead=0.1)
            self.play(Write(VGroup(*eq1[0:7])), run_time=0.7)
            self.play(Write(VGroup(*eq1[16:22])), run_time=0.5)
            self.at(b, "fan")
            # left column: the formula's footnotes sit right under it, the dial + chip below
            fan = txt("fan in = inputs per neuron (30, then 100)", size=SIZE_SMALL, color=DIM)
            fan.move_to([-6.5, -1.17, 0], aligned_edge=LEFT)
            note = txt("assumes zero-mean, independent weights and inputs", size=SIZE_TINY, color=MUTED)
            note.next_to(fan, DOWN, buff=0.14).align_to(fan, LEFT)
            self.play(Write(VGroup(*eq1[7:10])), FadeIn(fan, shift=0.05 * UP),
                      strip.dim_labels[0].animate(rate_func=there_and_back_with_pause).set_opacity(1.0),
                      strip.dim_labels[1].animate(rate_func=there_and_back_with_pause).set_opacity(1.0),
                      run_time=0.9)
            self.at(b, "weights", lead=0.1)
            self.play(Write(VGroup(*eq1[10:16])), FadeIn(note, shift=0.05 * UP), run_time=0.6)
            # with this init: n_in Var(w) = g^2
            self.at(b, "with", nth=1, lead=0.05)
            part = VGroup(*eq1[7:16]).copy()
            self.play(Transform(part, VGroup(*eq2[0:9])), run_time=0.8)
            self.at(b, "gain", nth=1, lead=0.05)
            # variance x g^2 per layer  ->  std x g per layer (shown, not just implied)
            # (kept short and tight to eq2 so it ends well before the plot's tick labels)
            eq_std = txt("std × g", size=SIZE_TINY, color=DIM)
            eq_std.next_to(eq2, RIGHT, buff=0.22)
            align_baselines(eq_std, y=eq2.baseline)
            self.play(Write(VGroup(*eq2[9:12])), Succession(Wait(0.3), FadeIn(eq_std, run_time=0.4)),
                      run_time=0.7)
            self.remove(part)
            self.add(eq2)
            # chip: fixed-width box sized for its widest value ('1/2'); the number jumps
            # between the real stops (3 -> 1/2 -> 3), never shows in-between multipliers
            chip_t = txt("per Linear layer: spread (std) ×", size=SIZE_SMALL, color=INK)
            chip_n = LiveNumber(3.0, fmt=gain_fmt, size=SIZE_SMALL, color=INK, font=SANS)
            widest = LiveNumber(0.5, fmt=gain_fmt, size=SIZE_SMALL, color=INK, font=SANS)
            for n in (chip_n, widest):
                n.next_to(chip_t, RIGHT, buff=0.12).align_baseline(text_baseline(chip_t))
            chip = VGroup(chip_t, chip_n)
            chip_box = SurroundingRectangle(VGroup(chip_t, widest), buff=0.12, corner_radius=0.1, color=GRID,
                                            stroke_width=1.5, fill_color=PANEL, fill_opacity=1)
            cb = VGroup(chip_box, chip)
            cb.shift(RIGHT * (dial.face.get_right()[0] + 0.38 - chip_box.get_left()[0])
                     + UP * (dial.face.get_center()[1] + 0.24 - chip_box.get_center()[1]))
            # the chip's rule is for the Linear part; tanh then squeezes it (b03 showed 0.66 -> 0.33
            # at gain 1, not x1): pointer to ch03, where tanh's squashing is explained
            tanh_note = txt("tanh then squeezes it (why 5/3 → ch 3)", size=SIZE_TINY, color=DIM)
            tanh_note.next_to(chip_box, DOWN, buff=0.16).align_to(chip_box, LEFT).shift(RIGHT * 0.06)
            self.play(FadeIn(chip_box), FadeIn(chip), FadeIn(tanh_note, shift=0.04 * UP), run_time=0.5)
            # gain 1/2: the spread halves every layer
            self.at(b, "At", nth=1, lead=0.05)
            self.play(H.g.animate.set_value(0.5), chip_flip(chip_n, 0.5), run_time=0.7, rate_func=smooth)
            self.play(P.pos[0].animate(rate_func=hop_rate(5)).set_value(4.0), run_time=2.3)
            # gain 3 (no tanh): it triples. Dial and chip land on 3 first, so every frame of
            # the hop reads 'spread x 3'
            self.at(b, "three", lead=0.25)
            self.play(H.g.animate.set_value(3.0), chip_flip(chip_n, 3.0), run_time=0.35, rate_func=smooth)
            self.play(P.pos[1].animate(rate_func=hop_rate(5)).set_value(4.0), run_time=1.35)
            # until tanh caps it at +-1 (ceiling over lane 2 only, tagged 'tanh cap +-1')
            no_t, legend = P.legend()
            self.play(P.ceiling.animate.set_stroke(opacity=1.0), run_time=0.2)
            self.play(P.cap.animate.set_value(1.0), run_time=0.7, rate_func=linear)
            # lane 2's 'no tanh' subtitle becomes a legend: red = with tanh (saturated), dashed = no tanh
            self.play(P.settle.animate.set_value(1.0), P.ceiling.animate.set_stroke(DANGER),
                      Transform(P.sub1, no_t), FadeIn(legend, shift=0.05 * UP), run_time=0.6)
            self.play(P.ceiling.animate(rate_func=there_and_back).set_stroke(width=8), run_time=0.6)
            self.b04_mobs = VGroup(eq1, eq2, eq_std, fan, note, chip_box, chip, tanh_note, legend)

    # ---- b05: compounding, then batch norm -------------------------------------------
    def b05(self):
        strip, H, dial, P = self.strip, self.H, self.dial, self.P
        with self.beat("b05", min_dur=13.0) as b:
            # 'Small mismatches': each lane's four per-layer factors collect into one tally
            formulas, datas = P.tallies()
            for tg in self.tags:
                tg.clear_updaters()
            self.wait(0.15)
            self.play(*[FadeTransform(tg, f) for tg, f in zip(self.tags, formulas)], run_time=0.9)
            # '... compound exponentially': straight lines on a log axis, plus the real
            # end-to-end change under each tally
            self.at(b, "compound", lead=0.15)
            t0, t1 = P.trend(0), P.trend(1)
            self.play(Create(t0), Create(t1), Succession(Wait(0.4), FadeIn(VGroup(*datas), run_time=0.6)),
                      run_time=1.3)
            # back to the strip at gain 3: the plot and the dial fade out in place, then the
            # histogram view (bars, readouts, axes together via H.alpha) and the dial fade in
            self.at(b, "This", lead=0.3)
            P.clear_updaters()
            H.horn.set_value(1.0)
            self.play(FadeOut(VGroup(P, t0, t1, self.b04_mobs, *formulas, *datas)), FadeOut(dial),
                      self.strip_fader.to(1.0), run_time=0.8)
            dial.scale(1 / self.DIAL_SMALL).move_to(DIAL_HOME)
            self.dial_sub.next_to(dial, DOWN, buff=0.1)
            self.play(H.alpha.animate.set_value(1.0), FadeIn(VGroup(self.sqrt_tag, self.dial_sub, dial)),
                      run_time=0.6, rate_func=smooth)
            # the layer that fixes it
            self.at(b, "layer", lead=0.1)
            self.play(slot_glow(strip, color=STAT, width=4, cycles=2, run_time=2.6))
            # batch normalization
            self.at(b, "batch", lead=0.1)
            self.play(strip.fill_bn(run_time=1.3), H.bn.animate(run_time=1.1).set_value(1.0),
                      H.horn.animate(run_time=0.8).set_value(0.0))
            # every layer is healthy now, and the dial never moved: still gain 3
            still = txt("still gain 3", size=SIZE_TINY, color=DIM).next_to(dial.label, UP, buff=0.18)
            self.play(strip_pulse(strip, run_time=1.05), dial_flash(dial, run_time=0.9),
                      FadeIn(still, shift=0.05 * DOWN, run_time=0.45))
            # bars fly up and assemble into the title; the healthy ~3 % readouts fade, not pop
            self.at(b, "scratch", lead=0.0)
            bars = VGroup(*[bar.copy() for h in H.hists for bar in h.bars if bar.height > 0.03])
            H.row.clear_updaters()
            H.readouts.clear_updaters()
            for h in H.hists:                   # the copies fly; the originals lift off
                for bar in h.bars:
                    bar.set_fill(opacity=0)
            title = txt("Batch Normalization", size=80, color=INK, weight=BOLD).move_to(UP * 0.75)
            sub = txt("built from scratch, on your makemore model", size=SIZE_BODY, color=DIM)
            sub.next_to(title, DOWN, buff=0.55)
            ul = underline(title, buff=0.18)
            self.add(bars)
            self.play(Transform(bars, title, lag_ratio=0.004, run_time=1.3),
                      FadeOut(VGroup(H.readouts, H.connectors), run_time=0.4),
                      FadeOut(VGroup(strip, H.row, dial, still, self.sqrt_tag, self.dial_sub, self.chapter_label),
                              run_time=0.8))
            self.remove(bars)
            self.add(title)
            self.play(Create(ul), FadeIn(sub, shift=0.08 * UP), run_time=0.6)
            # hold the title to the end of the beat (>= 0.8 s)
            self.wait(max(0.8, b.dur - b.elapsed))
        # storyboard: then self.title_card(1, 'Deep nets break', hold=0.5) and fade to BG.
        # Same card and timings; its intro overlaps the title's fade-out so the silent tail
        # stays short (the chapter label is not re-added: the chapter ends here)
        card = TitleCard(1, self.chapter_meta()[1])
        intro = card.intro()
        intro.run_time = 1.6                # as NarratedScene.title_card plays it
        self.play(FadeOut(VGroup(title, ul, sub), run_time=0.6), intro)
        self.wait(0.5)
        self.play(card.outro(), run_time=0.8)
