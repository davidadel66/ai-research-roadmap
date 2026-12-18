"""Chapter 11 - Its effect on training.

b01  Back to the cold open: David's NetworkStrip with empty BN slots, the no-BN gain-3
     horned tanh histograms (41-53 % saturated). A BatchNorm toggle flips on and the
     gold BN blocks snap into the slots.
b02  Every layer snaps into the same shape (BN, ~3 % saturated). The gain dial sweeps
     3 -> 0.5 -> 3 -> 5/3: the BN row is frozen while a ghost no-BN row below goes wild
     (real no-BN stops every 0.1 of gain). BN(cWx) = BN(Wx), "for any weight scale c > 0, e.g. the
     gain": the c divides out -> "scale invariance".
b03  The chapter-3 drift plot returns small: no-BN % saturated climbs over 2,000 steps,
     the BN lines stay flat at 2-3 %.
b04  Karpathy's four diagnostics as a 2x2 dashboard (BN, gain 5/3), filled panel by panel:
     activations (with the |tanh| > 0.97 bands and the 2.6-3.0 % saturated readout),
     activation gradients, weight gradients, log10 update:data ratio. The header says plots
     1-3 are at init on the 1024-example batch (a notebook minibatch of 32 gives other ticks).
b05  Gain cycles 0.2 / 3 / 5/3: plots 1-2 identical, plot 3 widens as the gain shrinks
     (shared axis), plot 4 follows the dial through real lr-0.1 runs (0.2 settles at -1.7,
     5/3 at -2.5, 3 at -2.9). Plot 4 enlarges at gain 0.2 with the 5/3 run drawn under it.
     Retune: same gain 0.2, lr 0.1 -> 0.002 (lr / 50) brings that run down to about -3.
b06  Validation loss 2.080 (BN) vs 2.091 (no BN), "~ the same, one run each", "forgiving, not
     irrelevant". Holds to the end of the narration, then a 0.5 s fade to BG.

Data (all real, VD/precomputed):
  init_stats.json    nobn_tanh_gain{0.5,1,1.667,3}, bn_tanh_gain{0.2,1,1.667,3} at batch 1024:
                     tanh-output histograms, std, % saturated, activation-gradient and
                     weight-gradient histograms, lin2 data/grad std
  depth_drift.json   sat_pct vs step, nobn / bn gain 5/3
  update_ratio.json  ratio[t][lin1..lin5] for bn gain 5/3 lr 0.1, bn gain 0.2 lr 0.1
  ch11_extra.json    (precompute/ch11_extra.py, chapter-local) bn gain 0.2 at lr 0.002, the
                     retuned run; bn lr-0.1 runs at gains 0.5, 1, 3 (plot 4 follows the dial);
                     no-BN init histograms on a gain grid 0.5, 0.6, .., 3.0 (+5/3)
  full_training.json final_eval_mode tr/dev of the 200k-step runs
Between real gain stops the histograms interpolate. The no-BN stops are 0.1 of gain apart,
so every in-between frame is close to a measured one; BN rows barely change with gain.

Render (from VD):
    uv run manim render -qm --disable_caching --media_dir media/ch11 \
        chapters/ch11_effect_on_training.py Ch11EffectOnTraining
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *  # noqa: E402,F403

# =============================================================================
# Data
# =============================================================================
INIT = load_precomputed("init_stats")
DRIFT = load_precomputed("depth_drift")
UPD = load_precomputed("update_ratio")
FULL = load_precomputed("full_training")
EXTRA = load_precomputed("ch11_extra")      # chapter-local: precompute/ch11_extra.py


def _batch(key):
    return INIT["configs"][key]["batches"]["1024"]


def _act_pack(key):
    return _pack(_batch(key)["layers"])


def _pack(layers):
    """(density[5][50], std[5], sat%[5]) of the five tanh outputs of one config."""
    dens, std, sat = [], [], []
    for l in layers:
        h = l["act"]["hist"]
        c = np.asarray(h["counts"], float)
        bw = h["edges"][1] - h["edges"][0]
        dens.append(c / h["n"] / bw)
        std.append(l["act"]["std"])
        sat.append(l["act"]["sat_pct"] or 0.0)
    return np.array(dens), np.array(std), np.array(sat)


def _line(h):
    """Histogram as a Karpathy-style density line: (bin centres, density)."""
    e = np.asarray(h["edges"], float)
    c = np.asarray(h["counts"], float)
    return 0.5 * (e[1:] + e[:-1]), c / h["n"] / (e[1] - e[0])


# no-BN: real stops every 0.1 of gain (0.5 .. 3.0, plus 5/3), so blends never invent shapes
NOBN_STOPS = [float(g) for g in EXTRA["nobn_grid"]["gains"]]
NOBN_PACKS = [_pack(ls) for ls in EXTRA["nobn_grid"]["layers"]]
assert all(EXTRA["nobn_grid"]["check_matches_init_stats"].values())
BN_STOPS = [0.2, 1.0, 5 / 3, 3.0]
BN_KEYS = ["bn_tanh_gain0.2", "bn_tanh_gain1", "bn_tanh_gain1.667", "bn_tanh_gain3"]
BN_PACKS = [_act_pack(k) for k in BN_KEYS]


def stop_interp(g, stops, packs, log=False):
    """Interpolate a tuple of arrays between the two real data stops around gain g."""
    g = float(np.clip(g, stops[0], stops[-1]))
    i = 0
    while i < len(stops) - 2 and g > stops[i + 1]:
        i += 1
    if log:
        f = (np.log(g) - np.log(stops[i])) / (np.log(stops[i + 1]) - np.log(stops[i]))
    else:
        f = (g - stops[i]) / (stops[i + 1] - stops[i])
    return tuple(a + (b - a) * f for a, b in zip(packs[i], packs[i + 1]))


# dashboard (BN model, batch 1024 at init)
_BN53 = _batch("bn_tanh_gain1.667")
P1_LINES = [_line(l["act"]["hist"]) for l in _BN53["layers"]]
P2_LINES = [_line(l["act_grad"]["hist"]) for l in _BN53["layers"]]
P1_MAX = max(d.max() for _, d in P1_LINES)
P2_MAX = max(d.max() for _, d in P2_LINES)
P2_R = 1.0e-4
# weight gradients lin1..lin5 in gain-normalised units: C = centre * g, D = density / g
# (BN is scale invariant, so these agree across gains; we still interpolate real stops)
P3_NORM = []
for _g, _k in zip(BN_STOPS, BN_KEYS):
    _ws = _batch(_k)["weights"][1:6]
    P3_NORM.append((np.array([_line(w["hist"])[0] * _g for w in _ws]),
                    np.array([_line(w["hist"])[1] / _g for w in _ws])))
P3_DMAX = max(D.max() for _, D in P3_NORM)
P3_R_NEAR = 2.5e-3     # fits gain 5/3 (lin1 99.9th pct 0.00236)
P3_R_FAR = 2.0e-2      # fits gain 0.2 (lin1 99.9th pct 0.0197)
LIN2 = [(np.array(np.log(_batch(k)["weights"][2]["data_std"])), np.array(np.log(_batch(k)["weights"][2]["grad_std"])))
        for k in BN_KEYS]


def lin2_at(g):
    """(std(W), std(grad W)) of lin2 at gain g (log-interpolated between real stops)."""
    a, b = stop_interp(g, BN_STOPS, LIN2, log=True)
    return float(np.exp(a)), float(np.exp(b))


def _run(key):
    return np.asarray(UPD["runs"][key]["ratio"], float)[:, 1:6]    # lin1..lin5


def _settle(key):
    s = UPD["runs"][key]["summary_last200"]
    return float(np.mean([s[f"lin{i}"] for i in range(1, 6)]))


RUN_KEYS = {"g53": "bn_tanh_gain1.667_lr0.1", "g02": "bn_tanh_gain0.2_lr0.1"}
RUNS = {k: _run(v) for k, v in RUN_KEYS.items()}
SETTLE = {k: _settle(v) for k, v in RUN_KEYS.items()}
# the retune: the SAME gain-0.2 run with lr / 50 (lr / 10 only reaches -2.1, see ch11_extra.py)
RETUNE_LR = 0.002
_RT = EXTRA["retune"]["runs"][f"bn_tanh_gain0.2_lr{RETUNE_LR:g}"]
assert EXTRA["retune"]["weight_names"] == UPD["weight_names"] and _RT["lr"] == RETUNE_LR
assert EXTRA["retune"]["check_lr0.1_max_abs_diff"] < 2e-3       # same model / batches as update_ratio.json
RUNS["g02r"] = np.asarray(_RT["ratio"], float)[:, 1:6]
SETTLE["g02r"] = float(np.mean([_RT["summary_last200"][f"lin{i}"] for i in range(1, 6)]))
# plot 4 follows the gain dial through REAL lr-0.1 runs (ch11_extra.json gain_runs adds 0.5, 1, 3),
# so it never shows one gain's run under another gain in the header
assert EXTRA["gain_runs"]["lr"] == 0.1 and all(v == 0 for v in EXTRA["gain_runs"]["check_max_abs_diff"].values())
_GR = EXTRA["gain_runs"]["runs"]
RUN_STOPS = [0.2, 0.5, 1.0, 5 / 3, 3.0]
RUN_PACKS = [(RUNS["g02"],), (np.asarray(_GR["bn_tanh_gain0.5_lr0.1"]["ratio"], float)[:, 1:6],),
             (np.asarray(_GR["bn_tanh_gain1_lr0.1"]["ratio"], float)[:, 1:6],), (RUNS["g53"],),
             (np.asarray(_GR["bn_tanh_gain3_lr0.1"]["ratio"], float)[:, 1:6],)]
RUN_SETTLE = [float(np.mean(p[0][-200:])) for p in RUN_PACKS]
assert all(a > b for a, b in zip(RUN_SETTLE, RUN_SETTLE[1:]))      # smaller gain -> relatively bigger updates
assert -3.0 < RUN_SETTLE[-1] < -2.8                                    # gain 3 settles near -2.9


def run_at(g):
    """update:data ratio [1000][lin1..lin5] at gain g (log-interpolated between real lr-0.1 runs)."""
    return stop_interp(g, RUN_STOPS, RUN_PACKS, log=True)[0]

DSTEPS = np.asarray(DRIFT["steps"], float)
DSAT_NOBN = np.asarray(DRIFT["configs"]["nobn_tanh_gain1.667"]["sat_pct"], float)
DSAT_BN = np.asarray(DRIFT["configs"]["bn_tanh_gain1.667"]["sat_pct"], float)

FE_BN = FULL["runs"]["bn"]["final_eval_mode"]
FE_NOBN = FULL["runs"]["nobn"]["final_eval_mode"]

# sanity: numbers the narration speaks or the screen shows
assert round(FE_BN["dev"], 2) == 2.08 and round(FE_NOBN["dev"], 2) == 2.09
assert FE_BN["tr"] > FE_NOBN["tr"] and FE_BN["dev"] < FE_NOBN["dev"]
assert NOBN_STOPS[-1] == 3.0 and all(40 < s < 53 for s in NOBN_PACKS[-1][2])   # gain-3 horns: 41-53 %
assert all(2 < s < 3.1 for s in BN_PACKS[2][2])                   # BN: about 3 %
assert 1.95 <= DSAT_BN.min() and DSAT_BN.max() <= 3.0             # flat 2-3 % for 2,000 steps
assert -2.6 < SETTLE["g53"] < -2.4 and -1.7 < SETTLE["g02"] < -1.6
assert -2.95 < SETTLE["g02r"] < -2.75                                 # retuned: next to the -3 guide
assert RUNS["g02r"][100:650].min() > -3.3                             # ... and above the guide label
assert all(abs(np.mean(RUNS["g02r"][s:s + 100]) + 3) < 0.2 for s in range(0, 1000, 100))   # "stays near -3"
assert 8 < lin2_at(0.2)[1] / lin2_at(5 / 3)[1] < 8.6                # grad std ~8x at gain 0.2


# =============================================================================
# Look
# =============================================================================
W_LIGHT = interpolate_color(ManimColor(WEIGHT), ManimColor(INK), 0.4)
W4 = interpolate_color(ManimColor(WEIGHT), ManimColor(INK), 0.3)      # panel-4 hue (update:data is a weight
#   property, not a gradient, so plot 4 stays in the slate WEIGHT family; GRAD orange = actual gradients)
R02 = interpolate_color(ManimColor(W4), ManimColor(DANGER), 0.75)    # gain 0.2 at lr 0.1: updates too big
W4P = interpolate_color(ManimColor(W4), ManimColor(INK), 0.5)         # the retuned gain-0.2 run (pale slate)


def live_color(g):
    """Plot-4 hue at gain g: slate at 5/3 and above, DANGER-tinted as the gain (and updates) go to 0.2."""
    w = float(np.clip((np.log(5 / 3) - np.log(g)) / (np.log(5 / 3) - np.log(0.2)), 0, 1))
    return interpolate_color(ManimColor(W4), ManimColor(R02), w)


def ramp(base, k, light=INK):
    """5-step lightness ramp of a hue across layers (layer 1 darkest)."""
    t = [-0.42, -0.2, 0.0, 0.32, 0.62][k]
    b = ManimColor(base)
    return interpolate_color(b, ManimColor(BG), -t) if t < 0 else interpolate_color(b, ManimColor(light), t)


def sat_color(v):
    return DANGER if v >= 20 else DIM


def gain_fmt(v):
    if abs(v - 5 / 3) < 6e-3:
        return "5/3"
    for s in (0.2, 0.5, 1.0, 2.0, 3.0):
        if abs(v - s) < 6e-3:
            return f"{s:g}"
    return f"{v:.2f}"


def c(x):
    return ManimColor(x)


# b01-b02 layout
STRIP_Y = 2.02
COL_H = 1.6
HW, HH = 1.5, 1.2
MAIN_AXIS_Y = -1.0
GH_AXIS_Y = -3.10       # ghost-row readouts stay > 0.4 above the frame bottom
STD_Y, SAT_Y = 0.98, 0.62
HEAD_X = -5.2
RIGHT_X = 5.75          # toggle label keeps ~50 px from the right edge
DIAL_Y = -1.72
TOGGLE_Y = 0.42

# dashboard layout
PW, PH = 6.42, 3.3
PGX, PGY = 0.26, 0.24
PX = PW / 2 + PGX / 2
PY_TOP = 3.1 - PH / 2
PY_BOT = PY_TOP - PH - PGY
PANEL_CENTERS = [(-PX, PY_TOP), (PX, PY_TOP), (-PX, PY_BOT), (PX, PY_BOT)]
RATIO_TEX = r"\log_{10}\dfrac{\mathrm{std}(\eta\,\nabla_{W} L)}{\mathrm{std}(W)}"
BIG_GEOM = (-1.62, -0.3, 10.3, 6.3, 1.3)    # cx, cy, w, h, text scale of the enlarged plot 4


# =============================================================================
# Timeline machinery: every beat is a list of (t0, t1, f(u)) events in beat time,
# played as ONE ComponentAnimation on an anchor mobject that sits at the bottom of
# the scene with an updater (so every mobject is redrawn each frame and nothing we
# mutate is frozen into Manim's static background).
# =============================================================================
class Ev:
    __slots__ = ("t0", "t1", "f", "rate", "done")

    def __init__(self, t0, t1, f, rate=smooth):
        self.t0 = float(t0)
        self.t1 = float(max(t1, t0 + 1e-3))
        self.f, self.rate, self.done = f, rate, False


def _vms(mob):
    return [m for m in mob.get_family() if isinstance(m, VMobject)]


def hide(*mobs):
    """Remember every member's opacity as its target and make it invisible."""
    for mob in mobs:
        for m in _vms(mob):
            m._op = (m.get_fill_opacity(), m.get_stroke_opacity())
            m.set_fill(opacity=0, family=False)
            m.set_stroke(opacity=0, family=False)
    return mobs[0]


def set_vis(mob, e):
    for m in _vms(mob):
        if not hasattr(m, "_op"):
            m._op = (m.get_fill_opacity(), m.get_stroke_opacity())
        fo, so = m._op
        m.set_fill(opacity=fo * e, family=False)
        m.set_stroke(opacity=so * e, family=False)


def fade_in(mob, t0, t1, rate=smooth):
    return Ev(t0, t1, lambda u: set_vis(mob, u), rate)


def fade_out(mob, t0, t1, rate=smooth, to=0.0):
    st = {}

    def f(u):
        if not st:
            for m in _vms(mob):
                m._op = (m.get_fill_opacity(), m.get_stroke_opacity())
            st["c"] = True
        set_vis(mob, 1 + (to - 1) * u)

    return Ev(t0, t1, f, rate)


def sweep_in(mob, t0, t1, soft=0.18, rate=linear, direction=RIGHT):
    """Reveal `mob` along `direction` (members must have been hide()-n)."""
    mem = [m for m in _vms(mob) if m.has_points()]
    d = np.asarray(direction, float)
    xs = np.array([np.dot(m.get_center(), d) for m in mem])
    uk = (xs - xs.min()) / max(xs.max() - xs.min(), 1e-9)

    def f(a):
        for m, k in zip(mem, uk):
            e = smooth(float(np.clip((a * (1 + soft) - k) / soft, 0, 1)))
            fo, so = m._op
            m.set_fill(opacity=fo * e, family=False)
            m.set_stroke(opacity=so * e, family=False)

    return Ev(t0, t1, f, rate)


def anim_ev(scene, anim, t0, t1):
    """Drive a (Component)Animation from inside a timeline."""
    st = {}

    def f(u):
        if "b" not in st:
            anim.begin()
            st["b"] = True
        anim.interpolate(u)
        if u >= 1 and "f" not in st:
            anim.finish()
            anim.clean_up_from_scene(scene)
            st["f"] = True

    return Ev(t0, t1, f, linear)


def ring(target, color=HILITE, shape="circle", width=3.0, pad=0.08):
    """An invisible ring around target; ring_ev expands and fades it."""
    if shape == "circle":
        base = Circle(radius=0.5 * max(target.width, target.height) + pad, stroke_color=color, stroke_width=width)
    else:
        base = RoundedRectangle(width=target.width + 2 * pad, height=target.height + 2 * pad, corner_radius=0.1,
                                stroke_color=color, stroke_width=width)
    base.move_to(target.get_center())
    r = base.copy().set_stroke(opacity=0)
    r._base = base
    return r


def ring_ev(r, t0, t1, grow=0.45):
    def f(u):
        r.become(r._base.copy().scale(1 + grow * u)).set_stroke(opacity=(1 - u) * (u > 0) * (u < 1))
    return Ev(t0, t1, f, linear)


def stroke_flash(mobs, t0, t1, color=INK, extra_w=3.0):
    """Outline strokes flash toward `color` and back (there_and_back)."""
    items = [(m, m.get_stroke_color(), m.get_stroke_width()) for m in mobs]

    def f(u):
        t = there_and_back(u) if 0 < u < 1 else 0.0
        for m, c0, w0 in items:
            m.set_stroke(interpolate_color(c(c0), c(color), t), width=w0 + extra_w * t, family=False)

    return Ev(t0, t1, f, linear)


def span_part(f, T0, T1, ta, tb, rate=smooth):
    """The [ta, tb] slice of a motion f(progress) that runs over [T0, T1] (beat time), so one
    motion can continue across two self.tl() calls."""
    def g(u):
        t = ta + u * (tb - ta)
        f(rate(float(np.clip((t - T0) / (T1 - T0), 0, 1))))
    return Ev(ta, tb, g, linear)


def draw_line_ev(line, start, end, t0, t1, rate=smooth):
    def f(u):
        if u <= 0:
            return
        line.set_points_as_corners([start, start + (end - start) * max(u, 1e-3)])
    return Ev(t0, t1, f, rate)


# =============================================================================
# b01-b02 components
# =============================================================================
class Toggle(VGroup):
    """BatchNorm off/on switch; 'on' is HILITE (INK track, BG knob)."""

    def __init__(self):
        super().__init__()
        self.track = RoundedRectangle(width=1.0, height=0.44, corner_radius=0.22, stroke_width=2.5,
                                      stroke_color=FAINT, fill_color=PANEL_2, fill_opacity=1)
        self.knob = Circle(radius=0.15, stroke_width=0, fill_color=DIM, fill_opacity=1)
        self.name = txt("BatchNorm", size=SIZE_SMALL, color=INK, weight=MEDIUM).next_to(self.track, UP, buff=0.16)
        self.off = txt("off", size=SIZE_SMALL, color=DIM).next_to(self.track, DOWN, buff=0.14)
        self.on = txt("on", size=SIZE_SMALL, color=INK, weight=SEMIBOLD).move_to(self.off)
        align_baselines(self.off, self.on)
        self.add(self.track, self.knob, self.name, self.off, self.on)
        self.t, self.a = 0.0, 0.0
        self.render()

    def render(self):
        t, a = self.t, self.a
        x0 = self.track.get_left()[0] + 0.22
        x1 = self.track.get_right()[0] - 0.22
        self.knob.move_to([x0 + (x1 - x0) * smooth(t), self.track.get_center()[1], 0])
        self.track.set_fill(interpolate_color(c(PANEL_2), c(INK), t), opacity=a)
        self.track.set_stroke(interpolate_color(c(FAINT), c(INK), t), opacity=a)
        self.knob.set_fill(interpolate_color(c(DIM), c(BG), t), opacity=a)
        self.name.set_fill(opacity=a)
        self.off.set_fill(opacity=a * (1 - min(1.0, 2 * t)))
        self.on.set_fill(opacity=a * max(0.0, 2 * t - 1))


class GainRows(VGroup):
    """The five tanh-output histograms under the strip (main row) plus a ghost no-BN row.

    State (set by events, drawn by render()):
      g       dial gain (both rows follow it; data interpolates between real stops)
      mix[l]  0 -> 1: layer l switches from no-BN to BN
      grow[l] reveal of layer l (the forward pulse in b01)
      horn    0 -> 1: the saturated outer bins pulse
      axis_a  axis/ticks/labels opacity;  a  global opacity
      gh_a, gh_dy  ghost row opacity and vertical offset (it drops out of the main row)
    """

    YM = 2.8   # sqrt(density) at the panel top (same look as ch1)

    def __init__(self, strip):
        super().__init__()
        self.xs = strip.anchor_xs()
        self.main, self.ghost = VGroup(), VGroup()
        for x in self.xs:
            h = Histogram(None, x_range=(-1, 1), bins=50, width=HW, height=HH, y_max=self.YM, sat_x=TANH_SAT,
                          x_ticks=[-1, 0, 1], bar_gap=0.12)
            h.shift(np.array([x, MAIN_AXIS_Y, 0]) - h.axis_line.get_center())
            self.main.add(h)
            g = Histogram(None, x_range=(-1, 1), bins=50, width=HW, height=HH, y_max=self.YM, sat_x=TANH_SAT,
                          x_ticks=[], bar_gap=0.12)
            g.shift(np.array([x, GH_AXIS_Y, 0]) - g.axis_line.get_center())
            self.ghost.add(g)
        lab_y = self.main[0].tick_labels.get_bottom()[1] - 0.2
        self.layer_labels = VGroup(*[txt(f"layer {k + 1}", size=SIZE_TINY, color=DIM) for k in range(5)])
        for lab, x in zip(self.layer_labels, self.xs):
            lab.move_to([x, lab_y, 0], aligned_edge=UP)
        align_baselines(*self.layer_labels)
        # readouts
        self.std_nums, self.sat_nums, self.gh_nums = VGroup(), VGroup(), VGroup()
        for x in self.xs:
            self.std_nums.add(LiveNumber(0.0, fmt="{:.2f}", size=SIZE_SMALL, color=DIM, font=SANS, align="center")
                              .move_to([x, STD_Y, 0]))
            self.sat_nums.add(LiveNumber(0.0, fmt="{:.1f}%", size=SIZE_SMALL, color=DIM, font=SANS, align="center")
                              .move_to([x, SAT_Y, 0]))
            self.gh_nums.add(LiveNumber(0.0, fmt="{:.1f}%", size=SIZE_SMALL, color=DIM, font=SANS, align="center")
                             .move_to([x, GH_AXIS_Y - 0.32, 0]))
        self.h_std = txt("std", size=SIZE_TINY, color=MUTED)
        self.h_sat = txt("saturated", size=SIZE_TINY, color=MUTED)
        self.h_std.move_to([0, STD_Y, 0]).align_to([HEAD_X, 0, 0], RIGHT)
        self.h_sat.move_to([0, SAT_Y, 0]).align_to([HEAD_X, 0, 0], RIGHT)
        self.std_nums[0].set_value(0.88)
        self.sat_nums[0].set_value(52.8)
        self.gh_nums[0].set_value(52.8)
        align_baselines(self.h_std, y=self.std_nums[0].baseline)
        align_baselines(self.h_sat, y=self.sat_nums[0].baseline)
        self.h_gh = txt("saturated", size=SIZE_TINY, color=MUTED)
        self.h_gh.move_to([0, GH_AXIS_Y - 0.32, 0]).align_to([HEAD_X, 0, 0], RIGHT)
        align_baselines(self.h_gh, y=self.gh_nums[0].baseline)
        self.headers = VGroup(self.h_std, self.h_sat)
        # dashed connectors tanh glyph -> readouts
        self.connectors = VGroup()
        for t in strip.tanhs:
            x = t.get_center()[0]
            self.connectors.add(DashedLine([x, t.get_bottom()[1] - 0.12, 0], [x, STD_Y + 0.2, 0],
                                           color=FAINT, stroke_width=2, dash_length=0.06))
        # row labels
        self.lab_off = txt("no BN", size=SIZE_SMALL, color=DIM)
        self.lab_on = txt("with BN", size=SIZE_SMALL, color=INK, weight=MEDIUM)
        for lab in (self.lab_off, self.lab_on):
            lab.move_to([0, MAIN_AXIS_Y + 0.55, 0]).align_to([HEAD_X - 0.12, 0, 0], RIGHT)
        self.lab_gh = txt("no BN", size=SIZE_SMALL, color=DIM)
        self.lab_gh.move_to([0, GH_AXIS_Y + 0.55, 0]).align_to([HEAD_X - 0.12, 0, 0], RIGHT)
        self.add(self.connectors, self.main, self.ghost, self.layer_labels, self.std_nums, self.sat_nums,
                 self.gh_nums, self.headers, self.h_gh, self.lab_off, self.lab_on, self.lab_gh)
        for m in (self.connectors, self.headers, self.h_gh, self.lab_off, self.lab_on, self.lab_gh):
            hide(m)
        # state
        self.g = 3.0
        self.mix = np.zeros(5)
        self.grow = np.zeros(5)
        self.horn = 0.0
        self.clock = 0.0
        self.axis_a = 0.0
        self.a = 1.0
        self.gh_a = 0.0
        self.gh_dy = 0.0
        self.bin_d = np.abs(np.arange(50) - 24.5) / 25.0
        self.render()

    def render(self):
        dn, sn, tn = stop_interp(self.g, NOBN_STOPS, NOBN_PACKS)
        db, sb, tb = stop_interp(self.g, BN_STOPS, BN_PACKS)
        wave = 0.5 + 0.5 * np.cos(2 * PI * self.clock / 0.9)
        hot = interpolate_color(c(DANGER), c(INK), 0.5 * self.horn * wave)
        A = self.a
        for l, h in enumerate(self.main):
            m = self.mix[l]
            d = dn[l] * (1 - m) + db[l] * m
            s = sn[l] * (1 - m) + sb[l] * m
            t = tn[l] * (1 - m) + tb[l] * m
            e = self.grow[l]
            ba = np.clip((e * 1.35 - self.bin_d) / 0.35, 0, 1)
            ba = ba * ba * (3 - 2 * ba)
            h._apply(np.sqrt(d) * ba, 0.0, s, t)
            op = 0.9 * A * (1.0 if e > 0 else 0.0)
            for i, bar in enumerate(h.bars):
                bar.set_fill(hot if h.sat_mask[i] else ACT, opacity=op)
            for part in (h.axis_line, h.tick_marks):
                part.set_stroke(opacity=self.axis_a * A)
            h.tick_labels.set_fill(opacity=self.axis_a * A)
            ee = smooth(e)
            self.std_nums[l].set_value(s * ee)
            self.std_nums[l].set_fill(DIM, opacity=min(1, 3 * e) * A)
            self.sat_nums[l].set_value(t * ee)
            self.sat_nums[l].set_fill(sat_color(t * ee), opacity=min(1, 3 * e) * A)
        self.layer_labels.set_fill(opacity=self.axis_a * A)
        dg, sg, tg = stop_interp(self.g, NOBN_STOPS, NOBN_PACKS)
        ga = self.gh_a * A
        for l, h in enumerate(self.ghost):
            y = GH_AXIS_Y + self.gh_dy
            h.shift(UP * (y - h.axis_line.get_center()[1]))
            h._apply(np.sqrt(dg[l]), 0.0, sg[l], tg[l])
            for i, bar in enumerate(h.bars):
                bar.set_fill(DANGER if h.sat_mask[i] else MUTED, opacity=(0.75 if h.sat_mask[i] else 0.6) * ga)
            h.axis_line.set_stroke(opacity=ga)
            n = self.gh_nums[l]
            n.set_value(tg[l])
            n.move_to([self.xs[l], y - 0.32, 0])
            n.set_fill(sat_color(tg[l]), opacity=ga)


def strip_pulse_ev(strip, rows, t0, t1, color=ACT, radius=0.09):
    """Forward pulse through the strip; each layer's histogram grows as it passes."""
    blocks = list(strip.blocks)
    pts = np.array([b.get_center() for b in blocks])
    n = len(blocks)
    dot = Dot(pts[0], radius=radius, color=color, fill_opacity=0)
    glow = Dot(pts[0], radius=radius * 2.6, color=color, fill_opacity=0)
    hl = c(color)
    parts = []
    for b in blocks:
        kind = getattr(b, "kind", "")
        if kind in ("linear", "slot", "bn", "tanh"):
            o = b[0]
            subs = o.submobjects if kind == "slot" else [o]
            parts.append([(s, s.get_stroke_color(), s.get_stroke_width()) for s in subs])
        else:
            parts.append(None)
    alphas = [blocks.index(t) / (n - 1) for t in strip.tanhs]

    def f(a):
        idx = a * (n - 1)
        k = min(int(idx), n - 2)
        fr = idx - k
        p = pts[k] + (pts[k + 1] - pts[k]) * fr
        fade = min(1.0, a / 0.04, (1 - a) / 0.05) if 0 < a < 1 else 0.0
        dot.move_to(p).set_fill(opacity=fade)
        glow.move_to(p).set_fill(opacity=0.28 * fade)
        for j, pl in enumerate(parts):
            if pl is None:
                continue
            t = max(0.0, 1 - abs(idx - j) / 1.1) * (1 if 0 < a < 1 else 0)
            for s, c0, w0 in pl:
                s.set_stroke(interpolate_color(c(c0), hl, t), width=w0 + 2.5 * t, family=False)
        for l, al in enumerate(alphas):
            rows.grow[l] = float(np.clip((a - al) / 0.13, 0, 1)) if a < 1 else 1.0

    return Ev(t0, t1, f, linear), VGroup(glow, dot)


# =============================================================================
# dashboard components
# =============================================================================
class Panel(VGroup):
    def __init__(self, k, title, sub="", hue=INK, frame_color=GRID, left_pad=0.4, top_pad=0.8, legend=True,
                 num_color=None, legend_word="layer"):
        super().__init__()
        cx, cy = PANEL_CENTERS[k]
        self.frame = RoundedRectangle(width=PW, height=PH, corner_radius=0.16, fill_color=PANEL, fill_opacity=1,
                                      stroke_color=frame_color, stroke_width=2).move_to([cx, cy, 0])
        L, R = self.frame.get_left()[0], self.frame.get_right()[0]
        T, B = self.frame.get_top()[1], self.frame.get_bottom()[1]
        self.hue = hue
        self.num = txt(str(k + 1), size=SIZE_SMALL, color=num_color or hue, weight=BOLD)
        self.title = txt(title, size=SIZE_SMALL, color=INK, weight=MEDIUM)
        self.num.move_to([L + 0.32, T - 0.38, 0], aligned_edge=LEFT)
        self.title.next_to(self.num, RIGHT, buff=0.16)
        parts = [self.num, self.title]
        self.sub = VGroup()
        if sub:
            self.sub = txt(sub, size=SIZE_TINY, color=DIM).next_to(self.title, RIGHT, buff=0.22)
            parts.append(self.sub)
        align_baselines(*parts, y=T - 0.46)
        self.legend = VGroup()
        if legend:
            lw = txt(legend_word, size=SIZE_TINY, color=DIM)
            digs = [txt(str(i + 1), size=SIZE_TINY, color=ramp(hue, i), weight=BOLD) for i in range(5)]
            for i, d in enumerate(digs):          # fixed pitch: "1 2 3 4 5", never "12 3 4 5"
                d.move_to([0.23 * i, 0, 0])
            lw.next_to(digs[0], LEFT, buff=0.14)
            self.legend = VGroup(lw, *digs)
            align_baselines(*self.legend, y=T - 0.46)
            self.legend.align_to([R - 0.3, 0, 0], RIGHT)
        self.x0, self.x1 = L + left_pad, R - 0.4
        self.y0, self.y1 = B + 0.62, T - top_pad
        self.add(self.frame, self.num, self.title, self.sub, self.legend)


class HistPanel(Panel):
    """Five overlaid density lines (one per layer) on a shared x axis [-R, R]."""

    def __init__(self, k, title, sub, hue, lines_fn, R, frame_color=GRID, tick_fmt=None, num_color=None,
                 legend_word="layer"):
        # legend in the title row, right-aligned (Panel's default), so the tick row holds only tick values
        super().__init__(k, title, sub, hue, frame_color, left_pad=0.6, legend=True, num_color=num_color,
                         legend_word=legend_word)
        self.x1 = self.frame.get_right()[0] - 0.6
        self.lines_fn, self.R = lines_fn, R
        self.base = Line([self.x0, self.y0, 0], [self.x1, self.y0, 0], color=AXIS, stroke_width=2)
        xm = 0.5 * (self.x0 + self.x1)
        self.ticks = VGroup(*[Line([x, self.y0, 0], [x, self.y0 - 0.06, 0], color=AXIS, stroke_width=2)
                              for x in (self.x0, xm, self.x1)])
        fmt = tick_fmt or (lambda v: f"{v:g}")
        ty = self.y0 - 0.26
        self.tick_l = LiveNumber(-R, fmt=fmt, size=SIZE_TINY, color=DIM, font=SANS, align="center").move_to([self.x0, ty, 0])
        self.tick_0 = txt("0", size=SIZE_TINY, color=DIM).move_to([xm, ty, 0])
        self.tick_r = LiveNumber(R, fmt=fmt, size=SIZE_TINY, color=DIM, font=SANS, align="center").move_to([self.x1, ty, 0])
        align_baselines(self.tick_0, self.tick_l, self.tick_r)
        self.axis = VGroup(self.base, self.ticks, self.tick_l, self.tick_0, self.tick_r)
        self.curves = VGroup(*[VMobject(stroke_color=ramp(hue, i), stroke_width=2.8) for i in range(5)])
        self.grow = np.zeros(5)
        self.a = 1.0
        self.hscale = 1.0
        self.add(self.axis, self.curves)

    def set_R(self, R):
        self.R = R
        self.tick_l.set_value(-R)
        self.tick_r.set_value(R)

    def render(self):
        xm, hw = 0.5 * (self.x0 + self.x1), 0.5 * (self.x1 - self.x0)
        H = self.y1 - self.y0
        for i, (cx, hy) in enumerate(self.lines_fn()):
            e = self.grow[i]
            cv = self.curves[i]
            if e <= 0:
                cv.set_stroke(opacity=0)
                continue
            u = np.asarray(cx) / self.R
            keep = np.abs(u) <= 1.0
            X = xm + u[keep] * hw
            Y = self.y0 + np.asarray(hy)[keep] * H * smooth(e) * self.hscale
            pts = np.stack([X, Y, np.zeros_like(X)], axis=1)
            cv.set_points_as_corners(pts)
            cv.set_stroke(opacity=min(1.0, 3 * e) * self.a)


class RatioPanel(VGroup):
    """log10 update:data ratio vs step, y in [-4.5, -1], x steps 1..1000.
    layout(cx, cy, w, h, ts) re-lays the whole panel (text scaled by ts) so it can grow
    into the big view with crisp strokes; the drawn curves follow."""

    Y0, Y1 = -4.5, -1.0
    N_DASH = 34
    GUIDE_LABEL_Y = -3.3     # label hangs below this, clear of the retuned band (min -3.25)

    def __init__(self, k):
        super().__init__()
        cx, cy = PANEL_CENTERS[k]
        self.geom0 = (cx, cy, PW, PH, 1.0)
        self.frame = RoundedRectangle(width=PW, height=PH, corner_radius=0.16, fill_color=PANEL, fill_opacity=1,
                                      stroke_color=GRID, stroke_width=2)
        self.num = txt(str(k + 1), size=SIZE_SMALL, color=W4, weight=BOLD)
        self.title = txt("update : data", size=SIZE_SMALL, color=INK, weight=MEDIUM)
        self.sub, self.legend = VGroup(), VGroup()
        self.formula = math(RATIO_TEX, font_size=21, color=INK, tex_to_color={r"\eta": DIM, r"\nabla_{W} L": GRAD})
        self.xaxis = Line(LEFT, RIGHT, color=AXIS, stroke_width=2)
        self.yaxis = Line(DOWN, UP, color=AXIS, stroke_width=2)
        self.yt = [(v, Line(ORIGIN, RIGHT * 0.06, color=AXIS, stroke_width=2),
                    txt(f"{v}".replace("-", "−"), size=SIZE_TINY, color=DIM)) for v in (-4, -3, -2, -1)]
        self.xt = [(v, Line(ORIGIN, RIGHT * 0.06, color=AXIS, stroke_width=2), txt(s, size=SIZE_TINY, color=DIM))
                   for v, s in ((0, "0"), (500, "500"), (1000, "1,000 steps"))]
        self.ticks = VGroup(*[t for _, t, _ in self.yt + self.xt])
        self.tlabels = VGroup(*[l for _, _, l in self.yt + self.xt])
        self.guide = VGroup(*[Line(LEFT, RIGHT, color=MUTED, stroke_width=2) for _ in range(self.N_DASH)])
        self.guide_label = txt("rule of thumb: about −3", size=SIZE_TINY, color=MUTED)
        self.axes = VGroup(self.yaxis, self.xaxis, self.ticks, self.tlabels)
        # live: the run at the header's gain (lr 0.1), so the plot always matches the dial;
        # g53: the gain-5/3 reference band of the big view; g02r: the retuned gain-0.2 run
        self.live_g = 5 / 3
        self.live_op = 1.0
        self.lines = {
            "live": VGroup(*[VMobject(stroke_color=ramp(W4, i), stroke_width=2.3) for i in range(5)]),
            "g53": VGroup(*[VMobject(stroke_color=ramp(W4, i), stroke_width=2.2) for i in range(5)]),
            "g02r": VGroup(*[VMobject(stroke_color=ramp(W4P, i), stroke_width=2.4) for i in range(5)]),
        }
        self.prog = {k_: 0.0 for k_ in self.lines}
        # one tag for the five lines (per-layer end digits were indistinguishable and read as a number)
        self.tag = txt("Linear 1–5", size=SIZE_TINY, color=DIM)
        self.texts = [self.num, self.title, self.formula, self.guide_label, *self.tlabels, self.tag]
        for t in self.texts:
            t._s = 1.0
        self.add(self.frame, self.num, self.title, self.formula, self.axes, self.guide, self.guide_label,
                 self.lines["g53"], self.lines["live"], self.lines["g02r"], self.tag)
        self.layout(*self.geom0)

    def set_gain(self, g):
        """Follow the header gain: real lr-0.1 runs at 0.2, 0.5, 1, 5/3, 3 (log-blended in between)."""
        self.live_g = float(g)
        col = live_color(g)
        for i, ln in enumerate(self.lines["live"]):
            ln.set_stroke(ramp(col, i), opacity=self.live_op)
        # the gain-3 run starts below -3, under the guide's label: let the label step back there
        w = float(np.clip((g - 2.0) / 0.7, 0, 1))
        self.guide_label.set_fill(opacity=1 - 0.88 * w)
        self.draw("live", self.prog["live"])

    def set_live_opacity(self, o):
        self.live_op = float(o)
        self.lines["live"].set_stroke(opacity=o)

    def layout(self, cx, cy, w, h, ts):
        self.geom = (cx, cy, w, h, ts)
        rr = RoundedRectangle(width=w, height=h, corner_radius=0.16 * ts).move_to([cx, cy, 0])
        self.frame.set_points(rr.points)
        L, R, T, B = cx - w / 2, cx + w / 2, cy + h / 2, cy - h / 2
        for t in self.texts:
            t.scale(ts / t._s)
            t._s = ts
        self.num.move_to([L + 0.32 * ts, T - 0.4 * ts, 0], aligned_edge=LEFT)
        self.title.next_to(self.num, RIGHT, buff=0.16 * ts)
        align_baselines(self.num, self.title, y=T - 0.46 * ts)
        self.formula.move_to([R - 0.3 * ts, T - 0.52 * ts, 0], aligned_edge=RIGHT)
        self.box = (L + 0.78 * ts, R - 0.4 * ts, B + 0.62 * ts, T - 1.02 * ts)
        x0, x1, y0, y1 = self.box
        self.xaxis.put_start_and_end_on(np.array([x0, y0, 0]), np.array([x1, y0, 0]))
        self.yaxis.put_start_and_end_on(np.array([x0, y0, 0]), np.array([x0, y1, 0]))
        for v, tk, lab in self.yt:
            p_ = self.c2p(0, v)
            tk.put_start_and_end_on(p_, p_ + LEFT * 0.06 * ts)
            lab.next_to(p_, LEFT, buff=0.12 * ts)
        for v, tk, lab in self.xt:
            p_ = self.c2p(v, self.Y0)
            tk.put_start_and_end_on(p_, p_ + DOWN * 0.06 * ts)
            lab.next_to(p_, DOWN, buff=0.12 * ts)
            if v == 1000:
                lab.align_to(p_ + RIGHT * 0.25 * ts, RIGHT)
        align_baselines(*[lab for _, _, lab in self.xt])
        g0, g1 = self.c2p(0, -3), self.c2p(1000, -3)
        seg = (g1 - g0) / self.N_DASH
        for i, d in enumerate(self.guide):
            d.put_start_and_end_on(g0 + seg * i, g0 + seg * (i + 0.55))
        gl = self.c2p(150, self.GUIDE_LABEL_Y)
        self.guide_label.next_to(gl, DOWN, buff=0.04 * ts).align_to(gl, LEFT)
        # tag in the always-empty bottom-right corner of the plot (every run stays above -3.8)
        self.tag.move_to(self.c2p(1000, -4.36), aligned_edge=DR)
        for run in self.lines:
            self.draw(run, self.prog[run])

    def c2p(self, x, y):
        x0, x1, y0, y1 = self.box
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        X = x0 + (x1 - x0) * x / 1000.0
        Y = y0 + (y1 - y0) * (y - self.Y0) / (self.Y1 - self.Y0)
        return np.stack([X, Y, np.zeros_like(X)], axis=-1)

    def draw(self, run, p):
        self.prog[run] = float(p)
        n = int(round(np.clip(p, 0, 1) * 1000))
        arr = run_at(self.live_g) if run == "live" else RUNS[run]
        if n < 2:
            for ln in self.lines[run]:
                ln.clear_points()
            return
        xs = np.arange(1, n + 1, dtype=float)
        for i, ln in enumerate(self.lines[run]):
            ln.set_points_as_corners(self.c2p(xs, arr[:n, i]))


def affine_ev(mob, t0, t1, scale, target):
    """Scale `mob` about its centre and move it to `target` (points only; strokes keep width)."""
    st = {}

    def f(u):
        if not st:
            st["mem"] = [m for m in mob.get_family() if m.has_points()]
            st["P"] = [m.points.copy() for m in st["mem"]]
            st["c0"] = mob.get_center().copy()
        s = 1 + (scale - 1) * u
        d = (np.asarray(target) - st["c0"]) * u
        for m, P in zip(st["mem"], st["P"]):
            m.set_points((P - st["c0"]) * s + st["c0"] + d)

    return Ev(t0, t1, f, smooth)


# =============================================================================
# Scene
# =============================================================================
class Ch11EffectOnTraining(NarratedScene):
    chapter = "ch11"

    def construct(self):
        self.anchor = Mobject()
        self.anchor.add_updater(lambda m, dt: None)
        self.add(self.anchor)
        self.title_card(hold=0.5)
        self.beat01()
        self.beat02()
        self.beat03()
        self.beat04()
        self.beat05()
        self.beat06()

    # ---- timeline ---------------------------------------------------------------
    def tl(self, b, t_end, events, renders=(), extra=()):
        t0 = b.elapsed
        T = max(float(t_end) - t0, 1 / 30)
        evs = sorted(events, key=lambda e: e.t0)
        for e in evs:
            if e.t1 > t0 + T + 1e-6:
                logger.warning(f"ch11/{b.id}: event {e.t0:.2f}-{e.t1:.2f} ends after timeline end {t0 + T:.2f}")

        def upd(m, a):
            t = t0 + a * T
            for e in evs:
                if e.done or t < e.t0:
                    continue
                u = min(1.0, (t - e.t0) / (e.t1 - e.t0))
                e.f(e.rate(u))
                if u >= 1.0:
                    e.done = True
            for r in renders:
                r()

        self.play(ComponentAnimation(self.anchor, upd, run_time=T), *extra)

    # ---- b01 --------------------------------------------------------------------
    def beat01(self):
        with self.beat("b01", gap=0.35) as b:          # a breath before "Every layer"
            T = b.at
            strip = NetworkStrip(col_h=COL_H)
            strip.shift(UP * (STRIP_Y - strip.linears[0].get_center()[1]))
            self.strip = strip
            rows = GainRows(strip)
            self.rows = rows
            dial = GainDial(3.0, vmin=0, vmax=3, radius=0.5, label="gain", fmt=gain_fmt).move_to([RIGHT_X, DIAL_Y, 0])
            self.dial = dial
            tog = Toggle().move_to([RIGHT_X, TOGGLE_Y, 0])
            self.toggle = tog
            fill = strip.fill_bn(lag_ratio=0.12, run_time=1.0)    # bns + rings attached, invisible
            hide(strip, dial)
            pulse, temps = strip_pulse_ev(strip, rows, T("Back") - 0.05, T("wrecked") + 0.05)
            dial_ring = ring(dial.face, color=INK)
            self.add(rows, strip, temps, dial, tog, dial_ring)
            self.b01_extra = VGroup(temps, dial_ring)

            def horn(u):
                rows.horn = there_and_back(u) if 0 < u < 1 else 0.0
                rows.clock = 1.6 * u
            t_on = T("switch")
            ev = [
                sweep_in(strip, 0.0, 1.2),
                fade_in(dial, 0.35, 1.1),
                Ev(0.8, 1.5, lambda u: setattr(rows, "axis_a", u)),
                fade_in(rows.connectors, 1.0, 1.6), fade_in(rows.headers, 1.0, 1.6), fade_in(rows.lab_off, 1.1, 1.7),
                pulse,
                ring_ev(dial_ring, T("gain") - 0.1, T("gain") + 0.6, grow=0.6),
                Ev(T("wrecked") - 0.05, T("wrecked") + 1.45, horn, linear),
                Ev(T("and", 1) - 0.65, T("and", 1) - 0.05, lambda u: setattr(tog, "a", u)),
                Ev(t_on, T("on") + 0.12, lambda u: setattr(tog, "t", u)),
                anim_ev(self, fill, t_on + 0.2, b.dur),
            ]
            self.tl(b, b.dur, ev, renders=[rows.render, tog.render])

    # ---- b02 --------------------------------------------------------------------
    def beat02(self):
        strip, rows, dial, tog = self.strip, self.rows, self.dial, self.toggle
        with self.beat("b02", min_dur=13) as b:
            T = b.at
            ev = []
            # the old horned state drops down and becomes the ghost no-BN row
            dy0 = MAIN_AXIS_Y - GH_AXIS_Y

            def ghost_in(u):
                rows.gh_a = u
                rows.gh_dy = dy0 * (1 - u)
            ev += [Ev(0.0, 0.9, ghost_in), fade_in(rows.lab_gh, 0.5, 1.0), fade_in(rows.h_gh, 0.5, 1.0),
                   fade_out(rows.lab_off, 0.25, 0.6), fade_in(rows.lab_on, 0.45, 0.95)]
            # every layer snaps (its BN block flashes as it does)
            for l in range(5):
                t0 = 0.3 + 0.32 * l

                def snap(u, l=l):
                    rows.mix[l] = u
                ev.append(Ev(t0, t0 + 0.5, snap, rate_functions.ease_out_cubic))
                ev.append(stroke_flash([strip.bns[l][0]], t0 - 0.05, t0 + 0.55, color=INK, extra_w=3))
            # gain sweep: tiny, huge, and back to 5/3
            def dial_to(v0, v1):
                def f(u):
                    v = v0 + (v1 - v0) * u
                    dial.set_value(v)
                    rows.g = v
                return f
            t_sw = T("Sweep")
            ev += [Ev(t_sw, T("huge") - 0.1, dial_to(3.0, 0.5)),
                   Ev(T("huge") - 0.05, T("don't") - 0.3, dial_to(0.5, 3.0)),
                   Ev(T("don't") - 0.2, T("batch") - 0.2, dial_to(3.0, 5 / 3))]
            box = focus_box(VGroup(*[VGroup(h.bars, h.axis_line, h.tick_labels) for h in rows.main]), buff=0.12)
            hide(box)
            ev += [fade_in(box, T("don't") - 0.1, T("don't") + 0.3), fade_out(box, T("batch") - 0.5, T("batch") - 0.1)]
            # ghost row makes room for the equation
            def ghost_out(u):
                rows.gh_a = 1 - u
            ev += [Ev(T("batch") - 0.45, T("batch") + 0.05, ghost_out),
                   fade_out(VGroup(rows.lab_gh, rows.h_gh), T("batch") - 0.45, T("batch") + 0.05)]
            self.add(box)
            # equation pieces
            cmap = {"c": INK, "W": W_LIGHT, "x": ACT}
            left = math(r"\mathrm{BN}(c\,Wx)", font_size=SIZE_MATH, tex_to_color=cmap)
            right = math(r"=\mathrm{BN}(Wx)", font_size=SIZE_MATH, tex_to_color={"W": W_LIGHT, "x": ACT})
            # same gap on both sides of "=": mathtext's own gap after it, as the arrange buff before it
            rg = right.glyphs()
            eq_gap = float(rg[1].get_left()[0] - rg[0].get_right()[0])
            row1 = VGroup(left, right).arrange(RIGHT, buff=eq_gap)
            align_baselines(left, right)
            row1.move_to([-1.75, -2.40, 0])
            # row 2 says what c is (any positive rescaling of W, e.g. a gain change); it arrives at "divides"
            cond = math(r"\mathrm{for\ any\ weight\ scale}\ c > 0\mathrm{,\ e.g.\ the\ gain}"
                        r"\ \ (\mathrm{ignoring}\ \epsilon)", font_size=26, color=DIM, tex_to_color={"c": INK})
            cond.next_to(row1, DOWN, buff=0.3).align_to(row1, LEFT)
            # the property's name sits on the equation row, well clear of the gain dial
            chip = pill("scale invariance", color=INK, size=SIZE_LABEL)
            chip.next_to(row1, RIGHT, buff=0.5).set_y(row1.get_center()[1])
            assert (RIGHT_X - 0.5) - chip.get_right()[0] > 0.3            # dial face (and its value) to the right
            assert cond.get_bottom()[1] > -3.6 and cond.get_right()[0] < RIGHT_X - 0.6
            hide(left, cond, chip)
            # "c" is pulsed and underlined (a tight box around it read as a copyright sign)
            cpart = left.get_part("c")
            cu0 = np.array([cpart.get_left()[0] - 0.03, left.baseline - 0.1, 0])
            cu1 = np.array([cpart.get_right()[0] + 0.03, left.baseline - 0.1, 0])
            cbox = Line(cu0, cu1, color=HILITE, stroke_width=3.5)
            cbox.set_points_as_corners([cu0, cu0 + RIGHT * 1e-3])
            hide(cbox)
            c_pts = [(m, m.points.copy()) for m in cpart.get_family() if m.has_points()]
            c_ctr = cpart.get_center().copy()

            def c_pulse(u):
                k = 1 + 0.32 * there_and_back(u) if 0 < u < 1 else 1.0
                for m, P in c_pts:
                    m.set_points((P - c_ctr) * k + c_ctr)

            def c_under(u):
                set_vis(cbox, 1.0)
                cbox.set_points_as_corners([cu0, cu0 + (cu1 - cu0) * max(u, 1e-3)])
            dial_ring = ring(dial.face, color=INK)
            self.add(left, cond, chip, cbox, dial_ring)
            t_div = T("divides")
            ev += [sweep_in(left, T("batch") - 0.1, t_div + 0.05, soft=0.3)]
            self.tl(b, t_div + 0.05, ev, renders=[rows.render, tog.render])
            # "divides the weight scale": c is boxed, the dial rings
            ev = [Ev(t_div + 0.0, t_div + 0.55, c_pulse, linear), Ev(t_div + 0.1, t_div + 0.45, c_under),
                  sweep_in(cond, t_div + 0.15, t_div + 0.95, soft=0.3),
                  ring_ev(dial_ring, T("weight") - 0.1, T("weight") + 0.55, grow=0.6)]
            self.tl(b, T("weight") + 0.55, ev, renders=[rows.render])
            # "right back out": c drops out of a copy that slides into the right-hand side
            src = left.copy()
            for m in _vms(src):
                m.set_fill(opacity=1, family=False)
            self.add(src)
            rt = max(0.6, T("out") + 0.25 - b.elapsed)
            ev = [fade_out(cbox, b.elapsed, b.elapsed + 0.4)]
            self.tl(b, b.elapsed + rt, ev, extra=[TransformMatchingGlyphs(src, right, run_time=rt, path_arc=PI / 2.2)])
            # the name of the property
            t_inv = T("scale", 2)
            ev = [Ev(t_inv - 0.1, t_inv + 0.35, lambda u: set_vis(chip, u))]
            chip_ring = ring(chip[0], color=INK, shape="rect", pad=0.04)
            self.add(chip_ring)
            ev.append(ring_ev(chip_ring, t_inv + 0.25, t_inv + 0.95, grow=0.18))
            # everything leaves for the drift plot
            gone = VGroup(strip, dial, left, right, cond, chip, rows.connectors, rows.headers, rows.lab_on)

            def rows_out(u):
                rows.a = 1 - u
                tog.a = 1 - u
            t_out = b.dur - 0.85
            ev += [fade_out(gone, t_out, b.dur - 0.05), Ev(t_out, b.dur - 0.05, rows_out)]
            self.tl(b, b.dur, ev, renders=[rows.render, tog.render])
            self.remove(strip, dial, left, right, cond, chip, rows, tog, box, cbox, dial_ring, chip_ring, src,
                        self.b01_extra)

    # ---- b03 --------------------------------------------------------------------
    def beat03(self):
        with self.beat("b03", min_dur=5.6) as b:
            T = b.at
            ax = make_axes(x_range=(0, 2000, 500), y_range=(0, 30, 10), width=6.4, height=3.5,
                           x_labels=[0, 1000, 2000], y_labels=[0, 10, 20, 30], x_title="training step",
                           y_title="% saturated", grid=True)
            ax.move_to([-1.55, -0.05, 0])
            cap = txt("gain 5/3 · lr 0.1 · batch 32", size=SIZE_TINY, color=MUTED)
            cap.next_to(ax, DOWN, buff=0.18).align_to(ax.x_axis, RIGHT)
            legend = VGroup(txt("layer", size=SIZE_TINY, color=DIM),
                            *[txt(str(i + 1), size=SIZE_TINY, color=ramp(ACT, i), weight=BOLD) for i in range(5)])
            legend.arrange(RIGHT, buff=0.1)
            align_baselines(*legend)
            legend.next_to(ax.c2p(2000, 30), UP, buff=0.18).align_to(ax.c2p(2000, 30), RIGHT)
            nob = VGroup(*[VMobject(stroke_color=ramp(ACT, i), stroke_width=3) for i in range(5)])
            wbn = VGroup(*[VMobject(stroke_color=ramp(ACT, i), stroke_width=3.4) for i in range(5)])
            lab_n = txt("no BN", size=SIZE_SMALL, color=DIM)
            lab_n.next_to(ax.c2p(2000, float(np.mean(DSAT_NOBN[-1]))), RIGHT, buff=0.2)
            lab_b = txt("with BN", size=SIZE_SMALL, color=INK, weight=MEDIUM)
            lab_b.next_to(ax.c2p(2000, float(np.mean(DSAT_BN[-1]))), RIGHT, buff=0.2)
            rng = txt(f"{DSAT_BN.min():.0f}–{DSAT_BN.max():.0f}% the whole way", size=SIZE_SMALL, color=DIM)
            rng.next_to(lab_b, RIGHT, buff=0.22)
            align_baselines(lab_b, rng)
            hide(ax, cap, legend, lab_n, lab_b, rng)
            self.add(ax, nob, wbn, cap, legend, lab_n, lab_b, rng)

            def drawer(lines, data):
                def f(u):
                    stp = 2000 * u
                    mask = DSTEPS <= stp
                    for k, ln in enumerate(lines):
                        xs = list(DSTEPS[mask]) + [stp]
                        ys = list(data[mask, k]) + [float(np.interp(stp, DSTEPS, data[:, k]))]
                        if len(xs) < 2:
                            xs, ys = [0, 1], [data[0, k]] * 2
                        ln.set_points_as_corners([ax.c2p(x, y) for x, y in zip(xs, ys)])
                return f
            t_bn = T("With")
            ev = [sweep_in(ax, 0.0, 0.5, soft=0.3, direction=UP), fade_in(cap, 0.1, 0.5), fade_in(legend, 0.1, 0.5),
                  Ev(0.2, t_bn - 0.15, drawer(nob, DSAT_NOBN), smooth),
                  fade_in(lab_n, t_bn - 0.45, t_bn - 0.05),
                  Ev(t_bn - 0.1, t_bn + 0.3, lambda u: nob.set_stroke(opacity=1 - 0.62 * u)),
                  Ev(t_bn - 0.05, T("those"), drawer(wbn, DSAT_BN), smooth),
                  fade_in(lab_b, T("those") - 0.2, T("those") + 0.15),
                  fade_in(rng, T("those") + 0.05, T("lines"))]
            self.tl(b, b.dur, ev)
            self.drift = VGroup(ax, nob, wbn, cap, legend, lab_n, lab_b, rng)

    # ---- b04 --------------------------------------------------------------------
    def beat04(self):
        with self.beat("b04", gap=0.35) as b:          # a breath before the dashboard's gain sweep
            T = b.at
            self.g3 = 5 / 3
            # plots 1-3 are measured at init on the 1024-example probe batch; the header says so
            # ("at init, batch 1024"), since a 32-example notebook minibatch gives other tick values
            p1 = HistPanel(0, "tanh activations", "", ACT, lambda: [(cx, d / P1_MAX) for cx, d in P1_LINES],
                           1.0, tick_fmt=lambda v: f"{v:g}")
            p2 = HistPanel(1, "activation gradients", "", GRAD,
                           lambda: [(cx, d / P2_MAX) for cx, d in P2_LINES], P2_R, tick_fmt=lambda v: f"{v:.4f}")

            def p3_lines():
                g = self.g3
                C, D = stop_interp(g, BN_STOPS, P3_NORM, log=True)
                return [(C[i] / g, D[i] / P3_DMAX) for i in range(5)]
            # GRID frame like the others (a brighter frame read as "selected"); the weight theme is the
            # WEIGHT-coloured "3" and the "Linear 1-5" legend
            p3 = HistPanel(2, "weight gradients", "", GRAD, p3_lines, P3_R_NEAR, tick_fmt=lambda v: f"{v:.2g}",
                           num_color=W_LIGHT, legend_word="Linear")
            p4 = RatioPanel(3)
            self.panels = [p1, p2, p3, p4]
            # panel 1: faint |tanh| > 0.97 bands at both ends + Karpathy's saturated-% readout, so the
            # (peak-normalised) U reads as "mostly inside the safe zone", not as horns
            xm1, hw1 = 0.5 * (p1.x0 + p1.x1), 0.5 * (p1.x1 - p1.x0)
            bands = VGroup(*[Rectangle(width=(1 - TANH_SAT) * hw1, height=p1.y1 + 0.12 - p1.y0, stroke_width=0,
                                       fill_color=DANGER, fill_opacity=0.3)
                             .move_to([xm1 + s_ * (1 + TANH_SAT) / 2 * hw1, 0.5 * (p1.y0 + p1.y1 + 0.12), 0])
                             for s_ in (-1, 1)])
            sats = BN_PACKS[2][2]
            sw = Square(0.13, stroke_width=0, fill_color=DANGER, fill_opacity=0.3)
            s_txt = txt(f"saturated {sats.min():.1f}–{sats.max():.1f}%", size=SIZE_TINY, color=DIM)
            s_row = VGroup(sw, s_txt).arrange(RIGHT, buff=0.12)
            sw.align_to(s_txt, DOWN).shift(UP * 0.02)
            s_why = txt("(tanh naturally bunches near ±1)", size=SIZE_TINY, color=DIM)    # clear of the U's peaks
            sat_cap = VGroup(s_row, s_why).arrange(DOWN, buff=0.1)
            sat_cap.move_to([xm1, p1.y1 - 0.02, 0], aligned_edge=UP).shift(UP * 0.1)
            p1.submobjects.insert(1, bands)          # above the panel fill, under the curves
            p1.add(sat_cap)
            # forward / backward arrows next to the first two titles
            fa = Arrow(ORIGIN, RIGHT * 0.4, buff=0, color=ACT, stroke_width=3, tip_length=0.13,
                       max_tip_length_to_length_ratio=0.45).next_to(p1.sub if len(p1.sub) else p1.title, RIGHT, buff=0.16)
            ba = Arrow(RIGHT * 0.4, ORIGIN, buff=0, color=GRAD, stroke_width=3, tip_length=0.13,
                       max_tip_length_to_length_ratio=0.45).next_to(p2.sub if len(p2.sub) else p2.title, RIGHT, buff=0.16)
            for a_, p in ((fa, p1), (ba, p2)):
                a_.set_y(p.title.get_center()[1])
                assert p.legend.get_left()[0] - a_.get_right()[0] > 0.35       # arrow reads apart from the legend
            # header: gain dial (this is the BN model at gain 5/3, lr 0.1)
            hd = GainDial(5 / 3, vmin=0, vmax=3, radius=0.2, label=None, fmt=gain_fmt)
            hd.value_text.align = "left"
            g_lab = txt("gain", size=SIZE_SMALL, color=DIM)
            lr_lab = txt("lr", size=SIZE_SMALL, color=DIM)
            lr1 = txt("0.1", size=SIZE_LABEL, color=INK)
            lr2 = txt(f"{RETUNE_LR:g}", size=SIZE_LABEL, color=INK)      # b05's retune
            bn_chip = bn_block(0.56, 0.34)
            g_lab.move_to(ORIGIN)
            hd.shift(g_lab.get_right() + RIGHT * 0.34 - hd.face.get_center())
            hd.value_text.next_to(hd.face, RIGHT, buff=0.12)
            align_baselines(g_lab, hd.value_text)
            hd.value_text.shift(UP * (text_baseline(g_lab) - hd.value_text.baseline))
            lr_lab.move_to([hd.value_text.get_left()[0] + 0.85, 0, 0], aligned_edge=LEFT)
            align_baselines(g_lab, lr_lab)
            for lr in (lr1, lr2):
                lr.next_to(lr_lab, RIGHT, buff=0.14)
                align_baselines(g_lab, lr)
            bn_chip.next_to(g_lab, LEFT, buff=0.3)
            h_cap = txt("plots 1–3: at init, batch 1024", size=SIZE_TINY, color=DIM)
            h_cap.next_to(bn_chip, LEFT, buff=0.5)
            align_baselines(g_lab, h_cap)
            hgrp = VGroup(h_cap, bn_chip, g_lab, hd, lr_lab, lr1, lr2)
            hgrp.shift(np.array([6.6 - lr2.get_right()[0], 3.56 - g_lab.get_center()[1], 0]))
            self.hdr = dict(dial=hd, g_lab=g_lab, lr_lab=lr_lab, lr1=lr1, lr2=lr2, chip=bn_chip, grp=hgrp, cap=h_cap)
            frames = [VGroup(p.frame, p.num, p.title, p.sub, p.legend) for p in self.panels]
            frames[3].add(p4.formula)
            hide(*frames, p1.axis, p2.axis, p3.axis, p4.axes, p4.guide, p4.guide_label, p4.tag, fa, ba,
                 h_cap, bn_chip, g_lab, hd, lr_lab, lr1, bands, sat_cap)
            hide(lr2)
            self.add(*self.panels, fa, ba, hgrp)

            ev = [fade_out(self.drift, 0.4, 0.9)]
            t_four = T("four")
            for k, fr in enumerate(frames):
                t0 = 0.6 + (t_four + 0.15 - 0.6 - 0.55) * k / 3
                ev.append(fade_in(fr, t0, t0 + 0.55))
            t_nb = T("notebook")
            ev += [fade_in(VGroup(bn_chip, g_lab, hd, lr_lab, lr1), t_nb - 0.6, t_nb + 0.2),
                   fade_in(h_cap, t_nb - 0.3, t_nb + 0.4)]
            t_dg = T("diagnostic")
            ev += [fade_in(VGroup(p.axis), t_dg + 0.2 + 0.35 * i, t_dg + 0.7 + 0.35 * i) for i, p in enumerate((p1, p2, p3))]
            ev += [fade_in(p4.axes, t_dg + 1.25, t_dg + 1.75)]

            def grower(p, t0, t1):
                out = []
                d = (t1 - t0) / 1.6
                for i in range(5):
                    s = t0 + i * 0.15 * d

                    def f(u, i=i, p=p):
                        p.grow[i] = u
                    out.append(Ev(s, s + d, f, linear))
                return out
            ta = T("activations")
            ev += grower(p1, ta - 0.05, ta + 1.25) + [fade_in(fa, T("forward") - 0.1, T("forward") + 0.3),
                                                       fade_in(bands, ta + 0.5, ta + 1.0),
                                                       fade_in(sat_cap, ta + 0.8, ta + 1.3)]
            tg = T("gradients", 1)
            ev += grower(p2, tg - 0.05, tg + 1.15) + [fade_in(ba, T("backward") - 0.1, T("backward") + 0.3)]
            tw = T("gradients", 2)
            ev += grower(p3, tw - 0.05, tw + 1.2)
            tu = T("update")
            ev += [sweep_in(p4.guide, tu - 0.2, tu + 0.35, soft=0.3), fade_in(p4.guide_label, tu + 0.1, tu + 0.5),
                   Ev(tu, b.dur - 0.25, lambda u: p4.draw("live", u), rate_functions.ease_in_out_sine),
                   fade_in(p4.tag, tu + 0.3, tu + 0.8)]
            self.tl(b, b.dur, ev, renders=[p1.render, p2.render, p3.render])
            self.fa, self.ba = fa, ba

    # ---- b05 --------------------------------------------------------------------
    def beat05(self):
        p1, p2, p3, p4 = self.panels
        H = self.hdr
        hd = H["dial"]
        # 11.96 s of audio; the retune lands by "rate" (~11.65 s), then ~0.6 s of tail
        with self.beat("b05", min_dur=12.45) as b:
            T = b.at
            # panel 3 readouts (layer 2) and note
            # (layer 2 = the first 100x100 Linear; W_2 names it in the readout itself)
            r_w = math(r"\mathrm{std}(W_{2})", font_size=21, color=W_LIGHT)
            r_g = math(r"\mathrm{std}(\nabla_{W_{2}} L)", font_size=21, color=GRAD)
            w0, g0 = lin2_at(5 / 3)
            n_w = LiveNumber(w0, fmt="{:.3f}", size=20, color=INK, font=SANS)
            n_g = LiveNumber(g0, fmt="{:.5f}", size=20, color=INK, font=SANS)
            r_w.move_to([p3.frame.get_left()[0] + 0.32, p3.y1 + 0.08, 0], aligned_edge=UL)
            r_g.next_to(r_w, DOWN, buff=0.12).align_to(r_w, LEFT)
            n_g.next_to(r_g, RIGHT, buff=0.16)
            n_w.next_to(r_w, RIGHT, buff=0.16).align_to(n_g, LEFT)
            n_w.align_baseline(r_w)
            n_g.align_baseline(r_g)
            reads = VGroup(r_w, r_g, n_w, n_g)
            note = VGroup(txt("smaller W,", size=20, color=MUTED), txt("bigger gradient on W", size=20, color=MUTED))
            note.arrange(DOWN, buff=0.1, aligned_edge=RIGHT)
            note.move_to([p3.frame.get_right()[0] - 0.3, p3.y1 + 0.08, 0], aligned_edge=UR)

            def sbox(*frames_):
                return SurroundingRectangle(VGroup(*frames_), buff=0.06, corner_radius=0.2,
                                            stroke_color=HILITE, stroke_width=3)
            box_top, box_bot = sbox(p1.frame, p2.frame), sbox(p3.frame, p4.frame)
            box_p3, box_p4 = sbox(p3.frame), sbox(p4.frame)
            box = box_top.copy()
            same = pill("same at any gain", color=INK, size=SIZE_SMALL)
            same[0].set_fill(BG, opacity=1)
            same.move_to([0, box_top.get_top()[1], 0])
            hide(reads, note, box, same)
            self.add(reads, note, box, same)

            def gain(v0, v1):
                def f(u):
                    v = v0 + (v1 - v0) * u
                    self.g3 = v
                    hd.set_value(v)
                    w, g = lin2_at(v)
                    n_w.set_value(w)
                    n_g.set_value(g)
                    p4.set_gain(v)          # plot 4 shows the real lr-0.1 run at the dial's gain
                return f

            def zoom(u):
                p3.set_R(P3_R_NEAR * (P3_R_FAR / P3_R_NEAR) ** u)
                p3.hscale = 1 - 0.38 * u        # make room for the readouts above the curves

            def box_move(src, dst):
                P0, P1 = src.points.copy(), dst.points.copy()
                return lambda u: box.set_points(P0 + (P1 - P0) * u)
            t_first, t_last, t_sm = T("first"), T("last"), T("smaller")
            ev = [Ev(0.0, 0.85, zoom), fade_in(reads, 0.3, 0.8),
                  Ev(0.9, 1.85, gain(5 / 3, 0.2)),
                  fade_in(box, t_first - 0.15, t_first + 0.25), fade_in(same, t_first + 0.1, t_first + 0.5),
                  Ev(2.0, 2.95, gain(0.2, 3.0)),
                  Ev(3.05, 3.95, gain(3.0, 5 / 3)),
                  # "the last two don't": both bottom panels ...
                  fade_out(same, t_last - 0.35, t_last), Ev(t_last - 0.25, t_last + 0.35, box_move(box_top, box_bot)),
                  # ... "smaller weights get bigger gradients": panel 3 only, while the gain drops to 0.2
                  Ev(t_sm - 0.3, t_sm + 0.1, box_move(box_bot, box_p3)),
                  Ev(t_sm - 0.2, T("gradients") + 0.2, gain(5 / 3, 0.2)),
                  fade_in(note, t_sm + 0.2, t_sm + 0.65)]
            # "relatively bigger updates": the box moves to plot 4 (already showing the gain-0.2 run),
            # which takes over; while it grows, the gain-5/3 run is drawn underneath for comparison
            t_rel, t_so = T("relatively"), T("so")
            gone = VGroup(p1, p2, p3, reads, note, self.fa, self.ba, H["cap"])    # "plots 1-3: ..." leaves with them

            def panels_out(u):
                for p in (p1, p2, p3):
                    p.a = 1 - u

            def enlarge(u):
                p4.layout(*[a_ + (b_ - a_) * u for a_, b_ in zip(p4.geom0, BIG_GEOM)])
                box.set_points(sbox(p4.frame).points)
            g53_T0, g53_T1 = t_rel + 0.05, t_rel + 1.25
            p4.lines["g53"].set_stroke(opacity=0.55)
            draw_g53 = lambda u: p4.draw("g53", u)          # noqa: E731
            ev += [Ev(t_rel - 0.4, t_rel - 0.1, box_move(box_p3, box_p4)),
                   fade_out(gone, t_rel - 0.3, t_rel + 0.25), Ev(t_rel - 0.3, t_rel + 0.25, panels_out),
                   Ev(t_rel - 0.08, t_rel + 0.8, enlarge),
                   fade_out(box, t_rel + 0.15, t_rel + 0.6),
                   span_part(draw_g53, g53_T0, g53_T1, g53_T0, t_rel + 0.8, rate_functions.ease_in_out_sine)]
            self.tl(b, t_rel + 0.8, ev, renders=[p1.render, p2.render, p3.render])
            self.remove(p1, p2, p3, reads, note, box, same)

            # right-hand run labels (positions in the enlarged plot)
            def run_label(key, top, color, tcol=INK, l2=None):
                y = p4.c2p(1000, SETTLE[key])[1]
                l1 = txt(top, size=SIZE_SMALL, color=color, weight=MEDIUM)
                l2 = txt(l2 or f"settles ≈ {SETTLE[key]:.1f}".replace("-", "−"), size=SIZE_SMALL, color=tcol)
                grp = VGroup(l1, l2).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
                grp.move_to([3.92, y, 0], aligned_edge=LEFT)
                lead = Line([p4.frame.get_right()[0] - 0.02, y, 0], [3.8, y, 0], color=color, stroke_width=2)
                return VGroup(lead, grp)
            L53 = run_label("g53", "gain 5/3 · lr 0.1", ramp(W4, 3))
            L02 = run_label("g02", "gain 0.2 · lr 0.1", R02)          # = the live run, now at gain 0.2
            L02r = run_label("g02r", f"gain 0.2 · lr {RETUNE_LR:g}", W4P, l2="stays near −3")
            assert abs(p4.live_g - 0.2) < 1e-9
            assert L02[1].get_bottom()[1] - L02r[1].get_top()[1] > 0.25          # the two labels never touch
            hide(L53, L02, L02r)
            # "lr / 50": from the lr-0.1 band down to the retuned band, at step 900
            arr_x = 900
            a0 = p4.c2p(arr_x, SETTLE["g02"] - 0.2)
            a1 = p4.c2p(arr_x, SETTLE["g02r"] + 0.24)
            darr = Arrow(a0, a1, buff=0, color=INK, stroke_width=3, tip_length=0.16, max_tip_length_to_length_ratio=0.3)
            dlab = txt(f"lr ÷ {round(0.1 / RETUNE_LR)}", size=SIZE_SMALL, color=INK, weight=MEDIUM)
            dlab.next_to(darr, LEFT, buff=0.14).set_y(0.5 * (a0[1] + a1[1]))
            dlab_bg = BackgroundRectangle(dlab, color=PANEL, fill_opacity=0.9, buff=0.06)
            hide(darr, dlab, dlab_bg)
            self.add(L53, L02, L02r, dlab_bg, darr, dlab)
            # the -3 guide is drawn above the curves, so it stays visible through the retuned band
            p4.remove(p4.guide)
            p4.add(p4.guide)
            g_col = [(d, d.get_stroke_color()) for d in p4.guide]

            def guide_on(u):
                for d, c0 in g_col:
                    d.set_stroke(interpolate_color(c(c0), c(INK), 0.75 * u), width=2 + 0.5 * u)

            t_need, t_rate = T("need"), T("rate")

            def dim_lines(key, o0, o1):
                return lambda u: p4.lines[key].set_stroke(opacity=o0 + (o1 - o0) * u)
            ev = [fade_in(L02, b.elapsed, b.elapsed + 0.45),
                  span_part(draw_g53, g53_T0, g53_T1, b.elapsed, g53_T1, rate_functions.ease_in_out_sine),
                  fade_in(L53, g53_T1 - 0.2, g53_T1 + 0.25),
                  # retune: the SAME gain-0.2 run (header gain stays 0.2), only the learning rate changes;
                  # the 5/3 reference leaves together with its label (no unlabelled band in the final hold)
                  Ev(t_need - 0.2, t_need + 0.2, dim_lines("g53", 0.55, 0.0)), fade_out(L53, t_need - 0.2, t_need + 0.2),
                  fade_out(H["lr1"], t_need - 0.05, t_need + 0.2),
                  fade_in(H["lr2"], t_need + 0.05, t_need + 0.3),
                  Ev(t_need + 0.1, t_need + 0.5, dim_lines("live", 1.0, 0.16)),   # 5 noisy lines stack up
                  Ev(t_need + 0.1, t_rate + 0.05, lambda u: p4.draw("g02r", u), rate_functions.ease_in_out_sine),
                  fade_in(VGroup(darr, dlab_bg, dlab), t_rate - 0.3, t_rate + 0.15),
                  fade_in(L02r, t_rate - 0.2, t_rate + 0.2),
                  Ev(t_rate - 0.2, t_rate + 0.2, guide_on),
                  ]
            self.tl(b, b.dur, ev)
            self.dash_left = VGroup(p4, L53, L02, L02r, darr, dlab, dlab_bg, H["grp"])

    # ---- b06 --------------------------------------------------------------------
    def beat06(self):
        FADE = 0.5
        audio_end = float(self.beat_info("b06")["seconds"])
        with self.beat("b06", min_dur=audio_end + FADE + 0.05) as b:
            T = b.at
            X0, SC = -3.6, 2.7
            title = txt("validation loss", size=SIZE_H2, color=INK, weight=SEMIBOLD)
            title.move_to([X0 - 1.75, 2.55, 0], aligned_edge=LEFT)
            c1 = txt("your model ·", size=SIZE_SMALL, color=DIM)
            c2 = txt("gain 5/3", size=SIZE_SMALL, color=DIM)
            c3 = txt("· 200k steps · lower is better", size=SIZE_SMALL, color=DIM)
            cap = VGroup(c1, c2, c3).arrange(RIGHT, buff=0.13)
            align_baselines(*cap)
            cap.next_to(title, DOWN, buff=0.22).align_to(title, LEFT)
            ys = (1.05, 0.2)
            vals = (FE_BN["dev"], FE_NOBN["dev"])
            cols = (INK, MUTED)
            names = (txt("with BN", size=SIZE_LABEL, color=INK, weight=MEDIUM), txt("no BN", size=SIZE_LABEL, color=DIM))
            bars, nums = VGroup(), VGroup()
            for y, v, col, nm in zip(ys, vals, cols, names):
                bar = VMobject(stroke_width=0, fill_color=col, fill_opacity=0.9)
                bar.set_points_as_corners([[X0, y - 0.25, 0], [X0 + 0.001, y - 0.25, 0], [X0 + 0.001, y + 0.25, 0],
                                           [X0, y + 0.25, 0], [X0, y - 0.25, 0]])
                bar._y, bar._w = y, v * SC
                bars.add(bar)
                nm.move_to([X0 - 0.25, y, 0], aligned_edge=RIGHT)
                nums.add(txt(f"{v:.3f}", size=SIZE_LABEL, color=INK if col == INK else DIM)
                         .move_to([X0 + v * SC + 0.2, y, 0], aligned_edge=LEFT))
            axis = Line([X0, -0.2, 0], [X0 + 2.25 * SC, -0.2, 0], color=AXIS, stroke_width=2)
            ticks = VGroup(*[Line([X0 + v * SC, -0.2, 0], [X0 + v * SC, -0.26, 0], color=AXIS, stroke_width=2)
                             for v in (0, 1, 2)])
            tl = VGroup(*[txt(str(v), size=SIZE_TINY, color=DIM).next_to([X0 + v * SC, -0.26, 0], DOWN, buff=0.1)
                          for v in (0, 1, 2)])
            align_baselines(*tl)
            # one seed per model: the 0.011 dev gap is not a headline (their test losses tie), so the
            # chip says what the narration says, with the sample size underneath
            dchip = pill("≈ the same", color=INK, size=SIZE_SMALL)
            dchip.move_to([nums.get_right()[0] + 0.45, np.mean(ys) + 0.1, 0], aligned_edge=LEFT)
            d_n = txt("one run each", size=SIZE_TINY, color=DIM).next_to(dchip, DOWN, buff=0.1)
            dchip.add(d_n)
            brk = VMobject(stroke_color=DIM, stroke_width=2)
            bx = nums.get_right()[0] + 0.15
            brk.set_points_as_corners([[bx - 0.1, ys[0], 0], [bx, ys[0], 0], [bx, ys[1], 0], [bx - 0.1, ys[1], 0]])
            ul_init = Line(c2.get_corner(DL) + DOWN * 0.07, c2.get_corner(DR) + DOWN * 0.07, color=HILITE, stroke_width=2.5)
            ul_init.set_points_as_corners([ul_init.get_start(), ul_init.get_start() + RIGHT * 1e-3])
            w1 = txt("forgiving", size=SIZE_H1, color=INK, weight=SEMIBOLD)
            w2 = txt(", not irrelevant", size=SIZE_H1, color=INK, weight=SEMIBOLD)
            phrase = VGroup(w1, w2).arrange(RIGHT, buff=0.04)
            align_baselines(w1, w2)
            phrase.move_to([0, -2.15, 0])
            ul = Line(ORIGIN, RIGHT, color=HILITE, stroke_width=4)
            u0 = np.array([w1.get_left()[0], text_baseline(w1) - 0.16, 0])
            u1 = np.array([w1.get_right()[0], text_baseline(w1) - 0.16, 0])
            ul.set_points_as_corners([u0, u0 + RIGHT * 1e-3])
            line2 = txt("it pays off most in deep nets", size=SIZE_BODY, color=DIM)
            line2.next_to(phrase, DOWN, buff=0.4)
            hide(title, cap, names[0], names[1], nums, axis, ticks, tl, dchip, brk, phrase, line2, ul, ul_init)
            self.add(title, cap, axis, ticks, tl, bars, names[0], names[1], nums, brk, dchip, ul_init, phrase, ul,
                     line2)

            def grow(u):
                for bar in bars:
                    w = max(bar._w * u, 1e-3)
                    y = bar._y
                    bar.set_points_as_corners([[X0, y - 0.25, 0], [X0 + w, y - 0.25, 0], [X0 + w, y + 0.25, 0],
                                               [X0, y + 0.25, 0], [X0, y - 0.25, 0]])

            def ul_draw(line, a, z):
                def f(u):
                    line.set_stroke(opacity=1)
                    line.set_points_as_corners([a, a + (z - a) * max(u, 1e-3)])
                return f
            t_v = T("validation")
            ev = [fade_out(self.dash_left, 0.0, 0.55),
                  fade_in(VGroup(title, cap), 0.35, 0.9),
                  fade_in(VGroup(axis, ticks, tl, names[0], names[1]), 0.7, 1.2),
                  Ev(t_v, T("moves") + 0.4, grow, rate_functions.ease_out_cubic),
                  fade_in(nums[0], T("two", 1) - 0.1, T("two", 1) + 0.3),
                  fade_in(nums[1], T("two", 2) - 0.1, T("two", 2) + 0.3),
                  fade_in(VGroup(brk, dchip), T("nine") + 0.15, T("nine") + 0.55),
                  Ev(T("init", 1) - 0.1, T("good") + 0.1,
                     ul_draw(ul_init, c2.get_corner(DL) + DOWN * 0.07, c2.get_corner(DR) + DOWN * 0.07)),
                  fade_out(VGroup(bars, nums, names[0], names[1], axis, ticks, tl, brk, dchip), T("Batch") - 0.3,
                           T("Batch") + 0.3, to=0.35),
                  fade_in(phrase, T("Batch") - 0.1, T("makes") + 0.2),
                  Ev(T("forgiving") - 0.05, T("forgiving") + 0.6, ul_draw(ul, u0, u1)),
                  fade_in(line2, T("it") - 0.3, T("it") + 0.15),
                  ]
            # hold everything until the narration has ended, then fade to BG
            self.tl(b, audio_end, ev)
            everything = [m for m in self.mobjects if m is not self.anchor]
            self.tl(b, b.dur, [fade_out(Group(*everything), audio_end, audio_end + FADE)])
