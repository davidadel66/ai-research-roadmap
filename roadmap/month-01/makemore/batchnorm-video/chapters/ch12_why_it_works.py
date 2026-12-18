"""Chapter 12 - Why it really works.

b01  A gold BN block asks 'why?'; the ch4 paper card (parked top-right) twists in and
     enlarges; its title phrase 'Reducing Internal Covariate Shift' lights up.
b02  The covariate-shift story on REAL data (depth_drift.json): layer 4's tanh output
     (= Linear 5's input) drifts over no-BN training steps 0 -> 2,000 (std 0.66 -> 0.76,
     saturated 6.2% -> 15.9%) away from a dashed 'where Linear 5's input started'.
     A BN block drops in, gold clamps pin the distribution, and the BN run's
     checkpoints barely move (std 0.64 -> 0.66).
b03  Four claims pop out of the paper card, each with a small moving icon.
b04  Santurkar et al. 2018 card 'tests' the story; the clamped histogram gets random
     shift + scale noise after BN on every step (illustration).
b05  Schematic training-loss curves after Santurkar et al. (BN + noise ~ BN >> no BN)
     and their covariate-shift measure (BN not lower).
b06  Two contour landscapes (jagged ravine vs smooth bowl) in fog (opaque beyond ~1 stride); probes a
     few strides ahead; one long stride on each; the smoothness inequality.
b07  Three overlapping explanations, 'still debated'; it works (image models, decent
     batches). Fade to BG.

Render (from VD):
    uv run manim render -qm --media_dir media/ch12 chapters/ch12_why_it_works.py Ch12WhyItWorks
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

import contourpy

# =======================================================================================
# data: depth_drift.json, layer 4 (index 3) tanh output = the input of Linear 5
# =======================================================================================
_DD = load_precomputed("depth_drift")
SNAP_STEPS = [int(s) for s in _DD["snapshot_steps"]]          # [0, 100, 500, 1000, 2000]
DD_STEPS = np.asarray(_DD["steps"], float)                     # 0, 50, ..., 2000
L4 = 3


def _run(cfg: str) -> dict:
    c = _DD["configs"][cfg]
    H = [c["hist_snapshots"][str(s)][L4] for s in SNAP_STEPS]
    edges = np.asarray(H[0]["edges"], float)
    assert len(edges) == 41 and abs(edges[0] + 1) < 1e-9 and abs(edges[-1] - 1) < 1e-9
    counts = [np.asarray(h["counts"], float) for h in H]
    assert all(abs(cc.sum() - counts[0].sum()) < 1e-6 for cc in counts)
    return dict(counts=counts,
                std=np.asarray([r[L4] for r in c["act_std"]], float),
                sat=np.asarray([r[L4] for r in c["sat_pct"]], float),
                mean=np.asarray([r[L4] for r in c["act_mean"]], float))


NOBN = _run("nobn_tanh_gain1.667")
BNRUN = _run("bn_tanh_gain1.667")
EDGES = np.linspace(-1, 1, 41)
BIN_W = 0.05
_ALL = NOBN["counts"] + BNRUN["counts"]
YMAX = max(float((c / c.sum() / BIN_W).max()) for c in _ALL) * 1.04
# storyboard numbers (b02): std 0.66 -> 0.76, saturated 6.2% -> 15.9%; BN 0.64 -> 0.66
assert abs(NOBN["std"][0] - 0.6637) < 1e-3 and abs(NOBN["std"][40] - 0.7559) < 1e-3
assert abs(NOBN["sat"][0] - 6.241) < 1e-2 and abs(NOBN["sat"][40] - 15.87) < 1e-2
assert abs(BNRUN["std"][0] - 0.6396) < 1e-3 and abs(BNRUN["std"][40] - 0.6552) < 1e-3


def run_state(run: dict, u: float):
    """u in [0, 4] walks the 5 real snapshots. Returns (counts, step, std, sat, mean);
    std/sat/mean come from the 50-step series at that step."""
    u = float(np.clip(u, 0, len(SNAP_STEPS) - 1))
    k = min(int(u), len(SNAP_STEPS) - 2)
    f = u - k
    counts = run["counts"][k] * (1 - f) + run["counts"][k + 1] * f
    step = SNAP_STEPS[k] * (1 - f) + SNAP_STEPS[k + 1] * f
    return (counts, step, float(np.interp(step, DD_STEPS, run["std"])),
            float(np.interp(step, DD_STEPS, run["sat"])), float(np.interp(step, DD_STEPS, run["mean"])))


# ---- b04 illustration: random shift + scale noise after BN, pushed through tanh ------
_SUB = 24
_T_SUB = (EDGES[:-1, None] + BIN_W * (np.arange(_SUB)[None, :] + 0.5) / _SUB)     # (40, 24)
_X_SUB = np.arctanh(np.clip(_T_SUB, -0.9995, 0.9995))                           # pre-tanh
_W_SUB = BNRUN["counts"][-1][:, None] / _SUB * np.ones((1, _SUB))


def noisy_counts(m: float, s: float) -> np.ndarray:
    t = np.tanh(s * _X_SUB + m)
    c, _ = np.histogram(np.clip(t, -0.99999, 0.99999).ravel(), bins=EDGES, weights=_W_SUB.ravel())
    return c


_RNG = np.random.default_rng(1218)
JOLTS = [(float(_RNG.uniform(-0.85, 0.85)), float(np.exp(_RNG.uniform(np.log(0.5), np.log(1.9)))))
         for _ in range(64)]
JOLT_COUNTS = [noisy_counts(m, s) for m, s in JOLTS]
JOLT_ZIG = [_RNG.uniform(-1, 1, 7) for _ in range(64)]

# =======================================================================================
# small helpers
# =======================================================================================
BIG = 1.1          # b01 enlarged card
CARD_W = 6.2       # natural card width (storyboard: about 6.2)
# Parked cards use a compact layout so no text drops below SIZE_TINY (review fix):
# authors at AUTH_PT, the key title phrase at KEY_PT (effective point sizes).
AUTH_PT, KEY_PT = 18.5, 20.5
UR_PT = np.array([config.frame_width / 2 - 0.3, config.frame_height / 2 - 0.3, 0.0])


def fout(*mobs, **kw):
    return [FadeOut(m, **kw) for m in mobs]


def delayed(d: float, f=smooth):
    """rate_func that waits for fraction d of the run time, then runs f."""
    return lambda t: f(float(np.clip((t - d) / max(1 - d, 1e-6), 0, 1)))


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _card(authors: str, lines: list[list[str]], text_scale: float | None = None) -> VGroup:
    """storyboard paper_card motif: PANEL card + GRID stroke, DIM authors/year (SIZE_SMALL),
    INK title (SIZE_LABEL) in 2 lines. lines = [[part, part..], [part..]] so phrases can
    be lit separately. Returns card with .bg .authors .parts (flat list) .rows."""
    a = txt(authors, size=SIZE_SMALL, color=DIM)
    rows, parts = [], []
    for ln in lines:
        ps = [txt(p, size=SIZE_LABEL, color=INK, weight=MEDIUM) for p in ln]
        for p, q in zip(ps[:-1], ps[1:]):
            q.next_to(p, RIGHT, buff=0.14)
        align_baselines(*ps)
        rows.append(VGroup(*ps))
        parts += ps
    body = VGroup(a, *rows).arrange(DOWN, aligned_edge=LEFT, buff=0.17)
    for r in rows:
        r.align_to(a, LEFT)
    k = text_scale if text_scale is not None else (CARD_W - 0.6) / body.width
    body.scale(k)
    bg = panel(body, buff=0.3)
    card = VGroup(bg, body)
    card.bg, card.body, card.authors, card.parts, card.rows, card.k = bg, body, a, parts, rows, k
    return card


def ioffe_card() -> VGroup:
    """3 title rows (narrower card, so the text stays >= SIZE_TINY at the b03 size).
    .full0 = untouched scale-1 copy, the reference for ioffe_full / ioffe_compact."""
    c = _card("Ioffe & Szegedy, 2015",
              [["Batch Normalization: Accelerating"], ["Deep Network Training by"],
               ["Reducing Internal Covariate Shift"]])
    c.l1, c.l2a, c.ics = c.parts
    c.glow = c.ul = None              # added in b01 (the ICS phrase lights up)
    c.full0 = c.copy()
    return c


def _ioffe_units(c):
    """(unit, reference part) pairs; the ICS unit carries its glow + underline."""
    ph = VGroup(*[m for m in (c.glow, c.ics, c.ul) if m is not None])
    return [(c.authors, c.authors), (c.l1, c.l1), (c.l2a, c.l2a), (ph, c.ics)]


def _put(unit, ref, ref0, s: float, pos):
    """scale `unit` so `ref` is s x its natural size (ref0), then centre ref at pos."""
    unit.scale(s * ref0.width / ref.width, about_point=ref.get_center())
    unit.shift(np.asarray(pos) - ref.get_center())


def ioffe_full(card, s: float, center) -> VGroup:
    """target copy: the full 3-row layout at scale s, centred at `center` (keeps colours)."""
    t, f0 = card.copy(), card.full0
    o = f0.bg.get_center()
    for (u, r), (_, r0) in zip(_ioffe_units(t), _ioffe_units(f0)):
        _put(u, r, r0, s, np.asarray(center) + s * (r0.get_center() - o))
    t.bg.become(f0.bg.copy().scale(s).move_to(center))
    for p in (t.authors, t.l1, t.l2a, t.ics):
        p.set_opacity(1)
    return t


def ioffe_compact(card, point, edge=UR, inplace: bool = False, pad: float = 0.27, gap: float = 0.1) -> VGroup:
    """parked layout: authors (AUTH_PT) over 'Reducing Internal Covariate Shift' (KEY_PT);
    the other title rows shrink into the phrase and fade. The card's `edge` lands on point."""
    t, f0 = (card if inplace else card.copy()), card.full0
    sa, sp = AUTH_PT / (SIZE_SMALL * card.k), KEY_PT / (SIZE_LABEL * card.k)
    _put(t.authors, t.authors, f0.authors, sa, ORIGIN)
    ph = _ioffe_units(t)[3][0]
    _put(ph, t.ics, f0.ics, sp, ORIGIN)
    ph.shift(RIGHT * (t.authors.get_left()[0] - t.ics.get_left()[0])
             + UP * (t.authors.get_bottom()[1] - gap - t.ics.get_top()[1]))
    for p, p0 in ((t.l1, f0.l1), (t.l2a, f0.l2a)):
        _put(p, p, p0, sp, t.ics.get_center() + sp * (p0.get_center() - f0.ics.get_center()))
        p.set_opacity(0)
    content = VGroup(t.authors, t.ics)
    t.bg.become(RoundedRectangle(width=content.width + 2 * pad, height=content.height + 2 * pad,
                                 corner_radius=0.16, fill_color=PANEL, fill_opacity=1, stroke_color=GRID,
                                 stroke_width=1.5).move_to(content))
    t.shift(np.asarray(point) - t.bg.get_critical_point(edge))
    return t


def card_morph(card, dst, twist: float = 0.0, **kw) -> Animation:
    """morph card -> dst (same family structure) part by part; optional twist (radians)."""
    src = card.copy()
    fam, f1, f2 = card.get_family(), src.get_family(), dst.get_family()
    assert len(fam) == len(f1) == len(f2)
    # parts that vanish fade out early, parts that appear fade in late, so hidden title
    # rows never show while they cross the authors line mid-morph
    op = lambda m: float(m.get_fill_opacity()) if isinstance(m, VMobject) else 1.0
    modes = [(-1 if op(q) < op(p) - 0.5 else 1 if op(q) > op(p) + 0.5 else 0) for p, q in zip(f1, f2)]

    def upd(m, a):
        for x, p, q, md in zip(fam, f1, f2, modes):
            x.points = p.points + (q.points - p.points) * a
            ac = a if md == 0 else (min(1.0, a / 0.35) if md < 0 else max(0.0, (a - 0.68) / 0.32))
            x.interpolate_color(p, q, ac)
        if twist:
            m.rotate(twist * np.sin(PI * a) * (1 - a))

    kw.setdefault("rate_func", smooth)
    return UpdateFromAlphaFunc(card, upd, **kw)


def santurkar_card(k: float) -> VGroup:
    c = _card("Santurkar, Tsipras, Ilyas & Madry, 2018",
              [["How Does Batch Normalization"], ["Help Optimization?"]], text_scale=k)
    return c


def linear_block(h: float = 2.0, w: float = 0.42) -> VGroup:
    """WEIGHT Linear column (NetworkStrip look) with weight-row stripes that shimmer
    while the network trains (see FeedRig.shimmer)."""
    box = RoundedRectangle(width=w, height=h, corner_radius=0.1, stroke_color=WEIGHT, stroke_width=2.5,
                           fill_color=WEIGHT, fill_opacity=0.14)
    n = 8
    pitch = (h - 0.3) / n
    stripes = VGroup(*[Rectangle(width=w * 0.56, height=pitch * 0.5, stroke_width=0, fill_color=WEIGHT,
                                 fill_opacity=0.3).move_to(box.get_top() + DOWN * (0.15 + pitch * (i + 0.5)))
                       for i in range(n)])
    g = VGroup(box, stripes)
    g.box, g.stripes = box, stripes
    rng = np.random.default_rng(int(h * 100) + 7)
    g.omega = rng.uniform(2.5, 6.0, n)
    g.phase = rng.uniform(0, TAU, n)
    return g


def bracket(x, y0, y1, side: int, color=STAT, tick: float = 0.13, width: float = 4) -> VMobject:
    """'[' (side=-1, opens right) or ']' (side=+1) at scene x, from y0 to y1."""
    m = VMobject(stroke_color=color, stroke_width=width)
    m.set_points_as_corners([[x - side * tick, y1, 0], [x, y1, 0], [x, y0, 0], [x - side * tick, y0, 0]])
    return m


# =======================================================================================
# b02/b04 rig: Linear 4 -> [BN slot] -> (noise) -> tanh -> histogram -> Linear 5
# A plain container of TOP-LEVEL mobjects (not a VGroup), so fades never re-parent parts.
# One driver Mobject runs refresh (real data), shimmer (training) and an optional hook.
# =======================================================================================
class FeedRig:
    YB = 0.1

    def __init__(self):
        yb = self.YB
        self.lin4 = linear_block().move_to([-6.05, yb, 0])
        self.slot = DashedVMobject(RoundedRectangle(width=0.5, height=1.15, corner_radius=0.08, stroke_color=FAINT,
                                                    stroke_width=2), num_dashes=22).move_to([-5.25, yb, 0])
        self.bn = bn_block(0.5, 1.15).move_to(self.slot)
        self.noise_pos = np.array([-4.42, yb, 0])
        self.tanh = tanh_glyph(0.5).move_to([-3.62, yb, 0])
        self.hist = Histogram(counts=NOBN["counts"][0], x_range=(-1, 1), bins=40, width=5.0, height=2.55,
                              y_max=YMAX, sat_x=TANH_SAT, x_ticks=[-1, 0, 1], bar_gap=0.18)
        self.hist.shift(RIGHT * (0.05 - self.hist.axis_line.get_center()[0])
                        + UP * (-1.2 - self.hist.axis_line.get_center()[1]))
        self.lin5 = linear_block().move_to([4.3, yb, 0])
        w = dict(color=FAINT, stroke_width=2)
        hl = self.hist.axis_line.get_left()[0]
        hr = self.hist.axis_line.get_right()[0]
        self.w1 = Line(self.lin4.get_right(), self.slot.get_left(), **w)
        self.w2 = Line(self.slot.get_right(), self.tanh.get_left() + LEFT * 0.05, **w)
        self.w3 = Arrow([self.tanh.get_right()[0] + 0.05, yb, 0], [hl - 0.12, yb, 0], buff=0, color=DIM,
                        stroke_width=2.5, tip_length=0.14, max_tip_length_to_length_ratio=0.4)
        self.w4 = Arrow([hr + 0.12, yb, 0], self.lin5.get_left() + LEFT * 0.04, buff=0, color=DIM,
                        stroke_width=2.5, tip_length=0.14, max_tip_length_to_length_ratio=0.4)
        lab = lambda s, m: txt(s, size=SIZE_SMALL, color=DIM).next_to(m, DOWN, buff=0.22)
        self.l_lin4 = lab("Linear 4", self.lin4)
        self.l_tanh = txt("tanh", size=SIZE_SMALL, color=DIM).move_to([self.tanh.get_x(), 0, 0])
        self.l_lin5 = lab("Linear 5", self.lin5)
        align_baselines(self.l_lin4, self.l_tanh, self.l_lin5)
        self.caption = txt("layer 4 output = Linear 5's input", size=SIZE_SMALL, color=DIM)
        self.caption.next_to(self.hist.tick_labels, DOWN, buff=0.22).set_x(self.hist.axis_line.get_x())
        self.blocks = [self.w1, self.w2, self.lin4, self.slot, self.tanh, self.lin5,
                       self.l_lin4, self.l_tanh, self.l_lin5]

        # ---- live state: two real runs blended by mix --------------------------------
        self.u_n, self.u_b, self.mix = ValueTracker(0), ValueTracker(0), ValueTracker(0)
        self.train_speed = ValueTracker(0)
        self.clamp = ValueTracker(0)
        self.hist_live = False
        self.hook = None
        self._T = 0.0
        # readouts
        self.pill_n = pill("no BN", color=MUTED, size=SIZE_SMALL)
        self.pill_b = pill("with BN", color=INK, size=SIZE_SMALL)     # review fix: gold stays on the BN block
        y_r = self.hist.axis_line.get_y() + 2.55 + 1.1     # readout row; the legend sits below it
        self.l_step = txt("step", size=SIZE_SMALL, color=DIM)
        self.n_step = LiveNumber(0, fmt=lambda v: f"{int(round(v)):,}", size=SIZE_SMALL, color=INK, font=SANS)
        self.l_std = txt("std", size=SIZE_SMALL, color=DIM)
        self.n_std = LiveNumber(NOBN["std"][0], fmt="{:.2f}", size=SIZE_SMALL, color=INK, font=SANS)
        self.l_sat = txt("saturated", size=SIZE_SMALL, color=DIM)
        self.n_sat = LiveNumber(NOBN["sat"][0], fmt="{:.1f}%", size=SIZE_SMALL, color=DIM, font=SANS)
        self.pill_n.move_to([self.tanh.get_left()[0] - 0.1, y_r, 0], aligned_edge=LEFT)
        self.pill_b.move_to(self.pill_n, aligned_edge=LEFT)
        self.l_step.next_to(self.pill_b, RIGHT, buff=0.3)
        self.n_step.next_to(self.l_step, RIGHT, buff=0.14)
        self.n_sat.move_to([self.lin5.get_right()[0] + 0.15, y_r, 0], aligned_edge=RIGHT)
        self.l_sat.next_to(self.n_sat, LEFT, buff=0.14)
        self.n_std.next_to(self.l_sat, LEFT, buff=0.5)
        self.l_std.next_to(self.n_std, LEFT, buff=0.14)
        align_baselines(self.l_step, self.n_step, self.l_std, self.n_std, self.l_sat, self.n_sat,
                        y=text_baseline(self.pill_n[1]))
        self.readouts = [self.l_step, self.n_step, self.l_std, self.n_std, self.l_sat, self.n_sat]
        # the gold clamps (b02 'pin'). Review fix: the unlabeled +-sigma markers were dropped
        # (they read as stray light bars inside the histogram)
        self.clamps = VGroup(VMobject(), VMobject())
        # dashed outline: 'where Linear 5's input started' (step-0 shape of the current run)
        self.outline = self._outline(self._dens(NOBN["counts"][0]))
        # legend above the histogram: dashed swatch + label (review fix: was floating among the bars)
        sw = DashedLine(ORIGIN, RIGHT * 0.62, dash_length=0.09, dashed_ratio=0.6)
        sw.set_stroke(INK, width=3.4, opacity=1)
        lt = txt("where Linear 5's input started", size=SIZE_SMALL, color=INK)     # review fix (was 'learned to expect')
        l0 = txt("(step 0)", size=SIZE_SMALL, color=DIM)
        l0.next_to(lt, RIGHT, buff=0.14)
        align_baselines(lt, l0)
        sw.next_to(lt, LEFT, buff=0.2).set_y(lt.get_y() - 0.02)
        self.exp_label = VGroup(sw, lt, l0)
        self.exp_label.move_to(self.hist.x_to_point(0.0, 0) + UP * (2.55 + 0.5))
        # clamp caption (b02 pin): BN pins the pre-activation, so the tanh output spread stays put
        self.clamp_cap = txt("BN fixes the pre-activation, so the tanh output stays put", size=SIZE_TINY, color=DIM)
        self.clamp_cap.next_to(self.caption, DOWN, buff=0.2).set_x(self.hist.axis_line.get_x())
        # 'new run' tag (b02): the BN numbers come from a separate training run
        self.run_tag = txt("a separate training run", size=SIZE_SMALL, color=DIM)
        self.run_tag.next_to(self.pill_b, UP, buff=0.2, aligned_edge=LEFT).shift(RIGHT * 0.05)
        self.std_now = NOBN["std"][0]
        self.driver = Mobject()
        self.driver.add_updater(lambda m, dt: self.tick(dt))
        Group(*self.parts()).shift(DOWN * 0.35)
        self.noise_pos = self.noise_pos + DOWN * 0.35
        self.refresh()

    def parts(self):
        """Everything that can be on screen (for scaling the whole rig)."""
        return [*self.blocks, self.bn, self.w3, self.w4, self.hist, self.caption, self.pill_n, self.pill_b,
                *self.readouts, self.clamps, self.outline, self.exp_label, self.clamp_cap,
                self.run_tag]

    # ---- geometry helpers ---------------------------------------------------------------
    def k(self):
        return self.hist.axis_line.get_length() / 5.0

    def _dens(self, counts):
        return np.asarray(counts, float) / max(np.sum(counts), 1) / BIN_W

    def _outline_points(self, dens):
        h = self.hist
        pts = [h.x_to_point(-1.0, 0)]
        for i, d in enumerate(dens):
            pts += [h.x_to_point(EDGES[i], d), h.x_to_point(EDGES[i + 1], d)]
        pts.append(h.x_to_point(1.0, 0))
        return pts

    def _outline(self, dens, opacity: float = 0.9):
        poly = VMobject().set_points_as_corners(self._outline_points(dens))
        d = DashedVMobject(poly, num_dashes=120, dashed_ratio=0.6)
        d.set_stroke(INK, width=3.4 * self.k(), opacity=opacity)
        return d

    def set_outline(self, dens, opacity: float = 0.9):
        self.outline.become(self._outline(dens, opacity))

    def state(self):
        cn, sn, dn, tn, mn = run_state(NOBN, self.u_n.get_value())
        cb, sb, db, tb, mb = run_state(BNRUN, self.u_b.get_value())
        a = self.mix.get_value()
        lerp = lambda p, q: p * (1 - a) + q * a
        # the step is never blended: as soon as the BN run mixes in, show the BN run's own step
        # (review fix: lerping 2,000 -> 0 read as 'adding BN undid the training')
        step = sb if a > 1e-6 else sn
        return lerp(cn, cb), step, lerp(dn, db), lerp(tn, tb), lerp(mn, mb)

    def refresh(self):
        counts, step, std, sat, mean = self.state()
        self.hist.set_data(counts=counts)
        self.n_step.set_value(step)
        self.n_std.set_value(std)
        self.n_sat.set_value(sat)
        self.std_now = std
        h, k = self.hist, self.k()
        c = self.clamp.get_value()
        y0 = h.axis_line.get_y() + 0.02 * k
        y1 = y0 + 1.0 * k
        for sgn, cl in zip((-1, 1), self.clamps):
            x = interpolate(sgn * 1.22, sgn * std, smooth(min(c, 1.0)))
            px = h.x_to_point(x, 0)[0]
            cl.become(bracket(px, y0, y1, sgn, tick=0.14 * k, width=4.5 * k))
            cl.set_stroke(opacity=float(np.clip(c * 2.5, 0, 1)))

    def shimmer(self, dt):
        sp = self.train_speed.get_value()
        self._T += dt * min(sp, 1.0)
        for blk, amp in ((self.lin4, 1.0), (self.lin5, float(np.clip(sp - 1.0, 0, 1) * 2))):
            for i, s in enumerate(blk.stripes):
                o = 0.3 + amp * 0.42 * np.sin(blk.omega[i] * self._T + blk.phase[i]) ** 2 * min(self._T, 1.0)
                s.set_fill(opacity=float(o))

    def tick(self, dt):
        if self.hist_live:
            self.refresh()
        if self.hook is not None:
            self.hook(dt)
        self.shimmer(dt)


# =======================================================================================
# b03 claim chips with small moving icons
# =======================================================================================
ANCHOR_W = 1.65     # icon slot width (wide enough for the 'no BN' / 'BN' bar labels)


class ClaimChip(VGroup):
    def __init__(self, line1: str, kind: str, width: float, line2: str | None = None, height: float = 1.02):
        super().__init__()
        self.kind = kind
        self.bg = RoundedRectangle(width=width, height=height, corner_radius=0.16, fill_color=PANEL,
                                   fill_opacity=1, stroke_color=GRID, stroke_width=1.5)
        self.anchor = Rectangle(width=ANCHOR_W, height=height - 0.2, stroke_width=0, fill_opacity=0)
        self.anchor.move_to(self.bg.get_left() + RIGHT * (0.15 + ANCHOR_W / 2))
        t1 = txt(line1, size=SIZE_LABEL, color=INK)
        rows = VGroup(t1)
        if line2:
            rows.add(txt(line2, size=SIZE_SMALL, color=DIM))
            rows.arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        rows.next_to(self.anchor, RIGHT, buff=0.2)
        self.rows = rows
        self.add(self.bg, self.anchor, rows)
        self.T = 0.0
        self.v = 0.0          # 0 -> 1 'activation' of the icon (slider up / bar shrink)
        if kind == "lr":
            self.track = Line(LEFT * 0.45, RIGHT * 0.45, color=FAINT, stroke_width=5)
            self.fill = Line(LEFT * 0.45, LEFT * 0.44, color=INK, stroke_width=5)
            self.knob = Dot(radius=0.08, color=INK)
            self.cap = txt("lr", size=SIZE_TINY, color=DIM)
            self.icon = VGroup(self.track, self.fill, self.knob, self.cap)
        elif kind == "init":
            d = GainDial(1.0, vmin=0, vmax=3, radius=0.3, label=None)
            d.remove(d.value_text)
            self.dial = d
            self.icon = VGroup(d)
        elif kind == "reg":
            self.trace = VMobject(stroke_color=XHAT, stroke_width=3)
            self.tip = Dot(radius=0.06, color=XHAT)
            self.icon = VGroup(self.trace, self.tip)
        else:  # 'steps': long MUTED bar (without BN) vs ACT bar that shrinks to 1/14
            self.bar0 = Rectangle(width=1.0, height=0.16, stroke_width=0, fill_color=MUTED, fill_opacity=0.9)
            self.bar1 = Rectangle(width=1.0, height=0.16, stroke_width=0, fill_color=ACT, fill_opacity=0.95)
            self.lab0 = txt("no BN", size=SIZE_TINY, color=DIM)
            self.lab1 = txt("BN", size=SIZE_TINY, color=ACT)
            self.icon = VGroup(self.bar0, self.bar1, self.lab0, self.lab1)
        self.add(self.icon)
        self.refresh(0.0)

    def refresh(self, dt: float):
        self.T += dt
        c = self.anchor.get_center()
        k = self.anchor.width / ANCHOR_W
        if self.kind == "lr":
            v = 0.12 + 0.83 * smooth(np.clip(self.v, 0, 1)) + 0.03 * np.sin(2.2 * self.T) * (self.v >= 1)
            a, bpt = c + LEFT * 0.45 * k + DOWN * 0.08 * k, c + RIGHT * 0.45 * k + DOWN * 0.08 * k
            self.track.put_start_and_end_on(a, bpt)
            self.fill.put_start_and_end_on(a, a + (bpt - a) * max(v, 0.01))
            self.knob.move_to(a + (bpt - a) * v)
            self.cap.move_to(a + UP * 0.28 * k, aligned_edge=LEFT)
        elif self.kind == "init":
            self.dial.move_to(c)
            self.dial.set_value(1.5 + 1.2 * np.sin(1.7 * self.T))
        elif self.kind == "reg":
            xs = np.linspace(-0.5, 0.5, 34)
            ph = 4.0 * self.T
            ys = 0.15 * (np.sin(9.1 * xs - ph) * 0.55 + np.sin(17.3 * xs + 1.3 * ph) * 0.3
                         + np.sin(29.0 * xs - 2.1 * ph + 1.0) * 0.25)
            pts = [c + k * np.array([x, y, 0]) for x, y in zip(xs, ys)]
            self.trace.set_points_smoothly(pts)
            self.tip.move_to(pts[-1])
        else:
            full = 0.86
            w1 = full * (1.0 - (1.0 - 1.0 / 14.0) * smooth(np.clip(self.v, 0, 1)))
            left = c + LEFT * 0.06 * k
            self.bar0.stretch_to_fit_width(full * k).move_to(left + UP * 0.15 * k, aligned_edge=LEFT)
            self.bar1.stretch_to_fit_width(max(w1, 0.01) * k).move_to(left + DOWN * 0.15 * k, aligned_edge=LEFT)
            self.lab0.move_to(left + LEFT * 0.1 * k + UP * 0.15 * k, aligned_edge=RIGHT)
            self.lab1.move_to(left + LEFT * 0.1 * k + DOWN * 0.15 * k, aligned_edge=RIGHT)

    def go(self):
        self.add_updater(lambda m, dt: m.refresh(dt))


# =======================================================================================
# b06 contour landscapes
# =======================================================================================
XR, YR = (-2.4, 2.4), (-1.5, 1.5)


def f_jag(x, y):
    return x ** 2 + 20 * y ** 2 + 0.4 * np.sin(5 * x) * np.sin(5 * y)


def g_jag(x, y):
    return np.array([2 * x + 2 * np.cos(5 * x) * np.sin(5 * y), 40 * y + 2 * np.sin(5 * x) * np.cos(5 * y)])


def f_bowl(x, y):
    return x ** 2 + 2 * y ** 2


def g_bowl(x, y):
    return np.array([2 * x, 4 * y])


ETA = 0.35
START = np.array([-1.9, 0.08])     # theta_2 lands ~0.4 inside the jagged map (was on its border)


def gd_path(g, n):
    p, out = START.copy(), [START.copy()]
    for _ in range(n):
        p = p - ETA * g(*p)
        out.append(p.copy())
    return out


PATH_JAG = gd_path(g_jag, 1)      # one long stride: across the ravine, high up the far wall
PATH_BOWL = gd_path(g_bowl, 3)    # three long strides: straight down to the bottom
FOG_RGB = np.array([0x26, 0x30, 0x40], float)   # haze between PANEL_2 and GRID
CLEAR_RGB = np.array([0x4C, 0x5A, 0x6E], float)  # 'clear air' lift around the hiker (lighter than the fog)
FOG_IN, FOG_OUT = 0.35, 0.95      # clear radius / fully fogged radius (scene units, ~one stride)


def _hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


class Landscape(Group):
    """2-D loss landscape: PANEL card, soft valley shading (image), an 'air' layer under the
    contours (lightens the clear zone around the hiker), contour lines (contourpy ->
    VMobjects), a fog layer over them (opaque beyond about one stride), and the border on
    top. Both fog images are rewritten every frame around the hiker. d2s(x, y) maps data
    coords to the scene.

    Review fix: the fog used to be a ~0.9-alpha grey wash that left every contour readable,
    and the clear disk showed the darker PANEL, so it read as a hole. Now contours beyond
    ~1 unit are >= 96 % covered, and the clear zone is the valley shade lifted toward
    CLEAR_RGB (lighter than the fog)."""

    FOG_PAD = 0.05

    def __init__(self, f, levels, width: float = 5.6, height: float = 3.5, radius: float = 0.18):
        super().__init__()
        self.f, self.W, self.H, self.R = f, width, height, radius
        self.frame = Rectangle(width=width, height=height, stroke_width=0, fill_opacity=0)
        self.bg = RoundedRectangle(width=width, height=height, corner_radius=radius, fill_color=PANEL,
                                   fill_opacity=1, stroke_width=0)
        # valley shading (log height), alpha-masked to the rounded rectangle
        nx, ny = 448, 280
        xs = np.linspace(XR[0], XR[1], nx)
        ys = np.linspace(YR[1], YR[0], ny)                      # row 0 = top
        Xg, Yg = np.meshgrid(xs, ys)
        Z = f(Xg, Yg)
        zn = np.clip(np.log1p(np.clip(Z - Z.min(), 0, None)) / np.log1p(levels[-1] - Z.min()), 0, 1)
        valley = (1 - zn) ** 2.2
        base, tint = _hex_rgb(PANEL), _hex_rgb(ACT)
        rgb = base[None, None, :] + (tint - base)[None, None, :] * (0.2 * valley)[..., None]
        self._mask_hi = self._mask(nx, ny)
        rgba = np.concatenate([rgb, 255 * self._mask_hi[..., None]], axis=-1).astype(np.uint8)
        self.shade = ImageMobject(rgba)
        self.shade.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
        self.shade.stretch_to_fit_width(width).stretch_to_fit_height(height)
        # contour lines
        gx = np.linspace(XR[0], XR[1], 520)
        gy = np.linspace(YR[0], YR[1], 330)
        GX, GY = np.meshgrid(gx, gy)
        gen = contourpy.contour_generator(GX, GY, f(GX, GY))
        self.lines = VGroup()
        self.level_of = []
        n = len(levels)
        for li, lv in enumerate(levels):
            # INK -> MUTED ramp (review fix: XHAT is the normalized-activation role)
            col = interpolate_color(ManimColor(INK), ManimColor(MUTED), li / max(n - 1, 1) * 0.95)
            op = 0.95 - 0.4 * li / max(n - 1, 1)
            for seg in gen.lines(lv):
                if len(seg) < 3:
                    continue
                pts = [self._d2l(x, y) for x, y in seg]
                vm = VMobject(stroke_color=col, stroke_width=2.3, stroke_opacity=op)
                vm.set_points_as_corners(pts)
                self.lines.add(vm)
                self.level_of.append(li)
        self._full = VGroup(*[l.copy() for l in self.lines]).set_stroke(opacity=0)
        # fog (low-res, bilinear). The two fog images overhang the card by FOG_PAD and their mask
        # is grown by ~0.6 px, so contour strokes ending at the card edge can't poke out; the
        # fringe sits under the GRID border, which has nearly the fog colour
        self.fnx, self.fny = 168, 105
        self.Wf, self.Hf = width + 2 * self.FOG_PAD, height + 2 * self.FOG_PAD
        lx = ((np.arange(self.fnx) + 0.5) / self.fnx - 0.5) * self.Wf
        ly = (0.5 - (np.arange(self.fny) + 0.5) / self.fny) * self.Hf      # row 0 = top
        self._lx, self._ly = np.meshgrid(lx, ly)            # local (unscaled) coords, y up
        qx = np.abs(self._lx) - (width / 2 - radius)
        qy = np.abs(self._ly) - (height / 2 - radius)
        sd = np.hypot(np.clip(qx, 0, None), np.clip(qy, 0, None)) - radius - 0.02
        self._mask_lo = np.clip(0.5 - sd / (self.Wf / self.fnx), 0, 1)
        # the valley shade at fog resolution (the clear zone is this, lifted toward CLEAR_RGB)
        Zl = f(XR[0] + (self._lx / width + 0.5) * (XR[1] - XR[0]), YR[0] + (self._ly / height + 0.5) * (YR[1] - YR[0]))
        znl = np.clip(np.log1p(np.clip(Zl - Z.min(), 0, None)) / np.log1p(levels[-1] - Z.min()), 0, 1)
        shade_lo = base + (tint - base) * (0.2 * (1 - znl) ** 2.2)[..., None]
        self._clear_rgb = shade_lo + (CLEAR_RGB - shade_lo) * 0.55
        blank = np.zeros((self.fny, self.fnx, 4), np.uint8)
        self.air = ImageMobject(blank.copy())       # under the contour lines
        self.fog = ImageMobject(blank.copy())       # over the contour lines
        for im in (self.air, self.fog):
            im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
            im.stretch_to_fit_width(self.Wf).stretch_to_fit_height(self.Hf)
        self.fog_amt = 0.0
        self.border = RoundedRectangle(width=width, height=height, corner_radius=radius, stroke_color=GRID,
                                       stroke_width=1.5, fill_opacity=0)
        self.add(self.frame, self._full, self.bg, self.shade, self.air, self.lines, self.fog, self.border)
        self.set_lines(0.0)

    def _mask(self, nx, ny):
        px = ((np.arange(nx) + 0.5) / nx - 0.5) * self.W
        py = ((np.arange(ny) + 0.5) / ny - 0.5) * self.H
        PX, PY = np.meshgrid(px, py)
        qx = np.abs(PX) - (self.W / 2 - self.R)
        qy = np.abs(PY) - (self.H / 2 - self.R)
        d = np.hypot(np.clip(qx, 0, None), np.clip(qy, 0, None)) - self.R
        return np.clip(0.5 - d / (self.W / nx), 0, 1)

    def _d2l(self, x, y):
        return np.array([(x - XR[0]) / (XR[1] - XR[0]) * self.W - self.W / 2,
                         (y - YR[0]) / (YR[1] - YR[0]) * self.H - self.H / 2, 0.0])

    def d2s(self, x, y):
        k = self.frame.width / self.W
        return self.frame.get_center() + self._d2l(x, y) * k

    def scale_k(self):
        return self.frame.width / self.W

    def set_lines(self, a: float, lag: float = 0.6):
        """Reveal contour lines: alpha 0..1, innermost levels first."""
        n = max(self.level_of) + 1 if self.level_of else 1
        for line, full, li in zip(self.lines, self._full, self.level_of):
            s = li / max(n - 1, 1) * lag
            t = float(np.clip((a - s) / (1 - lag), 0, 1))
            if t <= 0:
                line.pointwise_become_partial(full, 0, 0)
            else:
                line.pointwise_become_partial(full, 0, t)

    def draw_lines(self, **kw):
        kw.setdefault("rate_func", linear)
        return ComponentAnimation(self, lambda m, a: m.set_lines(smooth(a)), **kw)

    def update_fog(self, pos, T: float):
        amt = self.fog_amt
        if amt <= 1e-3:
            for im in (self.air, self.fog):
                im.pixel_array = np.zeros((self.fny, self.fnx, 4), np.uint8)
            return
        h = (np.asarray(pos) - self.frame.get_center()) / self.scale_k()      # hiker, local coords
        d = np.hypot(self._lx - h[0], self._ly - h[1])
        # slow drifting wisps, colour only (+-5 % brightness), so it reads as haze, not a card;
        # alpha is exactly 1 beyond FOG_OUT, so no contour (or the bowl's minimum) shows through
        X, Y = self._lx + self.W / 2, self.H / 2 - self._ly
        wisp = (np.sin(1.25 * X + 0.55 * Y + 0.3 * T) * np.sin(1.05 * Y - 0.45 * X - 0.22 * T)
                + 0.5 * np.sin(2.1 * X - 1.6 * Y + 0.4 * T)) / 1.5
        fog_rgb = FOG_RGB[None, None, :] * (1 + 0.05 * wisp)[..., None]
        s = smoothstep(FOG_IN, FOG_OUT, d)
        fog_a = amt * s * self._mask_lo
        # air (under the lines): clear-air colour at the hiker, the fog colour beyond the radius,
        # so the opaque fog on top is seamless and the clear zone is the lightest spot
        ca = smoothstep(0.0, FOG_OUT, d)[..., None]
        air_rgb = self._clear_rgb * (1 - ca) + fog_rgb * ca
        for im, rgb, a in ((self.air, air_rgb, amt * self._mask_lo), (self.fog, fog_rgb, fog_a)):
            rgba = np.empty((self.fny, self.fnx, 4))
            rgba[..., :3] = np.clip(rgb, 0, 255)
            rgba[..., 3] = 255 * np.clip(a, 0, 1)
            im.pixel_array = rgba.astype(np.uint8)


def grad_arrow(start, vec, color=GRAD, width: float = 4) -> Arrow:
    L = float(np.linalg.norm(vec))
    return Arrow(start, start + vec, buff=0, color=color, stroke_width=width, tip_length=min(0.16, 0.45 * L),
                 max_tip_length_to_length_ratio=0.45)


# =======================================================================================
# the scene
# =======================================================================================
class Ch12WhyItWorks(NarratedScene):
    chapter = "ch12"

    # ---- timing helpers ---------------------------------------------------------------
    def until(self, b, t: float):
        dt = t - b.elapsed
        if dt > 1 / 30:
            self.wait(dt)

    @staticmethod
    def rt(b, t_end: float, lo: float = 0.25, hi: float | None = None) -> float:
        r = max(lo, t_end - b.elapsed)
        return min(hi, r) if hi else r

    def construct(self):
        self.title_card(hold=0.5)
        self.beat01()
        self.beat02()
        self.beat03()
        self.beat04()
        self.beat05()
        self.beat06()
        self.beat07()

    # -----------------------------------------------------------------------------------
    def beat01(self):
        with self.beat("b01") as b:
            T = b.at
            card = ioffe_card()
            ioffe_compact(card, UR_PT, UR, inplace=True)       # parked (ch4 motif), readable
            self.card = card
            box = RoundedRectangle(width=1.05, height=2.1, corner_radius=0.16, stroke_color=STAT, stroke_width=4,
                                   fill_color=STAT, fill_opacity=0.12)
            bn_t = txt("BN", size=SIZE_H2, color=STAT, weight=BOLD).move_to(box)
            q = txt("?", size=96, color=INK, weight=MEDIUM).next_to(box, RIGHT, buff=0.45)
            q.align_to(box, DOWN).shift(UP * 0.35)
            halo = VGroup(*[RoundedRectangle(width=1.05 + 2 * w, height=2.1 + 2 * w, corner_radius=0.16 + w,
                                             stroke_color=STAT, stroke_width=w * 40, stroke_opacity=o)
                            for w, o in ((0.06, 0.22), (0.13, 0.1), (0.22, 0.05))])
            bnq = VGroup(halo, box, bn_t, q).move_to(DOWN * 0.2)
            halo.set_opacity(0)
            self.play(FadeIn(card, shift=0.1 * DOWN), FadeIn(VGroup(box, bn_t), scale=0.9),
                      FadeIn(q, shift=0.15 * UP), run_time=0.75)
            # 'work': the block glows once
            self.until(b, T("work") - 0.25)
            self.play(halo.animate.set_opacity(1), q.animate.scale(1.12), run_time=0.35)
            self.play(halo.animate.set_opacity(0), q.animate.scale(1 / 1.12), run_time=0.5)

            # 'honest twist': the parked card twists in and enlarges to the centre
            self.until(b, T("twist") - 0.55)
            self.play(card_morph(card, ioffe_full(card, BIG, UP * 0.35), twist=-0.22),
                      FadeOut(bnq, shift=1.2 * LEFT + 0.4 * DOWN, scale=0.6), run_time=1.15)

            # "the original paper's": authors line pulses
            self.until(b, T("original") - 0.1)
            self.play(card.authors.animate.set_color(INK), run_time=0.35)
            self.play(card.authors.animate.set_color(DIM), run_time=0.45)

            # "internal covariate shift": the phrase lights up
            self.until(b, T("internal") - 0.2)
            glow = RoundedRectangle(width=card.ics.width + 0.36, height=card.ics.height + 0.26, corner_radius=0.1,
                                    stroke_width=0, fill_color=INK, fill_opacity=0.08).move_to(card.ics)
            ul = underline(card.ics, buff=0.1, width=3)
            self.play(card.l1.animate.set_color(MUTED), card.l2a.animate.set_color(MUTED),
                      FadeIn(glow), run_time=0.45)
            self.play(Create(ul), run_time=self.rt(b, T("shift", end=True), lo=0.5, hi=1.4), rate_func=linear)
            self.remove(glow, ul)            # fold them into the card (they move with it)
            card.submobjects.insert(1, glow)
            card.add(ul)
            card.glow, card.ul = glow, ul

    # -----------------------------------------------------------------------------------
    def beat02(self):
        with self.beat("b02") as b:
            T = b.at
            card = self.card
            rig = FeedRig()
            self.rig = rig
            h = rig.hist
            self.add(rig.driver)
            self.play(card_morph(card, ioffe_compact(card, UR_PT, UR)),
                      *[FadeIn(m, rate_func=delayed(0.05 * i)) for i, m in enumerate(rig.blocks)], run_time=0.95)
            # 'learn': Linear 4 starts training (its weight rows shimmer)
            self.until(b, T("learn") - 0.3)
            self.play(rig.train_speed.animate.set_value(1.0), run_time=0.5)
            # 'distribution': the histogram rises (real step-0 data, no-BN run)
            self.until(b, T("distribution") - 0.25)
            h0 = h.heights.copy()
            frame_parts = [h.axis_line, h.tick_marks, h.tick_labels]

            def rise(m, a):
                m._apply(h0 * max(a, 1e-3), m.mu, m.sigma, m.sat)
                h.axis_line.set_stroke(opacity=a)
                h.tick_marks.set_stroke(opacity=a)
                h.tick_labels.set_fill(opacity=a)

            rise(h, 0)
            self.add(h)
            self.play(UpdateFromAlphaFunc(h, rise, rate_func=smooth), FadeIn(rig.caption, shift=0.1 * UP),
                      FadeIn(rig.w3), FadeIn(rig.w4), FadeIn(rig.pill_n), *[FadeIn(m) for m in rig.readouts],
                      run_time=0.8)
            rig.hist_live = True
            self.play(Create(rig.outline, lag_ratio=1), FadeIn(rig.exp_label, shift=0.08 * DOWN), run_time=0.9)
            self.bring_to_front(rig.outline)          # dashes above the bars
            # 'shifts': real checkpoints 0 -> 100 -> 500 -> 1,000 -> 2,000 of no-BN training
            self.until(b, T("shifts") - 0.45)
            t_end = T("target", end=True) + 0.25
            self.play(rig.u_n.animate.set_value(4), rig.train_speed.animate.set_value(1.5),
                      run_time=self.rt(b, t_end, lo=2.5), rate_func=lambda t: smooth(t) * 0.25 + t * 0.75)
            # 'Pin the mean and variance': BN drops in, clamps engage, switch to the BN run
            # the 'no BN' pill leaves first; the 'with BN' pill + 'new run' tag arrive with the mix
            # (review fix: the two pills cross-faded into garbled text)
            self.until(b, T("pin") - 0.15)
            self.play(FadeIn(rig.bn, shift=0.9 * DOWN), FadeOut(rig.slot), FadeOut(rig.pill_n), run_time=0.45)
            self.add(rig.clamps)
            dn0 = rig._dens(NOBN["counts"][0])
            db0 = rig._dens(BNRUN["counts"][0])

            def outline_mix(m, a):
                rig.set_outline(dn0 * (1 - a) + db0 * a)

            self.play(rig.mix.animate.set_value(1), rig.clamp.animate.set_value(1),
                      UpdateFromAlphaFunc(rig.outline, outline_mix),
                      FadeIn(rig.pill_b, rate_func=lambda t: smooth(min(1.0, t / 0.5))),
                      FadeIn(rig.run_tag, shift=0.06 * DOWN, rate_func=lambda t: smooth(min(1.0, t / 0.5))),
                      run_time=self.rt(b, T("variance", end=True) + 0.35, lo=0.8, hi=1.3))
            # 'each gets a stable input': the BN run's checkpoints barely move
            self.play(rig.u_b.animate(rate_func=lambda t: smooth(t) * 0.25 + t * 0.75).set_value(4),
                      FadeIn(rig.clamp_cap, shift=0.06 * UP, rate_func=lambda t: smooth(min(1.0, t / 0.3))),
                      run_time=self.rt(b, b.dur - 0.12, lo=1.2))

    # -----------------------------------------------------------------------------------
    def beat03(self):
        with self.beat("b03") as b:
            T = b.at
            card, rig = self.card, self.rig
            rig.hist_live = False
            self.remove(rig.driver)
            gone = [*[m for m in rig.blocks if m is not rig.slot], rig.bn, rig.w3, rig.w4, rig.hist, rig.caption,
                    rig.pill_b, *rig.readouts,
                    rig.clamps, rig.outline, rig.exp_label, rig.clamp_cap, rig.run_tag]
            card_to = [-3.95, 0.2, 0]
            sc = 0.87                     # 3-row card: authors ~19 pt, title ~23 pt here
            dst = ioffe_full(card, sc, card_to)
            dst.l1.set_color(INK)
            dst.l2a.set_color(INK)
            # review fix: the rig is gone (first 40 %) before the card slides across it
            self.play(*fout(*gone, shift=0.2 * DOWN, rate_func=lambda t: smooth(min(1.0, t / 0.4))),
                      card_morph(card, dst), run_time=0.9)
            # chips
            specs = [("much higher learning rates", "lr", None, "higher"),
                     ("less careful init", "init", None, "less"),
                     ("regularizes", "reg", None, "regularizing"),
                     ("same accuracy, 14× fewer steps", "steps", "ImageNet image classifier", "same")]
            probe = max(txt(sp[0], size=SIZE_LABEL).width for sp in specs)
            w = probe + 1.75 + (ANCHOR_W - 1.2)
            chips = []
            ys = [2.0, 0.78, -0.44, -1.8]
            for (l1, kind, l2, word), y in zip(specs, ys):
                c = ClaimChip(l1, kind, width=w, line2=l2, height=1.02 if l2 is None else 1.32)
                c.move_to([3.65, y, 0])
                if c.get_right()[0] > 6.78:
                    c.shift(LEFT * (c.get_right()[0] - 6.78))
                chips.append(c)
            self.chips = chips
            for c, (l1, kind, l2, word) in zip(chips, specs):
                self.until(b, T(word) - 0.3)
                c.save_state()
                c.scale(0.12).move_to(card.get_right() + LEFT * 0.3).set_opacity(0)
                self.play(Restore(c, path_arc=-0.6), run_time=0.55)
                c.go()
                if kind == "lr":
                    self.play(UpdateFromAlphaFunc(c, lambda m, a: setattr(m, "v", a)), run_time=0.9)
            # "fourteen times fewer": the BN bar shrinks to 1/14
            self.until(b, T("fourteen") - 0.15)
            c4 = chips[3]
            self.play(UpdateFromAlphaFunc(c4, lambda m, a: setattr(m, "v", a)),
                      run_time=self.rt(b, T("steps", end=True), lo=1.0, hi=1.8), rate_func=linear)

    # -----------------------------------------------------------------------------------
    def beat04(self):
        with self.beat("b04") as b:
            T = b.at
            card, rig = self.card, self.rig
            for c in self.chips:
                c.clear_updaters()
            # review fix: the new paper gets a big centred reveal (like Ioffe in b01); on 'tested'
            # it parks top-right while the arrow draws. Parked text stays >= SIZE_TINY.
            park_l = np.array([-3.75, 2.55, 0])           # Ioffe compact card (centre)
            park_r = np.array([3.6, 2.6, 0])              # Santurkar card (centre)
            s2 = santurkar_card(card.k)                   # natural: authors ~22 pt, title ~26 pt
            s2_big, s2_park = 1.0, AUTH_PT / (SIZE_SMALL * card.k)
            s2.scale(s2_big).move_to(UP * 0.25)
            self.s2 = s2
            dst = ioffe_compact(card, park_l, ORIGIN)
            # review fix: chips finish shrinking (55 %) before the new card fades in (60 %)
            self.play(*[FadeOut(c, target_position=dst.bg.get_right(), scale=0.15,
                                rate_func=lambda t: smooth(min(1.0, t / 0.55))) for c in self.chips],
                      card_morph(card, dst), FadeIn(s2, scale=0.94, rate_func=delayed(0.6)), run_time=0.95)
            self.until(b, T("Santurkar") - 0.1)
            self.play(s2.authors.animate.set_color(INK), run_time=0.35)
            self.play(s2.authors.animate.set_color(DIM), run_time=0.4)
            # 'tested that story': the card parks; an arrow runs to the ICS phrase
            self.until(b, T("tested") - 0.25)
            s2.generate_target()
            s2.target.scale(s2_park / s2_big).move_to(park_r)
            a0 = np.array([s2.target.get_left()[0] - 0.12, s2.target.get_y() - 0.1, 0])
            a1 = np.array([card.bg.get_right()[0] + 0.12, card.ics.get_y(), 0])
            test_arrow = CurvedArrow(a0, a1, angle=-0.5, color=DIM, stroke_width=3, tip_length=0.16)
            test_lab = txt("tested", size=SIZE_SMALL, color=DIM).next_to(test_arrow, DOWN, buff=0.1)
            self.play(MoveToTarget(s2), Create(test_arrow, rate_func=delayed(0.4)),
                      FadeIn(test_lab, shift=0.08 * UP, rate_func=delayed(0.55)), run_time=1.0)
            self.test_arrow, self.test_lab = test_arrow, test_lab
            # the clamped BN histogram returns at full size (ticks stay SIZE_TINY), without readouts
            show = [*rig.blocks, rig.bn, rig.w3, rig.w4, rig.hist, rig.caption, rig.clamps, rig.outline]
            G = Group(*rig.parts())
            vis = Group(*show)
            G.shift(np.array([0.25, -1.1, 0]) - vis.get_center())
            rig.slot.set_opacity(0)
            rig.set_outline(rig._dens(BNRUN["counts"][0]), opacity=0.55)
            rig.refresh()
            self.until(b, T("story", end=True) - 0.25)
            self.add(rig.driver)            # before the parts: Cairo redraws from the first updater on
            rig.train_speed.set_value(1.0)
            self.play(*[FadeIn(m, shift=0.15 * UP) for m in show],
                      run_time=self.rt(b, T("injecting") - 0.05, lo=0.5, hi=0.9))
            # 'injecting random noise after every batch norm layer'
            k = rig.k()
            npos = rig.tanh.get_center() + (rig.bn.get_center() - rig.tanh.get_center()) * 0.5
            nb_bg = RoundedRectangle(width=0.5 * k, height=1.15 * k, corner_radius=0.08 * k, stroke_width=0,
                                     fill_color=BG, fill_opacity=1).move_to(npos)
            nb = RoundedRectangle(width=0.5 * k, height=1.15 * k, corner_radius=0.08 * k, stroke_color=DANGER,
                                  stroke_width=3, fill_color=DANGER, fill_opacity=0.14).move_to(npos)
            zig = VMobject(stroke_color=DANGER, stroke_width=3)

            def zig_pts(r):
                ys_ = np.linspace(0.42, -0.42, 7) * k
                return [npos + np.array([0.13 * k * r[i], ys_[i], 0]) for i in range(7)]

            zig.set_points_as_corners(zig_pts(JOLT_ZIG[0]))
            n_lab = txt("noise", size=SIZE_TINY, color=DANGER).next_to(nb, UP, buff=0.14)   # not 'noise tanh'
            noise = VGroup(nb_bg, nb, zig)
            self.play(FadeIn(noise, shift=0.8 * DOWN), FadeIn(n_lab), run_time=0.5)
            tag = txt("illustration", size=SIZE_TINY, color=MUTED)
            tag.next_to(rig.caption, RIGHT, buff=0.4)
            align_baselines(tag, rig.caption)
            self.noise, self.n_lab, self.tag4 = noise, n_lab, tag
            # jolts: a new random shift + scale on every step (seeded), ~3.6 steps per second
            jt = ValueTracker(0.0)
            self.jt = jt
            base_c = BNRUN["counts"][-1]
            rate = 3.6

            def jolt(dt):
                v = jt.get_value()
                i = int(v)
                f = v - i
                prev = base_c if i == 0 else JOLT_COUNTS[(i - 1) % len(JOLTS)]
                cur = JOLT_COUNTS[i % len(JOLTS)]
                e = smooth(min(f / 0.28, 1.0))
                rig.hist.set_data(counts=prev * (1 - e) + cur * e)
                zig.set_points_as_corners(zig_pts(JOLT_ZIG[i % len(JOLT_ZIG)] * (0.6 + 0.4 * e)))
                nb.set_stroke(width=3 + 3 * (1 - e))
                # review fix: BN still runs, but its pin no longer holds -> the clamps dim to 40 %
                # and get knocked a little by every jolt (0 before the first jolt)
                if clamp_live[0]:
                    on = min(v, 1.0)
                    for j, (cl, c0) in enumerate(zip(rig.clamps, cl0)):
                        wob = 0.06 * k * JOLT_ZIG[i % len(JOLT_ZIG)][j] * (1 - e) * on
                        cl.become(c0.copy().shift(RIGHT * wob)).set_stroke(opacity=1 - 0.6 * smooth(on))

            cl0 = [c.copy() for c in rig.clamps]
            clamp_live = [True]
            self.clamp_live = clamp_live
            rig.hook = jolt
            self.until(b, T("random") - 0.1)
            self.play(FadeIn(tag), jt.animate.set_value(rate * (b.dur - b.elapsed)),
                      run_time=self.rt(b, b.dur - 0.02, lo=1.0), rate_func=linear)

    # -----------------------------------------------------------------------------------
    def beat05(self):
        with self.beat("b05", min_dur=11.9) as b:
            T = b.at
            card, rig, s2 = self.card, self.rig, self.s2
            jt = self.jt
            gone = [*rig.blocks, rig.bn, rig.w3, rig.w4, rig.caption, rig.clamps, rig.outline, self.noise,
                    self.n_lab, self.tag4]
            # the histogram keeps jolting while everything else leaves (the clamps freeze so they fade)
            self.clamp_live[0] = False
            self.play(*fout(*gone, shift=0.2 * DOWN), FadeOut(card), FadeOut(self.test_arrow),
                      FadeOut(self.test_lab), s2.animate.to_corner(UR, buff=0.3),
                      jt.animate.increment_value(1.6), run_time=0.5)
            rig.hook = None
            self.remove(rig.driver)
            self.play(FadeOut(rig.hist, shift=0.2 * DOWN), run_time=0.3)
            # chart (schematic)
            ax = make_axes(x_range=(0, 1, 0.25), y_range=(0, 1, 0.25), width=6.4, height=3.3,
                           x_title="training steps", y_title="training loss")
            ax.move_to([-1.75, -0.15, 0])
            curves = dict(
                noisy=lambda t: 0.135 + 0.765 * np.exp(-t / 0.155) + 0.014 * np.sin(47 * t) * (1 - 0.6 * t),
                bn=lambda t: 0.12 + 0.78 * np.exp(-t / 0.14),
                none=lambda t: 0.2 + 0.7 * np.exp(-t / 0.62),
            )
            c_noisy = DashedVMobject(ax.plot(curves["noisy"], x_range=[0, 1, 0.004], color=DANGER, stroke_width=3.5),
                                     num_dashes=70, dashed_ratio=0.6)
            c_bn = ax.plot(curves["bn"], x_range=[0, 1, 0.004], color=ACT, stroke_width=4)
            c_none = ax.plot(curves["none"], x_range=[0, 1, 0.004], color=MUTED, stroke_width=4)
            end = lambda key: ax.c2p(1.0, curves[key](1.0))
            l_noisy = txt("BN + noise", size=SIZE_SMALL, color=DANGER).next_to(end("noisy"), RIGHT, buff=0.15)
            l_noisy.shift(UP * 0.2)
            l_bn = txt("BN", size=SIZE_SMALL, color=ACT).next_to(end("bn"), RIGHT, buff=0.15).shift(DOWN * 0.18)
            l_none = txt("no BN", size=SIZE_SMALL, color=MUTED).next_to(end("none"), RIGHT, buff=0.15)
            ctag = txt("schematic, after Santurkar et al. 2018 (VGG on CIFAR-10)", size=SIZE_TINY, color=MUTED)
            ctag.to_edge(DOWN, buff=0.32).to_edge(RIGHT, buff=0.45)
            self.play(Create(ax), FadeIn(ctag), run_time=0.7)
            # noisy first ("the noisy network trained...")
            self.until(b, T("noisy") - 0.3)
            self.play(Create(c_noisy, lag_ratio=1), run_time=self.rt(b, T("as", 2) - 0.1, lo=1.2, hi=1.8),
                      rate_func=linear)
            self.play(FadeIn(l_noisy, shift=0.1 * RIGHT), run_time=0.3)
            # "...about as fast as plain batch norm"
            self.until(b, T("plain") - 0.3)
            self.play(Create(c_bn), run_time=self.rt(b, T("norm", end=True), lo=0.8, hi=1.2), rate_func=linear)
            self.play(FadeIn(l_bn, shift=0.1 * RIGHT), run_time=0.3)
            # "...and much faster than none"
            self.until(b, T("much") - 0.15)
            self.play(Create(c_none), run_time=self.rt(b, T("none", end=True) - 0.1, lo=0.9, hi=1.2),
                      rate_func=linear)
            # 'faster': the same loss level, reached much sooner. Review fix: the 'no BN' label, the
            # 'much sooner' arrow and the covariate-shift panel title + axis now arrive together, so
            # the twist panel is complete ~2 s before b06 (min_dur 11.9) instead of ~1 s.
            Lv = 0.42
            t_bn = -0.14 * np.log((Lv - 0.12) / 0.78)
            t_no = -0.62 * np.log((Lv - 0.2) / 0.7)
            lvl = DashedLine(ax.c2p(0, Lv), ax.c2p(1, Lv), color=FAINT, stroke_width=2, dash_length=0.08)
            gap = DoubleArrow(ax.c2p(t_bn, Lv), ax.c2p(t_no, Lv), buff=0.04, color=INK, stroke_width=3,
                              tip_length=0.14, max_tip_length_to_length_ratio=0.2)
            gl = txt("much sooner", size=SIZE_SMALL, color=INK).move_to(ax.c2p(0.5, 0.315))
            # 'By their measure, batch norm didn't even reduce the shift'
            base_y = ax.c2p(0, 0)[1]
            x0 = 4.2
            # say what 'their measure' is (so it doesn't contradict b02's histograms), in 2 short lines
            t1 = txt("covariate shift", size=SIZE_SMALL, color=INK)
            t1b = txt("(their measure)", size=SIZE_SMALL, color=DIM).next_to(t1, RIGHT, buff=0.12)
            align_baselines(t1, t1b)
            defs = [txt(s_, size=SIZE_SMALL, color=DIM) for s_ in
                    ("change in a layer's gradient", "when earlier layers update")]
            ttl = VGroup(VGroup(t1, t1b), *defs).arrange(DOWN, buff=0.1)
            ttl[0].shift(UP * 0.06)
            ttl.move_to([x0 + 0.55, 0, 0]).align_to(np.array([0, s2.get_bottom()[1] - 0.28, 0]), UP)
            axl = Line([x0 - 0.35, base_y, 0], [x0 + 1.45, base_y, 0], color=AXIS, stroke_width=2)
            hb = 0.95
            bar_n = Rectangle(width=0.55, height=hb, stroke_width=0, fill_color=MUTED, fill_opacity=0.9)
            bar_b = Rectangle(width=0.55, height=hb * 1.08, stroke_width=0, fill_color=ACT, fill_opacity=0.9)
            bar_n.move_to([x0 + 0.1, base_y, 0], aligned_edge=DOWN)
            bar_b.move_to([x0 + 1.0, base_y, 0], aligned_edge=DOWN)
            ln = txt("no BN", size=SIZE_SMALL, color=MUTED).next_to(bar_n, DOWN, buff=0.15)
            lb = txt("BN", size=SIZE_SMALL, color=ACT).next_to(bar_b, DOWN, buff=0.15)
            align_baselines(ln, lb)
            self.play(FadeIn(l_none, shift=0.1 * RIGHT), Create(lvl), GrowFromCenter(gap),
                      FadeIn(gl, shift=0.06 * UP), FadeIn(ttl, shift=0.08 * DOWN), Create(axl), run_time=0.7)
            self.until(b, T("measure") - 0.05)
            self.play(GrowFromEdge(bar_n, DOWN), FadeIn(ln), run_time=0.55)
            self.until(b, T("batch", 2) - 0.05)
            self.play(GrowFromEdge(bar_b, DOWN), FadeIn(lb), run_time=0.6)
            self.until(b, T("reduce") - 0.2)
            ref = DashedLine([x0 - 0.25, bar_n.get_top()[1], 0], [x0 + 1.4, bar_n.get_top()[1], 0], color=INK,
                             stroke_width=2, dash_length=0.07)
            nr = txt("not reduced", size=SIZE_SMALL, color=INK, weight=SEMIBOLD).next_to(bar_b, UP, buff=0.2)
            nr.set_x(x0 + 0.55)
            self.play(Create(ref), FadeIn(nr, shift=0.08 * UP), run_time=0.6)
            self.b05 = [ax, c_noisy, c_bn, c_none, l_noisy, l_bn, l_none, ctag, lvl, gap, gl, ttl, axl,
                        bar_n, bar_b, ln, lb, ref, nr]

    # -----------------------------------------------------------------------------------
    def beat06(self):
        with self.beat("b06", min_dur=16.8) as b:
            T = b.at
            lv_j = [0.25, 0.7, 1.4, 2.4, 3.8, 5.8, 8.6, 12.5, 18.0, 26.0]
            lv_b = [0.12, 0.4, 0.8, 1.35, 2.05, 2.9, 3.9, 5.1, 6.5, 8.2]
            L = Landscape(f_jag, lv_j).move_to([-3.2, 0.3, 0])
            R = Landscape(f_bowl, lv_b).move_to([3.2, 0.3, 0])
            self.L, self.R = L, R
            t_l = txt("without BN", size=SIZE_LABEL, color=DIM).next_to(L.frame, UP, buff=0.18)
            t_r = txt("with BN", size=SIZE_LABEL, color=INK, weight=MEDIUM).next_to(R.frame, UP, buff=0.18)
            align_baselines(t_l, t_r)
            stag = schematic_tag(R.frame, "schematic", corner=UR).align_to(t_r, DOWN)
            fog_driver = Mobject()
            self.add(fog_driver)            # first in z-order so the fog layers redraw every frame
            dl = delayed(0.4)
            self.play(*fout(*self.b05, rate_func=lambda t: smooth(min(1.0, t / 0.55))), FadeOut(self.s2),
                      FadeIn(L, scale=0.97, rate_func=dl), FadeIn(R, scale=0.97, rate_func=dl),
                      FadeIn(t_l, shift=0.08 * DOWN, rate_func=dl), FadeIn(t_r, shift=0.08 * DOWN, rate_func=dl),
                      FadeIn(stag, rate_func=dl), run_time=1.1)
            # 'loss landscape smoother': contours draw in (innermost first)
            self.until(b, T("loss") - 0.1)
            self.play(L.draw_lines(), R.draw_lines(), run_time=self.rt(b, T("smoother", end=True), lo=1.2, hi=1.8))
            # 'Like hiking in fog': the hikers appear, fog rolls in
            self.until(b, T("like") - 0.1)
            balls, glows = [], []
            for P in (L, R):
                g_ = Dot(radius=0.2, color=ACT, fill_opacity=0.22).move_to(P.d2s(*START))
                d_ = Dot(radius=0.085, color=ACT).move_to(P.d2s(*START))
                d_.set_stroke(BG, width=2)
                balls.append(d_)
                glows.append(g_)
            bL, bR = balls
            fog_T = [0.0]

            def fog_upd(m, dt):
                fog_T[0] += dt
                L.update_fog(bL.get_center(), fog_T[0])
                R.update_fog(bR.get_center(), fog_T[0] + 3.0)

            fog_driver.add_updater(fog_upd)
            fog_amt = ValueTracker(0.0)

            def set_amt(m):
                L.fog_amt = R.fog_amt = fog_amt.get_value()

            fog_amt.add_updater(set_amt)
            self.add(fog_amt)
            for g_, d_ in zip(glows, balls):
                g_.add_updater(lambda m, d_=d_: m.move_to(d_))
            self.play(*[GrowFromCenter(x) for x in balls + glows], fog_amt.animate.set_value(1.0),
                      run_time=self.rt(b, T("fog", end=True) + 0.1, lo=0.8, hi=1.2))
            # 'on a smooth hill': the BN map brightens briefly
            self.until(b, T("smooth") - 0.15)
            self.play(R.border.animate.set_stroke(INK, width=2.5), t_r.animate.set_color(INK), run_time=0.4)
            self.play(R.border.animate.set_stroke(GRID, width=1.5), run_time=0.5)
            # 'the slope under your feet': a GRAD downhill arrow at each hiker
            base_len = {id(L): 0.62, id(R): 0.72}
            cap = 1.45

            def dn_vec(P, g, p, g0n):
                v = -g(*p)
                n = float(np.linalg.norm(v))
                # min drawn length (review fix: grad at theta_2 on the bowl was ~20 px, hidden by the trail)
                ln = max(min(base_len[id(P)] * n / g0n, cap), 0.4)
                u = np.array([v[0] * (P.W / (XR[1] - XR[0])), v[1] * (P.H / (YR[1] - YR[0])), 0.0])
                u = u / max(np.linalg.norm(u), 1e-9)
                return u * ln * P.scale_k()

            g0L = float(np.linalg.norm(g_jag(*START)))
            g0R = float(np.linalg.norm(g_bowl(*START)))
            feetL = grad_arrow(bL.get_center(), dn_vec(L, g_jag, START, g0L))
            feetR = grad_arrow(bR.get_center(), dn_vec(R, g_bowl, START, g0R))
            # one-time notation note (review fix): the orange arrows point downhill, i.e. -grad L
            # (a shared legend centred in the title row between the two maps; it lifts with them)
            dh_sw = Arrow(ORIGIN, RIGHT * 0.36, buff=0, color=GRAD, stroke_width=3, tip_length=0.1,
                          max_tip_length_to_length_ratio=0.4)
            dh_t = math_row(txt("downhill =", size=SIZE_TINY, color=DIM),
                            math(r"-\nabla L", font_size=SIZE_TINY + 2, color=DIM), buff=0.1)
            dh_sw.next_to(dh_t, LEFT, buff=0.12).set_y(text_baseline(dh_t[0]) + 0.075)
            dh = VGroup(dh_sw, dh_t)
            dh.move_to([0, 0, 0])
            dh.shift(UP * (text_baseline(t_r) - text_baseline(dh_t[0])))
            self.until(b, T("slope") - 0.15)
            self.play(GrowArrow(feetL), GrowArrow(feetR), FadeIn(dh, rate_func=delayed(0.3)), run_time=0.6)
            # '...still holds a few strides ahead': probes along the first stride
            ts = [0.25, 0.5, 0.75, 1.0]
            probes = {}
            guides = []
            for P, g, path, g0 in ((L, g_jag, PATH_JAG, g0L), (R, g_bowl, PATH_BOWL, g0R)):
                p0, p1 = path[0], path[1]
                arrs = VGroup()
                for t in ts:
                    p = p0 + (p1 - p0) * t
                    arrs.add(grad_arrow(P.d2s(*p), dn_vec(P, g, p, g0), width=3.5))
                probes[id(P)] = arrs
                guides.append(DashedLine(P.d2s(*p0), P.d2s(*p1), color=INK, stroke_width=2, dash_length=0.07)
                              .set_stroke(opacity=0.55))
            self.until(b, T("still") - 0.1)
            self.play(Create(guides[0]), Create(guides[1]), run_time=0.45)
            for i in range(len(ts)):
                self.play(GrowArrow(probes[id(L)][i]), GrowArrow(probes[id(R)][i]), run_time=0.22)
            # 'so long strides are safe': one long stride on each map
            self.until(b, T("long") - 0.25)
            keep_L, keep_R = probes[id(L)][-1], probes[id(R)][-1]
            self.play(*fout(*probes[id(L)][:-1], *probes[id(R)][:-1], *guides), run_time=0.3)
            trailL = VMobject(stroke_color=DANGER, stroke_width=3.5)
            trailR = VMobject(stroke_color=ACT, stroke_width=3.5)
            trailL.set_points_as_corners([bL.get_center(), bL.get_center() + 1e-3 * RIGHT])
            trailR.set_points_as_corners([bR.get_center(), bR.get_center() + 1e-3 * RIGHT])
            self.add(trailL, trailR)
            # the kept probes (grad at theta_2) stay above the trails (review fix: the teal trail hid it)
            self.bring_to_front(keep_L, keep_R, *glows, *balls)

            def stride(ball, trail, P, pts, col_end=None, slots: int = 3):
                """Every stride takes the same time (one slot); a path with fewer strides
                holds at its last point, so both maps show 'the same long step'."""
                sp = [P.d2s(*p) for p in pts]
                n = len(sp) - 1

                def upd(m, a):
                    T_ = a * slots
                    k = int(T_)
                    if k >= n:
                        k, f = n - 1, 1.0
                    else:
                        f = T_ - k
                    e = smooth(f)
                    pos = sp[k] + (sp[k + 1] - sp[k]) * e
                    m.move_to(pos)
                    m.set(width=0.17 * (1 + 0.45 * np.sin(PI * f)))
                    trail.set_points_as_corners(sp[:k + 1] + [pos])
                    if col_end is not None:
                        m.set_fill(interpolate_color(ManimColor(ACT), ManimColor(col_end), e if k == n - 1 else 0))

                return UpdateFromAlphaFunc(ball, upd)

            self.play(stride(bL, trailL, L, PATH_JAG, col_end=DANGER), stride(bR, trailR, R, PATH_BOWL),
                      run_time=self.rt(b, T("safe", end=True) + 0.35, lo=1.3, hi=1.4), rate_func=linear)
            glows[0].set_color(DANGER)
            upL = txt("loss ↑", size=SIZE_SMALL, color=DANGER, weight=SEMIBOLD)
            upL.next_to(bL, RIGHT, buff=0.22).shift(UP * 0.12)
            dnR = txt("loss ↓", size=SIZE_SMALL, color=ACT, weight=SEMIBOLD).next_to(bR, RIGHT, buff=0.28)
            for lab_ in (upL, dnR):
                bk = RoundedRectangle(width=lab_.width + 0.2, height=lab_.height + 0.14, corner_radius=0.08,
                                      stroke_width=0, fill_color=BG, fill_opacity=0.7).move_to(lab_)
                lab_.add_to_back(bk)
            ring = Circle(radius=0.12, color=DANGER, stroke_width=4).move_to(bL)
            self.play(FadeIn(upL, shift=0.1 * UP), FadeIn(dnR, shift=0.1 * DOWN),
                      ring.animate.scale(3.2).set_stroke(opacity=0), run_time=0.6)
            self.remove(ring)
            # 'In math terms': the fog lifts while theta_1 / theta_2 fade in at their lifted spots
            self.until(b, T("math") - 0.3)
            # right map: strides 2-3 dim, so theta_1 -> theta_2 reads as ONE stride, like on the left
            spR = [R.d2s(*p) for p in PATH_BOWL]
            trailR.set_points_as_corners(spR[:2])
            trailR23 = VMobject(stroke_color=ACT, stroke_width=3.5).set_points_as_corners(spR[1:])
            self.add(trailR23)
            self.bring_to_front(keep_L, keep_R, *glows, *balls)
            lift = Group(L, R, t_l, t_r, stag, trailL, trailR, feetL, feetR, keep_L, keep_R, *glows,
                         *balls, upL, dnR, dh)
            th, th_dots = [], []
            for P, path in ((L, PATH_JAG), (R, PATH_BOWL)):
                p1s, p2s = P.d2s(*path[0]) + UP * 0.55, P.d2s(*path[1]) + UP * 0.55
                t1 = math(r"\theta_{1}", font_size=SIZE_LABEL, color=INK).next_to(p1s, DOWN + LEFT, buff=0.06)
                t2 = math(r"\theta_{2}", font_size=SIZE_LABEL, color=INK)
                if P is R:
                    t2.next_to(p2s, DOWN + LEFT, buff=0.1)
                else:                     # review fix: clear the red ball's glow
                    t2.next_to(p2s, LEFT, buff=0.24).shift(DOWN * 0.06)
                th += [t1, t2]
                # small INK dots so each label marks a point (theta_2 on the left = the ball)
                th_dots += [Dot(p1s, radius=0.05, color=INK).set_stroke(BG, width=1.5),
                            Dot(p2s, radius=0.05 if P is R else 0.04, color=INK).set_stroke(BG, width=1.5)]
            self.play(fog_amt.animate.set_value(0.0), lift.animate.shift(UP * 0.55),
                      trailR23.animate.shift(UP * 0.55).set_stroke(opacity=0.4),     # one animation: lift + dim
                      *[FadeIn(t, scale=0.8, rate_func=delayed(0.45)) for t in th + th_dots],
                      run_time=self.rt(b, T("terms") + 0.05, lo=0.6, hi=0.8))
            eqA = math(r"\|\nabla L(\theta_{1}) - \nabla L(\theta_{2})\|", font_size=32)
            eqB = math(r"\leq \kappa\,", font_size=32)
            eqC = math(r"\|\theta_{1} - \theta_{2}\|", font_size=32)
            for part in (r"\nabla L(\theta_{1})", r"\nabla L(\theta_{2})"):
                eqA.get_part(part).set_fill(GRAD)
            eq = math_row(eqA, eqB, eqC, buff=0.22).move_to([0, -1.78, 0])
            # kappa label + per-map captions
            k1 = math_row(math(r"\kappa", font_size=SIZE_LABEL, color=INK),
                          txt(": how fast the slope can change.  Smaller = smoother", size=SIZE_SMALL, color=DIM),
                          buff=0.06)
            k2 = math_row(txt("(the paper calls it", size=SIZE_SMALL, color=MUTED),
                          math(r"\beta", font_size=SIZE_LABEL, color=MUTED),
                          txt("-smoothness)", size=SIZE_SMALL, color=MUTED), buff=0.07)
            k2[2].shift(LEFT * 0.04)
            kl = VGroup(k1, k2).arrange(DOWN, buff=0.16).next_to(eq, DOWN, buff=0.35)
            kbox = focus_box(eqB, buff=0.07)
            capL = math_row(txt("large", size=SIZE_SMALL, color=DANGER), math(r"\kappa", font_size=SIZE_LABEL,
                                                                                color=DANGER), buff=0.1)
            capR = math_row(txt("small", size=SIZE_SMALL, color=ACT), math(r"\kappa", font_size=SIZE_LABEL,
                                                                             color=ACT), buff=0.1)
            capL.next_to(L.frame, DOWN, buff=0.18)
            capR.next_to(R.frame, DOWN, buff=0.18)
            # 'the gradient': the left side
            self.until(b, T("gradient") - 0.2)
            self.play(Write(eqA), Indicate(feetL, color=GRAD, scale_factor=1.15),
                      Indicate(keep_L, color=GRAD, scale_factor=1.08), run_time=self.rt(b, T("slowly"), lo=0.7, hi=1.1))
            # 'changes slowly': kappa arrives together with its plain-words definition (review fix:
            # the definition used to land after the narration ended)
            self.play(Write(eqB), Create(kbox), FadeIn(k1, shift=0.08 * UP), run_time=0.6)
            # 'as you move': the step size, and which map has the large / small kappa
            self.until(b, T("move") - 0.35)
            self.play(Write(eqC), FadeIn(capL, shift=0.08 * DOWN), FadeIn(capR, shift=0.08 * DOWN),
                      FadeIn(k2, shift=0.06 * UP), run_time=0.6)
            # hold on the complete inequality (min_dur 16.8, b07 keeps it 0.45 s longer); a slow
            # pulse on kappa and the two captions so the hold doesn't read as a stall (review fix)
            hold = b.dur - b.elapsed - 0.05
            if hold > 0.5:
                kb0, cl0, cr0 = kbox.copy(), capL.copy(), capR.copy()

                def pulse(m, a):
                    w = np.sin(PI * a) ** 2
                    kbox.become(kb0.copy().scale(1 + 0.08 * w)).set_stroke(width=3 + 2.5 * w)
                    capL.become(cl0.copy().scale(1 + 0.1 * w))
                    capR.become(cr0.copy().scale(1 + 0.1 * w))

                self.play(UpdateFromAlphaFunc(kbox, pulse), run_time=hold, rate_func=linear)
            fog_driver.clear_updaters()
            fog_amt.clear_updaters()
            self.remove(fog_driver, fog_amt)
            for g_ in glows:
                g_.clear_updaters()
            self.b06 = dict(L=L, R=R, rest=[t_l, t_r, stag, *balls, *glows, feetL, feetR, keep_L, keep_R, trailL,
                                            trailR, trailR23, upL, dnR, dh, *th, *th_dots, eq, kl, kbox, capL,
                                            capR])

    # -----------------------------------------------------------------------------------
    def beat07(self):
        with self.beat("b07") as b:
            T = b.at
            d = self.b06
            L, R = d["L"], d["R"]
            r = 1.42
            ctr = np.array([0.0, -0.32, 0])
            cs = [ctr + np.array([-0.8, 0.46, 0]), ctr + np.array([0.8, 0.46, 0]), ctr + np.array([0.0, -0.93, 0])]
            cols = [GRAD, INK, XHAT]
            circles = [Circle(radius=r, stroke_color=c, stroke_width=3, fill_color=c, fill_opacity=0.13).move_to(p)
                       for c, p in zip(cols, cs)]
            labs = [txt("smoother landscape", size=SIZE_LABEL, color=GRAD),
                    VGroup(txt("scale invariance", size=SIZE_LABEL, color=INK),
                           txt("tolerates bigger steps", size=SIZE_SMALL, color=DIM)).arrange(
                        DOWN, aligned_edge=LEFT, buff=0.1),
                    txt("batch noise regularizes", size=SIZE_LABEL, color=XHAT)]
            labs[0].next_to(circles[0], LEFT, buff=0.25).shift(UP * 0.55)
            labs[1].next_to(circles[1], RIGHT, buff=0.25).shift(UP * 0.55)
            labs[2].next_to(circles[2], DOWN, buff=0.22)
            # 'Is that the final word?': the inequality stays a moment, the maps clear first,
            # then the smooth bowl's outline becomes the first (unfilled) circle; fill fades in
            # (review fix: the filled morph slid over the half-faded maps like a smudge)
            seed = R.border.copy().set_fill(opacity=0)
            self.until(b, 0.45)
            self.add(seed)
            self.play(*fout(L, *d["rest"]), FadeOut(R), run_time=0.4)
            ring0 = circles[0].copy().set_fill(opacity=0)
            self.play(ReplacementTransform(seed, ring0), run_time=self.rt(b, T("word", end=True) - 0.1, lo=0.5, hi=0.7))
            self.remove(ring0)
            self.add(circles[0])
            circles[0].set_fill(opacity=0)
            self.play(circles[0].animate.set_fill(opacity=0.13), FadeIn(labs[0], shift=0.1 * RIGHT), run_time=0.4)
            # 'Not quite: it's still debated, probably several effects at once'
            self.until(b, T("quite") - 0.15)
            self.play(FadeIn(circles[1], shift=1.2 * RIGHT), FadeIn(labs[1], shift=0.6 * RIGHT), run_time=0.6)
            self.until(b, T("still") - 0.5)
            self.play(FadeIn(circles[2], shift=1.0 * DOWN), FadeIn(labs[2], shift=0.5 * DOWN), run_time=0.55)
            mid = np.mean(cs, axis=0) + UP * 0.02
            deb = VGroup(txt("still", size=SIZE_SMALL, color=DIM, weight=SEMIBOLD),
                         txt("debated", size=SIZE_SMALL, color=DIM, weight=SEMIBOLD)).arrange(DOWN, buff=0.06)
            deb.move_to(mid)
            deb_bg = RoundedRectangle(width=deb.width + 0.3, height=deb.height + 0.22, corner_radius=0.12,
                                      fill_color=BG, fill_opacity=0.72, stroke_width=0).move_to(deb)
            # right after the third circle lands, on 'debated' (review fix: was ~1.5 s late)
            self.play(FadeIn(deb_bg), FadeIn(deb, scale=0.85), run_time=0.4)
            # gentle breathing so the picture never freezes
            bt = [0.0]

            def breathe(m, dt, i=0):
                bt[0] += dt / 3
                s = 1 + 0.018 * np.sin(2.1 * bt[0] + i * 2.1)
                m.set(width=2 * r * s).move_to(cs[i] + 0.03 * np.array([np.cos(1.3 * bt[0] + i), np.sin(bt[0] + i), 0]))

            for i, c in enumerate(circles):
                c.add_updater(lambda m, dt, i=i: breathe(m, dt, i))
            # 'Nobody disputes that it works'
            self.until(b, T("nobody") - 0.1)
            allg = VGroup(*circles, *labs)
            frame = RoundedRectangle(width=allg.width + 0.6, height=allg.height + 0.45, corner_radius=0.3,
                                     stroke_color=INK, stroke_width=2.5, fill_opacity=0).move_to(allg)
            works = txt("it works", size=SIZE_BODY, color=INK, weight=SEMIBOLD)
            works.next_to(frame, UP, buff=0.16).align_to(frame, LEFT).shift(RIGHT * 0.25)
            self.play(Create(frame), FadeIn(works, shift=0.08 * DOWN),
                      run_time=self.rt(b, T("works", end=True), lo=0.7, hi=1.2))
            # 'at least for image models with decent batches'
            p1 = pill("image models", color=DIM, size=SIZE_SMALL)
            p2 = pill("decent batch sizes", color=DIM, size=SIZE_SMALL)
            pr = VGroup(txt("at least for", size=SIZE_SMALL, color=DIM), p1, p2).arrange(RIGHT, buff=0.2)
            pr.next_to(works, RIGHT, buff=0.45)
            align_baselines(works, pr[0], p1[1], p2[1])
            self.until(b, T("least") - 0.2)
            self.play(FadeIn(pr[0]), FadeIn(p1, shift=0.08 * LEFT), FadeIn(p2, shift=0.08 * LEFT, rate_func=delayed(0.5)),
                      run_time=0.8)
            # fade to BG inside the beat
            self.until(b, max(b.elapsed, b.dur - 0.78))
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.7)
            for c in circles:
                c.clear_updaters()
