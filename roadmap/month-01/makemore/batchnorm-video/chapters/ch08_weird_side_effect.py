"""Chapter 8 - The weird side effect: one example's output depends on its batchmates.

b01  x-hat needs the whole batch: mu_B(x_1..x_32), sigma_B^2(x_1..x_32); STAT threads row 0 -> all rows.
b02  'abe' -> 'l' (isabella) returns; its raw layer-1 value (neuron 69) is fixed; batchmates rain in.
b03  WOW: batches resample; a 'projector' (mu_B +- sigma_B -> [-1, 1]) swings the example's x-hat;
     three live traces (BN output, p('l'), loss) jitter around their eval values (50 real batches).
b04  The smear becomes a cloud (batch noise, a span under the axis); the projector, map line and
     readout fade (batch 50 holds); 'augmentation': 4 ghost tags rise out of the example's dot and land
     at 4 real x-hats; train-dev gaps; 'regularizer' + a small paper chip (paraphrase).
b05  Backward coupling: GRAD pulse from one example's loss; word-cued STAT hits on mean / var;
     32 threads into all rows (row 0 INK, the 31 batchmates GRAD).
b06  The threads knot ('examples coupled'); the column highlight tilts ~13 deg (ch13 teaser only;
     ch13 b02 owns the full turn onto a row); fade.

Data (VD/precomputed): jitter.json (example, 50 train-mode batches, eval), bn_mechanics.json
(gamma/beta/running stats of neuron 69, the 32x100 matrix), full_training.json (final losses).
The batchmate dots are an illustration (seeded), built so each batch's mean/std reproduce the
REAL x-hat of the example in that batch: x_hat_b = (y_b - beta_69) / gamma_69.

Render (from VD):
  uv run manim render -qm --disable_caching --media_dir media/ch08 chapters/ch08_weird_side_effect.py Ch08WeirdSideEffect
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *
from collections import defaultdict

# =================================================================================================
# Real data
# =================================================================================================
J = load_precomputed("jitter")
BM = load_precomputed("bn_mechanics")
FT = load_precomputed("full_training")

NEURON = J["bn_layer1"]["neurons"][0]                                  # 69
G69, B69 = BM["gamma"][NEURON], BM["beta"][NEURON]                     # 1.456, -0.2074
RM69, RV69, EPS = BM["running_mean"][NEURON], BM["running_var"][NEURON], BM["eps"]
Y_B = np.array([row[0] for row in J["bn_layer1"]["train_mode"]], float)  # BN-1 output, 50 batches
Y_EVAL = float(J["bn_layer1"]["eval"][0])                               # -2.795
XH_B = (Y_B - B69) / G69                                                # real x-hat per batch
XH_EVAL = (Y_EVAL - B69) / G69                                          # -1.78
assert (XH_B < 0).all()                                                 # -2.76 .. -1.12
X_STAR = XH_EVAL * np.sqrt(RV69 + EPS) + RM69                           # fixed raw value, -4.16
P_B = np.array(J["p_true_train_mode"], float)
P_EVAL = float(J["p_true_eval"])
L_B = -np.log(P_B)
L_EVAL = -np.log(P_EVAL)
NB = len(Y_B)
CTX, TGT, WORD = J["example"]["context"], J["example"]["target"], J["example"]["word"]
assert CTX == "abe" and TGT == "l" and WORD == "isabella" and NB == 50
assert all(a == TGT for a in J["argmax_train_mode"])
I_MIN, I_MAX = int(np.argmin(P_B)), int(np.argmax(P_B))                 # 10 (0.37), 3 (0.82)
SPREAD_PTS = round(100 * J["p_true_summary"]["std"])                    # 11
TYPICAL_PTS = round(100 * J["typical_300_random_examples"]["median_std_p_true"])  # 4
BN_TR, BN_DEV = FT["runs"]["bn"]["final_eval_mode"]["tr"], FT["runs"]["bn"]["final_eval_mode"]["dev"]
NO_TR, NO_DEV = FT["runs"]["nobn"]["final_eval_mode"]["tr"], FT["runs"]["nobn"]["final_eval_mode"]["dev"]
X_MAT = np.asarray(BM["x"], float)                                      # (32, 100) pre-BN layer-1
HERO_COL = BM["highlight"]["col"]                                       # 28

EQ_A = r"\hat{x}_i = \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma^{2}_{\mathcal{B}} + \epsilon}}"
EQ_B = (r"\hat{x}_i = \dfrac{x_i - \mu_{\mathcal{B}}(x_1, \ldots, x_{32})}"
        r"{\sqrt{\sigma^{2}_{\mathcal{B}}(x_1, \ldots, x_{32}) + \epsilon}}")
EQ_ARGS = r"(x_1, \ldots, x_{32})"


def make_batches(seed: int = 869):
    """Illustrative batchmates, consistent with the real x-hat of every batch.
    The batch-to-batch change in x_hat_b is split between the two statistics (as it is for
    real n = 32 draws, where the mean and the std wobble by similar amounts in standard-error
    units): sigma_b = sqrt(running_var) (x_hat_b / x_hat_ref)^(-1/2) (1 + 0.03 z_b), with
    x_hat_ref the geometric mean of the 50 real x-hats, then mu_b = x* - x_hat_b sigma_b.
    (The storyboard's first recipe, sigma_b = sqrt(running_var)(1 + 0.08 z_b), put nearly all
    of the change into mu_b, so the cloud jumped up to ~3 raw units between batches; now <= 1.6
    and the sigma bracket visibly breathes.) Then 31 seeded normals are affinely fitted so the
    32 values have exactly mean mu_b and (biased) std sigma_b."""
    rng = np.random.default_rng(seed)
    zb = rng.standard_normal(NB)
    xh_ref = -np.exp(np.mean(np.log(-XH_B)))                  # all real x-hats are negative
    sig = np.sqrt(RV69) * (XH_B / xh_ref) ** -0.5 * (1 + 0.03 * zb)
    mu = X_STAR - XH_B * sig
    mates, rain = [], []
    for b in range(NB):
        z = rng.standard_normal(31)
        z = (z - z.mean()) / z.std()
        c = (32 * mu[b] - X_STAR) / 31
        a2 = (32 * sig[b] ** 2 - (X_STAR - mu[b]) ** 2 - 31 * (c - mu[b]) ** 2) / 31
        m = c + np.sqrt(a2) * z
        v = np.concatenate([[X_STAR], m])
        assert abs(v.mean() - mu[b]) < 1e-9 and abs(v.std() - sig[b]) < 1e-9
        assert abs((X_STAR - v.mean()) / np.sqrt(v.var() + EPS) - XH_B[b]) < 1e-5
        mates.append(m)
        rain.append(rng.uniform(size=31))
    return mu, sig, mates, rain


# =================================================================================================
# Small helpers
# =================================================================================================
def sstep(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3 - 2 * x)


def capture(mob):
    """Remember the full-visibility opacities of every part (for set_alpha)."""
    mob._a_base = [(m.get_fill_opacity(), m.get_stroke_opacity()) for m in mob.family_members_with_points()]
    return mob


def set_alpha(mob, r):
    fam = mob.family_members_with_points()
    base = getattr(mob, "_a_base", None)
    if base is None or len(base) != len(fam):
        for m in fam:
            m.set_fill(opacity=r, family=False)
        return
    for m, (f, s) in zip(fam, base):
        m.set_fill(opacity=f * r, family=False)
        m.set_stroke(opacity=s * r, family=False)


def letter_tile(ch: str, size: float = 0.86, color=INK, stroke=GRID, dashed: bool = False):
    sq = RoundedRectangle(width=size, height=size, corner_radius=0.12 * size, fill_color=PANEL_2,
                          fill_opacity=1, stroke_color=stroke, stroke_width=2)
    t = txt(ch, size=46 * size / 0.86, color=color, weight=SEMIBOLD).move_to(sq)
    t.shift(UP * ((sq.get_center()[1] - 0.2 * size) - text_baseline(t)))
    if dashed:
        sq.set_stroke(opacity=0)
        border = DashedVMobject(RoundedRectangle(width=size, height=size, corner_radius=0.12 * size),
                                num_dashes=22, dashed_ratio=0.6).set_stroke(color, width=2.5)
        return VGroup(sq, border, t)
    return VGroup(sq, t)


def chip(lines, color, size=SIZE_SMALL, text_color=None, fill=0.10, buff_x=0.22, buff_y=0.13):
    rows = VGroup(*[txt(s, size=size, color=text_color or color) for s in lines]).arrange(
        DOWN, aligned_edge=LEFT, buff=0.1)
    r = RoundedRectangle(width=rows.width + 2 * buff_x, height=rows.height + 2 * buff_y,
                         corner_radius=min(0.16, (rows.height + 2 * buff_y) / 2), fill_color=color,
                         fill_opacity=fill, stroke_color=color, stroke_width=1.5).move_to(rows)
    return VGroup(r, rows)


def matrix_labels(M):
    """Same label sides for every batch matrix in this chapter: batch on the right, features below."""
    rlab = txt(f"batch: {M.B} examples", size=SIZE_SMALL, color=DIM).rotate(PI / 2)
    rlab.next_to(M.frame, RIGHT, buff=0.25)
    clab = txt(f"features: {M.N} neurons", size=SIZE_SMALL, color=DIM).next_to(M.frame, DOWN, buff=0.18)
    return rlab, clab


def ghost_tag():
    """A small copy of the example's tag ('abe -> l'): the same example, seen in another batch."""
    return mono(f"{CTX}→{TGT}", size=SIZE_TINY, color=INK)


def fmt2(v):
    """2-decimal string, halves rounded away from zero (data are stored to 4 s.f.)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(float(v))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)).replace("-", "−")


def kde(xs, grid, bw):
    d = np.zeros_like(grid)
    for v in xs:
        d += np.exp(-0.5 * ((grid - v) / bw) ** 2)
    return d / d.max()


# =================================================================================================
# The batch-swap rig: raw number line (DotPlot geometry) -> 'projector' -> normalized line
# Every part is a top-level mobject; one time-based driver sets all of their state each frame
# (positions + opacities from ValueTrackers), so no Manim animation ever re-parents a part.
# =================================================================================================
class JitterRig:
    W = 6.0
    RAW = (-9.0, 9.0)
    XH = (-3.0, 3.0)
    BR_Y = -0.62          # sigma bracket / projector top (local)
    XH_Y = -2.3           # normalized axis (local)
    LAYOUTS = ((1.15, np.array([0.3, -0.1, 0.0])), (1.0, np.array([-3.2, 0.55, 0.0])))   # >= 0.4 u from edges

    def __init__(self):
        self.mu, self.sig, self.mates, self.rain = make_batches()
        W = self.W
        self.raw = DotPlot([X_STAR], x_range=self.RAW, width=W, dot_r=0.07, show_mean=False,
                           show_sigma=False, ticks=[-6, -3, 0, 3, 6])
        self.raw.highlight(0)
        self.ex = self.raw.dots[0]
        self.ex_home_local = self.ex.get_center().copy()
        self.pos_local = [self.raw.positions(np.concatenate([[X_STAR], m])) for m in self.mates]
        assert all(np.allclose(p[0], self.ex_home_local) for p in self.pos_local)
        self.top_local = np.array([p[:, 1].max() for p in self.pos_local])
        self._S, self._O = 1.0, np.zeros(3)

        # ---- static parts (local coords; origin = centre of the raw axis) ----
        self.x_lab = math("x", color=ACT, font_size=SIZE_LABEL).next_to(self.raw.line, LEFT, buff=0.22)
        self.raw_word = txt("raw", size=SIZE_TINY, color=DIM).move_to([-W / 2, 0.3, 0], aligned_edge=LEFT)
        self.axis_parts = [self.raw.line, self.raw.tick_marks, self.raw.tick_labels, self.x_lab, self.raw_word]

        self.xh_line = Line([-W / 2, self.XH_Y, 0], [W / 2, self.XH_Y, 0], color=AXIS, stroke_width=2)
        self.xh_ticks = VGroup(*[Line(UP * 0.06, DOWN * 0.06, color=AXIS, stroke_width=2).move_to(
            [self.hx(t), self.XH_Y, 0]) for t in range(-3, 4)])
        self.xh_tlabs = VGroup(*[txt(str(t).replace("-", "−"), size=SIZE_TINY, color=DIM).next_to(
            [self.hx(t), self.XH_Y, 0], DOWN, buff=0.16) for t in range(-3, 4)])
        self.xh_lab = math(r"\hat{x}", color=XHAT, font_size=SIZE_LABEL).next_to(self.xh_line, LEFT, buff=0.22)
        self.xh_word = txt("normalized", size=SIZE_TINY, color=DIM).move_to(
            [W / 2, self.XH_Y + 0.3, 0], aligned_edge=RIGHT)
        self.xh_parts = [self.xh_line, self.xh_ticks, self.xh_tlabs, self.xh_lab, self.xh_word]

        exx = self.rx(X_STAR)
        self.drop = DashedLine(self.ex_home_local + DOWN * 0.08, [exx, self.BR_Y, 0], color=INK,
                               stroke_width=1.5, dash_length=0.06).set_stroke(opacity=0.5)
        self.xval = math(r"x = -4.16" if abs(X_STAR + 4.16) < 0.005 else f"x = {X_STAR:.2f}",
                         font_size=SIZE_SMALL, tex_to_color={"x": ACT})
        self.xval.move_to([exx - 0.14, 1.22, 0], aligned_edge=RIGHT)

        cnt_a = txt("batch", size=SIZE_TINY, color=DIM)
        self.cnt = LiveNumber(NB, fmt="{:.0f}", size=SIZE_SMALL, color=INK, font=SANS, align="right")
        cnt_b = txt(f"of {NB}", size=SIZE_TINY, color=DIM)
        self.cnt_row = [cnt_a, self.cnt, cnt_b]
        VGroup(cnt_a, self.cnt, cnt_b).arrange(RIGHT, buff=0.1)
        align_baselines(cnt_a, self.cnt, cnt_b)
        VGroup(cnt_a, self.cnt, cnt_b).move_to([W / 2, 2.08, 0], aligned_edge=RIGHT)
        self.cnt.set_value(1)
        self.illus = txt("batchmates: illustration", size=SIZE_TINY, color=MUTED).move_to(
            [W / 2, 1.76, 0], aligned_edge=RIGHT)

        # ---- dynamic parts ----
        self.pools = [VGroup(*[Dot(radius=0.07, color=MUTED) for _ in range(31)]) for _ in range(2)]
        for pl in self.pools:
            pl.set_fill(opacity=0)
        self.mean_line = Line(ORIGIN, UP, color=STAT, stroke_width=2.5)
        self.mu_lab = math(r"\mu_{\mathcal{B}}", color=STAT, font_size=SIZE_SMALL)
        self.bracket = VMobject(stroke_color=STAT, stroke_width=2.5)
        self.br_tick = Line(ORIGIN, UP * 0.1, color=STAT, stroke_width=2.5)
        self.sig_lab = math(r"\pm\sigma_{\mathcal{B}}", color=STAT, font_size=SIZE_SMALL)
        self.funnel = VMobject(stroke_width=0, fill_color=STAT, fill_opacity=0.09)
        self.f_edges = VGroup(Line(ORIGIN, RIGHT, color=STAT, stroke_width=1.6),
                              Line(ORIGIN, RIGHT, color=STAT, stroke_width=1.6))
        self.f_mid = Line(ORIGIN, RIGHT, color=STAT, stroke_width=1.2)
        self.map_line = Line(ORIGIN, RIGHT, color=INK, stroke_width=2.4)
        self.marker = Dot(radius=0.09, color=XHAT).set_stroke(INK, width=2.5)
        self.read_lab = math(r"\hat{x} =", color=XHAT, font_size=SIZE_LABEL)
        self.read_num = LiveNumber(XH_B[0], fmt="{:.2f}", size=SIZE_LABEL, color=XHAT, align="left")
        self.smear = VGroup(*[Line(DOWN * 0.17, UP * 0.17, color=XHAT, stroke_width=3) for _ in range(NB)])

        self.static_groups = {
            "axis": self.axis_parts,
            "ex": [self.ex],
            "lead": [self.xval],
            "stats": [self.illus] + self.cnt_row,
            "xh": self.xh_parts,
            "read": [self.drop, self.read_lab],
        }
        for parts in self.static_groups.values():
            for m in parts:
                if m is not self.cnt:
                    capture(m)
        self.extra_static = []        # tag + leader (registered by the scene once they land)
        self.parts = ([*self.axis_parts, self.ex, self.xval, *self.cnt_row, self.illus, *self.xh_parts,
                       self.drop, self.funnel, self.f_edges, self.f_mid, self.map_line, self.smear,
                       self.pools[0], self.pools[1], self.mean_line, self.mu_lab, self.bracket, self.br_tick,
                       self.sig_lab, self.marker, self.read_lab, self.read_num])
        self._last = {}
        self.ex_from = None
        self.set_layout(0.0)

    # ---- geometry ----------------------------------------------------------------------------
    def rx(self, v):
        return (np.clip(v, *self.RAW) - self.RAW[0]) / (self.RAW[1] - self.RAW[0]) * self.W - self.W / 2

    def hx(self, v):
        return (np.clip(v, *self.XH) - self.XH[0]) / (self.XH[1] - self.XH[0]) * self.W - self.W / 2

    def P(self, x, y):
        return self._O + self._S * np.array([x, y, 0.0])

    def layout_of(self, u):
        (s0, o0), (s1, o1) = self.LAYOUTS
        return s0 + (s1 - s0) * u, o0 + (o1 - o0) * u

    def set_layout(self, u):
        S, O = self.layout_of(u)
        if abs(S - self._S) < 1e-9 and np.allclose(O, self._O):
            return
        k = S / self._S
        for m in self.parts + self.extra_static:
            m.scale(k, about_point=self._O)
            m.shift(O - self._O)
        if self.ex_from is not None:
            pass
        self._S, self._O = S, O

    def screen_of_local(self, pt, u):
        S, O = self.layout_of(u)
        return O + S * np.asarray(pt, float)

    # ---- per-frame state -------------------------------------------------------------------------
    def _alpha(self, key, parts, r):
        if self._last.get(key) == round(r, 4):
            return
        self._last[key] = round(r, 4)
        for m in parts:
            set_alpha(m, r)

    def update(self, p, T):
        self.set_layout(T["layout"])
        S = self._S
        for key in ("axis", "ex", "lead", "stats", "read"):
            self._alpha(key, self.static_groups[key], T[key])
        self._alpha("xh", self.xh_parts, T["fun"])
        self.cnt.set_fill(opacity=T["stats"])
        # example dot: drops from the tag onto the axis
        home = self.P(*self.ex_home_local[:2])
        if T["drop"] < 1 and self.ex_from is not None:
            e = sstep(T["drop"])
            self.ex.move_to(self.ex_from + (home - self.ex_from) * e)
        else:
            self.ex.move_to(home)

        # ---- which batches are on screen ----
        mates_col = interpolate_color(ManimColor(MUTED), ManimColor(DIM), T["glow"])
        if p < 0:
            k_old, b_new, f = None, 0, p + 1.0
        else:
            k = int(np.floor(p + 1e-9))
            f = p - k
            k_old, b_new = k, (k + 1)
        H = 0.8 * S * T["rain"]
        # old pool
        if k_old is not None:
            pool = self.pools[k_old % 2]
            b = k_old % NB
            pos = self.pos_local[b]
            fo = sstep(f / 0.38)
            for i, d in enumerate(pool):
                d.move_to(self.P(*pos[i + 1][:2]) + DOWN * 0.12 * S * fo)
                d.set_fill(mates_col, opacity=1 - fo)
        else:
            self.pools[1].set_fill(opacity=0)
        # new pool (rain)
        pool = self.pools[b_new % 2]
        b = b_new % NB
        pos = self.pos_local[b]
        u = self.rain[b]
        for i, d in enumerate(pool):
            g = float(np.clip((f - (0.10 + 0.38 * u[i])) / 0.42, 0, 1))
            d.move_to(self.P(*pos[i + 1][:2]) + UP * H * (1 - g * g))
            d.set_fill(mates_col, opacity=float(np.clip(3.2 * g - 0.6, 0, 1)))

        # ---- batch statistics (interpolated between batches) ----
        if p < 0:
            mu, sg, top = self.mu[0], self.sig[0], self.top_local[0]
        else:
            s = sstep((f - 0.1) / 0.75)
            b0, b1 = k_old % NB, b_new % NB
            mu = self.mu[b0] + (self.mu[b1] - self.mu[b0]) * s
            sg = self.sig[b0] + (self.sig[b1] - self.sig[b0]) * s
            top = self.top_local[b0] + (self.top_local[b1] - self.top_local[b0]) * s
        xh = (X_STAR - mu) / np.sqrt(sg * sg + EPS)
        rs = T["stats"]
        xm, xl, xr = self.rx(mu), self.rx(mu - sg), self.rx(mu + sg)
        self.mean_line.put_start_and_end_on(self.P(xm, 0.0), self.P(xm, top + 0.25))
        self.mean_line.set_stroke(opacity=rs)
        self.mu_lab.next_to(self.mean_line.get_end(), UP, buff=0.06 * S).set_fill(opacity=rs)
        by = self.BR_Y
        self.bracket.set_points_as_corners([self.P(xl, by + 0.11), self.P(xl, by), self.P(xr, by),
                                            self.P(xr, by + 0.11)])
        self.bracket.set_stroke(opacity=rs)
        self.br_tick.put_start_and_end_on(self.P(xm, by), self.P(xm, by + 0.11))
        self.br_tick.set_stroke(opacity=rs)
        self.sig_lab.next_to(self.P(xr, by), RIGHT, buff=0.1 * S).set_fill(opacity=rs)

        # ---- projector: [mu - sigma, mu + sigma] -> [-1, 1] ----
        g = T["fun"]
        fd = T["fdim"]
        tl, tr_ = self.P(xl, by), self.P(xr, by)
        bl, br = self.P(self.hx(-1), self.XH_Y), self.P(self.hx(1), self.XH_Y)
        bl, br = tl + (bl - tl) * g, tr_ + (br - tr_) * g
        if g > 1e-3:
            self.funnel.set_points_as_corners([tl, tr_, br, bl, tl])
        self.funnel.set_fill(opacity=0.09 * g * fd)
        self.f_edges[0].put_start_and_end_on(tl, bl if g > 1e-3 else tl + 1e-3 * DOWN)
        self.f_edges[1].put_start_and_end_on(tr_, br if g > 1e-3 else tr_ + 1e-3 * DOWN)
        self.f_edges.set_stroke(opacity=0.55 * g * fd)
        mt, mb = self.P(xm, by), self.P(self.hx(0), self.XH_Y)
        self.f_mid.put_start_and_end_on(mt, mt + (mb - mt) * max(g, 1e-3))
        self.f_mid.set_stroke(opacity=0.35 * g * fd)

        # ---- the example after normalization ----
        rr = T["read"]
        mk = self.P(self.hx(xh), self.XH_Y)
        self.marker.move_to(mk)
        self.marker.set_fill(opacity=rr).set_stroke(opacity=rr)
        self.map_line.put_start_and_end_on(self.P(self.rx(X_STAR), by), mk)
        self.map_line.set_stroke(opacity=0.9 * rr)
        self.read_num.set_value(xh)
        row = VGroup(self.read_lab, self.read_num)
        self.read_num.next_to(self.read_lab, RIGHT, buff=0.12 * S)
        self.read_num.align_baseline(self.read_lab)
        row.move_to([mk[0], self.P(0, self.XH_Y - 0.72)[1], 0])
        x_min = -config.frame_width / 2 + 0.45                    # title-safe at the extreme x-hat
        if row.get_left()[0] < x_min:
            row.shift(RIGHT * (x_min - row.get_left()[0]))
        self.read_num.set_fill(opacity=rr)

        # ---- smear: one tick per settled batch (first pass), recent ones brighter ----
        rsm = T["smear"]
        for j, t in enumerate(self.smear):
            if p >= j and rsm > 0:
                op = rsm * (0.16 + 0.5 * np.exp(-(p - j) / 2.5))
                t.put_start_and_end_on(self.P(self.hx(XH_B[j]), self.XH_Y - 0.17),
                                       self.P(self.hx(XH_B[j]), self.XH_Y + 0.17))
                t.set_stroke(opacity=op)
            else:
                t.set_stroke(opacity=0)

        # ---- batch counter ----
        n = int(np.clip(np.floor(p + 0.5) + 1, 1, NB)) if p >= 0 else 1
        if p >= NB - 0.5:
            n = (int(np.floor(p + 0.5)) % NB) + 1
        self.cnt.set_value(n)
        # the number is right-aligned (fixed right edge); keep 'batch' snug against its left edge
        lab = self.cnt_row[0]
        lab.shift(RIGHT * ((self.cnt.get_left()[0] - 0.1 * S) - lab.get_right()[0]))


# =================================================================================================
# Jitter traces (storyboard jitter_traces): 3 stacked mini line charts, one point per batch
# =================================================================================================
class Trace:
    def __init__(self, values, lo, hi, ref, color, label, ref_text, center, w=4.5, h=0.78):
        cx, cy = center
        self.x0, self.y0, self.w, self.h, self.lo, self.hi = cx - w / 2, cy - h / 2, w, h, lo, hi
        self.box = RoundedRectangle(width=w + 0.36, height=h + 0.32, corner_radius=0.12, fill_color=PANEL,
                                    fill_opacity=1, stroke_color=GRID, stroke_width=1.5).move_to([cx, cy, 0])
        yr = self.y(ref)
        self.ref = DashedLine([self.x0, yr, 0], [self.x0 + w, yr, 0], dash_length=0.08, color=RUN, stroke_width=2)
        self.ref_lab = txt(ref_text, size=SIZE_TINY, color=RUN).next_to(self.box, RIGHT, buff=0.12)
        self.ref_lab.set_y(yr)
        self.label = label.next_to(self.box, UP, buff=0.1).align_to(self.box, LEFT)
        self.static = VGroup(self.box, self.ref, self.ref_lab, self.label)
        self.pts = [np.array([self.x0 + w * j / (len(values) - 1), self.y(v), 0]) for j, v in enumerate(values)]
        self.line = VMobject(stroke_color=color, stroke_width=2.6)
        self.line.set_points_as_corners([self.pts[0], self.pts[0] + 1e-3 * RIGHT])
        self.dots = VGroup(*[Dot(radius=0.034, color=color).move_to(q) for q in self.pts])
        self.head = Dot(radius=0.065, color=color)
        self.dyn = [self.line, self.dots, self.head]
        self.n = len(values)

    def y(self, v):
        return self.y0 + self.h * (np.clip(v, self.lo, self.hi) - self.lo) / (self.hi - self.lo)

    def update(self, p, r):
        if p < 0 or r <= 0:
            self.line.set_stroke(opacity=0)
            self.dots.set_fill(opacity=0)
            self.head.set_fill(opacity=0)
            return
        k = min(int(np.floor(p + 1e-9)), self.n - 1)
        f = p - k
        s = sstep((f - 0.1) / 0.75) if k < self.n - 1 else 0.0
        pts = list(self.pts[:k + 1])
        if s > 0:
            pts.append(self.pts[k] + (self.pts[k + 1] - self.pts[k]) * s)
        if len(pts) < 2:
            pts = [pts[0], pts[0] + 1e-3 * RIGHT]
        self.line.set_points_as_corners(pts)
        self.line.set_stroke(opacity=0.85 * r)
        for j, d in enumerate(self.dots):
            d.set_fill(opacity=r if j <= k else 0)
        self.head.move_to(pts[-1]).set_fill(opacity=r)


# =================================================================================================
# The scene
# =================================================================================================
class Ch08WeirdSideEffect(NarratedScene):
    chapter = "ch08"
    beat_gap = 0.18

    # ---- scene utilities ---------------------------------------------------------------------------
    def adopt(self, group):
        """Make `group` the only top-level owner of its parts (no double drawing)."""
        fam = set(id(m) for m in group.get_family())
        tops = [m for m in self.mobjects if m is not group and
                all(id(x) in fam for x in m.get_family())]
        if tops:
            self.remove(*tops)
        self.add(group)
        return group

    def fade_list(self, mobs, run_time=0.6, shift=None):
        mobs = [m for m in mobs if m in self.mobjects]
        if mobs:
            self.play(*[FadeOut(m, shift=shift) if shift is not None else FadeOut(m) for m in mobs],
                      run_time=run_time)

    def tween(self, run_time=0.8, rate_func=smooth, extra=(), **targets):
        anims = [self.tr[k].animate(rate_func=rate_func).set_value(v) for k, v in targets.items()]
        self.play(*anims, *extra, run_time=run_time)

    def sched(self, c):
        return -1.0 + float(np.sum(np.clip((c - self.t_start) / self.t_dur, 0.0, 1.0)))

    def morph_anims(self, a, b, new_parts, rate_func=smooth):
        """Animations for a glyph-by-glyph morph a -> b (play them, then self.adopt(b)).
        Glyph groups in new_parts fade in at their own final place (slightly scaled up from 85%),
        in the second half of the morph, once the glyphs they push aside have mostly moved on.
        (Growing them out of a point put them at superscript size/position mid-morph.)"""
        new_idx = set(i for grp in new_parts for i in grp)

        def by_key(m, skip):
            d = defaultdict(list)
            for i, sm in enumerate(m.submobjects):
                if i not in skip:
                    d[m.keys[i]].append(i)
            for key in d:
                d[key].sort(key=lambda i: (-round(m.submobjects[i].get_center()[1], 1),
                                           m.submobjects[i].get_center()[0]))
            return d

        da, db = by_key(a, set()), by_key(b, new_idx)
        pairs, lost = [], []
        for key, ia in da.items():
            ib = db.get(key, [])
            for n, i in enumerate(ia):
                (pairs.append((i, ib[n])) if n < len(ib) else lost.append(i))
        self.remove(a)
        srcs = [a.submobjects[i].copy() for i, _ in pairs]
        gone = [a.submobjects[i].copy() for i in lost]
        self.add(*srcs, *gone)
        anims = [ReplacementTransform(s, b.submobjects[j], rate_func=rate_func) for s, (_, j) in zip(srcs, pairs)]
        anims += [FadeOut(g, rate_func=rate_func) for g in gone]
        late = lambda t: smooth(float(np.clip((rate_func(t) - 0.45) / 0.55, 0, 1)))
        for grp in new_parts:
            anims.append(FadeIn(VGroup(*[b.submobjects[i] for i in grp]), scale=0.85, rate_func=late))
        return anims

    # ---- construct -------------------------------------------------------------------------------
    def construct(self):
        self.title_card(hold=0.5)
        self.b01()
        self.b02()
        self.b03()
        self.b04()
        self.b05()
        self.b06()

    # ================================================================================== b01
    def b01(self):
        # gap: hold the finished equation (>= 2 s readable) before b02 clears the stage
        with self.beat("b01", gap=0.9) as b:
            M = BatchMatrix(X_MAT, width=9.0, row_label=None, col_label=None)
            M.move_to([0.3, -1.3, 0])
            rlab, clab = matrix_labels(M)
            eqA = math(EQ_A, font_size=46, tex_to_color=BN_COLORS).move_to([0, 2.15, 0])
            self.play(FadeIn(M, shift=0.15 * UP), FadeIn(rlab, shift=0.15 * UP), FadeIn(clab, shift=0.15 * UP),
                      run_time=1.0)
            self.play(Write(eqA), run_time=1.5)

            # one example = row 0
            b.wait_until("normalize")
            rbox = M.highlight_row(0, color=INK)
            r0 = M.row(0)
            one = txt("one example", size=SIZE_SMALL, color=INK, weight=MEDIUM)
            one.next_to(r0.get_corner(UR), UP, buff=0.14).align_to(r0, RIGHT)
            xi_hits = eqA.part_indices("x_i")
            xi_hit = max(xi_hits, key=lambda h: np.mean([eqA.submobjects[i].get_center()[1] for i in h]))
            xi = VGroup(*[eqA.submobjects[i] for i in xi_hit])
            xi_box = focus_box(xi, color=INK, buff=0.07)
            self.play(Create(rbox), FadeIn(one, shift=0.08 * DOWN), Create(xi_box), run_time=0.8)

            # the whole batch: STAT threads from row 0 to the 31 other rows (on the left, like b05's threads),
            # while mu_B and sigma_B^2 reveal their arguments x_1 ... x_32 (morph starts on 'whole')
            b.wait_until("you need")
            x_l = r0.get_left()[0] - 0.06
            y0 = M.cell_center(0, 0)[1]
            arcs = VGroup(*[ArcBetweenPoints([x_l, y0, 0], [x_l, M.cell_center(i, 0)[1], 0],
                                             angle=0.78 * PI, color=STAT, stroke_width=1.3)
                            for i in range(1, 32)]).set_stroke(opacity=0.8)
            arc_lab = math(r"\mu_{\mathcal{B}},\ \sigma^{2}_{\mathcal{B}}", color=STAT, font_size=SIZE_LABEL)
            arc_lab.next_to(arcs, LEFT, buff=0.18)
            eqB = math(EQ_B, font_size=46, tex_to_color=BN_COLORS).move_to([0, 2.1, 0])
            hits = eqB.part_indices(EQ_ARGS)
            hits.sort(key=lambda h: -np.mean([eqB.submobjects[i].get_center()[1] for i in h]))  # numerator first
            t_arcs, t_morph = 0.9, 0.8
            delay = max(0.0, b.at("whole") - b.elapsed)
            rt = max(t_arcs, delay + t_morph)
            arcs_rf = lambda t: float(np.clip(t * rt / t_arcs, 0, 1))
            morph_rf = lambda t: smooth(float(np.clip((t * rt - delay) / t_morph, 0, 1)))
            self.play(LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.05, rate_func=arcs_rf),
                      FadeIn(arc_lab, shift=0.1 * RIGHT, rate_func=lambda t: smooth(arcs_rf(t))),
                      FadeOut(xi_box, rate_func=lambda t: smooth(arcs_rf(t))),
                      *self.morph_anims(eqA, eqB, hits, rate_func=morph_rf), run_time=rt)
            self.adopt(eqB)
            # word-cued: the mu_B arguments on 'mean', the sigma^2_B arguments on 'variance'
            mu_args = VGroup(*[eqB.submobjects[i] for i in hits[0]])
            sg_args = VGroup(*[eqB.submobjects[i] for i in hits[1]])
            for word, grp in (("mean", mu_args), ("variance", sg_args)):
                b.wait_until(word)
                self.play(Indicate(grp, color=STAT, scale_factor=1.06), run_time=0.45)
                self.adopt(eqB)
            self.b01_mobs = dict(M=M, eq=eqB)

    # ================================================================================== b02
    def b02(self):
        with self.beat("b02") as b:
            self.b02_dur = b.dur
            self.fade_all(run_time=0.5)
            word = mono(WORD, size=64, color=INK).move_to([0, 1.25, 0])
            self.play(AddTextLetterByLetter(word, time_per_char=0.09), run_time=0.9)

            # the letters a, b, e lift out of the word into tiles; 'l' becomes the target
            tiles = [letter_tile(c) for c in CTX]
            arr = Arrow(LEFT * 0.32, RIGHT * 0.32, color=DIM, stroke_width=3, buff=0, tip_length=0.16)
            tl = letter_tile(TGT, color=INK, stroke=INK, dashed=True)
            row = VGroup(*tiles, arr, tl).arrange(RIGHT, buff=0.16).move_to([0, -0.55, 0])
            idx = [WORD.index(CTX), WORD.index(CTX) + 1, WORD.index(CTX) + 2]   # 2, 3, 4
            for n, (cue, i) in enumerate(zip(["A", "B", "E"], idx)):
                b.wait_until(cue)
                self.add(tiles[n][0])
                self.play(GrowFromCenter(tiles[n][0]), TransformFromCopy(word[i], tiles[n][1]),
                          word[i].animate.set_color(ACT), run_time=0.42)
            b.wait_until("from Isabella")
            others = [word[k] for k in range(len(WORD)) if k not in idx]
            self.play(*[m.animate.set_color(MUTED) for m in others], run_time=0.5)
            b.wait_until("predict")
            j = idx[-1] + 1                                                         # 'l'
            self.add(tl[0], tl[1])
            self.play(GrowArrow(arr), FadeIn(tl[0]), Create(tl[1]), TransformFromCopy(word[j], tl[2]),
                      word[j].animate.set_color(INK), run_time=0.55)
            tcap = txt("target", size=SIZE_TINY, color=DIM).next_to(tl, DOWN, buff=0.12)
            self.play(FadeIn(tcap, shift=0.05 * UP), tl.animate(rate_func=there_and_back).scale(1.12),
                      run_time=0.5)

            # keep that example: the tiles become the tag above its dot on the raw number line
            rig = JitterRig()
            self.rig = rig
            self.traces = self.build_traces()
            self.start_driver()
            tag_row = VGroup(*tiles, arr, tl)
            self.adopt(tag_row)
            cap = txt("from isabella · layer-1 neuron 69", size=SIZE_TINY, color=DIM)
            S0 = rig.layout_of(0)[0]
            ex_home0 = rig.screen_of_local(rig.ex_home_local, 0)
            tag_scale = 0.5 * S0
            tag_bottom = ex_home0 + UP * (1.72 * S0)
            tag_target_w = tag_row.width * tag_scale
            row_target = tag_row.copy().scale(tag_scale)
            cap.scale(S0)
            cap.next_to(row_target, DOWN, buff=0.08)
            VGroup(row_target, cap).move_to(tag_bottom, aligned_edge=DOWN)
            self.add(*rig.parts)
            b.wait_until("Keep")
            rig.ex_from = cap.get_bottom() + DOWN * 0.1
            # 1) the tiles travel up to the tag spot; the raw axis fades in only once they have passed it
            after_pass = lambda a: smooth(float(np.clip((a - 0.4) / 0.6, 0, 1)))
            self.play(FadeOut(word), FadeOut(tcap), tag_row.animate.become(row_target),
                      self.tr["axis"].animate(rate_func=after_pass).set_value(1), run_time=0.9)
            # 2) settled: the caption fades in, the example's dot drops out of it, the leader follows the dot
            ex_top = ex_home0 + UP * (rig.ex.height / 2 + 0.06)
            leader = Line(cap.get_bottom() + DOWN * 0.06, ex_top, color=DIM, stroke_width=1.5)
            capture(leader)
            self.play(FadeIn(cap, shift=0.05 * UP),
                      self.tr["ex"].animate(rate_func=lambda a: float(np.clip(a / 0.15, 0, 1))).set_value(1),
                      self.tr["drop"].animate(rate_func=smooth).set_value(1), Create(leader, rate_func=smooth),
                      self.tr["lead"].animate.set_value(1), run_time=0.6)
            self.tag = VGroup(tag_row, cap)
            rig.extra_static += [tag_row, cap, leader]
            self.leader = leader

            # swap out its 31 batchmates: the clock starts (batch 0 rains in, then the first swap)
            b.wait_until("swap")
            T_SWAP = b.elapsed
            self.c0 = self.time
            gap = self.beat_gap
            self.C_B03 = self.b02_dur + gap - T_SWAP
            self.build_schedule()
            b.wait_until("thirty-one")
            self.tween(run_time=0.6, stats=1)
        self.C_B04 = self.C_B03 + self.beat_info("b03")["seconds"] + self.beat_gap

    def build_traces(self):
        lab1 = VGroup(txt("BN output", size=SIZE_SMALL, color=XHAT, weight=MEDIUM),
                      math(r"y = \gamma\,\hat{x} + \beta", font_size=SIZE_SMALL,
                           tex_to_color={r"\gamma": GAMMA, r"\beta": BETA, r"\hat{x}": XHAT, "y": XHAT}))
        lab1.arrange(RIGHT, buff=0.2)
        align_baselines(lab1[0], lab1[1])
        lab2 = txt("p(‘l’)", size=SIZE_SMALL, color=ACT, weight=MEDIUM)
        lab3 = VGroup(txt("loss", size=SIZE_SMALL, color=INK, weight=MEDIUM),
                      math(r"= -\ln p", font_size=SIZE_SMALL, color=DIM)).arrange(RIGHT, buff=0.14)
        align_baselines(lab3[0], lab3[1])
        cx, w = 2.95, 4.2                      # ref labels end >= 0.5 u from the right edge
        t1 = Trace(Y_B, -4.5, -1.5, Y_EVAL, XHAT, lab1, f"eval {fmt2(Y_EVAL)}", (cx, 2.35), w=w)
        t2 = Trace(P_B, 0.3, 0.9, P_EVAL, ACT, lab2, f"eval {fmt2(P_EVAL)}", (cx, 0.6), w=w)
        t3 = Trace(L_B, 0.1, 1.1, L_EVAL, INK, lab3, f"eval {fmt2(L_EVAL)}", (cx, -1.15), w=w)
        # p and the loss swing because every BN neuron (all 6 layers) jitters at once, not only the
        # neuron-69 value the left rig follows: say so next to the p('l') title
        self.p_cap = txt("moves because all 6 BN layers shift at once", size=SIZE_TINY, color=DIM)
        self.p_cap.next_to(lab2, RIGHT, buff=0.22)
        align_baselines(lab2, self.p_cap)
        return [t1, t2, t3]

    def start_driver(self):
        self.tr = {k: ValueTracker(v) for k, v in dict(
            layout=0, ex=0, drop=0, axis=0, lead=0, stats=0, fun=0, read=0, smear=0, glow=0, fdim=1, rain=1,
            t0=0, t1=0, t2=0).items()}
        self.c0 = 1e9
        self.t_start = np.array([1e9])
        self.t_dur = np.array([1.0])
        self.driver = Mobject()

        def upd(m, dt):
            vals = {k: t.get_value() for k, t in self.tr.items()}
            p = self.sched(self.time - self.c0)
            self.rig.update(p, vals)
            for i, T in enumerate(self.traces):
                T.update(min(p, NB - 1.0), vals[f"t{i}"])

        self.driver.add_updater(upd)
        self.add(self.driver)
        for T in self.traces:
            self.add(*T.dyn)

    def build_schedule(self):
        """Batch transitions on the clock c (0 = 'swap' in b02). Transition i moves the batch
        position p by +1 (p = -1: no batch; p = 0: batch 1 shown; p = 49: batch 50)."""
        st, du = [0.0, 1.35], [1.0, 0.8]                     # rain batch 0, first swap (b02)
        t = self.C_B03 + 0.25                                   # b03: slow, then faster
        for P in [0.95, 0.85, 0.75, 0.65, 0.55]:
            st.append(t)
            du.append(0.78 * P)
            t += P
        n_fast = NB - 1 - 6
        end = self.C_B03 + 10.9
        ramp = np.linspace(0.30, 0.12, n_fast)
        ramp *= (end - t) / ramp.sum()
        for P in ramp:
            st.append(t)
            du.append(0.8 * P)
            t += P
        assert len(st) == NB, len(st)
        for i in range(1, len(st)):                 # never overlap two transitions
            st[i] = max(st[i], st[i - 1] + du[i - 1] + 0.04)
        # b04 has no second pass: batch 50 holds (counter frozen at 50) while the cloud summarises all 50
        self.t_start, self.t_dur = np.array(st), np.array(du)

    # ================================================================================== b03
    def b03(self):
        with self.beat("b03", min_dur=13) as b:
            self.c0 = b.start - self.C_B03
            rig, (t1, t2, t3) = self.rig, self.traces
            # slide the rig left, grow the projector, bring in the first trace
            self.tween(run_time=0.85, layout=1)
            self.play(FadeIn(t1.static, shift=0.1 * LEFT), self.tr["t0"].animate.set_value(1),
                      self.tr["fun"].animate.set_value(1), self.tr["smear"].animate.set_value(1), run_time=0.75)
            self.add(*t1.dyn)
            self.tween(run_time=0.5, read=1)
            b.wait_until("probability")
            self.play(FadeIn(t2.static, shift=0.1 * LEFT), self.tr["t1"].animate.set_value(1), run_time=0.6)
            self.add(*t2.dyn)
            self.play(FadeIn(self.p_cap, shift=0.05 * LEFT), run_time=0.4)
            b.wait_until("loss")
            # legend for the dashed lines (eval mode is ch9's topic)
            dash = DashedLine(ORIGIN, RIGHT * 0.42, dash_length=0.08, color=RUN, stroke_width=2)
            leg = VGroup(dash, txt("eval: same example without batch stats (ch 9)", size=SIZE_TINY, color=DIM))
            leg.arrange(RIGHT, buff=0.14).next_to(t3.box, DOWN, buff=0.14).align_to(t3.box, LEFT)
            self.play(FadeIn(t3.static, shift=0.1 * LEFT), FadeIn(leg, shift=0.05 * UP),
                      self.tr["t2"].animate.set_value(1), run_time=0.6)
            self.add(*t3.dyn)

            # same input, same weights
            b.wait_until("Same input")
            ring = Circle(radius=0.12, color=INK, stroke_width=3).move_to(rig.ex)
            self.play(ring.animate.scale(2.6).set_stroke(opacity=0), Indicate(rig.xval, color=INK, scale_factor=1.15),
                      run_time=0.7)
            self.remove(ring)
            b.wait_until("swings")
            self.play(t2.box.animate.set_stroke(HILITE, width=2.5), run_time=0.4)

            # under forty percent ... over eighty (percent, as narrated; labels stay inside the box)
            def flash(i, below):
                q = t2.pts[i]
                ring = Circle(radius=0.11, color=INK, stroke_width=2.5).move_to(q)
                lab = txt(f"{round(100 * P_B[i])}%", size=SIZE_SMALL, color=INK, weight=SEMIBOLD)
                lab.next_to(ring, RIGHT, buff=0.08)
                if not below:
                    lab.shift(UP * 0.12)
                lo, hi = t2.box.get_bottom()[1] + 0.16, t2.box.get_top()[1] - 0.1
                lab.shift(UP * max(0.0, lo - lab.get_bottom()[1]) + DOWN * max(0.0, lab.get_top()[1] - hi))
                return ring, lab

            b.wait_until("forty")
            r_lo, l_lo = flash(I_MIN, below=True)
            self.play(GrowFromCenter(r_lo), FadeIn(l_lo, scale=0.8), run_time=0.45)
            b.wait_until("eighty")
            r_hi, l_hi = flash(I_MAX, below=False)
            self.play(GrowFromCenter(r_hi), FadeIn(l_hi, scale=0.8), run_time=0.45)

            # depending on its batchmates
            b.wait_until("depending")
            c1 = chip([f"top prediction is still \u2018l\u2019 in all {NB} batches"], DIM, size=SIZE_SMALL,
                      fill=0.08)
            c1.next_to(leg, DOWN, buff=0.17).align_to(t3.box, LEFT)
            note = VGroup(txt(f"a vivid case, picked for its spread (±{SPREAD_PTS} pts);", size=SIZE_TINY,
                              color=DIM),
                          txt(f"a typical example wobbles ±{TYPICAL_PTS} pts (median of 300)", size=SIZE_TINY,
                              color=DIM)).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
            note.next_to(c1, DOWN, buff=0.14).align_to(c1, LEFT)
            self.play(self.tr["glow"].animate(rate_func=there_and_back).set_value(1),
                      FadeIn(c1, shift=0.08 * UP), FadeIn(note, shift=0.05 * UP),
                      t2.box.animate.set_stroke(GRID, width=1.5), run_time=0.9)
            self.b03_mobs = [r_lo, l_lo, r_hi, l_hi, c1, note, leg]

    # ================================================================================== b04
    def b04(self):
        # gap: the paper chip arrives on the last word; hold it long enough to read before b05 clears
        with self.beat("b04", gap=1.1) as b:
            self.c0 = b.start - self.C_B04
            rig, (t1, t2, t3) = self.rig, self.traces
            # the p('l') caption leaves first (the pill takes its row), then: looks like a bug ...
            self.play(FadeOut(self.p_cap), run_time=0.3)
            b.wait_until("looks like")
            bug = pill("bug?", DANGER, size=SIZE_SMALL)
            bug.next_to(t2.box, UP, buff=0.12).align_to(t2.box, RIGHT).shift(LEFT * 0.1)
            self.play(FadeIn(bug, scale=0.7), run_time=0.4)
            b.wait_until("but it helps")
            strike = Line(bug.get_left() + LEFT * 0.05, bug.get_right() + RIGHT * 0.05, color=INK, stroke_width=3)
            self.play(Create(strike), run_time=0.3)
            statics = [t1.static, t2.static, t3.static, bug, strike] + self.b03_mobs
            self.play(*[FadeOut(m) for m in statics], self.tr["t0"].animate.set_value(0),
                      self.tr["t1"].animate.set_value(0), self.tr["t2"].animate.set_value(0), run_time=0.6)

            # the jitter is noise: the smear becomes a soft cloud (KDE of the 50 real x-hats). Batch 50 holds
            # (no second pass); the projector, the map line and the x-hat readout fade so the cloud stands alone.
            b.wait_until("the jitter")
            grid = np.linspace(-3.0, -0.6, 120)
            dens = np.clip((kde(XH_B, grid, 0.17) - 0.02) / 0.98, 0.0, 1.0)     # tail settles onto the axis
            end = min(len(grid) - 1, int(np.nonzero(dens > 0)[0][-1]) + 1)       # stop where it meets the axis
            grid, dens = grid[:end + 1], dens[:end + 1]
            hmax = 0.8
            y_ax = rig.P(0, rig.XH_Y)[1]
            pts = [rig.P(rig.hx(v), rig.XH_Y + hmax * d) for v, d in zip(grid, dens)]
            base = [rig.P(rig.hx(grid[-1]), rig.XH_Y), rig.P(rig.hx(grid[0]), rig.XH_Y)]
            cloud = VMobject().set_points_smoothly(pts)
            cloud.add_line_to(base[0]).add_line_to(base[1]).add_line_to(pts[0])
            cloud.set_fill(XHAT, opacity=0.26).set_stroke(width=0)
            glow = VGroup(*[VMobject().set_points_smoothly(pts).set_stroke(XHAT, width=w, opacity=o)
                            for w, o in ((9, 0.12), (16, 0.06), (24, 0.03))])
            glow.add(VMobject().set_points_smoothly(pts).set_stroke(XHAT, width=2.2, opacity=0.9))
            flat = cloud.copy().stretch(0.02, 1, about_point=[0, y_ax, 0])
            flat_glow = glow.copy().stretch(0.02, 1, about_point=[0, y_ax, 0])
            # the right half is empty once the traces leave: the (empty) chart frame fades in on 'noise'
            chart = self.gap_chart()
            chart.move_to([3.6, -1.45, 0])
            rt = 1.0
            d_n = float(np.clip(b.at("noise") - b.elapsed, 0.0, rt - 0.3))
            frame_rf = lambda a: smooth(float(np.clip((a * rt - d_n) / 0.6, 0, 1)))
            self.play(ReplacementTransform(flat, cloud), ReplacementTransform(flat_glow, glow),
                      self.tr["smear"].animate.set_value(0), self.tr["fdim"].animate.set_value(0),
                      self.tr["read"].animate.set_value(0), FadeIn(chart["frame"], rate_func=frame_rf), run_time=rt)
            # 'batch noise' labels the span of the 50 real x-hats, under the axis (the readout's old slot)
            lo_x = rig.P(rig.hx(float(XH_B.min())), 0)[0]
            hi_x = rig.P(rig.hx(float(XH_B.max())), 0)[0]
            y_sp = y_ax - 0.56
            span = VGroup(Line([lo_x, y_sp, 0], [hi_x, y_sp, 0]),
                          Line([lo_x, y_sp - 0.07, 0], [lo_x, y_sp + 0.07, 0]),
                          Line([hi_x, y_sp - 0.07, 0], [hi_x, y_sp + 0.07, 0])).set_stroke(XHAT, width=2)
            lab = txt("batch noise", size=SIZE_SMALL, color=XHAT, weight=MEDIUM)
            lab.next_to(span, DOWN, buff=0.12)
            self.play(GrowFromCenter(span), FadeIn(lab, shift=0.06 * UP), run_time=0.5)

            # like data augmentation: 4 ghost copies of the example's tag drop out of its column (just under the
            # raw ticks) and land on the cloud, each at the REAL x-hat this same example got in one batch.
            # One row, 0.24 apart, 0.35+ below the sigma bracket (the projector has faded); bent stems.
            b.wait_until("data")
            order = np.argsort(XH_B)
            picks = [int(order[int(round(q * (NB - 1)))]) for q in (0.03, 0.27, 0.62, 0.97)]
            tag_w, tag_h = ghost_tag().width, ghost_tag().height
            pitch = tag_w + 0.24
            land_x = [rig.P(rig.hx(XH_B[bi]), 0)[0] for bi in picks]
            row_w = 3 * pitch + tag_w
            x_left = max(-config.frame_width / 2 + 0.45, float(np.mean(land_x)) - row_w / 2)
            y_row = y_ax + 1.2
            ghosts, stems, lands = VGroup(), VGroup(), VGroup()
            for k, bi in enumerate(picks):
                cx = x_left + tag_w / 2 + k * pitch
                yc = y_ax + hmax * float(np.interp(XH_B[bi], grid, dens))
                g = ghost_tag().move_to([cx, y_row, 0]).set_opacity(0.85)
                ghosts.add(g)
                y0 = y_row - tag_h / 2 - 0.05
                stems.add(VMobject().set_points_as_corners([[cx, y0, 0], [cx, y0 - 0.07, 0], [land_x[k], yc, 0]])
                          .set_stroke(XHAT, width=1.5, opacity=0.7))
                lands.add(Dot([land_x[k], yc, 0], radius=0.045, color=XHAT))
            ex_c = np.array([rig.ex.get_x(), y_ax + 1.5, 0.0])        # under the example dot, below the ticks
            srcs = [g.copy().scale(0.4).move_to(ex_c).set_opacity(0) for g in ghosts]
            self.play(LaggedStart(*[ReplacementTransform(s, g, path_arc=(0.22 if g.get_x() > ex_c[0] else -0.22) * PI)
                                    for s, g in zip(srcs, ghosts)], lag_ratio=0.16), run_time=1.1)
            self.play(*[Create(s) for s in stems], *[GrowFromCenter(d) for d in lands], run_time=0.3)

            # your model: train-dev gap (real final losses)
            b.wait_until("makes single")
            self.play(*[GrowFromCenter(d) for d in chart["train"]], run_time=0.35)
            self.play(*[Create(s) for s in chart["bars"]], *[GrowFromCenter(d) for d in chart["dev"]],
                      run_time=0.8)
            self.play(*[FadeIn(g, shift=0.05 * RIGHT) for g in chart["gaps"]], FadeIn(chart["cap"]), run_time=0.5)

            # a regularizer: the label completes; the original paper in a small card (paraphrase, no quotes),
            # well above the chart so the two never read as a pair of headings
            b.wait_until("regularizer")
            reg = txt("→ regularization", size=SIZE_SMALL, color=XHAT, weight=MEDIUM)
            reg.next_to(lab, RIGHT, buff=0.14)
            align_baselines(lab, reg)
            pa = txt("original paper · Ioffe & Szegedy, 2015", size=SIZE_TINY, color=DIM)
            p1 = txt("a regularizing effect, in some cases", size=SIZE_SMALL, color=INK)
            p2 = txt("removing the need for dropout", size=SIZE_SMALL, color=INK)
            body = VGroup(pa, p1, p2).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            card = VGroup(panel(body, buff=0.2, radius=0.14), body)
            card.next_to(chart.all, UP, buff=0.6).align_to(chart["frame"][0], LEFT)
            self.play(FadeIn(reg, shift=0.08 * LEFT), FadeIn(card, shift=0.06 * UP),
                      *[g.animate.set_stroke(opacity=o) for g, o in zip(glow, (0.3, 0.16, 0.08, 1.0))],
                      run_time=0.6)
            self.play(*[g.animate.set_stroke(opacity=o) for g, o in zip(glow, (0.12, 0.06, 0.03, 0.9))],
                      run_time=0.4)

    def gap_chart(self):
        lo, hi, W = 1.93, 2.12, 3.0
        x0 = -W / 2 + 0.9

        def X(v):
            return x0 + (v - lo) / (hi - lo) * W

        title = txt("your model: final loss", size=SIZE_SMALL, color=DIM).move_to([x0 - 1.7, 1.0, 0],
                                                                                   aligned_edge=LEFT)
        rows = [("with BN", BN_TR, BN_DEV, 0.45), ("without BN", NO_TR, NO_DEV, -0.25)]
        frame, train, dev, bars, gaps = VGroup(title), VGroup(), VGroup(), VGroup(), VGroup()
        for name, tr, dv, y in rows:
            frame.add(txt(name, size=SIZE_SMALL, color=INK).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT))
            frame.add(Line([X(lo), y, 0], [X(hi), y, 0], color=GRID, stroke_width=1.5))
            train.add(Circle(radius=0.08, color=DIM, stroke_width=2.5).set_fill(BG, 1).move_to([X(tr), y, 0]))
            dev.add(Dot([X(dv), y, 0], radius=0.085, color=INK))
            bars.add(Line([X(tr), y, 0], [X(dv), y, 0], color=INK, stroke_width=5).set_stroke(opacity=0.45))
            gaps.add(txt(f"gap {dv - tr:.2f}", size=SIZE_SMALL, color=INK, weight=SEMIBOLD).next_to(
                [X(hi), y, 0], RIGHT, buff=0.15))
        ax_y = -0.75
        frame.add(Line([X(lo), ax_y, 0], [X(hi), ax_y, 0], color=AXIS, stroke_width=1.5))
        for v in (1.95, 2.00, 2.05, 2.10):
            frame.add(Line([X(v), ax_y - 0.05, 0], [X(v), ax_y + 0.05, 0], color=AXIS, stroke_width=1.5))
            frame.add(txt(f"{v:.2f}", size=SIZE_TINY, color=DIM).next_to([X(v), ax_y, 0], DOWN, buff=0.1))
        leg = VGroup(Circle(radius=0.07, color=DIM, stroke_width=2.5), txt("train", size=SIZE_TINY, color=DIM),
                     Dot(radius=0.075, color=INK), txt("dev", size=SIZE_TINY, color=DIM)).arrange(RIGHT, buff=0.1)
        leg[2].shift(RIGHT * 0.15)
        leg[3].shift(RIGHT * 0.15)
        leg.move_to([X(hi) + 1.25, 1.0, 0], aligned_edge=RIGHT)
        frame.add(leg)
        cap = txt("one run each", size=SIZE_TINY, color=DIM)
        cap.move_to([x0 - 1.7, ax_y - 0.62, 0], aligned_edge=LEFT)
        return _Chart(frame, train, dev, bars, gaps, cap)

    # ================================================================================== b05
    def b05(self):
        with self.beat("b05") as b:
            # stop the rig driver, then clear the stage
            self.driver.clear_updaters()
            self.remove(self.driver, *self.tr.values())
            self.fade_all(run_time=0.55)

            G = self.loss_graph()
            M = BatchMatrix(X_MAT, width=8.0, row_label=None, col_label=None)
            M.move_to([1.15, -1.95, 0])
            rlab, clab = matrix_labels(M)
            rbox = M.highlight_row(0, color=INK)
            self.play(FadeIn(G, shift=0.1 * DOWN), FadeIn(M, shift=0.1 * UP), FadeIn(rlab), FadeIn(clab),
                      run_time=0.9)
            loss_box = G.node("loss")[0]
            link = DashedLine(rbox.get_right() + LEFT * 0.0, loss_box.get_bottom(), color=INK, stroke_width=1.8,
                              dash_length=0.07).set_stroke(opacity=0.7)
            link.put_start_and_end_on(rbox.get_corner(UR) + LEFT * 0.35, loss_box.get_bottom() + DOWN * 0.04)
            one = txt("one example", size=SIZE_TINY, color=DIM).next_to(loss_box, UP, buff=0.12)
            self.play(Create(rbox), Create(link), FadeIn(one), run_time=0.6)

            # the gradient of one example's loss ...
            b.wait_until("gradient")
            self.play(loss_box.animate.set_stroke(GRAD, width=4), Flash(loss_box, color=GRAD, line_length=0.14,
                                                                          flash_radius=0.45), run_time=0.6)
            # ... flows back (uniform brightness, no formulas); the wave is done before the word 'mean'
            self.play(G.pulse(backward=True), run_time=max(2.5, b.at("mean") - b.elapsed - 0.12))
            # ... through the batch mean and variance: word-cued STAT hits on exactly those two nodes
            b.wait_until("mean")
            self.stat_hit(G, "mean", run_time=0.55)
            b.wait_until("variance")
            self.stat_hit(G, "var", run_time=0.5)

            # ... into all of its batchmates: 32 GRAD threads fan out to every row. Row 0 (the example
            # itself, which also has its direct x_i path) is the INK thread; the 31 batchmates are GRAD.
            b.wait_until("into")
            xb = G.node("x")[0].get_bottom()
            threads = VGroup()
            for i in range(31, -1, -1):                     # row 0 last, so its INK thread draws on top
                q = np.array([M.frame.get_left()[0] - 0.04, M.cell_center(i, 0)[1], 0])
                threads.add(CubicBezier(xb, xb + DOWN * 0.9, q + LEFT * 0.75, q))
            threads.set_stroke(GRAD, width=1.6, opacity=0.85)
            threads[-1].set_stroke(INK, width=2.6, opacity=1.0)
            dots = [Dot(radius=0.045, color=GRAD) for _ in range(31)] + [Dot(radius=0.05, color=INK)]
            overlays = VGroup(*[Rectangle(width=M.frame.width + 0.02, height=M.cell_size * M._k() + 0.01,
                                          stroke_width=0, fill_color=GRAD, fill_opacity=0).move_to(
                [M.frame.get_center()[0], M.cell_center(i, 0)[1], 0]) for i in range(32)])
            self.add(overlays)
            arrive = lambda a: smooth(float(np.clip((a - 0.6) / 0.4, 0, 1)))
            self.play(LaggedStart(*[Create(t) for t in reversed(threads)], lag_ratio=0.015),
                      LaggedStart(*[MoveAlongPath(d, t) for d, t in reversed(list(zip(dots, threads)))],
                                  lag_ratio=0.015),
                      overlays.animate(rate_func=arrive).set_fill(opacity=0.16), run_time=1.1)
            self.play(overlays.animate.set_fill(opacity=0.0), run_time=0.45)
            tag = schematic_tag(threads, "schematic", corner=DL)
            tag.next_to(threads, DOWN, buff=0.12).align_to(threads, LEFT)
            self.add(tag)
            self.b05_mobs = dict(G=G, M=M, threads=threads, overlays=overlays, rbox=rbox, tag=tag, link=link)

    def loss_graph(self):
        nodes = {
            "x": dict(label="x", pos=(-6.0, 0.0), color=ACT),
            "mean": dict(label=r"\mathrm{mean}", pos=(-4.3, 1.3), color=STAT, tag=r"\mu_{\mathcal{B}}"),
            "minus": dict(label="-", pos=(-2.6, 0.0)),
            "square": dict(label=r"(\cdot)^2", pos=(-1.0, 1.3)),
            "var": dict(label=r"\mathrm{var}", pos=(0.6, 1.3), color=STAT, tag=r"\sigma^{2}_{\mathcal{B}}"),
            "eps": dict(label=r"+\epsilon", pos=(2.1, 1.3)),
            "sqrt": dict(label=r"\sqrt{\cdot}", pos=(3.5, 1.3), color=STAT,
                         tag=r"\sqrt{\sigma^{2}_{\mathcal{B}}+\epsilon}"),       # exact, like b01 (eps kept)
            "divide": dict(label=r"\div", pos=(4.6, 0.0)),
            "xhat": dict(label=r"\hat{x}", pos=(6.1, 0.0), color=XHAT),
            "loss": dict(label=r"\mathrm{loss}", pos=(7.7, 0.0), color=INK),
        }
        edges = [("x", "mean"), ("x", "minus"), ("mean", "minus"), ("minus", "square"), ("square", "var"),
                 ("var", "eps"), ("eps", "sqrt"), ("sqrt", "divide"), ("minus", "divide"), ("divide", "xhat"),
                 ("xhat", "loss")]
        # chapter-local STAT tags (ComputeGraph's own tags would shrink below SIZE_TINY with the graph)
        tags = {k: nodes[k].pop("tag") for k in ("mean", "var", "sqrt")}
        G = ComputeGraph(nodes, edges).scale(0.8)
        G.stat_tags = {}
        for k, tex in tags.items():
            tag = math(tex, font_size=SIZE_LABEL, color=STAT).next_to(G.node(k)[0], UP, buff=0.1)
            G.node(k).add(tag)
            G.stat_tags[k] = tag
        G.move_to([0.5, 1.75, 0])
        return G

    def stat_hit(self, G, key, run_time=0.5):
        """Word-cued STAT emphasis on one graph node: expanding halo, thicker outline, tag pops."""
        box, tag = G.node(key)[0], G.stat_tags[key]
        halo = box.copy().set_fill(opacity=0).set_stroke(STAT, width=5, opacity=0.95)
        self.add(halo)
        self.play(halo.animate.scale(1.45).set_stroke(opacity=0),
                  box.animate(rate_func=there_and_back).set_stroke(width=5.5),
                  Indicate(tag, color=INK, scale_factor=1.3), run_time=run_time)
        self.remove(halo)

    # ================================================================================== b06
    def b06(self):
        # gap: the tilt holds through the last word; the fade to BG runs in the gap after it
        with self.beat("b06", gap=0.65) as b:
            d = self.b05_mobs
            G, M, threads, overlays = d["G"], d["M"], d["threads"], d["overlays"]
            # the threads tangle into a knot: examples coupled
            xb = G.node("x")[0].get_bottom()
            K = np.array([xb[0] + 0.15, -1.55, 0])
            rng = np.random.default_rng(8)
            knotted = VGroup()
            for i, t in enumerate(threads):
                q = t.get_end()
                r0 = 0.12 + 0.22 * rng.uniform()
                ph = rng.uniform(0, TAU)
                turns = 1.1 + 0.6 * rng.uniform()
                loop = [K + r0 * np.array([np.cos(ph + a), 0.8 * np.sin(ph + a), 0])
                        for a in np.linspace(0, turns * TAU, 9)]
                pts = [xb, xb + DOWN * 0.55 + RIGHT * 0.1 * np.sin(ph)] + loop + [q + LEFT * 0.45, q]
                knotted.add(VMobject().set_points_smoothly(pts))
            knotted.set_stroke(GRAD, width=1.6, opacity=0.85)
            knotted[-1].set_stroke(INK, width=2.6, opacity=1.0)          # row 0 stays the INK thread
            klab = VGroup(txt("examples", size=SIZE_SMALL, color=INK, weight=MEDIUM),
                          txt("coupled", size=SIZE_SMALL, color=INK, weight=MEDIUM)).arrange(
                DOWN, aligned_edge=RIGHT, buff=0.08)
            klab.next_to(K, LEFT, buff=0.62)
            self.play(Transform(threads, knotted), run_time=1.6)           # the knot is schematic too: tag stays
            self.play(FadeIn(klab, shift=0.08 * UP), run_time=0.5)
            b.wait_until("bugs")
            self.play(threads.animate.set_stroke(DANGER), run_time=0.35)
            home = [ManimColor(GRAD)] * (len(threads) - 1) + [ManimColor(INK)]

            def back(m, a):
                for t, c in zip(m, home):
                    t.set_stroke(interpolate_color(ManimColor(DANGER), c, a))

            self.play(UpdateFromAlphaFunc(threads, back), overlays.animate.set_fill(opacity=0), run_time=0.45)

            # teaser: a different normalizer (ch13). The STAT column highlight (BN: one feature across the batch)
            # only tilts ~13 degrees toward horizontal and holds there: a hint, not the reveal (ch13 b02 owns the
            # full quarter turn onto a row). The row-0 box and its dashed loss link leave first (no double outline).
            b.wait_until("one reason")
            self.play(M.focus_column(HERO_COL, others=0.35), FadeOut(d["rbox"]), FadeOut(d["link"]), run_time=0.5)
            box = M.focus_box
            M.remove(box)
            self.add(box)
            M.focus_box = None
            tilt = -13 * DEGREES
            c = box.get_center()
            top_pt = c + 0.5 * box.height * np.array([-np.sin(tilt), np.cos(tilt), 0.0])
            ch13 = txt("ch 13", size=SIZE_TINY, color=DIM).next_to(top_pt, UR, buff=0.1)
            self.play(Rotate(box, tilt, about_point=c), run_time=1.1)
            self.play(FadeIn(ch13, shift=0.05 * LEFT), run_time=0.4)
            # hold the tilt through 'different normalizer', then fade everything to BG (beat gap covers it)
            self.wait(max(0.0, b.at("normalizer", end=True) - b.elapsed - 0.1))
            self.play(*[FadeOut(m) for m in list(self.mobjects)], run_time=0.7)


class _Chart(dict):
    """dict of the gap chart's parts with a whole-group move_to."""

    def __init__(self, frame, train, dev, bars, gaps, cap):
        super().__init__(frame=frame, train=train, dev=dev, bars=bars, gaps=gaps, cap=cap)
        self.all = VGroup(frame, train, dev, bars, gaps, cap)

    def move_to(self, pt):
        self.all.move_to(pt)
        return self
