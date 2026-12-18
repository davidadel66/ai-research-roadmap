"""Chapter 13: Beyond BatchNorm.

b01  The ch5 batch matrix returns large and centred (bn_mechanics.json .x, 32 x 100, BN layer 1 input
     of the trained model) with an i/j legend and a STAT bar over column 28: batch norm, per feature,
     across the batch. On 'other' the bar leans towards the rows (tease).
b02  Still on the large matrix: the bar sweeps a few columns (real column stats in fixed-width slots),
     then rotates 90 degrees about the matrix centre (clipped to the matrix) and slides to row 0
     ('..s -> h'): layer norm. On 'takes them across each row' the matrix glides to the top-left
     corner while row statistics are gathered and the mu_i / sigma_i^2 definitions are written. On 'one
     example' row 0's 100 values drop onto a DotPlot; mean marker, sigma bracket, shift and squeeze
     (mean -0.29, std 1.90, numpy) play with the LN formula. On 'In a transformer' the token tag
     appears and a wave runs down all 32 rows (real per-row layer norm of the same matrix).
b03  Each example on its own; each panel arrives just before its cue: no batchmates (other rows dim,
     caption on the matrix), no jitter (jitter.json trace flattens, its eval-mode reference fades,
     tagged as an illustration), no running statistics (buffers drawer empties), train = eval (the
     ch9 TrainEvalSwitch, fed mu_j / sigma_j, is dimmed and crossed out, never flipped, then becomes
     'train = eval').
b04  RMSNorm on the same row: the mean marker fades, '- mu_i' dissolves (also dimmed inside sigma_i^2,
     the numerator x_i re-centres), '+ beta' dissolves, the formula becomes RMSNorm (with the
     'RMS ~ std' note) and the cloud only scales about zero (RMS 1.92, computed here); the output
     mean (-0.15, not 0) is read off under the zero pin.
b05  Their bet (re-scaling, not re-centering: the word is struck, 'x - mu' only dimmed) and the
     paper's speed claim, built centred; it slides left
     as a pre-norm transformer block glyph with RMSNorm arrives (Llama-style; David's Month 1
     transformer, CS336 A1).
b06  Three cards: BN / LN / RMSNorm formulas aligned on '=', each with an 8 x 12 thumbnail
     (norm_axes.json) that normalizes along its own axis; BN and LN bars carry a mean tick, RMSNorm's
     does not, and on 'skips' a ghosted '- mu_i' is struck out of the RMSNorm numerator. Fade to BG.

Sqrt denominators go through tidy_sqrt_fracs (mathtext's sqrt overbar sits too close to the fraction
bar). Render (from VD):
  uv run manim render -qm --media_dir media/ch13 chapters/ch13_beyond_batchnorm.py Ch13BeyondBatchnorm
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

# =================================================================================
# Real data (VD/precomputed)
# =================================================================================
MECH = load_precomputed("bn_mechanics")
NA = load_precomputed("norm_axes")
JIT = load_precomputed("jitter")

X = np.array(MECH["x"], float)                  # (32, 100) Linear(30->100) output = BN layer 1 input
B, N = X.shape
EPS = float(MECH["eps"])                        # 1e-5
J = int(MECH["highlight"]["col"])               # hero neuron 28
COL_MU = np.array(MECH["mean"], float)          # per-column batch mean
COL_SD = np.array(MECH["std"], float)           # per-column sqrt(biased var + eps)
CTX, TGT = MECH["contexts"], MECH["targets"]
assert J == 28 and CTX[0] == "..s" and TGT[0] == "h"

ROW0 = X[0]                                     # row 0: one example, all 100 features
R_MU = float(ROW0.mean())                       # -0.288
R_SD = float(np.sqrt(ROW0.var() + EPS))         # 1.901 (biased variance, like F.layer_norm)
R_RMS = float(np.sqrt((ROW0 ** 2).mean() + EPS))  # 1.923
assert abs(R_MU + 0.288) < 1e-3 and abs(R_SD - 1.901) < 1e-3 and abs(R_RMS - 1.923) < 1e-3
X_LN = (X - X.mean(1, keepdims=True)) / np.sqrt(X.var(1, keepdims=True) + EPS)   # layer norm, every row
ROW0_LN = X_LN[0]
ROW0_RMS = ROW0 / R_RMS
RMS_OUT_MEAN = float(ROW0_RMS.mean())           # -0.15: RMSNorm does not re-centre
VMAX = 4.0                                      # matrix colour scale (as in ch5)

JP = np.array(JIT["p_true_train_mode"], float)  # p('l' | 'abe') in 50 different batches
JP_EVAL = float(JIT["p_true_eval"])             # 0.691
assert JIT["example"]["context"] == "abe" and JIT["example"]["target"] == "l"

NX = np.array(NA["x"], float)                   # (8, 12) close-up (= bn_mechanics.sub.x)
N_BN = np.array(NA["batchnorm"]["out"], float)
N_LN = np.array(NA["layernorm"]["out"], float)
N_RMS = np.array(NA["rmsnorm"]["out"], float)
HPOS = int(MECH["sub"]["highlight_pos"])        # column 28 sits at position 3 of the close-up
assert NA["cols"][HPOS] == J

# =================================================================================
# Layout
# =================================================================================
BIG_W, BIG_L, BIG_T = 10.0, -5.0, 1.9          # b01-b02 matrix (until 'takes them'): frame width, left, top
SB_W, SB_L, SB_T = 6.4, -6.3, 2.95              # stage B (b02 'takes them' - b04): matrix thumbnail
EQ_CX = 3.65                                    # centre x of the equations, top right
LINE_Y = -2.3                                   # DotPlot axis
LAB_Y, RD_Y = 0.6, 0.12                         # stage-B label line and readout line under the matrix
# (the large matrix uses the same lines, translated with the matrix's lower-left corner: Ch13.OFF)

# math colours (storyboard roles); subscripted keys colour the whole symbol (mathtext parses
# sigma_i^{2} as sigma, 2, i, so it needs its own key)
LN_COLORS = {r"x_{ij}": ACT, r"x_i": ACT, r"x": ACT, r"\mu_i": STAT, r"\mu": STAT, r"\sigma_i^{2}": STAT,
             r"\sigma": STAT, r"\gamma": GAMMA, r"\beta": BETA, r"\epsilon": MUTED}

# one notation for the whole chapter: row i, feature j (matches the mu_i / sigma_i / RMS_i readouts
# and the b06 cards)
E_MU = r"\mu_i = \dfrac{1}{H}\sum_{j=1}^{H} x_{ij}"
# storyboard variance with plain parentheses (mathtext shrinks \left( \right) here, as in ch5)
E_VAR = r"\sigma_i^{2} = \dfrac{1}{H}\sum_{j=1}^{H} (x_{ij} - \mu_i)^{2}"
E_LN = r"\mathrm{LN}(x_i) = \gamma\,\dfrac{x_i - \mu_i}{\sqrt{\sigma_i^{2} + \epsilon}} + \beta"
E_RMS = r"\mathrm{RMS}(x_i) = \sqrt{\dfrac{1}{H}\sum_{j=1}^{H} x_{ij}^{2} + \epsilon}"
E_RMSN = r"\mathrm{RMSNorm}(x_i) = \gamma\,\dfrac{x_i}{\mathrm{RMS}(x_i)}"
E_BN6 = r"\mathrm{BN}:\ y_{ij} = \gamma_j\,\dfrac{x_{ij} - \mu_j}{\sqrt{\sigma_j^{2} + \epsilon}} + \beta_j"
E_LN6 = r"\mathrm{LN}:\ y_{ij} = \gamma_j\,\dfrac{x_{ij} - \mu_i}{\sqrt{\sigma_i^{2} + \epsilon}} + \beta_j"
E_RMS6 = r"\mathrm{RMSNorm}:\ y_{ij} = \gamma_j\,\dfrac{x_{ij}}{\sqrt{\dfrac{1}{H}\sum_{k} x_{ik}^{2} + \epsilon}}"


# =================================================================================
# Small chapter-local helpers (common.py is read-only for chapters)
# =================================================================================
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


def fade_comp(owner, part, a0: float, a1: float, **kw):
    """Fade a part of a component in place (no re-parenting)."""
    def upd(m, a):
        set_alpha(part, a0 + (a1 - a0) * a)
    kw.setdefault("rate_func", smooth)
    return ComponentAnimation(owner, upd, **kw)


def sstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def chip(parts, color, fill=0.12, buff_x=0.2, buff_y=0.12, stroke=1.6):
    """Rounded chip around a row of mobjects (text and math mixed)."""
    row = VGroup(*parts).arrange(RIGHT, buff=0.14) if len(parts) > 1 else VGroup(*parts)
    h = max(row.height, 0.28) + 2 * buff_y
    r = RoundedRectangle(width=row.width + 2 * buff_x, height=h, corner_radius=min(0.16, h / 2),
                         fill_color=color, fill_opacity=fill, stroke_color=color, stroke_width=stroke)
    r.move_to(row)
    return VGroup(r, row)


def cite(text):
    """Small citation chip: DIM text on a PANEL card (no logos)."""
    t = txt(text, size=SIZE_TINY, color=DIM)
    r = RoundedRectangle(width=t.width + 0.32, height=t.height + 0.2, corner_radius=0.1, fill_color=PANEL,
                         fill_opacity=1, stroke_color=GRID, stroke_width=1.5).move_to(t)
    return VGroup(r, t)


def label_line(head, rest, head_color=INK):
    """'layer norm: per example, across its features' with the name in SEMIBOLD."""
    a = txt(head, size=SIZE_SMALL, color=head_color, weight=SEMIBOLD)
    b = txt(rest, size=SIZE_SMALL, color=DIM)
    b.next_to(a, RIGHT, buff=0.12)
    align_baselines(a, b)
    return VGroup(a, b)


def pulse_parts(owner, parts, color=None, scale=1.35, about="center", **kw):
    """Scale (and optionally tint) some glyphs of `owner` there-and-back, in place.
    about='left' grows each part rightwards from its left edge (keeps clear of what is on its left)."""
    mobs = [s for p in parts for s in p.family_members_with_points()]
    orig = [s.points.copy() for s in mobs]
    cols = [s.get_fill_color() for s in mobs]
    ctrs = [p.get_left() if about == "left" else p.get_center() for p in parts]
    owners = [ctrs[k] for k, p in enumerate(parts) for _ in p.family_members_with_points()]

    def upd(m, a):
        e = there_and_back(a)
        s_ = 1 + (scale - 1) * e
        for s, p0, c, c0 in zip(mobs, orig, owners, cols):
            s.set_points((p0 - c) * s_ + c)
            if color is not None:
                s.set_fill(interpolate_color(c0, ManimColor(color), e), family=False)

    def done(m):
        for s, p0, c0 in zip(mobs, orig, cols):
            s.set_points(p0)
            s.set_fill(c0, family=False)

    kw.setdefault("rate_func", linear)
    return ComponentAnimation(owner, upd, on_finish=done, **kw)


_RADICALS = {f"Cmex10:{c}" for c in range(112, 117)}   # cmex10 radical signs (all sizes)


def tidy_sqrt_fracs(m, gap_em=0.36, pad_em=0.1, tail_em=0.06):
    r"""Fix mathtext's \dfrac{..}{\sqrt{..}} layout in place (chapter-local; common.py is read-only).

    mathtext puts the sqrt overbar ~0.1 units under the fraction bar (two parallel rules that read
    as '=') and picks a radical one size too tall, so the radicand floats under its overbar. For every
    radical that is a fraction denominator: shrink the radical sign (about its foot) and pull its
    overbar down to pad_em above the radicand, trim the overbar to the radicand, then move the whole
    denominator so the overbar sits gap_em below the fraction bar (TeX's 3-rule minimum reads as a
    double rule with mathtext's thicker rules at 720p). Submobject order is unchanged, so
    part_indices / get_part / TransformMatchingGlyphs still work; the baseline is preserved."""
    em = m.em
    base = m.baseline
    subs, keys = list(m.submobjects), list(m.keys)

    def bx(s):
        return s.get_left()[0], s.get_right()[0], s.get_bottom()[1], s.get_top()[1]

    rects = [i for i, k in enumerate(keys) if k == "rect"]
    tol = 0.08 * em
    for ri, k in enumerate(keys):
        if k not in _RADICALS:
            continue
        rad = subs[ri]
        rl, rr, rb, rt = bx(rad)
        obs = [i for i in rects if abs(bx(subs[i])[0] - rr) < tol and abs(bx(subs[i])[2] - rt) < tol]
        if not obs:
            continue
        ob = subs[obs[0]]
        ol, orr, ob_b, ob_t = bx(ob)
        fracs = [i for i in rects if i != obs[0] and bx(subs[i])[2] > ob_t - 1e-4
                 and bx(subs[i])[0] <= rl + 1e-3 and bx(subs[i])[1] >= orr - 1e-3]
        if not fracs:
            continue                                   # a bare sqrt: leave it alone
        fb = subs[min(fracs, key=lambda i: bx(subs[i])[2])]
        fl, fr, f_b, f_t = bx(fb)
        inside = [j for j, s in enumerate(subs) if j not in (ri, obs[0])
                  and ol - 1e-3 < s.get_center()[0] < orr + 1e-3 and bx(s)[3] <= ob_b + 1e-3 and bx(s)[2] >= rb - tol]
        if not inside:
            continue
        top_in = max(bx(subs[j])[3] for j in inside)
        right_in = max(bx(subs[j])[1] for j in inside)
        d = ob_b - (top_in + pad_em * em)
        if d > 0:                                      # radical one size too tall: squash it to fit
            rad.stretch((rt - rb - d) / (rt - rb), 1, about_edge=DOWN)
            ob.shift(DOWN * d)
        new_r = right_in + tail_em * em
        if new_r < orr:
            ob.stretch((new_r - ol) / (orr - ol), 0, about_edge=LEFT)
        den = [s for j, s in enumerate(subs) if s is not fb and fl - 1e-3 < s.get_center()[0] < fr + 1e-3
               and bx(s)[3] < f_b + 1e-4]
        dy = (f_b - gap_em * em) - ob.get_top()[1]
        for s in den:
            s.shift(UP * dy)
    m._depth_frac = (base - m.get_bottom()[1]) / max(m.height, 1e-9)
    return m


def legend(size, i_len, j_len):
    """i/j legend: 'j: feature (column)' with a right arrow, 'i: example (row)' rotated with a down arrow."""
    jm = math("j", font_size=size * 1.15, color=INK)
    jt = txt(": feature (column)", size=size, color=INK)
    jt.next_to(jm, RIGHT, buff=0.04)
    align_baselines(jm, jt)
    ja = Arrow(ORIGIN, RIGHT * j_len, buff=0, color=INK, stroke_width=2.5, tip_length=0.13,
               max_tip_length_to_length_ratio=0.3)
    jrow = VGroup(jm, jt)
    ja.next_to(jrow, RIGHT, buff=0.15).align_to(jrow, DOWN).shift(UP * 0.04)
    jg = VGroup(jrow, ja)
    im = math("i", font_size=size * 1.15, color=INK)
    it = txt(": example (row)", size=size, color=INK)
    it.next_to(im, RIGHT, buff=0.04)
    align_baselines(im, it)
    irow = VGroup(im, it).rotate(-PI / 2)
    ia = Arrow(ORIGIN, DOWN * i_len, buff=0, color=INK, stroke_width=2.5, tip_length=0.13,
               max_tip_length_to_length_ratio=0.3)
    ia.next_to(irow, DOWN, buff=0.15)
    ig = VGroup(irow, ia)
    return jg, ig


def place_legend(M, jg, ig):
    F = M.frame
    jg.next_to(F, UP, buff=0.16).align_to(F, LEFT)
    ig.next_to(F, LEFT, buff=0.16).align_to(F, UP)
    return VGroup(jg, ig)


# ---------------------------------------------------------------------------------
# The statistics-axis bar: a STAT outline over one column (theta=0) or one row (theta=1)
# ---------------------------------------------------------------------------------
class AxisBar(VMobject):
    """STAT rounded outline tied to a BatchMatrix. State: c (column index, float), r (row index),
    theta (0 = vertical over column c, 1 = horizontal over row r; in between it rotates about the
    interpolated centre), tilt (extra radians), op (opacity). Follows the matrix every frame."""

    def __init__(self, M, c=0.0, r=0.0, theta=0.0, margin=0.035, width=3.0, color=STAT):
        super().__init__()
        self.M, self.c, self.r, self.theta, self.tilt, self.op = M, c, r, theta, 0.0, 1.0
        self.margin, self.w, self.col = margin, width, color
        self.refresh()
        self.add_updater(lambda m: m.refresh())

    def geometry(self):
        """Centre, length, thickness, angle. The bar is the chord of the matrix frame through the
        interpolated centre at the current angle (+ margin), so mid-rotation it never overhangs."""
        M = self.M
        k = M._k()
        p, cs, mg = M.pitch * k, M.cell_size * k, self.margin
        c00, F = M.cell_center(0, 0), M.frame
        col_c = np.array([c00[0] + self.c * p, F.get_center()[1], 0])
        row_c = np.array([F.get_center()[0], c00[1] - self.r * p, 0])
        th = self.theta
        ctr = col_c + (row_c - col_c) * th
        ang = PI / 2 * (1 - th) + self.tilt
        d = np.array([np.cos(ang), np.sin(ang), 0.0])
        lo, hi = -1e9, 1e9
        for ax, (a, b) in enumerate([(F.get_left()[0], F.get_right()[0]), (F.get_bottom()[1], F.get_top()[1])]):
            if abs(d[ax]) < 1e-9:
                continue
            t1, t2 = (a - ctr[ax]) / d[ax], (b - ctr[ax]) / d[ax]
            lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
        ctr = ctr + d * 0.5 * (lo + hi)
        L = (hi - lo) + 2 * mg
        return ctr, L, cs + 2 * mg, ang

    def ends(self, inset=0.06):
        ctr, L, T, ang = self.geometry()
        d = np.array([np.cos(ang), np.sin(ang), 0])
        return ctr + d * (L / 2 - inset), ctr - d * (L / 2 - inset)   # (top or right end, other end)

    def refresh(self):
        ctr, L, T, ang = self.geometry()
        rr = RoundedRectangle(width=L, height=T, corner_radius=min(0.05, T * 0.45))
        rr.rotate(ang).move_to(ctr)
        self.set_points(rr.points)
        self.set_stroke(self.col, width=self.w, opacity=self.op)
        self.set_fill(opacity=0)
        return self


def flow(bar, n=8, color=STAT, reverse=False, radius=0.045, life=0.35, **kw):
    """Little STAT dots running along the bar (statistics being gathered). Removed afterwards."""
    dots = VGroup(*[Dot(radius=radius, color=color, fill_opacity=0) for _ in range(n)])

    def upd(g, a):
        p_a, p_b = bar.ends()
        if not reverse:   # vertical: top -> bottom; horizontal: left -> right
            if abs(p_a[1] - p_b[1]) < abs(p_a[0] - p_b[0]):
                p_a, p_b = (p_b, p_a) if p_a[0] > p_b[0] else (p_a, p_b)
            else:
                p_a, p_b = (p_a, p_b) if p_a[1] > p_b[1] else (p_b, p_a)
        for k, d in enumerate(g):
            s0 = (1 - life) * k / max(n - 1, 1)
            t = (a - s0) / life
            if t <= 0 or t >= 1:
                d.set_fill(opacity=0)
                continue
            d.move_to(p_a + (p_b - p_a) * smooth(t))
            d.set_fill(opacity=min(1.0, t / 0.15, (1 - t) / 0.15))

    kw.setdefault("rate_func", linear)
    return UpdateFromAlphaFunc(dots, upd, remover=True, **kw)


def row_wave(M, target, lag=0.07, sweep=True, **kw):
    """Top-to-bottom wave: every row of M recolours to `target` (one row after another);
    a thin STAT outline rides the wave front."""
    v0, v1 = M.values.copy(), np.asarray(target, float)
    Bn = M.B
    d = 1.0 / (1 + (Bn - 1) * lag)
    box = Rectangle(width=0.1, height=0.1, stroke_color=STAT, stroke_width=2.5, fill_opacity=0)
    box.set_stroke(opacity=0)
    temps = [box] if sweep else []

    def update(m, a):
        ai = sstep((a - np.arange(Bn) * lag * d) / d)
        M._paint(v0 + (v1 - v0) * ai[:, None])
        if sweep:
            k = M._k()
            c = float(np.clip((a - 0.5 * d) / (lag * d), 0, Bn - 1))
            F = M.frame
            y = M.cell_center(0, 0)[1] - c * M.pitch * k
            box.stretch_to_fit_width(F.width + 0.07).stretch_to_fit_height(M.cell_size * k + 0.05)
            box.move_to([F.get_center()[0], y, 0])
            box.set_stroke(opacity=min(1.0, a / 0.05, (1 - a) / 0.08) if 0 < a < 1 else 0.0)

    M.values = v1.copy()
    kw.setdefault("rate_func", linear)
    return ComponentAnimation(M, update, temps=temps, **kw)


def drop_row(dp, M, row, lag=0.55, **kw):
    """The cells of one matrix row lift off and fall onto the DotPlot (left to right)."""
    p1 = dp.positions(dp.values)
    p0 = np.array([M.cell_center(row, j) for j in range(M.N)])
    c0 = [ManimColor(value_color(v, M.vmax)) for v in M.values[row]]
    w0, w1 = M.cell_size * M._k(), 2 * dp.r * dp._k()
    n = len(dp.dots)
    act = ManimColor(ACT)

    def upd(m, a):
        for k, d in enumerate(dp.dots):
            t = float(np.clip((a - lag * k / max(n - 1, 1)) / (1 - lag), 0, 1))
            q = smooth(t)
            pos = p0[k] + (p1[k] - p0[k]) * q + UP * 0.35 * np.sin(PI * q) * (1 - q)
            d.set(width=w0 + (w1 - w0) * q)
            d.move_to(pos)
            d.set_fill(interpolate_color(c0[k], act, min(1.0, 1.6 * q)), opacity=1.0 if t > 0 else 0.0)

    kw.setdefault("rate_func", linear)
    return ComponentAnimation(dp, upd, **kw)


def tint_dots(dp, color, **kw):
    c0 = [d.get_fill_color() for d in dp.dots]

    def upd(m, a):
        for d, c in zip(dp.dots, c0):
            d.set_fill(interpolate_color(c, ManimColor(color), a))

    kw.setdefault("rate_func", smooth)
    return ComponentAnimation(dp, upd, **kw)


def dp_normalize(dp, stats=0.25, shift_end=0.57, tint=XHAT, **kw):
    """One choreography on a dropped row (no Succession of in-place animations on the same plot):
    [0, stats] mean marker + sigma bracket fade in; [stats, shift_end] shift to zero (x - mu);
    [shift_end, 1] squeeze (/ sigma) while the dots tint to `tint`."""
    v0 = dp.values.copy()
    v1 = v0 - v0.mean()
    v2 = v1 / np.sqrt(v1.var() + EPS)
    p0, p1, p2 = dp.positions(v0), dp.positions(v1), dp.positions(v2)
    c0 = [d.get_fill_color() for d in dp.dots]
    deco = VGroup(dp.mean_marker, dp.sigma_bracket)
    tc = ManimColor(tint)
    dp.values = v2

    def upd(m, a):
        set_alpha(deco, min(1.0, a / stats))
        qt = 0.0
        if a <= stats:
            vals, pos = v0, p0
        elif a <= shift_end:
            q = smooth((a - stats) / (shift_end - stats))
            vals, pos = v0 + (v1 - v0) * q, p0 + (p1 - p0) * q
        else:
            q = smooth((a - shift_end) / (1 - shift_end))
            vals, pos = v1 + (v2 - v1) * q, p1 + (p2 - p1) * q
            qt = q
        for d, p, c in zip(dp.dots, pos, c0):
            d.move_to(p)
            d.set_fill(interpolate_color(c, tc, qt))
        dp._decorate(vals, pos)

    kw.setdefault("rate_func", linear)
    return ComponentAnimation(dp, upd, **kw)


def move_part(owner, part, vec, **kw):
    """Shift a part of a component in place (incremental, so other in-place edits are kept)."""
    st = {"prev": 0.0}
    vec = np.asarray(vec, float)

    def upd(m, a):
        part.shift(vec * (a - st["prev"]))
        st["prev"] = a

    kw.setdefault("rate_func", smooth)
    return ComponentAnimation(owner, upd, **kw)


def slot_readout(label, color=STAT, widest=-8.88):
    """Readout whose number is right-aligned in a fixed slot sized for `widest`: arrange it with
    the others, then set_value(). Live values never reflow the row."""
    r = Readout(label, widest, color=color)
    r.number.align = "right"
    return r


def build_dotplot(values):
    dp = DotPlot(values, x_range=(-5, 5), width=11.4, dot_r=0.065, ticks=[-4, -3, -2, -1, 0, 1, 2, 3, 4])
    dp.shift(np.array([0, LINE_Y, 0]) - dp.line.get_center())
    # tick labels at even values only, and none at 0 (the mean marker sits there after the shift)
    for t, lab in zip([-4, -3, -2, -1, 0, 1, 2, 3, 4], dp.tick_labels):
        if t % 2 or t == 0:
            lab.set_opacity(0)
    axis_name = txt("value", size=SIZE_TINY, color=DIM).next_to(dp.line, RIGHT, buff=0.2)
    dp.add(axis_name)
    dp.axis_parts = VGroup(dp.line, dp.tick_marks, dp.tick_labels, axis_name)
    set_alpha(dp.axis_parts, 0)
    set_alpha(dp.mean_marker, 0)
    set_alpha(dp.sigma_bracket, 0)
    for d in dp.dots:
        d.set_fill(opacity=0)
    return dp


# ---------------------------------------------------------------------------------
# Jitter trace (ch8/ch9 motif, chapter-local): one live strip, one point per batch
# ---------------------------------------------------------------------------------
class Trace(VGroup):
    def __init__(self, vals, ev, width=3.9, height=1.15, lo=0.3, hi=0.88, window=24, rate=5.0, color=INK):
        super().__init__()
        self.vals, self.ev, self.lo, self.hi = list(vals), ev, lo, hi
        self.W, self.H, self.window, self.rate = width, height, window, rate
        self.amp, self.phase, self.k = 1.0, 0.0, window
        self.fr = Rectangle(width=width, height=height, stroke_width=0, fill_opacity=0)
        self.base = Line(self.fr.get_corner(DL), self.fr.get_corner(DR), color=FAINT, stroke_width=1.5)
        y_ev = self._y(ev)
        self.ref = DashedLine([self.fr.get_left()[0], y_ev, 0], [self.fr.get_right()[0], y_ev, 0], color=RUN,
                              stroke_width=2, dash_length=0.08)
        self.line = VMobject(stroke_color=color, stroke_width=2.5)
        self.dots = VGroup(*[Dot(radius=0.032, color=color) for _ in range(window + 1)])
        self.head = Dot(radius=0.06, color=color)
        self.hist = list(self.vals[:window])
        self.add(self.fr, self.base, self.ref, self.line, self.dots, self.head)
        self.redraw()
        self.add_updater(lambda m, dt: m.tick(dt))

    def _y(self, v):
        return self.fr.get_bottom()[1] + (np.clip(v, self.lo, self.hi) - self.lo) / (self.hi - self.lo) * self.H

    def tick(self, dt):
        self.phase += dt * self.rate
        while self.phase >= 1.0:
            self.phase -= 1.0
            self.hist.append(self.vals[self.k % len(self.vals)])
            self.hist = self.hist[-(self.window + 1):]
            self.k += 1
        self.redraw()

    def redraw(self):
        dx = self.W / (self.window - 1)
        xl, xr = self.fr.get_left()[0], self.fr.get_right()[0]
        n = len(self.hist)
        xs = np.array([xr - (n - 1 - i + self.phase) * dx for i in range(n)])
        ys = np.array([self._y(self.ev + self.amp * (v - self.ev)) for v in self.hist])
        pts = [np.array([x, y, 0]) for x, y in zip(xs, ys)]
        keep = [i for i in range(n) if xs[i] >= xl]
        if keep and keep[0] > 0:
            i = keep[0]
            f = (xl - xs[i - 1]) / (xs[i] - xs[i - 1])
            poly = [pts[i - 1] + f * (pts[i] - pts[i - 1])] + [pts[j] for j in keep]
        else:
            poly = [pts[j] for j in keep]
        if len(poly) < 2:
            poly = [poly[0], poly[0] + 1e-3 * RIGHT]
        self.line.set_points_as_corners(poly)
        for j, d in enumerate(self.dots):
            if j < n and xs[j] >= xl:
                d.move_to(pts[j]).set_fill(opacity=min(1.0, (xs[j] - xl) / (2 * dx)))
            else:
                d.set_fill(opacity=0)
        self.head.move_to(pts[-1])


def thumb(values, cell=0.15):
    M = BatchMatrix(values, cell=cell, vmax=2.6, row_label=None, col_label=None, radius=0.025)
    return M


def thumb_wave_cols(M, target, lag=0.3, **kw):
    v0, v1 = M.values.copy(), np.asarray(target, float)
    Nn = M.N
    d = 1.0 / (1 + (Nn - 1) * lag)

    def update(m, a):
        aj = sstep((a - np.arange(Nn) * lag * d) / d)
        M._paint(v0 + (v1 - v0) * aj[None, :])

    M.values = v1.copy()
    kw.setdefault("rate_func", linear)
    return ComponentAnimation(M, update, **kw)


def thumb_wave_rows(M, target, lag=0.3, **kw):
    v0, v1 = M.values.copy(), np.asarray(target, float)
    Bn = M.B
    d = 1.0 / (1 + (Bn - 1) * lag)

    def update(m, a):
        ai = sstep((a - np.arange(Bn) * lag * d) / d)
        M._paint(v0 + (v1 - v0) * ai[:, None])

    M.values = v1.copy()
    kw.setdefault("rate_func", linear)
    return ComponentAnimation(M, update, **kw)


def fin(*mobs, **kw):
    return [FadeIn(m, **kw) for m in mobs]


def fout(*mobs, **kw):
    return [FadeOut(m, **kw) for m in mobs]


# =================================================================================
# The scene
# =================================================================================
class Ch13BeyondBatchnorm(NarratedScene):
    chapter = "ch13"

    def drive(self, fn, **kw):
        """Play fn(alpha) on the driver: a point-less mobject kept at the bottom of the scene
        list, so every mobject counts as moving and in-place changes are redrawn each frame."""
        kw.setdefault("rate_func", smooth)
        return UpdateFromAlphaFunc(self.driver, lambda m, a: fn(a), **kw)

    def construct(self):
        self.driver = VMobject()
        self.add(self.driver)
        self.title_card(hold=0.5)
        self.b01()
        self.b02()
        self.b03()
        self.b04()
        self.b05()
        self.b06()

    # ------------------------------------------------------------------------- b01
    def b01(self):
        M = BatchMatrix(X, width=BIG_W, vmax=VMAX, row_label=None, col_label=None)
        M.shift(np.array([BIG_L, BIG_T, 0]) - M.frame.get_corner(UL))
        M._alpha = np.zeros((B, N))
        M._paint(M.values)
        self.M = M
        jg, ig = legend(SIZE_SMALL, 1.0, 0.8)
        leg_big = place_legend(M, jg, ig)
        dims = txt("32 × 100", size=SIZE_TINY, color=MUTED).next_to(M.frame, DOWN, buff=0.18).align_to(M.frame, RIGHT)
        bar = AxisBar(M, c=J)
        bar.op = 0.0
        bar.refresh()
        self.bar = bar
        # stage-B frame (where the matrix glides on 'takes them across each row', in b02) and the
        # translation that carries the label / readout lines from stage B to under the large matrix
        Ft = Rectangle(width=SB_W, height=SB_W * M.frame.height / M.frame.width)
        Ft.move_to([SB_L, SB_T, 0], aligned_edge=UL)
        self.Ft = Ft
        self.OFF = M.frame.get_corner(DL) - Ft.get_corner(DL)
        lab_bn = label_line("batch norm:", "per feature, across the batch")
        lab_bn.move_to([0, LAB_Y, 0]).align_to(Ft, LEFT).shift(self.OFF)
        self.lab_bn, self.dims = lab_bn, dims
        self.leg_big = (jg, ig)
        # compact legend for stage B (after the glide)
        jg2, ig2 = legend(SIZE_TINY, 0.55, 0.42)
        jg2.next_to(Ft, UP, buff=0.12).align_to(Ft, RIGHT)
        ig2.next_to(Ft, LEFT, buff=0.1).align_to(Ft, UP)
        self.leg_jg, self.leg_ig = jg2, ig2
        ghost = DashedVMobject(Rectangle(width=1, height=1), num_dashes=60, dashed_ratio=0.55)

        with self.beat("b01", min_dur=7.0) as b:
            ii = np.arange(B)[:, None] / (B - 1)
            jj = np.arange(N)[None, :] / (N - 1)
            start = 0.75 * ii + 0.15 * jj

            def reveal(m, a):
                m._alpha = np.clip((a - start) / 0.1, 0, 1)
                m._paint(m.values)

            self.add(M, bar)
            self.play(ComponentAnimation(M, reveal, run_time=1.3, rate_func=linear),
                      Succession(Wait(0.4), AnimationGroup(FadeIn(jg, shift=0.1 * RIGHT), FadeIn(ig, shift=0.1 * DOWN),
                                                           FadeIn(dims), run_time=0.8)))
            # 'strings attached': the bar locks onto neuron 28
            self.play(self.drive(lambda a: setattr(bar, "op", a), run_time=0.6),
                      FadeIn(lab_bn, shift=0.1 * UP, run_time=0.6))
            b.wait_until("depends")
            self.play(flow(bar, n=9, run_time=1.3))
            # the matrix stays large and centred: the column sweep, the rotation and the slide in b02
            # all play on it; it only glides to the corner when the equations need the space
            b.wait_until("other")
            # tease: the bar leans towards the other axis while a ghost outline flickers over row 0
            ghost.become(DashedVMobject(SurroundingRectangle(M.row(0), buff=0.035, corner_radius=0.04),
                                        num_dashes=120, dashed_ratio=0.55))
            ghost.set_stroke(STAT, width=2, opacity=0)

            def tease(a):
                e = there_and_back(a)
                bar.tilt = -0.22 * e
                ghost.set_stroke(opacity=0.85 * e)

            self.add(ghost)
            self.play(self.drive(tease, run_time=1.1, rate_func=linear))
            self.remove(ghost)

    # ------------------------------------------------------------------------- b02
    def b02(self):
        M, bar, Ft, OFF = self.M, self.bar, self.Ft, self.OFF
        # column readout (live), under the large matrix; numbers sit in fixed-width slots
        jl = math("j =", font_size=SIZE_LABEL)
        jn = LiveNumber(J, fmt="{:.0f}", size=SIZE_LABEL, color=INK)
        mu_c = slot_readout(r"\mu_j")
        sd_c = slot_readout(r"\sigma_j", widest=8.88)      # std >= 0: no minus slot
        jn.next_to(jl, RIGHT, buff=0.1).align_baseline(jl)
        rdA = VGroup(VGroup(jl, jn), mu_c, sd_c).arrange(RIGHT, buff=0.45)
        mu_c.align_baseline(jl)
        sd_c.align_baseline(jl)
        rdA.move_to([0, RD_Y, 0]).align_to(Ft, LEFT).shift(OFF)
        mu_c.set_value(COL_MU[J])
        sd_c.set_value(COL_SD[J])
        # row readout (built at its stage-B place, shown first under the large matrix)
        il = math("i = 0", font_size=SIZE_LABEL)
        ctx = mono("'..s → h'", size=SIZE_SMALL, color=DIM)
        mu_r = slot_readout(r"\mu_i")
        sd_r = slot_readout(r"\sigma_i", widest=8.88)
        ctx.next_to(il, RIGHT, buff=0.18)
        rdB = VGroup(VGroup(il, ctx), mu_r, sd_r).arrange(RIGHT, buff=0.42)
        for m in (mu_r, sd_r):
            m.align_baseline(il)
        ctx.align_to(il, DOWN)
        rdB.move_to([0, RD_Y, 0]).align_to(Ft, LEFT).shift(OFF)
        for m in (mu_r, sd_r):       # readouts stay hidden until computed (they count up on 'takes')
            m.number.set_value(0.0)
            set_alpha(m, 0)
        self.rdB, self.mu_r, self.sd_r = rdB, mu_r, sd_r
        lab_ln = label_line("layer norm:", "per example, across its features")
        lab_ln.move_to([0, LAB_Y, 0]).align_to(Ft, LEFT).shift(OFF)
        self.lab_ln = lab_ln
        ref = cite("Ba, Kiros & Hinton · 2016").next_to(lab_ln, RIGHT, buff=0.3)
        ref.align_to(lab_ln, DOWN).shift(DOWN * 0.06)
        self.ref_ln = ref
        # equations, top right (written while the matrix glides out of their way)
        mu_def = math(E_MU, font_size=29, tex_to_color=LN_COLORS)
        var_def = math(E_VAR, font_size=29, tex_to_color=LN_COLORS)
        line1 = VGroup(mu_def, var_def).arrange(RIGHT, buff=0.55)
        align_baselines(mu_def, var_def)
        line1.move_to([EQ_CX, 2.62, 0])
        if line1.width > 6.0:
            line1.scale_to_fit_width(6.0)
        line1.set_x(EQ_CX)
        ln_eq = tidy_sqrt_fracs(math(E_LN, font_size=36, tex_to_color=LN_COLORS)).move_to([EQ_CX + 0.15, 1.12, 0])
        h_note = txt("H = 100 features", size=SIZE_TINY, color=DIM)
        h_note.next_to(ln_eq, DOWN, buff=0.22).align_to(line1, RIGHT)
        self.mu_def, self.var_def, self.ln_eq, self.h_note = mu_def, var_def, ln_eq, h_note
        # dot plot of row 0
        dp = build_dotplot(ROW0)
        self.dp = dp
        tok = VGroup(txt("transformer:", size=SIZE_SMALL, color=INK, weight=SEMIBOLD),
                     txt("row = one token's feature vector", size=SIZE_SMALL, color=DIM)).arrange(RIGHT, buff=0.12)
        align_baselines(*tok)
        tok.move_to([0, -3.45, 0])
        self.tok = tok
        jg, ig = self.leg_big
        jg2, ig2 = self.leg_jg, self.leg_ig

        with self.beat("b02", min_dur=15.8) as b:
            # down each column: the bar visits a few neurons, live column statistics
            self.play(FadeIn(rdA, shift=0.1 * UP), run_time=0.5)
            path = [J, 72.0, 49.5]

            def sweep(a):
                if a < 0.55:
                    c = J + (path[1] - J) * smooth(a / 0.55)
                else:
                    c = path[1] + (path[2] - path[1]) * smooth((a - 0.55) / 0.45)
                bar.c = c
                j = int(np.clip(np.round(c), 0, N - 1))
                jn.set_value(j)
                mu_c.set_value(COL_MU[j])
                sd_c.set_value(COL_SD[j])

            self.play(self.drive(sweep, run_time=2.9, rate_func=linear))
            b.wait_until("Layer")
            # the WOW: rotate 90 degrees about the matrix centre, stretch to a full row
            bar.r = (B - 1) / 2

            def rotate(a):
                bar.theta = a

            # '32 x 100' leaves with the batch-norm line: the cite chip lands where it was
            self.play(self.drive(rotate, run_time=1.3), FadeOut(rdA, run_time=0.6),
                      FadeOut(self.lab_bn, run_time=0.6), FadeOut(self.dims, run_time=0.6),
                      Succession(Wait(0.85), FadeIn(ref, shift=0.1 * LEFT, run_time=0.5)))

            def slide(a):
                bar.r = (B - 1) / 2 * (1 - a)

            self.play(self.drive(slide, run_time=0.8), FadeIn(lab_ln, shift=0.1 * UP, run_time=0.8),
                      FadeIn(rdB, shift=0.1 * UP, run_time=0.8))
            b.wait_until("takes", nth=2)
            # across each row: the matrix glides to the corner (label + readout ride along) while the
            # statistics are gathered along row 0 and their formulas are written in the space it frees
            st = {}
            movers = [lab_ln, ref, rdB]

            def glide(a):
                if not st:
                    st["w0"], st["l0"], st["t0"] = M.frame.width, M.frame.get_left()[0], M.frame.get_top()[1]
                    st["prev"] = 0.0
                w = st["w0"] + (SB_W - st["w0"]) * a
                l = st["l0"] + (SB_L - st["l0"]) * a
                t = st["t0"] + (SB_T - st["t0"]) * a
                M.scale(w / M.frame.width, about_point=M.frame.get_corner(UL))
                M.shift(np.array([l, t, 0]) - M.frame.get_corner(UL))
                for m in movers:
                    m.shift(-OFF * (a - st["prev"]))
                st["prev"] = a

            self.play(self.drive(glide, run_time=0.9),           # first: the flow reads the moved matrix
                      flow(bar, n=10, run_time=1.2),
                      ReplacementTransform(jg, jg2, run_time=0.9), ReplacementTransform(ig, ig2, run_time=0.9),
                      UpdateFromAlphaFunc(mu_r, lambda m, a: set_alpha(m.set_value(R_MU * a), min(1, 4 * a)),
                                          run_time=1.1),
                      UpdateFromAlphaFunc(sd_r, lambda m, a: set_alpha(m.set_value(R_SD * a), min(1, 4 * a)),
                                          run_time=1.1),
                      Succession(Wait(0.65), Write(mu_def, run_time=0.9)),
                      Succession(Wait(0.95), Write(var_def, run_time=0.9)))
            b.wait_until("one", nth=1)
            # one example, all of its features: the row's 100 cells fall onto a dot plot, then the ch5
            # choreography sideways: mean + sigma, shift (tiny), squeeze (mostly), with the LN formula
            self.add(dp)
            self.play(fade_comp(dp, dp.axis_parts, 0, 1, run_time=0.45), drop_row(dp, M, 0, run_time=1.1))
            self.play(dp_normalize(dp, run_time=1.35), Write(ln_eq, run_time=1.2),
                      Succession(Wait(0.05), Indicate(mu_r, color=STAT, scale_factor=1.12, run_time=0.5)),
                      Succession(Wait(0.9), FadeIn(h_note, run_time=0.4)))
            # 'In a transformer, a row is one token': the tag, and every row gets the same treatment
            b.wait_until("In a transformer")       # (a bare 'In' would match 'in twenty sixteen')
            self.play(FadeIn(tok, shift=0.1 * UP, run_time=0.6),
                      row_wave(M, X_LN, run_time=max(1.2, min(2.0, b.remaining - 0.3))))

    # ------------------------------------------------------------------------- b03
    def b03(self):
        M, bar, dp = self.M, self.bar, self.dp
        # (1) the jitter trace (ch8): same example, 50 batches
        tr = Trace(JP, JP_EVAL, width=3.4, height=1.1)
        tr.move_to([-4.75, -0.95, 0])
        tr_t = VGroup(txt("p('l' | 'abe')", size=SIZE_TINY, color=INK),
                      txt("in 50 different batches", size=SIZE_TINY, color=DIM)).arrange(RIGHT, buff=0.14)
        tr_t.next_to(tr.fr, UP, buff=0.22).align_to(tr.fr, LEFT)
        ev_t = txt("dashed: eval-mode value", size=SIZE_TINY, color=RUN).next_to(tr.base, DOWN, buff=0.14)
        ev_t.align_to(tr.fr, LEFT)
        # (2) the buffers drawer (ch9)
        dr_t = mono("buffers", size=SIZE_SMALL, color=INK)
        dr_s = mono("(state_dict only)", size=SIZE_TINY, color=DIM)
        hd = VGroup(dr_t, dr_s).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        p1 = chip([mono("running_mean", size=SIZE_TINY, color=RUN)], RUN, fill=0.14, buff_x=0.16, buff_y=0.09)
        p2 = chip([mono("running_var", size=SIZE_TINY, color=RUN)], RUN, fill=0.14, buff_x=0.16, buff_y=0.09)
        pills = VGroup(p1, p2).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        inner = VGroup(hd, pills).arrange(DOWN, buff=0.24, aligned_edge=LEFT)
        dr_box = RoundedRectangle(width=3.2, height=2.15, corner_radius=0.18, fill_color=PANEL, fill_opacity=1,
                                  stroke_color=GRID, stroke_width=1.5)
        dr_box.move_to([-0.5, -0.95, 0])
        inner.move_to(dr_box).align_to(dr_box, LEFT).shift(RIGHT * 0.3)
        empty = txt("empty", size=SIZE_SMALL, color=MUTED).move_to(pills).align_to(pills, LEFT)
        # (3) the train/eval switch (ch9), captions rebuilt at a legible size
        sw = TrainEvalSwitch(mode="train")
        sw.remove(sw.l_train, sw.l_eval)
        sw.src_train.remove(sw.src_train[2], sw.src_train[1])
        sw.src_eval.remove(sw.src_eval[2], sw.src_eval[1])
        sw.bn.remove(sw.bn[1])
        sw.scale(0.5).move_to([4.3, -0.95, 0])
        bn_t = txt("BN", size=SIZE_TINY, color=STAT, weight=BOLD).move_to(sw.bn[0])
        # mu_j, sigma_j: the per-feature batch statistics, as in b02's column readout and the b06 BN card
        in_t = math(r"\mu_j,\ \sigma_j", font_size=22, color=STAT).move_to(sw.src_train[0])
        in_e = mono("running", size=SIZE_TINY, color=RUN).move_to(sw.src_eval[0])
        cap_t = mono("train()", size=SIZE_TINY, color=STAT).next_to(sw.src_train[0], UP, buff=0.1).align_to(sw.src_train[0], LEFT)
        cap_e = mono("eval()", size=SIZE_TINY, color=RUN).next_to(sw.src_eval[0], DOWN, buff=0.1).align_to(sw.src_eval[0], LEFT)
        sw_all = VGroup(sw, in_t, in_e, cap_t, cap_e, bn_t)
        # the switch is never flipped (layer norm has no mode to switch): it is dimmed and crossed out
        sw_x = Line(sw.get_corner(DL) + np.array([-0.05, -0.05, 0]), sw.get_corner(UR) + np.array([0.05, 0.05, 0]),
                    color=INK, stroke_width=3.5).set_stroke(opacity=0.85)
        same =VGroup(txt("train = eval", size=SIZE_BODY, color=INK, weight=SEMIBOLD),
                      txt("one code path", size=SIZE_TINY, color=DIM)).arrange(DOWN, buff=0.12)
        same.move_to(sw.get_center())
        # resolution labels
        lab_y = -2.45
        r1 = txt("no jitter", size=SIZE_SMALL, color=INK).move_to([tr.fr.get_center()[0], lab_y, 0])
        r2 = txt("no running statistics", size=SIZE_SMALL, color=INK).move_to([dr_box.get_center()[0], lab_y, 0])
        r3 = txt("same in training and inference", size=SIZE_SMALL, color=INK).move_to([sw.get_center()[0], lab_y, 0])
        ill = VGroup(txt("illustration: with layer norm, an example's output", size=SIZE_TINY, color=MUTED),
                     txt("cannot depend on its batchmates", size=SIZE_TINY, color=MUTED)).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        ill.next_to(r1, DOWN, buff=0.22).align_to(tr.fr, LEFT)
        why = chip([txt("a big reason transformers use layer norm", size=SIZE_SMALL, color=INK)], INK, fill=0.06)
        why.move_to([2.3, -3.3, 0])
        # the fourth claim's caption sits on the dimmed batchmates themselves
        nobm = txt("no batchmates", size=SIZE_SMALL, color=INK)
        nobm.move_to(self.Ft.get_center() + DOWN * 0.12)
        trace_g = [tr, tr_t, ev_t]
        drawer_g = [dr_box, hd, p1, p2]

        with self.beat("b03", gap=0.5) as b:
            # clear the dot plot and readout; the row bar stays on row 0
            self.play(FadeOut(dp), FadeOut(self.tok), FadeOut(self.rdB), FadeOut(self.ref_ln), run_time=0.5)
            # each example normalized on its own: every row lights its own bar
            outlines = VGroup(*[SurroundingRectangle(M.row(i), buff=0.02, corner_radius=0.02, stroke_width=1.6)
                                .set_stroke(STAT, opacity=0) for i in range(B)])

            def cascade(g, a):
                for i, o in enumerate(g):
                    t = (a - 0.7 * i / (B - 1)) / 0.3
                    o.set_stroke(opacity=0.9 * there_and_back(np.clip(t, 0, 1)) if 0 < t < 1 else 0)

            self.play(UpdateFromAlphaFunc(outlines, cascade, run_time=1.9, rate_func=linear, remover=True))
            # each panel arrives just before its cue word
            b.wait_until("batchmates")
            a0 = M._alpha.copy()
            tgt = np.full((B, N), 0.22)
            tgt[0] = 1.0

            def alone(m, a):
                m._alpha = a0 + (tgt - a0) * a
                m._paint(m.values)

            self.play(ComponentAnimation(M, alone, run_time=0.7, rate_func=smooth),
                      FadeIn(nobm, shift=0.1 * UP, run_time=0.5),
                      Succession(Wait(0.25), AnimationGroup(*fin(*trace_g, run_time=0.4))))
            b.wait_until("jitter")
            # the trace flattens; its eval-mode reference line (and caption) fade so nothing claims
            # the layer-norm output equals BN's eval value
            self.play(self.drive(lambda a: setattr(tr, "amp", 1 - a), run_time=0.85),
                      self.drive(lambda a: set_alpha(tr.ref, 1 - a), run_time=0.6, rate_func=linear),
                      FadeOut(ev_t, run_time=0.5),
                      FadeIn(r1, shift=0.1 * UP, run_time=0.6), FadeIn(ill, run_time=0.6),
                      Succession(Wait(0.36), AnimationGroup(*fin(*drawer_g, run_time=0.4))))
            b.wait_until("running")
            self.play(FadeOut(p1, shift=UP * 0.35, run_time=0.6),
                      Succession(Wait(0.15), FadeOut(p2, shift=UP * 0.35, run_time=0.55)),
                      Succession(Wait(0.4), FadeIn(empty, run_time=0.4)), FadeIn(r2, shift=0.1 * UP, run_time=0.6),
                      FadeIn(sw_all, run_time=0.45))
            # 'training and inference': BN's train/eval switch is not needed (dimmed, crossed out, not
            # flipped), then on 'same' it becomes one code path
            b.wait_until("training")
            self.play(UpdateFromAlphaFunc(sw_all, lambda m, a: set_alpha(m, 1 - 0.65 * a)), Create(sw_x),
                      FadeIn(r3, shift=0.1 * UP), run_time=0.55)
            b.wait_until("same")
            self.play(FadeOut(VGroup(sw_all, sw_x), scale=0.9), FadeIn(same, scale=1.1), run_time=0.7)
            b.wait_until("reason")
            self.play(FadeIn(why, shift=0.1 * UP),
                      *[Indicate(r, color=INK, scale_factor=1.08) for r in (nobm, r1, r2, r3)], run_time=0.9)
        self.b03_mobs = [tr, tr_t, dr_box, hd, empty, same, r1, r2, r3, ill, why, nobm]
        self.tr = tr

    # ------------------------------------------------------------------------- b04
    def b04(self):
        M, bar = self.M, self.bar
        dp = build_dotplot(ROW0)
        self.dp2 = dp
        lab_rms = label_line("RMSNorm:", "per example, no centering")
        lab_rms.move_to([0, LAB_Y, 0]).align_to(M.frame, LEFT)
        ref = cite("Zhang & Sennrich · 2019").next_to(lab_rms, RIGHT, buff=0.3)
        ref.align_to(lab_rms, DOWN).shift(DOWN * 0.06)
        il = math("i = 0", font_size=SIZE_LABEL)
        ctx = mono("'..s → h'", size=SIZE_SMALL, color=DIM).next_to(il, RIGHT, buff=0.18).align_to(il, DOWN)
        mu_r = Readout(r"\mu_i", R_MU, color=STAT)
        sd_r = Readout(r"\sigma_i", R_SD, color=STAT)
        rms_r = Readout(r"\mathrm{RMS}_i", R_RMS, color=STAT)
        rd = VGroup(VGroup(il, ctx), mu_r, sd_r, rms_r).arrange(RIGHT, buff=0.42)
        for m in (mu_r, sd_r, rms_r):
            m.align_baseline(il)
        rd.move_to([0, RD_Y, 0]).align_to(M.frame, LEFT)
        rd_base = VGroup(il, ctx, mu_r, sd_r)
        # formula pieces: explode LN(x) so its terms can dissolve independently
        ln = self.ln_eq
        idx_minus = ln.part_indices(r"- \mu_i")[0]
        idx_beta = ln.part_indices(r"+ \beta")[0]
        gone_mu = VGroup(*[ln.submobjects[i] for i in idx_minus])
        gone_beta = VGroup(*[ln.submobjects[i] for i in idx_beta])
        keep = VGroup(*[s for i, s in enumerate(ln.submobjects) if i not in idx_minus + idx_beta])
        frac_bar = max(ln.rules(), key=lambda r: r.width)
        # the numerator's x_i (x and its subscript): the second x_i, the first sits in LN(x_i)
        idx_num = ln.part_indices(r"x_i")[1]
        num_x = VGroup(*[ln.submobjects[i] for i in idx_num])
        assert len(idx_minus) == 3 and num_x.get_bottom()[1] > frac_bar.get_top()[1]
        # the '- mu_i' inside sigma_i^2's (x_ij - mu_i)^2: dimmed on 'skips' (what is left is the mean square)
        var_mu = self.var_def.get_part(r"- \mu_i")
        rmsn = math(E_RMSN, font_size=34, tex_to_color={r"x_i": ACT, r"x": ACT, r"\gamma": GAMMA})
        rmsn.get_part(r"\mathrm{RMS}", occurrence=1).set_fill(STAT)
        rmsn.move_to([EQ_CX, ln.get_center()[1], 0])
        rms_def = math(E_RMS, font_size=29, tex_to_color={r"x_i": ACT, r"x": ACT, r"\epsilon": MUTED})
        rms_def.get_part(r"\mathrm{RMS}", occurrence=0).set_fill(STAT)
        rms_def.move_to([EQ_CX, 2.55, 0])
        # RMS bracket about zero + zero pin
        zero_lab = txt("0", size=SIZE_TINY, color=INK)
        pin = Line(UP * 0.13, DOWN * 0.13, color=INK, stroke_width=3)
        rms_br = VMobject(stroke_color=STAT, stroke_width=2.5)
        rms_lab = math(r"\pm\mathrm{RMS}", font_size=SIZE_SMALL, color=STAT)
        st = {"rms": R_RMS, "op": 0.0}

        def br_update(m):
            top = max(d.get_center()[1] for d in dp.dots)
            y = top + 0.5
            xa, xb = dp._x(-st["rms"])[0], dp._x(st["rms"])[0]
            m.set_points_as_corners([[xa, y - 0.1, 0], [xa, y, 0], [xb, y, 0], [xb, y - 0.1, 0]])
            m.set_stroke(opacity=st["op"])
            rms_lab.next_to([0.5 * (xa + xb), y, 0], UP, buff=0.08).set_opacity(st["op"])

        note = VGroup(txt(f"this row's mean is already near 0 ({R_MU:.2f})".replace("-", "−"), size=SIZE_TINY, color=DIM),
                      txt(f"so its RMS {R_RMS:.2f} is close to its std {R_SD:.2f}", size=SIZE_TINY, color=DIM)
                      ).arrange(DOWN, buff=0.06, aligned_edge=LEFT)
        note.move_to([3.7, -3.45, 0])
        # sits under the zero pin's '0' (placed on 'only'); DIM, not MUTED: it is a teaching point
        still = txt(f"output mean stays {RMS_OUT_MEAN:.2f}".replace("-", "−"), size=SIZE_TINY, color=DIM)

        # min_dur: both notes hold >= 2 s after the narration's last word (10.08 s)
        with self.beat("b04", min_dur=12.1) as b:
            fades = [m for m in self.b03_mobs]
            a0 = M._alpha.copy()

            def restore(m, a):
                m._alpha = a0 + (1 - a0) * a
                m._paint(m.values)

            # the trace is flat by now: stop its redraw so the FadeOut owns the dots' opacity
            self.tr.clear_updaters()
            self.play(*fout(*fades), FadeOut(self.lab_ln), ComponentAnimation(M, restore, rate_func=smooth),
                      FadeIn(lab_rms, shift=0.1 * UP), run_time=0.6)
            # RMS norm starts again from the raw values of the same row
            self.play(M.recolor(X, run_time=0.8), FadeIn(rd_base, run_time=0.5),
                      Succession(Wait(0.5), FadeIn(ref, shift=0.1 * LEFT, run_time=0.5)))
            self.add(dp)
            self.play(fade_comp(dp, dp.axis_parts, 0, 1, run_time=0.4), drop_row(dp, M, 0, run_time=1.3))
            self.play(fade_comp(dp, VGroup(dp.mean_marker, dp.sigma_bracket), 0, 1, run_time=0.5))
            b.wait_until("goes")
            box = focus_box(VGroup(gone_mu, num_x), color=INK, buff=(0.08, 0.05))
            self.play(Create(box), run_time=0.6)
            b.wait_until("skips")
            self.remove(ln)
            self.add(keep, gone_mu, gone_beta)
            # skip the mean everywhere it appears: numerator, its definition, inside sigma^2, the plot
            self.play(FadeOut(gone_mu, shift=DOWN * 0.3, run_time=0.8), FadeOut(box, run_time=0.8),
                      FadeOut(self.mu_def, shift=DOWN * 0.2, run_time=0.8),
                      fade_comp(self.var_def, var_mu, 1, 0.22, run_time=0.8),
                      fade_comp(dp, dp.mean_marker, 1, 0, run_time=0.8),
                      Indicate(mu_r, color=STAT, scale_factor=1.1, run_time=0.8),
                      Succession(Wait(0.3), move_part(keep, num_x, RIGHT * (frac_bar.get_center()[0] - num_x.get_center()[0]),
                                                      run_time=0.5)))
            self.play(mu_r.animate.set_opacity(0.35), run_time=0.3)
            b.wait_until("drops")
            self.play(FadeOut(gone_beta, shift=DOWN * 0.3), run_time=0.6)
            b.wait_until("only")
            pin.move_to(dp._x(0))
            zero_lab.next_to(dp._x(0), DOWN, buff=0.16)
            still.next_to(zero_lab, DOWN, buff=0.14)
            rms_br.add_updater(br_update)
            br_update(rms_br)
            self.add(rms_br, rms_lab)
            # the RMS_i readout and the 'RMS ~ std' note arrive together
            self.play(TransformMatchingGlyphs(keep, rmsn), TransformMatchingGlyphs(self.var_def, rms_def),
                      FadeIn(rms_r, shift=0.1 * UP), fade_comp(dp, dp.sigma_bracket, 1, 0),
                      FadeIn(pin), FadeIn(zero_lab), self.drive(lambda a: st.update(op=a)),
                      FadeIn(note, shift=0.1 * UP), run_time=0.9)
            # divide by the RMS: the cloud only scales about zero (no slide); as it settles, the
            # output mean (still -0.15, not 0) is read off next to the zero pin
            self.play(dp.animate_values(ROW0_RMS, run_time=1.1), tint_dots(dp, XHAT, run_time=1.1),
                      self.drive(lambda a: st.update(rms=R_RMS + (1 - R_RMS) * a), run_time=1.1),
                      Indicate(rms_r, color=STAT, scale_factor=1.1, run_time=1.1),
                      Succession(Wait(0.85), FadeIn(still, shift=0.08 * UP, run_time=0.4)))
        rms_br.clear_updaters()
        self.rmsn, self.rms_def = rmsn, rms_def
        self.b04_mobs = [dp, pin, zero_lab, rms_br, rms_lab, note, still, rd, lab_rms, ref, M, bar,
                         self.leg_jg, self.leg_ig, self.h_note]

    # ------------------------------------------------------------------------- b05
    def b05(self):
        rmsn = self.rmsn
        # the bet: re-scaling, not re-centering
        # 'their bet': the visual states the paper's hypothesis, not a settled fact
        q = label_line("their bet:", "what makes layer norm work?")
        pa = chip([txt("re-centering", size=SIZE_SMALL, color=INK), math(r"x - \mu", font_size=SIZE_LABEL,
                                                                            tex_to_color={"x": ACT, r"\mu": STAT})],
                  INK, fill=0.06)
        pb = chip([txt("re-scaling", size=SIZE_SMALL, color=INK), math(r"x \,/\, \mathrm{RMS}", font_size=SIZE_LABEL,
                                                                          tex_to_color={"x": ACT, r"\mathrm{RMS}": STAT})],
                  INK, fill=0.06)
        pills = VGroup(pa, pb).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        grp = VGroup(q, pills).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        grp.move_to([-4.2, 0.55, 0]).align_to([-6.55, 0, 0], LEFT)
        # strike the word only: a full-width strike at minus height turned 'x - mu' into 'x = mu'
        pa_word = pa[1][0]
        strike = Line(pa_word.get_left() + LEFT * 0.06, pa_word.get_right() + RIGHT * 0.06,
                      color=INK, stroke_width=3).set_y(pa_word.get_center()[1] + 0.01)
        strike.set_stroke(opacity=0.8)
        tick = VGroup(Line(ORIGIN, DR * 0.12 + RIGHT * 0.02), Line(DR * 0.12 + RIGHT * 0.02, UR * 0.28 + RIGHT * 0.2))
        tick.set_stroke(INK, width=3.5).next_to(pb, RIGHT, buff=0.15)
        res = VGroup(txt("comparable quality,", size=SIZE_BODY, color=INK, weight=SEMIBOLD),
                     txt("7–64% less running time", size=SIZE_BODY, color=INK, weight=SEMIBOLD)
                     ).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        res_c = cite("Zhang & Sennrich · 2019 (their benchmarks)")
        res_c.next_to(res, DOWN, buff=0.22).align_to(res, LEFT)
        res_g = VGroup(res, res_c)
        res_bg = panel(res_g, buff=0.3)
        res_all = VGroup(res_bg, res_g).move_to([-3.55, -2.05, 0]).align_to(grp, LEFT)

        # pre-norm transformer block glyph (architecture diagram)
        SX = 1.75
        BW, BH = 2.3, 0.5

        def box(label, color, y, fill=0.12, text_color=None):
            r = RoundedRectangle(width=BW, height=BH, corner_radius=0.12, stroke_color=color, stroke_width=2.5,
                                 fill_color=color, fill_opacity=fill)
            t = txt(label, size=SIZE_SMALL, color=text_color or color, weight=MEDIUM)
            return VGroup(r, t.move_to(r)).move_to([SX, y, 0])

        def add_node(y):
            c = Circle(radius=0.17, stroke_color=INK, stroke_width=2.5, fill_color=BG, fill_opacity=1)
            p = VGroup(Line(LEFT * 0.09, RIGHT * 0.09), Line(DOWN * 0.09, UP * 0.09)).set_stroke(INK, width=2.5)
            return VGroup(c, p).move_to([SX, y, 0])

        n1 = box("RMSNorm", XHAT, -1.75)
        at = box("attention", WEIGHT, -0.95, text_color=INK)
        a1 = add_node(-0.2)
        n2 = box("RMSNorm", XHAT, 0.55)
        ml = box("MLP", WEIGHT, 1.35, text_color=INK)
        a2 = add_node(2.1)
        y_in, y_out = -3.0, 2.85
        stream = VGroup(
            Line([SX, y_in, 0], n1.get_bottom(), color=DIM, stroke_width=3),
            Line(n1.get_top(), at.get_bottom(), color=DIM, stroke_width=3),
            Line(at.get_top(), a1.get_bottom(), color=DIM, stroke_width=3),
            Line(a1.get_top(), n2.get_bottom(), color=DIM, stroke_width=3),
            Line(n2.get_top(), ml.get_bottom(), color=DIM, stroke_width=3),
            Line(ml.get_top(), a2.get_bottom(), color=DIM, stroke_width=3),
            Arrow(a2.get_top(), [SX, y_out, 0], buff=0, color=DIM, stroke_width=3, tip_length=0.15,
                  max_tip_length_to_length_ratio=0.4),
        )
        RX = SX - BW / 2 - 0.45

        def residual(y0, node):
            """Skip path: out of the stream at y0, up the side, then an arrow INTO the add node."""
            yn = node.get_center()[1]
            path = VMobject().set_points_as_corners([[SX, y0, 0], [RX, y0, 0], [RX, yn, 0]]).set_stroke(INK, width=2.5)
            head = Arrow([RX, yn, 0], node.get_left(), buff=0, color=INK, stroke_width=2.5, tip_length=0.14,
                         max_tip_length_to_length_ratio=0.3)
            return VGroup(path, head)

        res1 = residual(-2.4, a1)
        res2 = residual(0.17, a2)
        in_lab = txt("token vectors (one row each)", size=SIZE_TINY, color=DIM).next_to([SX, y_in, 0], DOWN, buff=0.12)
        rlab = txt("residual", size=SIZE_TINY, color=DIM).rotate(PI / 2).next_to([RX, -1.3, 0], LEFT, buff=0.1)
        title = txt("pre-norm transformer block", size=SIZE_SMALL, color=DIM).move_to([SX, 3.2, 0])
        blk = VGroup(stream, res1, res2, n1, at, a1, n2, ml, a2)
        BRX = SX + BW / 2 + 0.3          # bracket around the whole block
        TX = BRX + 0.4                   # left edge of the tags
        tag1 = pill("Llama-style models", XHAT, size=SIZE_SMALL)
        tag1.move_to([0, 1.25, 0]).align_to([TX, 0, 0], LEFT)
        tag2 = VGroup(txt("your Month 1", size=SIZE_SMALL, color=INK, weight=SEMIBOLD),
                      txt("transformer", size=SIZE_SMALL, color=INK, weight=SEMIBOLD),
                      txt("(CS336 A1)", size=SIZE_TINY, color=DIM)).arrange(DOWN, buff=0.07, aligned_edge=LEFT)
        tag2.move_to([0, -0.45, 0]).align_to([TX, 0, 0], LEFT)
        bracket2 = VGroup(Line([BRX, y_in + 0.15, 0], [BRX, y_out - 0.1, 0]),
                          Line([BRX, y_in + 0.15, 0], [BRX - 0.13, y_in + 0.15, 0]),
                          Line([BRX, y_out - 0.1, 0], [BRX - 0.13, y_out - 0.1, 0]))
        bracket2.set_stroke(INK, width=2)
        lead2 = Line([BRX, tag2.get_center()[1], 0], tag2.get_left() + LEFT * 0.1, color=INK, stroke_width=2)
        xN = txt("× N blocks", size=SIZE_TINY, color=DIM).move_to([0, 2.45, 0]).align_to([TX, 0, 0], LEFT)
        tok_path = VMobject().set_points_as_corners([[SX, y_in, 0], [SX, y_out, 0]])
        res_path = VMobject().set_points_as_corners([[SX, -2.4, 0], [RX, -2.4, 0], [RX, -0.2, 0], [SX - 0.17, -0.2, 0]])

        # the bet column is built centred (nothing else is on screen yet); it slides to the left
        # column just before the block arrives on "It's"
        rmsn_tgt = rmsn.copy().scale(0.92).move_to([-3.55, 2.35, 0]).align_to(grp, LEFT)
        col_l = grp.get_left()[0]
        col_r = max(rmsn_tgt.get_right()[0], tick.get_right()[0], res_all.get_right()[0], q.get_right()[0])
        DX = -0.5 * (col_l + col_r)
        for m in (grp, strike, tick, res_all, rmsn_tgt):
            m.shift(RIGHT * DX)
        col = [rmsn, q, pa, pb, strike, tick, res_all]

        with self.beat("b05") as b:
            gone = [m for m in self.b04_mobs]
            # the AxisBar's refresh() updater resets its opacity every frame: stop it so FadeOut works
            self.bar.clear_updaters()
            # RMSNorm only slides once the RMS definition is gone and the matrix is mostly faded
            self.play(*fout(*gone, run_time=0.6), FadeOut(self.rms_def, run_time=0.3),
                      Succession(Wait(0.3), rmsn.animate(run_time=0.75).move_to(rmsn_tgt).scale(0.92)))
            b.wait_until("re-centering")
            self.play(FadeIn(q, shift=0.1 * UP), FadeIn(pa, shift=0.1 * UP), FadeIn(pb, shift=0.1 * UP), run_time=0.5)
            b.wait_until("isn't")
            self.play(Create(strike), UpdateFromAlphaFunc(pa, lambda m, a: set_alpha(m, 1 - 0.55 * a)), run_time=0.5)
            self.play(Create(tick), Indicate(pb, color=INK, scale_factor=1.06), run_time=0.6)
            b.wait_until("dropping")
            self.play(FadeIn(res_all, shift=0.15 * UP), run_time=0.7)
            LEAD = 0.55
            b.wait_until(b.at("It's") - LEAD)
            sl = {"prev": 0.0}

            def slide_left(a):
                for m in col:
                    m.shift(LEFT * DX * (a - sl["prev"]))
                sl["prev"] = a

            block_in = AnimationGroup(
                FadeIn(title), Create(stream, lag_ratio=0.2), *[FadeIn(m, scale=0.9) for m in (n1, at, a1, n2, ml, a2)],
                FadeIn(in_lab), Succession(Wait(0.5), AnimationGroup(Create(res1), Create(res2), FadeIn(rlab),
                                                                      FadeIn(xN), run_time=0.6)), run_time=1.1)
            self.play(self.drive(slide_left, run_time=0.8), Succession(Wait(LEAD), block_in))
            b.wait_until("Llama-style")
            self.play(FadeIn(tag1, shift=0.1 * LEFT),
                      Indicate(n1, color=XHAT, scale_factor=1.08), Indicate(n2, color=XHAT, scale_factor=1.08),
                      run_time=0.7)
            b.wait_until("Month")
            d1 = Dot(radius=0.08, color=ACT)
            d2 = Dot(radius=0.07, color=ACT)
            self.play(FadeIn(tag2, shift=0.1 * UP), Create(bracket2), Create(lead2), run_time=0.5)
            self.play(MoveAlongPath(d1, tok_path, rate_func=smooth), MoveAlongPath(d2, res_path, rate_func=smooth,
                                                                                    run_time=1.0),
                      run_time=min(1.8, max(1.0, b.remaining - 0.1)))
            self.remove(d1, d2)

    # ------------------------------------------------------------------------- b06
    def b06(self):
        ROW_Y = [2.12, -0.15, -2.42]
        CH, CW = 2.16, 13.6
        specs = [
            dict(expr=E_BN6, M=NX, out=N_BN, axis="col", cap=("per feature,", "across the batch"),
                 sub=[(r"\mu_j", 1), (r"\sigma_j^{2}", 1)], stat=r"\mu_j,\ \sigma_j", tick=True),
            dict(expr=E_LN6, M=NX, out=N_LN, axis="row", cap=("per example,", "across its features"),
                 sub=[(r"\mu_i", 1), (r"\sigma_i^{2}", 1)], stat=r"\mu_i,\ \sigma_i", tick=True),
            dict(expr=E_RMS6, M=NX, out=N_RMS, axis="row", cap=("per example,", "no centering"),
                 sub=[], stat=r"\mathrm{RMS}_i", tick=False),
        ]
        cards, thumbs, forms, bars, extras, subs, ticks, fscale = [], [], [], [], [], [], [], []
        colors6 = {r"x_{ij}": ACT, r"x_{ik}": ACT, r"x": ACT, r"\mu": STAT, r"\sigma": STAT, r"\gamma": GAMMA,
                   r"\beta": BETA, r"\epsilon": MUTED}
        eq_x = 1.05
        for k, s in enumerate(specs):
            y = ROW_Y[k]
            card = RoundedRectangle(width=CW, height=CH, corner_radius=0.2, fill_color=PANEL, fill_opacity=1,
                                    stroke_color=GRID, stroke_width=1.5).move_to([0, y, 0])
            T = thumb(s["M"])
            T.move_to([-5.2, y - 0.1, 0])
            jg = VGroup(math("j", font_size=SIZE_SMALL, color=INK),
                        Arrow(ORIGIN, RIGHT * 0.45, buff=0, color=INK, stroke_width=2, tip_length=0.1,
                              max_tip_length_to_length_ratio=0.35)).arrange(RIGHT, buff=0.08)
            jg.next_to(T.frame, UP, buff=0.07).align_to(T.frame, LEFT)
            ig = VGroup(math("i", font_size=SIZE_SMALL, color=INK),
                        Arrow(ORIGIN, DOWN * 0.45, buff=0, color=INK, stroke_width=2, tip_length=0.1,
                              max_tip_length_to_length_ratio=0.35)).arrange(DOWN, buff=0.06)
            ig.next_to(T.frame, LEFT, buff=0.17).align_to(T.frame, UP)
            if s["axis"] == "col":
                rect = SurroundingRectangle(T.column(HPOS), buff=0.035, corner_radius=0.04, stroke_width=2.6, color=STAT)
                c = rect.get_center()
                tk = Line(c + LEFT * (rect.width / 2 + 0.09), c + RIGHT * (rect.width / 2 + 0.09))
            else:
                rect = SurroundingRectangle(T.row(0), buff=0.035, corner_radius=0.04, stroke_width=2.6, color=STAT)
                c = rect.get_center()
                tk = Line(c + DOWN * (rect.height / 2 + 0.09), c + UP * (rect.height / 2 + 0.09))
            # the mean tick: BN and LN centre their axis; RMSNorm's bar has none
            tk.set_stroke(STAT, width=3.5)
            bar = VGroup(rect, tk) if s["tick"] else VGroup(rect)
            st = math(s["stat"], font_size=SIZE_LABEL, color=STAT).next_to(T.frame, RIGHT, buff=0.25)
            st.set_y(y + 0.38)
            f = tidy_sqrt_fracs(math(s["expr"], font_size=31, tex_to_color=colors6))
            sc = 1.0
            if f.height > CH - 0.45:                     # keep >= 0.22 above and below inside the card
                sc = (CH - 0.45) / f.height
                f.scale(sc)
            eqg = f.get_part("=")[0]
            f.shift(np.array([eq_x - eqg.get_center()[0], y - f.get_center()[1], 0]))
            cap = VGroup(*[txt(c_, size=SIZE_TINY, color=DIM) for c_ in s["cap"]]).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
            cap.next_to(st, DOWN, buff=0.2).align_to(st, LEFT)
            cards.append(card); thumbs.append(T); forms.append(f); bars.append(bar); fscale.append(sc)
            ticks.append(tk if s["tick"] else None)
            extras.append(VGroup(jg, ig, st, cap))
            glyphs = []
            for sub, pos in s["sub"]:
                part = f.get_part(sub)
                glyphs.append(part[pos])
            subs.append(glyphs)

        # 'skips the centering': a ghosted '- mu_i' joins the RMSNorm numerator and is struck out
        fR = forms[2]
        num = fR.get_part(r"x_{ij}")
        fbar = max(fR.rules(), key=lambda r: r.width)
        gh = math(r"x_{ij} - \mu_i", font_size=31, tex_to_color={r"\mu": STAT, r"\mu_i": STAT}).scale(fscale[2])
        gx = gh.get_part(r"x_{ij}")
        gh.shift(num[0].get_center() - gx[0].get_center())
        ghost = VGroup(*[m for m in gh.submobjects if all(m is not g for g in gx)])
        num_dx = fbar.get_center()[0] - 0.5 * (num.get_left()[0] + ghost.get_right()[0])
        ghost.shift(RIGHT * num_dx)
        ghost.set_opacity(0.4)
        # a diagonal cross-out (a horizontal one would merge with the minus sign)
        g_strike = Line(ghost.get_corner(DL) + np.array([-0.04, 0.03, 0]), ghost.get_corner(UR) + np.array([0.04, -0.03, 0]),
                        color=INK, stroke_width=3)

        with self.beat("b06", min_dur=8.0) as b:
            self.play(*fout(*[m for m in self.mobjects if m is not self.driver and m is not self.chapter_label]),
                      run_time=0.5)
            anims = []
            for k in range(3):
                anims.append(AnimationGroup(*[FadeIn(m, shift=0.25 * UP) for m in (cards[k], thumbs[k], forms[k], extras[k])]))
            self.play(LaggedStart(*anims, lag_ratio=0.25), run_time=1.3)
            b.wait_until("same")
            self.play(*[f.animate(rate_func=there_and_back).scale(1.05) for f in forms], run_time=0.7)
            b.wait_until("different")
            self.play(*[Create(bb) for bb in bars],
                      thumb_wave_cols(thumbs[0], N_BN, run_time=1.0), thumb_wave_rows(thumbs[1], N_LN, run_time=1.0),
                      thumb_wave_rows(thumbs[2], N_RMS, run_time=1.0),
                      *[pulse_parts(forms[k], subs[k], color=STAT, run_time=1.0) for k in (0, 1)], run_time=1.0)
            b.wait_until("R")
            self.play(Circumscribe(fR, color=INK, buff=0.06),
                      pulse_parts(extras[2], [extras[2][2]], scale=1.12, about="left"),
                      forms[0].animate.set_opacity(0.45), forms[1].animate.set_opacity(0.45), run_time=1.0)
            b.wait_until("skips")
            # the mean ticks flash on BN and LN; RMSNorm's bar has none, and its numerator never
            # subtracts a mean: the ghost '- mu_i' slides in and is struck out
            self.play(*[Indicate(t, color=STAT, scale_factor=1.6, run_time=0.7) for t in ticks if t is not None],
                      move_part(fR, num, RIGHT * num_dx, run_time=0.45),
                      FadeIn(ghost, shift=0.1 * LEFT, run_time=0.45),
                      Succession(Wait(0.45), Create(g_strike, run_time=0.35)))
            rest = b.dur - b.elapsed
            self.wait(max(0.0, rest - 0.85))
            self.play(*[FadeOut(m) for m in self.mobjects if m is not self.driver], run_time=0.8)
