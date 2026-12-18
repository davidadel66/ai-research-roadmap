"""Chapter 4: The big idea.

If you want unit-Gaussian pre-activations, just standardize them; the standardizing
ops are ordinary differentiable nodes, so backprop flows through them (including
the paths through the mean and the std), and the statistics come from the batch.

Render (from VD):
    uv run manim render -qm --media_dir media/ch04 chapters/ch04_big_idea.py Ch04BigIdea

Real data used (VD/precomputed):
    bn_mechanics.json  .x[:, 93], .mean[93], .std[93], .x_hat[:, 93]  (one neuron, one batch of 32)
                       .x (32 x 100) for the closing batch matrix
    init_stats.json    nobn_tanh_gain3   layer 1 preact (hist, mean, std)   "too wide"
                       nobn_tanh_gain0.5 layer 2 preact (hist, mean, std)   "too narrow"
                       (both pooled over 100 neurons x 1,024 examples; captioned "a typical neuron")
                       nobn_tanh_gain3 layer 1 act.sat_pct = 52.8%  (b04 "was 53% at gain 3")
                       .dataset.n_train_examples = 182,625  (b07: 182,625 // 32 = 5,707 batches per pass)
    b04 "saturated" readout = share of the displayed tanh(standardized pool) beyond |0.97|.
Illustrations (tagged): the b06 'outside backprop / inside the graph' panel and the
b07 training-set column. No backward-pass formulas anywhere (content rule).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *  # noqa: E402,F403

# =============================================================================
# Data
# =============================================================================
BNM = load_precomputed("bn_mechanics")
INIT = load_precomputed("init_stats")
NEURON = 93
X1 = np.array([row[NEURON] for row in BNM["x"]], float)          # 32 pre-BN values, one neuron
MU1, SD1 = float(BNM["mean"][NEURON]), float(BNM["std"][NEURON])  # -2.993, 1.912
XH1 = np.array([row[NEURON] for row in BNM["x_hat"]], float)     # the same 32, standardized


def _preact(cfg: str, layer: int) -> dict:
    return INIT["configs"][cfg]["batches"]["1024"]["layers"][layer]["preact"]


P_WIDE = _preact("nobn_tanh_gain3", 0)      # layer 1 at gain 3: std 3.395
P_NARROW = _preact("nobn_tanh_gain0.5", 1)  # layer 2 at gain 0.5: std 0.233
N_TRAIN = int(INIT["dataset"]["n_train_examples"])  # 182,625
N_BATCHES = N_TRAIN // 32                            # 5,707 batches of 32 per full pass
# % of |tanh| > 0.97 for the "too wide" row (layer 1 at gain 3, no BN), measured at init
SAT_GAIN3 = float(INIT["configs"]["nobn_tanh_gain3"]["batches"]["1024"]["layers"][0]["act"]["sat_pct"])  # 52.8
B07_HOLD = 0.45  # the (now still) b06 panel stays up this long into b07 ("One question left")
B06_MIN = 18.35  # b06 runs ~1.6 s past its audio so both RouteLoop cycles land before b07
B07_MIN = 16.2   # b07 runs ~2.9 s past its audio (silent tail: batch matrix hold + fade)
SPINE_DX = 0.4   # b02 spine / arrow / dial sit this far right of their old place (longer captions)
TGT_DX = 0.2     # b02 target panel shift
ROWS_DX = 0.65   # b04: the three rows slide this far toward the centre
M_POS = (1.0, 0.37)  # b07 batch matrix centre (clear of the training-set label and the step counter)
STEP_X = -1.1    # b07 left edge of the 'training step' counter
CHIP_Y = -2.62   # b06 bias chips (low enough for the nudge labels under +b)


def _standardized_samples(pre: dict, n: int = 20000) -> np.ndarray:
    """Re-bin a real histogram as evenly spread samples inside each bin, standardized
    with the layer's own mean/std (no invented values, just the histogram's mass)."""
    e = np.asarray(pre["hist"]["edges"], float)
    c = np.asarray(pre["hist"]["counts"], float)
    k = np.round(c / c.sum() * n).astype(int)
    xs = [e[i] + (np.arange(m) + 0.5) / m * (e[i + 1] - e[i]) for i, m in enumerate(k) if m > 0]
    return (np.concatenate(xs) - pre["mean"]) / pre["std"]


# what lands on the tanh rail: the three standardized distributions, equal weight
POOL = np.concatenate([_standardized_samples(P_WIDE), _standardized_samples(P_NARROW)])

COMMON = (-4.5, 4.5)              # the shared unit-scale view after standardizing
COMMON_TICKS = [-4, -2, 0, 2, 4]
REF_DASHES = 44                   # dashes in each row's unit-Gaussian reference
FORMULA_COLORS = {"x": ACT, r"\mu": STAT, r"\sigma": STAT, r"\hat{x}": XHAT}  # order matters

# =============================================================================
# Small helpers
# =============================================================================


def fmt_tick(v: float) -> str:
    return f"{v:g}".replace("-", "−")


def delayed(d: float, f=smooth):
    """Rate function that holds at 0 until fraction d of the run time, then runs f."""
    return lambda t: f(min(max((t - d) / max(1 - d, 1e-6), 0.0), 1.0))


def box_exit(box: Mobject, toward) -> np.ndarray:
    c = box.get_center()
    d = np.asarray(toward, float) - c
    hw, hh = box.width / 2, box.height / 2
    if abs(d[0]) < 1e-9 and abs(d[1]) < 1e-9:
        return c
    s = min(hw / abs(d[0]) if abs(d[0]) > 1e-9 else np.inf, hh / abs(d[1]) if abs(d[1]) > 1e-9 else np.inf)
    return c + d * s


def fit_heights(h, cap: float = 1.05) -> np.ndarray:
    """If the tallest bar would leave the row, scale all bars down together (no y-axis is
    shown, so the shape stays true: a narrow distribution still reads as a spike)."""
    h = np.asarray(h, float)
    m = float(h.max()) if len(h) else 0.0
    return h * (cap / m) if m > cap else h


def dashed_box(mobs, buff: float = 0.14, color=INK) -> DashedVMobject:
    g = VGroup(*mobs)  # measuring only; never added to the scene
    r = RoundedRectangle(width=g.width + 2 * buff, height=g.height + 2 * buff, corner_radius=0.16).move_to(g)
    return DashedVMobject(r, num_dashes=int((r.width + r.height) * 6), dashed_ratio=0.55).set_stroke(color, 2, 0.85)


def pulse_readout(ro: Mobject, color=INK, factor: float = 1.25, run_time: float = 1.0, base=STAT) -> Animation:
    """Indicate-style pulse (grow + recolour and back) that coexists with DistRow.render(),
    which rewrites the readout's value and opacity every frame (Indicate would fight it)."""
    st = {"k": 1.0}
    c0, c1 = ManimColor(base), ManimColor(color)

    def upd(m, a):
        w = there_and_back(a)
        k = 1 + (factor - 1) * w
        m.scale(k / st["k"], about_edge=LEFT)
        st["k"] = k
        m.set_color(interpolate_color(c0, c1, w))

    def done(m):
        m.scale(1 / st["k"], about_edge=LEFT)
        st["k"] = 1.0
        m.set_color(base)

    return ComponentAnimation(ro, upd, on_finish=done, run_time=run_time)


def slide_group(owner: Mobject, mobs, shift, run_time: float = 0.5) -> Animation:
    """Shift several independent mobjects together (incrementally, so per-frame renders that
    position content from each row's own axis stay consistent)."""
    shift = np.asarray(shift, float)
    st = {"f": 0.0}

    def upd(m, a):
        f = smooth(a)
        for mob in mobs:
            mob.shift(shift * (f - st["f"]))
        st["f"] = f

    return ComponentAnimation(owner, upd, run_time=run_time)


def gauss_curve(x_of, y0: float, height_of, lo: float, hi: float, n: int = 181) -> VMobject:
    xs = np.linspace(lo, hi, n)
    return VMobject().set_points_smoothly([[x_of(x), y0 + height_of(x), 0] for x in xs])


# =============================================================================
# DistRow: one distribution on its own number line (number_line motif look:
# stacked dots or bars, STAT mean marker = line + triangle, STAT +-sigma bracket).
# Everything is drawn from a small state dict, so the shift (p), the squeeze (q),
# the view/zoom (lo, hi, with live sliding tick labels) and the colour (c) can be
# tweened independently and in one ComponentAnimation (no re-parenting).
# =============================================================================


class DistRow(VGroup):
    def __init__(self, kind: str, problem: str, desc: str, view, ticks, mu: float, sd: float,
                 values=None, edges=None, counts=None, width: float = 5.0, H: float = 0.95,
                 K: float = 1.3, dot_r: float = 0.066, outline: bool = False):
        super().__init__()
        self.kind, self.W, self.H, self.K, self.r = kind, float(width), H, K, dot_r
        self.outline = outline   # silhouette mode: hollow dots / one step outline, no frame
        self.mu0, self.sd0 = float(mu), float(sd)
        self.state = dict(p=0.0, q=0.0, lo=float(view[0]), hi=float(view[1]), c=0.0, g=1.0,
                          mk=0.0, mdy=0.0, br=0.0, ct=1.0, fr=1.0, ro=1.0, dim=1.0, gm=0.0, gb=0.0,
                          rf=0.0, ow=2.5)   # ow: silhouette stroke width
        self.axis = Line(LEFT * width / 2, RIGHT * width / 2, color=AXIS, stroke_width=2)
        self.tick_layer = VGroup()
        self.ticks = self._make_ticks(ticks)
        self.tick_layer.add(self.ticks)
        if kind == "dots":
            self.values = np.asarray(values, float)
            if outline:   # rings a touch larger than the dots, so they read on top of them
                self.content = VGroup(*[Circle(radius=dot_r * 1.15, stroke_color=MUTED, stroke_width=2.2)
                                        for _ in self.values])
            else:
                self.content = VGroup(*[Dot(radius=dot_r, color=ACT, fill_opacity=1) for _ in self.values])
        else:
            self.edges = np.asarray(edges, float)
            self.counts = np.asarray(counts, float)
            self.ntot = float(self.counts.sum())
            if outline:
                self.content = VGroup(VMobject(stroke_color=MUTED, stroke_width=2.5, fill_opacity=0))
            else:
                self.content = VGroup(*[VMobject(stroke_width=0, fill_color=ACT, fill_opacity=0.9)
                                        for _ in self.counts])
        # faint unit-Gaussian reference drawn in this row's own axis units (redrawn on zoom).
        # A fixed pool of dash objects whose points are rewritten in place: swapping
        # submobjects during a play() leaves the old ones drawn until the play ends.
        self.ref = VGroup(*[VMobject(stroke_color=INK, stroke_width=2, stroke_opacity=0) for _ in range(REF_DASHES)])
        self.mline = Line(ORIGIN, UP, color=STAT, stroke_width=2.5)
        self.mtri = Triangle(color=STAT, fill_color=STAT, fill_opacity=1, stroke_width=0).scale(0.075)
        self.bracket = VMobject(stroke_color=STAT, stroke_width=2.5)
        if problem:
            p = txt(problem, size=SIZE_SMALL, color=INK, weight=SEMIBOLD)
            d = txt(desc, size=SIZE_SMALL, color=DIM).next_to(p, RIGHT, buff=0.2)
            align_baselines(p, d)
            self.caption = VGroup(p, d)
            self.caption.shift(RIGHT * (self.axis.get_left()[0] - self.caption.get_left()[0])
                               + UP * (self.axis.get_y() + 1.27 - text_baseline(p)))
        else:
            self.caption = VGroup()
        self.ro_mu = Readout(r"\mu", self.mu0, fmt="{:.2f}", color=STAT, size=SIZE_SMALL)
        self.ro_sd = Readout(r"\sigma", self.sd0, fmt="{:.2f}", color=STAT, size=SIZE_SMALL)
        xr = self.axis.get_right()[0] + 0.3
        for ro, dy in ((self.ro_mu, 0.6), (self.ro_sd, 0.2)):
            ro.shift(RIGHT * (xr - ro.get_left()[0]))
            ro.align_baseline(self.axis.get_y() + dy)
        self.readouts = VGroup(self.ro_mu, self.ro_sd)
        self.add(self.tick_layer, self.axis, self.content, self.ref, self.mline, self.mtri, self.bracket,
                 self.caption, self.readouts)
        self.dot_local = self.layout(self.state)[0] if kind == "dots" else None
        self.render()

    # ---- pieces -------------------------------------------------------------------
    def _make_ticks(self, values) -> VGroup:
        g = VGroup()
        for v in values:
            t = VGroup(Line(ORIGIN, DOWN * 0.07, color=AXIS, stroke_width=2),
                       txt(fmt_tick(v), size=SIZE_TINY, color=DIM))
            t.value, t.alpha = float(v), 1.0
            g.add(t)
        return g

    def geom(self):
        a, b = self.axis.get_start(), self.axis.get_end()
        return a[0], b[0], a[1], (b[0] - a[0]) / self.W

    def den(self, s) -> float:
        return 1.0 + s["q"] * (self.sd0 - 1.0)

    def stats(self, s=None):
        s = s or self.state
        den = self.den(s)
        return self.mu0 * (1 - s["p"]) / den, self.sd0 / den

    def transformed_values(self, s=None):
        s = s or self.state
        return (self.values - s["p"] * self.mu0) / self.den(s)

    def layout(self, s):
        """Stacked dot-plot layout: ((u, h) snapped, exact u). u in [0, 1] along the axis."""
        v = self.transformed_values(s)
        u = (v - s["lo"]) / (s["hi"] - s["lo"])
        pitch = 2.1 * self.r
        bins = np.round((u if self.outline else np.clip(u, 0, 1)) * self.W / pitch).astype(int)
        us, hs, cnt = np.zeros(len(v)), np.zeros(len(v)), {}
        for i in range(len(v)):
            n = cnt.get(bins[i], 0)
            cnt[bins[i]] = n + 1
            us[i] = bins[i] * pitch / self.W
            hs[i] = 1.6 * self.r + n * pitch
        return np.stack([us, hs], 1), u

    # ---- drawing ------------------------------------------------------------------
    def render(self):
        s = self.state
        xa, xb, y0, k = self.geom()
        lo, hi = s["lo"], s["hi"]
        X = lambda v: xa + (np.asarray(v, float) - lo) / (hi - lo) * (xb - xa)
        mu_t, sd_t = self.stats(s)
        dim = s["dim"]
        col = interpolate_color(ManimColor(ACT), ManimColor(XHAT), s["c"])
        fr = s["fr"] * dim
        self.axis.set_stroke(opacity=fr)
        self.caption.set_opacity(fr)
        for grp in self.tick_layer:
            for t in grp:
                xt = float(X(t.value))
                inside = xa - 1e-3 <= xt <= xb + 1e-3
                t[0].move_to([xt, y0 - 0.035 * k, 0])
                t[1].move_to([xt, y0 - 0.27 * k, 0])
                op = fr * t.alpha * (1.0 if inside else 0.0)
                t[0].set_stroke(opacity=op)
                t[1].set_opacity(op)
        ct = s["ct"] * dim
        ocol = interpolate_color(ManimColor(MUTED), ManimColor(INK), 0.2 + 0.8 * s["c"])  # silhouette stroke
        top = 0.0
        if self.kind == "dots":
            U, Hh = self.dot_local[:, 0], self.dot_local[:, 1] * s["g"]
            if self.outline:  # hide (don't pile up) silhouette dots that are off this view
                ue = (self.transformed_values(s) - lo) / (hi - lo)
                vis = np.clip(1 - np.maximum(np.maximum(-ue, ue - 1), 0) / 0.02, 0, 1)
            for i, (d, u, h) in enumerate(zip(self.content, U, Hh)):
                d.move_to([xa + float(np.clip(u, 0, 1)) * (xb - xa), y0 + h * k, 0])
                if self.outline:   # INK ring with a BG halo once it has landed (c -> 1)
                    op = ct * float(vis[i])
                    d.set_stroke(ocol, width=0.88 * s["ow"], opacity=op)
                    d.set_stroke(BG, width=0.88 * s["ow"] + 3, opacity=0.6 * op * s["c"], background=True)
                else:
                    d.set_fill(col, opacity=ct)
            top = float(Hh.max() + self.r)
        elif self.outline:
            e = (self.edges - s["p"] * self.mu0) / self.den(s)
            Xe = X(e)
            w = np.diff(Xe)
            dens = self.counts / self.ntot / np.maximum(w / k, 1e-9)
            h = fit_heights(self.K * dens) * s["g"]
            pts, last = [], None
            for i in range(len(self.counts)):
                x0c, x1c = max(Xe[i], xa), min(Xe[i + 1], xb)
                if x1c - x0c <= 1e-6:
                    continue
                hh = float(h[i]) * k if self.counts[i] > 0 else 0.0
                if not pts:
                    pts.append([x0c, y0 + (hh if Xe[i] < xa else 0.0), 0])
                pts += [[x0c, y0 + hh, 0], [x1c, y0 + hh, 0]]
                last = (x1c, Xe[i + 1] > xb)
                top = max(top, float(h[i]))
            if last and not last[1]:
                pts.append([last[0], y0, 0])
            if len(pts) < 2:
                pts = [[xa, y0, 0], [xa + 1e-4, y0, 0]]
            self.content[0].set_points_as_corners(pts).set_stroke(ocol, width=s["ow"], opacity=ct)
            self.content[0].set_stroke(BG, width=s["ow"] + 3.5, opacity=0.6 * ct * s["c"], background=True)
        else:
            e = (self.edges - s["p"] * self.mu0) / self.den(s)
            Xe = X(e)
            w = np.diff(Xe)
            dens = self.counts / self.ntot / np.maximum(w / k, 1e-9)
            h = fit_heights(self.K * dens) * s["g"]
            for i, bar in enumerate(self.content):
                x0, x1 = Xe[i] + 0.07 * w[i], Xe[i + 1] - 0.07 * w[i]
                x0c, x1c = max(x0, xa), min(x1, xb)
                if x1c - x0c <= 1e-4 or self.counts[i] <= 0:
                    bar.set_points_as_corners([[xa, y0, 0], [xa + 1e-4, y0, 0], [xa, y0 + 1e-4, 0], [xa, y0, 0]])
                    bar.set_fill(col, opacity=0)
                    continue
                hh = max(h[i], 0.004) * k
                bar.set_points_as_corners([[x0c, y0, 0], [x1c, y0, 0], [x1c, y0 + hh, 0], [x0c, y0 + hh, 0],
                                           [x0c, y0, 0]])
                edge = min(x0c - xa, xb - x1c)
                bar.set_fill(col, opacity=0.9 * ct * float(np.clip(0.3 + edge / 0.35, 0.3, 1.0)))
                top = max(top, float(h[i]))
        # mean marker (drops in from above via mdy)
        mk = s["mk"] * dim
        xm = float(np.clip(X(mu_t), xa, xb))
        drop = s["mdy"] * k
        mcol = interpolate_color(ManimColor(STAT), ManimColor(INK), 0.55 * s["gm"])
        self.mline.put_start_and_end_on([xm, y0 + drop, 0], [xm, y0 + (top + 0.1) * k + drop + 1e-3, 0])
        self.mline.set_stroke(mcol, width=2.5 + 3 * s["gm"], opacity=mk)
        self.mtri.move_to([xm, y0 - 0.13 * k + drop, 0]).set_fill(mcol, opacity=mk)
        # +-sigma bracket
        br = s["br"] * dim
        yb = y0 + min(top + 0.2, self.H + 0.18) * k
        xl, xr = float(np.clip(X(mu_t - sd_t), xa, xb)), float(np.clip(X(mu_t + sd_t), xa, xb))
        self.bracket.set_points_as_corners([[xl, yb - 0.08 * k, 0], [xl, yb, 0], [xr, yb, 0], [xr, yb - 0.08 * k, 0]])
        bcol = interpolate_color(ManimColor(STAT), ManimColor(INK), 0.55 * s["gb"])
        self.bracket.set_stroke(bcol, width=2.5 + 3 * s["gb"], opacity=br)
        # readouts
        self.ro_mu.set_value(mu_t)
        self.ro_sd.set_value(sd_t)
        self.readouts.set_opacity(s["ro"] * dim)
        # unit-Gaussian reference in this view's units
        rf = s["rf"] * dim
        if rf > 1e-3:
            curve = VMobject().set_points_smoothly(self.ref_points(lo, hi))
            dashes = DashedVMobject(curve, num_dashes=REF_DASHES, dashed_ratio=0.55)
            for i, m in enumerate(self.ref):
                if i < len(dashes):
                    m.set_points(dashes[i].points.copy())
                    m.set_stroke(INK, width=2.5, opacity=0.85 * rf)
                    m.set_stroke(BG, width=5.5, opacity=0.55 * rf, background=True)  # reads over bars
                else:
                    m.set_stroke(opacity=0).set_stroke(opacity=0, background=True)
        else:
            for m in self.ref:
                m.set_stroke(opacity=0).set_stroke(opacity=0, background=True)

    def ref_points(self, lo: float, hi: float, n: int = 301, cap: float = 1.05):
        """N(0,1) drawn on this row's axis for the view [lo, hi], in the same units as the
        content (expected stack height for dots, density for bars). If its peak would leave
        the row it is scaled down like the bars (fit_heights), so it stays a thin spike."""
        xa, xb, y0, k = self.geom()
        dxdx = self.W / (hi - lo)
        xs = np.linspace(lo, hi, n)
        if self.kind == "dots":
            pitch = 2.1 * self.r
            hh = len(self.values) * gaussian_pdf(xs) * pitch / dxdx * pitch + 0.4 * self.r
        else:
            hh = self.K * gaussian_pdf(xs) / dxdx
        hh = fit_heights(hh, cap)
        return [[xa + (x - lo) / (hi - lo) * (xb - xa), y0 + h * k, 0] for x, h in zip(xs, hh)]

    def make_shadow(self) -> "DistRow":
        """This row's original (b02) data as a MUTED silhouette on the common unit view,
        sitting on the same axis. Tween its p (shift) and q (squeeze) to replay the
        standardization; at p = q = 1 it lands exactly on the row's result."""
        data = dict(values=self.values) if self.kind == "dots" else dict(edges=self.edges, counts=self.counts)
        sh = DistRow(self.kind, "", "", COMMON, COMMON_TICKS, self.mu0, self.sd0, width=self.W, H=self.H,
                     K=self.K, dot_r=self.r, outline=True, **data)
        sh.shift(self.axis.get_center() - sh.axis.get_center())
        sh.state.update(fr=0.0, mk=0.0, br=0.0, ro=0.0, ct=0.0, c=0.0)
        sh.render()
        return sh

    # ---- animation ----------------------------------------------------------------
    def tween(self, run_time: float = 1.0, rate=smooth, lag: float = 0.0, ticks=None, **target) -> Animation:
        """Animate any state keys to new values (ticks=[...] crossfades to a new tick set
        that slides with the zoom). One ComponentAnimation; build one per row per play()."""
        s0 = dict(self.state)
        s1 = dict(s0)
        s1.update({k_: float(v) for k_, v in target.items()})
        old = new = None
        P0 = P1 = off0 = off1 = None
        if ticks is not None:
            old, new = self.ticks, self._make_ticks(ticks)
            for t in new:
                t.alpha = 0.0
            self.tick_layer.add(new)
        if self.kind == "dots":
            P0 = self.dot_local.copy()
            _, u0 = self.layout(s0)
            P1, u1 = self.layout(s1)
            off0, off1 = P0[:, 0] - u0, P1[:, 0] - u1
        self.render()

        def upd(m, alpha):
            a = rate(float(np.clip((alpha - lag) / max(1 - lag, 1e-6), 0, 1)))
            for key in s1:
                self.state[key] = s0[key] + (s1[key] - s0[key]) * a
            if new is not None:  # old ticks gone in the first 35%, new ones in over the last 35%
                fo, fi = float(np.clip(a / 0.35, 0, 1)), float(np.clip((a - 0.65) / 0.35, 0, 1))
                for t in old:
                    t.alpha = 1 - fo
                for t in new:
                    t.alpha = fi
            if self.kind == "dots":
                _, ue = self.layout(self.state)
                self.dot_local = np.stack([ue + off0 * (1 - a) + off1 * a, P0[:, 1] + (P1[:, 1] - P0[:, 1]) * a], 1)
            self.render()

        def done(m):
            if new is not None:
                self.tick_layer.remove(old)
                self.ticks = new

        return ComponentAnimation(self, upd, on_finish=done, run_time=run_time, rate_func=linear)

    def make_target(self, lo: float = COMMON[0], hi: float = COMMON[1], num_dashes: int = 44) -> DashedVMobject:
        """Dashed unit-Gaussian outline on this row's axis, in the same units as its content
        (expected stack height for dots, density for bars)."""
        xa, xb, y0, k = self.geom()
        dxdx = self.W / (hi - lo)
        if self.kind == "dots":
            pitch = 2.1 * self.r
            hof = lambda x: (len(self.values) * gaussian_pdf(x) * pitch / dxdx * pitch + 0.4 * self.r) * k
        else:
            hof = lambda x: self.K * gaussian_pdf(x) / dxdx * k
        c = gauss_curve(lambda x: xa + (x - lo) / (hi - lo) * (xb - xa), y0, hof, lo, hi)
        return DashedVMobject(c, num_dashes=num_dashes, dashed_ratio=0.55).set_stroke(INK, 2.5, 0.95)

    def drop_to(self, hist: Histogram, run_time: float = 0.9) -> Animation:
        """Content flies onto `hist` (the rail's input histogram, data coordinates) and melts
        into it; frame, markers and readouts fade."""
        s = self.state
        if self.kind == "dots":
            P0 = np.array([d.get_center() for d in self.content])
            P1 = np.array([hist.x_to_point(float(np.clip(v, hist.x0, hist.x1))) + UP * 0.06
                           for v in self.transformed_values()])
        else:
            P0 = [np.array(bar.get_points()) for bar in self.content]
            den = self.den(s)
            e = (self.edges - s["p"] * self.mu0) / den
            w = np.diff(e)
            dens = self.counts / self.ntot / np.maximum(w, 1e-9)
            P1 = []
            for i in range(len(self.counts)):
                x0, x1 = e[i] + 0.07 * w[i], e[i + 1] - 0.07 * w[i]
                pts = [hist.x_to_point(x0), hist.x_to_point(x1), hist.x_to_point(x1, dens[i]),
                       hist.x_to_point(x0, dens[i]), hist.x_to_point(x0)]
                tmp = VMobject().set_points_as_corners(pts)
                P1.append(np.array(tmp.get_points()))
        ops0 = [float(c.get_fill_opacity()) for c in self.content]
        s0 = dict(s)

        def upd(m, alpha):
            a = smooth(alpha)
            f = smooth(min(1.0, alpha / 0.5))
            for key in ("fr", "mk", "br", "ro"):
                self.state[key] = s0[key] * (1 - f)
            self.render_frame_only()
            fade = 1 - smooth(float(np.clip((alpha - 0.7) / 0.3, 0, 1)))
            for i, c in enumerate(self.content):
                if self.kind == "dots":
                    c.move_to(P0[i] + (P1[i] - P0[i]) * a)
                else:
                    if len(P0[i]) == len(P1[i]):
                        c.set_points(P0[i] + (P1[i] - P0[i]) * a)
                c.set_fill(opacity=ops0[i] * fade)

        return ComponentAnimation(self, upd, run_time=run_time, rate_func=linear)

    def render_frame_only(self):
        """Opacities of the non-content parts (used while the content is flying)."""
        s, dim = self.state, self.state["dim"]
        fr = s["fr"] * dim
        self.axis.set_stroke(opacity=fr)
        self.caption.set_opacity(fr)
        for grp in self.tick_layer:
            for t in grp:
                t[0].set_stroke(opacity=min(fr, t[0].get_stroke_opacity()))
                t[1].set_opacity(min(fr, t[1].get_fill_opacity()))
        self.mline.set_stroke(opacity=s["mk"] * dim)
        self.mtri.set_fill(opacity=s["mk"] * dim)
        self.bracket.set_stroke(opacity=s["br"] * dim)
        self.readouts.set_opacity(s["ro"] * dim)


# =============================================================================
# Other pieces
# =============================================================================


def make_target_panel(width: float = 4.8, peak: float = 1.45):
    """The unit-Gaussian target: dashed INK outline on a [-4.5, 4.5] axis."""
    lo, hi = COMMON
    X = lambda v: (v - lo) / (hi - lo) * width - width / 2
    axis = Line(LEFT * width / 2, RIGHT * width / 2, color=AXIS, stroke_width=2)
    ticks = VGroup(*[VGroup(Line(ORIGIN, DOWN * 0.07, color=AXIS, stroke_width=2).move_to([X(v), -0.035, 0]),
                            txt(fmt_tick(v), size=SIZE_TINY, color=DIM).move_to([X(v), -0.27, 0]))
                     for v in COMMON_TICKS])
    curve = gauss_curve(X, 0.0, lambda x: peak * np.exp(-x * x / 2), lo, hi)
    dashed = DashedVMobject(curve, num_dashes=44, dashed_ratio=0.55).set_stroke(INK, 3, 1)
    c1 = txt("target", size=SIZE_SMALL, color=DIM)
    c2 = txt("unit Gaussian", size=SIZE_SMALL, color=INK, weight=SEMIBOLD).next_to(c1, RIGHT, buff=0.2)
    align_baselines(c1, c2)
    cap = VGroup(c1, c2)
    cap.shift(RIGHT * (-width / 2 - cap.get_left()[0]) + UP * (peak + 0.42 - text_baseline(c1)))
    lab = math(r"\mathcal{N}(0,\,1)", font_size=SIZE_LABEL, color=INK).move_to([X(3.0), 0.62, 0])
    g = VGroup(axis, ticks, dashed, cap, lab)
    g.axis, g.ticks, g.dashed, g.cap, g.lab = axis, ticks, dashed, cap, lab
    return g


def paper_parts():
    """paper_card motif (storyboard): PANEL card, DIM authors line, INK title (2 lines)."""
    a1 = txt("Ioffe & Szegedy", size=SIZE_SMALL, color=DIM)
    a2 = txt("·  Google", size=SIZE_SMALL, color=DIM)
    a3 = txt("·  2015", size=SIZE_SMALL, color=DIM)
    authors = VGroup(a1, a2, a3).arrange(RIGHT, buff=0.16)
    align_baselines(a1, a2, a3)
    t1a = txt("Batch Normalization:", size=SIZE_LABEL, color=INK, weight=SEMIBOLD)
    t1b = txt("Accelerating Deep Network", size=SIZE_LABEL, color=INK).next_to(t1a, RIGHT, buff=0.16)
    align_baselines(t1a, t1b)
    t2 = txt("Training by Reducing Internal Covariate Shift", size=SIZE_LABEL, color=INK)
    l1 = VGroup(t1a, t1b)
    body = VGroup(authors, l1, t2).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
    t2.shift(UP * 0.06)
    bg = panel(body, buff=0.34, color=PANEL, stroke=GRID)
    return dict(bg=bg, a1=a1, a2=a2, a3=a3, t1a=t1a, t1b=t1b, t2=t2, body=body)


def parked_card():
    """The compact card that stays top-right for the rest of the chapter."""
    a1 = txt("Ioffe & Szegedy", size=SIZE_SMALL, color=DIM)
    a3 = txt("·  2015", size=SIZE_SMALL, color=DIM).next_to(a1, RIGHT, buff=0.16)
    align_baselines(a1, a3)
    t = txt("Batch Normalization", size=SIZE_LABEL, color=INK, weight=SEMIBOLD)
    body = VGroup(VGroup(a1, a3), t).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
    bg = panel(body, buff=0.22, color=PANEL, stroke=GRID)
    g = VGroup(bg, a1, a3, t)
    g.scale(0.86).to_corner(UR, buff=0.3)
    g.bg, g.a1, g.a3, g.title = bg, a1, a3, t
    return g


def main_graph() -> ComputeGraph:
    """bn_compute_graph() plus the preceding Linear layer's W on the left; eps in MUTED."""
    nodes = {
        "W": dict(label="W", pos=(-7.6, 0.0), color=WEIGHT, tag=r"\mathrm{Linear}", tag_color=DIM),
        "x": dict(label="x", pos=(-6.0, 0.0), color=ACT),
        "mean": dict(label=r"\mathrm{mean}", pos=(-4.3, 1.3), color=STAT, tag=r"\mu_{\mathcal{B}}"),
        "minus": dict(label="-", pos=(-2.6, 0.0)),
        "square": dict(label=r"(\cdot)^2", pos=(-1.0, 1.3)),
        "var": dict(label=r"\mathrm{mean}", pos=(0.6, 1.3), color=STAT, tag=r"\sigma_{\mathcal{B}}^{2}"),
        "eps": dict(label=r"+\epsilon", pos=(2.1, 1.3), color=MUTED),
        "sqrt": dict(label=r"\sqrt{\cdot}", pos=(3.5, 1.3), color=STAT),
        "divide": dict(label=r"\div", pos=(4.6, 0.0)),
        "xhat": dict(label=r"\hat{x}", pos=(6.1, 0.0), color=XHAT),
    }
    edges = [("W", "x"), ("x", "mean"), ("x", "minus"), ("mean", "minus"), ("minus", "square"), ("square", "var"),
             ("var", "eps"), ("eps", "sqrt"), ("sqrt", "divide"), ("minus", "divide"), ("divide", "xhat")]
    g = ComputeGraph(nodes, edges)
    # sigma_B labels the sqrt's OUTPUT (the edge into the divide), i.e. sqrt(sigma_B^2 + eps)
    e = g.edge("sqrt", "divide")
    a, b_ = e.get_start(), e.get_end()
    d = (b_ - a) / np.linalg.norm(b_ - a)
    nrm = np.array([-d[1], d[0], 0.0])
    if nrm[0] < 0:
        nrm = -nrm   # upper-right side of the down-right edge
    g.sig_tag = math(r"\sigma_{\mathcal{B}}", font_size=SIZE_SMALL, color=STAT).move_to(a + 0.7 * (b_ - a) + 0.3 * nrm)
    g.tags.add(g.sig_tag)
    g.add(g.sig_tag)
    g.node("W")[2].shift(UP * 0.08)   # 'Linear' tag clear of the gradient halo
    g.scale(0.87)
    return g


def edge_of(g: ComputeGraph, a: str, b: str) -> Arrow:
    return g.edge_map[(a, b)] if (a, b) in g.edge_map else g.edge_map[(b, a)]


def light_path(g: ComputeGraph, path, run_time: float = 1.0, color=GRAD, width_add: float = 0.6) -> Animation:
    """A GRAD dot runs node to node along `path`; each edge it crosses turns GRAD and stays lit
    (uniform brightness, no magnitudes); nodes glow as it passes."""
    segs = list(zip(path[:-1], path[1:]))
    pts, arrows = [], []
    for s_, t_ in segs:
        ns, nt = g.node(s_)[0], g.node(t_)[0]
        pts.append((box_exit(ns, nt.get_center()), box_exit(nt, ns.get_center())))
        arrows.append(edge_of(g, s_, t_))
    c0 = [ManimColor(a.get_stroke_color()) for a in arrows]
    w0 = [a.get_stroke_width() for a in arrows]
    dot = Dot(radius=0.075, color=color, fill_opacity=0)
    glow = Dot(radius=0.19, color=color, fill_opacity=0)
    boxes = {n: g.node(n)[0] for n in path}
    orig = {n: (ManimColor(b.get_stroke_color()), b.get_stroke_width()) for n, b in boxes.items()}
    n = len(segs)
    hl = ManimColor(color)

    def upd(m, a):
        T = a * n
        k = min(int(T), n - 1)
        f = T - k
        p0, p1 = pts[k]
        pos = p0 + (p1 - p0) * smooth(min(f, 1.0))
        live = 1.0 if 0 < a < 1 else 0.0
        dot.move_to(pos).set_fill(opacity=live)
        glow.move_to(pos).set_fill(opacity=0.3 * live)
        for i, ar in enumerate(arrows):
            t = float(np.clip(T - i, 0, 1))
            ar.set_color(interpolate_color(c0[i], hl, t))
            ar.set_stroke(width=w0[i] + width_add * t)
        for j, nm in enumerate(path):
            t = max(0.0, 1 - abs(T - j) / 0.6) * live
            cc, ww = orig[nm]
            boxes[nm].set_stroke(interpolate_color(cc, hl, t), width=ww + 2 * t)

    def done(m):
        for nm, b in boxes.items():
            b.set_stroke(orig[nm][0], width=orig[nm][1])

    return ComponentAnimation(g, upd, temps=[glow, dot], on_finish=done, run_time=run_time)


def node_wave(g: ComputeGraph, names, color=INK, run_time: float = 1.4) -> Animation:
    """Op nodes brighten one after another (a 'these are ordinary nodes' roll call)."""
    boxes = [g.node(n)[0] for n in names]
    orig = [(ManimColor(b.get_stroke_color()), b.get_stroke_width()) for b in boxes]
    N = len(boxes)
    hl = ManimColor(color)

    def upd(m, a):
        for i, (b, (c0, w0)) in enumerate(zip(boxes, orig)):
            t = max(0.0, 1 - abs(a * (N + 1) - (i + 1)) / 1.3) if 0 < a < 1 else 0.0
            b.set_stroke(interpolate_color(c0, hl, t), width=w0 + 2.5 * t)

    def done(m):
        for b, (c0, w0) in zip(boxes, orig):
            b.set_stroke(c0, width=w0)

    return ComponentAnimation(g, upd, on_finish=done, run_time=run_time)


def mini_graph(inside: bool) -> ComputeGraph:
    """b06 panel graphs: x -> (+b) -> (-) -> x_hat, with the mean either a detached
    constant (outside backprop) or a real node fed by (+b) (inside the graph)."""
    lab = lambda e, c=INK: math(e, font_size=SIZE_SMALL, color=c)
    nodes = {
        "x": dict(label=lab("x", ACT), pos=(-2.6, 0.0), color=ACT),
        "addb": dict(label=math(r"+\,b", font_size=SIZE_SMALL, tex_to_color={"b": WEIGHT}), pos=(-1.35, 0.0),
                     color=WEIGHT),
        "minus": dict(label=lab("-"), pos=(0.75, 0.0)),
        "xhat": dict(label=lab(r"\hat{x}", XHAT), pos=(1.95, 0.0), color=XHAT),
    }
    if inside:
        nodes["mu"] = dict(label=lab(r"\mathrm{mean}", STAT), pos=(-0.3, 0.85), color=STAT)
        edges = [("x", "addb"), ("addb", "minus"), ("addb", "mu"), ("mu", "minus"), ("minus", "xhat")]
    else:
        nodes["mu"] = dict(label=lab(r"\mu", MUTED), pos=(-0.3, 0.85), color=MUTED)
        edges = [("x", "addb"), ("addb", "minus"), ("mu", "minus"), ("minus", "xhat")]
    g = ComputeGraph(nodes, edges, node_w=0.78, node_h=0.5)
    if not inside:
        # the mean IS recomputed from x + b going forward (dashed: forward only), but backprop
        # treats it as a constant, so no gradient path runs back through it
        ab, mu = g.node("addb")[0], g.node("mu")[0]
        p0, p1 = box_exit(ab, mu.get_center()), box_exit(mu, ab.get_center())
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        line = DashedLine(p0, p1 - u * 0.11, dash_length=0.07, dashed_ratio=0.55, color=MUTED, stroke_width=2.5)
        tip = Triangle(fill_color=MUTED, fill_opacity=1, stroke_width=0).scale(0.075)
        tip.rotate(np.arctan2(u[1], u[0]) - PI / 2).move_to(p1 - u * 0.065)
        g.fwd = VGroup(line, tip)
        t1 = txt("recomputed, but", size=SIZE_SMALL, color=DIM)
        t2 = txt("constant to backprop", size=SIZE_SMALL, color=DIM)
        g.mu_tag = VGroup(t1, t2).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        g.mu_tag.next_to(mu, RIGHT, buff=0.16).shift(UP * 0.06)
        g.add(g.fwd, g.mu_tag)
    return g


def place_mini(g: ComputeGraph, cx: float, y: float = -1.42) -> ComputeGraph:
    """Put a b06 mini graph in its half: the x node at cx - 2.85, the main row at y."""
    xn = g.node("x")[0]
    g.shift(np.array([cx - 2.85, y, 0]) - xn.get_center())
    return g


class BiasChip(VGroup):
    """WEIGHT chip 'b = +N' with a bar that grows N units to the right."""

    def __init__(self, unit: float = 0.26):
        super().__init__()
        self.unit = unit
        self.lab = math("b =", font_size=SIZE_SMALL, tex_to_color={"b": WEIGHT})
        self.num = LiveNumber(0, fmt=lambda v: f"{v:+.0f}", size=SIZE_SMALL, color=INK)
        self.num.next_to(self.lab, RIGHT, buff=0.1).align_baseline(self.lab)
        self.box = RoundedRectangle(width=1.35, height=0.46, corner_radius=0.12, stroke_color=WEIGHT,
                                    stroke_width=2, fill_color=WEIGHT, fill_opacity=0.12)
        self.box.move_to(VGroup(self.lab, self.num)).shift(RIGHT * 0.05)
        self.lab.shift(LEFT * 0.08)
        self.num.shift(LEFT * 0.08)
        self.bar = Rectangle(width=0.001, height=0.16, stroke_width=0, fill_color=WEIGHT, fill_opacity=0.85)
        self.track = Line(ORIGIN, RIGHT * 3.4, color=FAINT, stroke_width=2)
        self.add(self.track, self.bar, self.box, self.lab, self.num)
        self._place()
        self.value = 0

    def place_box_at(self, p):
        self.shift(np.asarray(p, float) - self.box.get_center())
        self._place()
        self.set_value(0)
        return self

    def _place(self):
        x0 = self.box.get_right()[0] + 0.15
        self.track.put_start_and_end_on([x0, self.box.get_y(), 0], [x0 + 3.4, self.box.get_y(), 0])
        self.x0 = x0

    def set_value(self, v: float):
        self.value = v
        self.num.set_value(v)
        w = max(self.unit * abs(v), 0.001)
        self.bar.stretch_to_fit_width(w).move_to([self.x0 + w / 2, self.box.get_y(), 0])
        return self


class PushLoop(VGroup):
    """Updater-driven 'gradient descent keeps pushing': GRAD dots travel the given polyline
    and every arrival bumps the bias chip by +1. Runs through plays and waits."""

    def __init__(self, pts, chip: BiasChip, starts, travel: float = 0.55, flash: Mobject | None = None):
        super().__init__()
        self.path = VMobject().set_points_as_corners(pts)
        self.chip, self.starts, self.travel = chip, list(starts), travel
        self.dot = Dot(radius=0.07, color=GRAD, fill_opacity=0)
        self.glow = Dot(radius=0.17, color=GRAD, fill_opacity=0)
        self.add(chip, self.glow, self.dot)
        self.flash, self.fl = flash, 0.0   # e.g. "x_hat unchanged": lights up on every bump
        if flash is not None:
            flash.set_opacity(0.35)
            self.add(flash)
        self.t = 0.0
        self.bump = 0.0
        self.add_updater(PushLoop._tick)

    def _tick(self, dt):
        self.t += dt
        t = self.t
        active = [s for s in self.starts if s <= t < s + self.travel]
        if active:
            f = (t - active[-1]) / self.travel
            p = self.path.point_from_proportion(smooth(min(max(f, 0), 1)))
            op = min(1.0, f / 0.08, (1 - f) / 0.08)
            self.dot.move_to(p).set_fill(opacity=op)
            self.glow.move_to(p).set_fill(opacity=0.3 * op)
        else:
            self.dot.set_fill(opacity=0)
            self.glow.set_fill(opacity=0)
        n = sum(1 for s in self.starts if s + self.travel <= t)
        if n != self.chip.value:
            self.chip.set_value(n)
            self.bump = 1.0
            self.fl = 1.0
        self.bump = max(0.0, self.bump - dt / 0.25)
        self.fl = max(0.0, self.fl - dt / 0.45)
        self.chip.box.set_stroke(interpolate_color(ManimColor(WEIGHT), ManimColor(GRAD), self.bump),
                                 width=2 + 2 * self.bump)
        if self.flash is not None:
            self.flash.set_opacity(0.35 + 0.65 * min(1.0, self.fl * 1.6))

    def stop(self):
        self.clear_updaters()
        self.dot.set_fill(opacity=0)
        self.glow.set_fill(opacity=0)


class RouteLoop(VGroup):
    """Right half of the b06 panel, on a loop: the gradient comes back from x_hat, splits at
    the minus node, and reaches +b twice: directly (a '+ direct' nudge) and through the mean
    node (a '- via mean' nudge). The two nudges are held, then meet and cancel; the bias chip
    flashes and a DIM 'net push on b: 0' appears after the first cancel. No formulas.
    Phases are in seconds (one cycle = PERIOD); `starts` are cycle start times."""

    T_IN, T_SPLIT, T_FADE, T_HOLD, T_CANCEL = 0.3, 0.5, 0.12, 0.8, 0.3
    PERIOD = T_IN + T_SPLIT + T_FADE + T_HOLD + T_CANCEL   # 2.02 s

    def __init__(self, g: ComputeGraph, chip: BiasChip, starts):
        super().__init__()
        xr, mr, mur, ar_ = g.node("xhat")[0], g.node("minus")[0], g.node("mu")[0], g.node("addb")[0]
        self.p_in = (box_exit(xr, mr.get_center()), box_exit(mr, xr.get_center()))
        self.p_direct = (box_exit(mr, ar_.get_center()), box_exit(ar_, mr.get_center()))
        self.via = VMobject().set_points_as_corners([box_exit(mr, mur.get_center()), box_exit(mur, mr.get_center()),
                                                     box_exit(mur, ar_.get_center()), box_exit(ar_, mur.get_center())])
        self.mur, self.chip, self.starts = mur, chip, list(starts)
        self.mu_orig = (ManimColor(mur.get_stroke_color()), mur.get_stroke_width())
        self.dots = [Dot(radius=0.07, color=GRAD, fill_opacity=0) for _ in range(3)]
        self.ring = Circle(radius=0.3, stroke_color=INK, stroke_width=3, stroke_opacity=0).move_to(ar_)
        self.ar_ = ar_
        c = np.array([ar_.get_x(), ar_.get_bottom()[1] - 0.25, 0])
        self.c = c

        def nudge(sgn: int, sym: str) -> VGroup:
            a = Arrow(c + sgn * RIGHT * 0.06, c + sgn * RIGHT * 0.56, buff=0, color=GRAD, stroke_width=5,
                      tip_length=0.15, max_tip_length_to_length_ratio=0.4)
            s = txt(sym, size=SIZE_LABEL, color=GRAD, weight=BOLD).move_to(c + sgn * RIGHT * 0.75)
            return VGroup(a, s)

        def word(sgn: int, s: str, shape: VGroup) -> Text:   # under its arrow, the pair kept apart
            t = txt(s, size=SIZE_SMALL, color=DIM)
            edge = LEFT if sgn > 0 else RIGHT
            return t.move_to(c + sgn * RIGHT * 0.17 + DOWN * 0.28, aligned_edge=edge)

        self.base = [nudge(+1, "+"), nudge(-1, "−")]
        self.words = [word(+1, "direct", self.base[0]), word(-1, "via mean", self.base[1])]
        self.nudges = [m.copy().set_opacity(0) for m in self.base]
        for w in self.words:
            w.set_opacity(0)
        self.net = txt("net push on b: 0", size=SIZE_SMALL, color=DIM)
        self.net.move_to([chip.x0, chip.box.get_y() - 0.36, 0], aligned_edge=LEFT).set_opacity(0)
        self.add(self.ring, *self.nudges, *self.words, self.net, *self.dots)
        self.t = 0.0
        self.add_updater(RouteLoop._tick)

    def _tick(self, dt):
        self.t += dt
        T = self.t
        t1 = self.T_IN
        t2 = t1 + self.T_SPLIT
        t3 = t2 + self.T_FADE
        t4 = t3 + self.T_HOLD
        t5 = t4 + self.T_CANCEL
        active = [s for s in self.starts if s <= T < s + t5]
        for d in self.dots:
            d.set_fill(opacity=0)
        self.ring.set_stroke(opacity=0)
        for n in self.nudges:
            n.set_opacity(0)
        for w in self.words:
            w.set_opacity(0)
        glow, chip_fl = 0.0, 0.0
        if active:
            u = T - active[-1]
            d0, d1, d2 = self.dots
            if u < t1:
                f = smooth(u / self.T_IN)
                d0.move_to(self.p_in[0] + (self.p_in[1] - self.p_in[0]) * f).set_fill(opacity=1)
            elif u < t2:
                f = smooth((u - t1) / self.T_SPLIT)
                d1.move_to(self.p_direct[0] + (self.p_direct[1] - self.p_direct[0]) * f).set_fill(opacity=1)
                d2.move_to(self.via.point_from_proportion(f)).set_fill(opacity=1)
            glow = max(0.0, 1 - abs(u - (t1 + 0.5 * self.T_SPLIT)) / 0.3)
            if t2 - 0.02 <= u < t4:   # the two nudges arrive and are held: + (direct), - (via mean)
                op = smooth(min(1.0, (u - t2 + 0.02) / self.T_FADE))
                for n, b in zip(self.nudges, self.base):
                    n.become(b.copy().set_opacity(op))
                for w in self.words:
                    w.set_opacity(op)
            elif t4 <= u < t5:        # ...and cancel
                f = (u - t4) / self.T_CANCEL
                for n, b in zip(self.nudges, self.base):
                    n.become(b.copy().scale(1 - 0.8 * f, about_point=self.c).set_opacity(1 - f))
                for w in self.words:
                    w.set_opacity(1 - f)
                self.ring.set_width(0.5 + 0.9 * f).move_to(self.ar_).set_stroke(opacity=max(0.0, 1 - f))
                chip_fl = 1 - f
        if self.starts and T >= self.starts[0] + t4:
            self.net.set_opacity(smooth(min(1.0, (T - self.starts[0] - t4) / 0.3)))
        self.mur.set_stroke(interpolate_color(self.mu_orig[0], ManimColor(GRAD), glow),
                            width=self.mu_orig[1] + 2.5 * glow)
        self.chip.box.set_stroke(interpolate_color(ManimColor(WEIGHT), ManimColor(INK), chip_fl),
                                 width=2 + 2 * chip_fl)

    def stop(self):
        self.clear_updaters()
        for d in self.dots:
            d.set_fill(opacity=0)
        self.ring.set_stroke(opacity=0)
        for n in self.nudges:
            n.set_opacity(0)
        for w in self.words:
            w.set_opacity(0)
        self.mur.set_stroke(self.mu_orig[0], width=self.mu_orig[1])


def corridor_path(start, end, waypoints):
    """path_func for Transform: the shape morphs as usual, but its centre travels a smooth
    curve start -> waypoints -> end (used to fly glyphs between the graph's two rows)."""
    curve = VMobject().set_points_smoothly([np.asarray(start, float), *[np.asarray(w, float) for w in waypoints],
                                            np.asarray(end, float)])
    s0, e0 = np.asarray(start, float), np.asarray(end, float)

    def f(sp, ep, a):
        base = sp + (ep - sp) * a
        return base + (curve.point_from_proportion(float(np.clip(a, 0, 1))) - (s0 + (e0 - s0) * a))

    return f


# =============================================================================
# The scene
# =============================================================================


class Ch04BigIdea(NarratedScene):
    chapter = "ch04"

    def sync(self, b, when, lead: float = 0.0, nth: int = 1):
        t = b.at(when, nth) if isinstance(when, str) else float(when)
        b.wait_until(max(0.0, t - lead))

    def construct(self):
        self.title_card(hold=0.5)

        # ---------------------------------------------------------------------
        # b01  paper card
        # ---------------------------------------------------------------------
        with self.beat("b01") as b:
            P = paper_parts()
            card = VGroup(P["bg"], P["body"]).scale(1.18).move_to(UP * 0.25)
            ul = underline(P["t1a"], buff=0.07, width=2.5)
            self.play(FadeIn(P["bg"], scale=0.97), Write(P["t1a"]), Write(P["t1b"]),
                      Write(P["t2"], rate_func=delayed(0.25)), run_time=1.5)
            self.sync(b, "batch normalization", lead=0.0)
            self.play(Create(ul), run_time=0.6)
            self.sync(b, "Ioffe", lead=0.15)
            self.play(FadeIn(P["a1"], shift=0.12 * UP), run_time=0.5)
            self.sync(b, "Google", lead=0.1)
            self.play(FadeIn(P["a2"], shift=0.12 * UP), run_time=0.45)
            self.sync(b, "twenty fifteen", lead=0.05)
            self.play(FadeIn(P["a3"], shift=0.12 * UP, scale=1.2), run_time=0.45)

        # ---------------------------------------------------------------------
        # b02  three badly behaved distributions + the target
        # ---------------------------------------------------------------------
        with self.beat("b02") as b:
            pc = parked_card()
            quick = lambda t: smooth(min(1.0, t / 0.35))   # subtitle gone before the card moves far
            t1a = P["t1a"]
            colon = t1a[-1]                      # the ':' has no partner in the parked title
            title_body = VGroup(*t1a[:-1])
            self.remove(t1a)
            self.add(title_body, colon)
            self.play(ReplacementTransform(P["bg"], pc.bg), ReplacementTransform(P["a1"], pc.a1),
                      ReplacementTransform(P["a3"], pc.a3), TransformMatchingShapes(title_body, pc.title),
                      FadeOut(colon, rate_func=quick),
                      FadeOut(P["a2"], rate_func=quick), FadeOut(P["t1b"], rate_func=quick),
                      FadeOut(P["t2"], rate_func=quick), FadeOut(ul, rate_func=quick), run_time=0.9)
            self.remove(pc.bg, pc.a1, pc.a3, pc.title)
            self.add(pc)
            self.card = pc

            rows = [
                DistRow("dots", "off-centre", "one neuron, 32 examples", (-8.5, 4.5), [-8, -6, -4, -2, 0, 2, 4],
                        MU1, SD1, values=X1),
                # rows 2-3 are pooled histograms (102,400 values = 1,024 examples x 100 neurons)
                DistRow("hist", "too wide", "layer 1, gain 3 · 100 neurons pooled", (-15, 15), [-10, -5, 0, 5, 10],
                        P_WIDE["mean"], P_WIDE["std"], edges=P_WIDE["hist"]["edges"], counts=P_WIDE["hist"]["counts"]),
                DistRow("hist", "too narrow", "layer 2, gain 0.5 · 100 neurons pooled", (-1, 1),
                        [-0.8, -0.4, 0, 0.4, 0.8], P_NARROW["mean"], P_NARROW["std"], edges=P_NARROW["hist"]["edges"],
                        counts=P_NARROW["hist"]["counts"]),
            ]
            for r, y in zip(rows, (1.52, -0.55, -2.62)):
                r.shift(RIGHT * (-4.15 - r.axis.get_x()) + UP * (y - r.axis.get_y()))
                r.state.update(fr=0.0, ct=0.0, g=0.0, ro=0.0)
                r.render()
                self.add(r)
            self.rows = rows
            self.play(*[r.tween(fr=1, ct=1, g=1, ro=1, lag=0.18 * i, run_time=1.5) for i, r in enumerate(rows)],
                      run_time=1.5)

            tgt = make_target_panel()
            tgt.shift(RIGHT * (4.0 + TGT_DX - tgt.axis.get_x()) + UP * (-1.05 - tgt.axis.get_y()))
            self.tgt = tgt
            self.sync(b, "unit Gaussian", lead=0.1)
            # the target, and a copy of it on every row in that row's own units: a thin spike on the
            # +-10 'too wide' axis, a broad hump running off the +-0.8 'too narrow' axis. Each row's
            # problem number pulses as its reference appears (mu off-centre, sigma too big / too small).
            self.play(FadeIn(tgt.axis), FadeIn(tgt.ticks), Create(tgt.dashed), FadeIn(tgt.cap, shift=0.08 * UP),
                      FadeIn(tgt.lab, rate_func=delayed(0.4)), *[r.tween(rf=1, run_time=1.0) for r in rows],
                      pulse_readout(rows[0].ro_mu), pulse_readout(rows[1].ro_sd), pulse_readout(rows[2].ro_sd),
                      run_time=1.0)
            self.remove(tgt.axis, tgt.ticks, tgt.dashed, tgt.cap, tgt.lab)
            self.add(tgt)

            sx = 0.12 + SPINE_DX
            spine = VMobject(stroke_color=DIM, stroke_width=3, stroke_opacity=0.5).set_points_as_corners(
                [[sx - 0.17, 2.45, 0], [sx, 2.45, 0], [sx, -2.95, 0], [sx - 0.17, -2.95, 0]])
            soft = Arrow([sx, -0.38, 0], [sx + 1.3, -0.38, 0], buff=0, stroke_width=7, color=DIM,
                         max_tip_length_to_length_ratio=0.3, tip_length=0.26).set_opacity(0.45)
            self.play(Create(spine), GrowArrow(soft), run_time=0.8)

            dial = GainDial(5 / 3, vmin=0, vmax=3, radius=0.44).move_to([0.82 + SPINE_DX, 1.15, 0])
            self.sync(b, "coax", lead=0.35)
            self.play(FadeIn(dial, scale=0.9), run_time=0.4)
            self.play(dial.animate_to(3.0), run_time=0.55)
            self.play(dial.animate_to(0.5), run_time=0.65)
            self.play(dial.animate_to(1.0), run_time=0.45)
            self.play(dial.animate_to(5 / 3), run_time=0.45)
            self.sync(b, "Just", lead=0.1)
            std_lab = txt("standardize", size=SIZE_SMALL, color=INK, weight=SEMIBOLD).move_to([1.06 + SPINE_DX, -0.02, 0])
            self.play(dial.animate.set_opacity(0.2), soft.animate.set_opacity(1).set_color(INK),
                      spine.animate.set_stroke(INK, opacity=0.8), FadeIn(std_lab, shift=0.08 * RIGHT), run_time=0.6)
            self.dial, self.spine, self.soft, self.std_lab = dial, spine, soft, std_lab

        # ---------------------------------------------------------------------
        # b03  subtract the mean, divide by the std; everything lands on the target
        # ---------------------------------------------------------------------
        with self.beat("b03", min_dur=12) as b:
            r1, r2, r3 = rows
            F_D = math(r"\hat{x} = \dfrac{x - \mu}{\sigma}", font_size=46, tex_to_color=FORMULA_COLORS)
            F_D.move_to([1.55, 2.68, 0])
            F_C = math(r"\dfrac{x - \mu}{\sigma}", font_size=46, tex_to_color=FORMULA_COLORS)
            F_C.move_to(VGroup(*[F_D[i] for i in (3, 4, 5, 6, 7)]))
            F_B = math(r"x - \mu", font_size=46, tex_to_color=FORMULA_COLORS)
            F_B.move_to(VGroup(F_C[0], F_C[2], F_C[4]))
            F_A = math("x", font_size=46, tex_to_color=FORMULA_COLORS).move_to(F_B[0])

            self.play(FadeOut(dial), r2.tween(dim=0.28, run_time=0.7), r3.tween(dim=0.28, run_time=0.7),
                      Write(F_A, rate_func=delayed(0.3)), run_time=0.7)
            self.play(r1.tween(gm=1, rate=there_and_back, run_time=0.8), Indicate(F_A, color=ACT, scale_factor=1.25),
                      run_time=0.8)

            # subtract the mean (the dots slide onto the faint unit-Gaussian reference)
            self.sync(b, "Subtract", lead=0.15)
            r1.state["mdy"] = 0.55
            self.play(r1.tween(mk=1, mdy=0, run_time=0.5), TransformMatchingGlyphs(F_A, F_B), run_time=0.55)
            self.play(r1.tween(p=1, run_time=1.0), Indicate(F_B[1], color=STAT, scale_factor=1.2),
                      Indicate(F_B[2], color=STAT, scale_factor=1.25), run_time=1.0)

            # divide by the std
            self.sync(b, "divide", lead=0.15)
            self.play(r1.tween(br=1, run_time=0.45), TransformMatchingGlyphs(F_B, F_C), run_time=0.6)
            self.sync(b, "standard", lead=0.0)
            self.play(r1.tween(q=1, run_time=1.1), Indicate(F_C[3], color=STAT, scale_factor=1.25), run_time=1.1)

            # all three onto one unit scale (the references follow the zoom); the others wake up
            self.play(*[r.tween(lo=COMMON[0], hi=COMMON[1], ticks=COMMON_TICKS, dim=1.0, run_time=0.85)
                        for r in rows], run_time=0.85)
            self.sync(b, "Whatever", lead=0.05)
            n2a = txt("BN does this for each neuron separately", size=SIZE_SMALL, color=DIM)
            n2b = txt("(here: pooled for display)", size=SIZE_SMALL, color=DIM)
            note2 = VGroup(n2a, n2b).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            note2.move_to([r3.axis.get_left()[0], -3.48, 0], aligned_edge=LEFT)
            r2.state["mdy"] = r3.state["mdy"] = 0.55
            self.play(r2.tween(mk=1, mdy=0, br=1, run_time=0.45), r3.tween(mk=1, mdy=0, br=1, run_time=0.45),
                      FadeIn(note2, shift=0.1 * UP), run_time=0.45)
            self.note = note2
            self.play(r2.tween(p=1, run_time=0.4), r3.tween(p=1, run_time=0.4), run_time=0.4)
            hat = VGroup(F_D[0], F_D[1], F_D[2]).copy()
            self.play(r2.tween(q=1, run_time=1.35), r3.tween(q=1, run_time=1.35),
                      FadeIn(hat, shift=0.15 * RIGHT, rate_func=delayed(0.15)), run_time=1.35)
            self.remove(F_C, hat)
            self.add(F_D)
            self.formula = F_D

            # land on the dashed unit target, all together (the faint references hand over)
            self.sync(b, "spread", lead=0.2)
            row_targets = [r.make_target() for r in rows]
            flyers = [tgt.dashed.copy() for _ in rows]
            self.add(*flyers)
            self.play(*[ReplacementTransform(f, t, path_arc=0.35) for f, t in zip(flyers, row_targets)],
                      *[r.tween(gb=1, rate=there_and_back, run_time=1.1) for r in rows], run_time=1.1)
            self.row_targets = row_targets
            self.play(*[t.animate(rate_func=there_and_back).set_stroke(width=3.5) for t in row_targets],
                      *[r.tween(rf=0, run_time=0.6) for r in rows], run_time=0.6)
            # clear the right-hand side: the next beat is about shape
            self.play(*[r.tween(ro=0, run_time=0.4) for r in rows], FadeOut(self.tgt), FadeOut(self.soft),
                      FadeOut(self.spine), FadeOut(self.std_lab), run_time=0.4)

        # ---------------------------------------------------------------------
        # b04  moves + resizes, keeps the shape; onto the tanh rail
        # ---------------------------------------------------------------------
        with self.beat("b04", min_dur=7.8) as b:
            # each row's original (b02) data as a MUTED silhouette at its true place on the unit view;
            # meanwhile the three rows slide toward the centre (the right side is empty now)
            shadows = [r.make_shadow() for r in rows]
            self.add(*shadows)   # on top of the rows: the landed outlines draw over the filled result
            movers = [*rows, *shadows, *self.row_targets, self.note]
            self.play(slide_group(rows[0], movers, RIGHT * ROWS_DX, run_time=0.5),
                      *[s.tween(ct=1, run_time=0.5) for s in shadows], run_time=0.5)
            self.sync(b, "moves", lead=0.05)
            self.play(*[s.tween(p=1, run_time=1.1) for s in shadows], run_time=1.1)
            self.sync(b, "resizes", lead=0.05)
            # ...and they turn INK (with a BG halo) as they land exactly on the result
            self.play(*[s.tween(q=1, c=1, run_time=1.0) for s in shadows], run_time=1.0)

            shape_labs = VGroup()
            for r in rows:
                lab = txt("shape preserved", size=SIZE_SMALL, color=INK)
                lab.move_to([r.axis.get_right()[0] + 0.3, r.axis.get_y() + 0.32, 0], aligned_edge=LEFT)  # clear of sigma
                shape_labs.add(lab)
            self.sync(b, "keeps", lead=0.15)
            early = lambda t: smooth(min(1.0, t / 0.6))   # (play() run_time applies to every animation)
            self.play(*[FadeOut(t, rate_func=early) for t in self.row_targets],
                      *[r.tween(c=1, rate=early, run_time=0.8) for r in rows],
                      *[s.tween(ow=4.5, rate=there_and_back, run_time=0.8) for s in shadows],
                      FadeIn(shape_labs, shift=0.06 * UP, lag_ratio=0.12, rate_func=early), run_time=0.8)

            # the rail, built at centre stage (output histogram starts empty and grows)
            rail = TanhPlot(x_max=6, width=5.0, height=2.2, inputs=POOL, zone_label=False, in_height=0.7,
                            out_width=1.1, in_color=XHAT, out_color=ACT, in_y_max=0.52)
            rail.shift(np.array([-0.65, 0.15, 0]) - rail.ax.get_center())
            in_hist = rail.in_hist
            rail.remove(in_hist)
            out_full = rail.out_hist.heights.copy()
            out_zero = np.zeros(rail.out_hist.nb)
            sat_out = float(rail.out_hist.sat)   # % of tanh(standardized pool) beyond |0.97|
            rail.out_hist._apply(out_zero, *rail._out_stats())
            # curve label inside the right band, below the flat top (clear of the y-axis and the
            # dashed |x| = 2.09 lines); the +-2 tick labels step inward, off the dashed lines
            rail.curve_label.move_to(rail.c2p(3.9, 0.55))
            xlabs = list(rail.ax.tick_labels)[:6]   # -6, -4, -2, 2, 4, 6
            xlabs[2].shift(RIGHT * 0.14)
            xlabs[3].shift(LEFT * 0.08)

            self.sync(b, "That's", lead=0.1)
            fast = lambda t: smooth(min(1.0, t / 0.3))
            self.play(FadeOut(shape_labs, rate_func=fast), *[FadeOut(s, rate_func=fast) for s in shadows],
                      FadeOut(self.note, rate_func=fast), FadeIn(rail, rate_func=delayed(0.2)),
                      *[r.drop_to(in_hist, run_time=0.95) for r in rows], FadeIn(in_hist, rate_func=delayed(0.5)),
                      run_time=0.95)
            for r in rows:
                self.remove(r)
            self.remove(*shadows)
            # the 32 standardized values ride through tanh
            rail.out_hist._apply(out_full, *rail._out_stats())
            feed_t = max(1.5, b.at("zone", end=True) + 0.07 - b.elapsed)
            feed = rail.feed(XH1, run_time=feed_t)   # captures the full output shape ...
            rail.out_hist._apply(out_zero, *rail._out_stats())  # ... which then grows from empty
            x0, x1 = rail.c2p(-2, 0)[0], rail.c2p(2, 0)[0]
            yt, yb = rail.c2p(0, 1.15)[1], rail.c2p(0, -1.15)[1]
            band = Rectangle(width=x1 - x0, height=yt - yb, stroke_width=0, fill_color=INK, fill_opacity=0.11)
            band.move_to([(x0 + x1) / 2, (yt + yb) / 2, 0])
            glow = rail.ax.plot(np.tanh, x_range=[-2, 2, 0.02], color=ACT, stroke_width=11).set_stroke(opacity=0.38)
            gold = txt("Goldilocks zone", size=SIZE_SMALL, color=INK, weight=SEMIBOLD).next_to(band, UP, buff=0.12)
            # colour rule: % saturated is DIM below 20%, DANGER at 20% or more
            s1a = txt("saturated:", size=SIZE_SMALL, color=DIM)
            s1b = txt(f"{sat_out:.1f}%", size=SIZE_SMALL, color=INK, weight=SEMIBOLD).next_to(s1a, RIGHT, buff=0.12)
            align_baselines(s1a, s1b)
            s2a = txt("was", size=SIZE_SMALL, color=DIM)
            s2b = txt(f"{SAT_GAIN3:.0f}%", size=SIZE_SMALL, color=DANGER, weight=SEMIBOLD).next_to(s2a, RIGHT, buff=0.12)
            s2c = txt("at gain 3", size=SIZE_SMALL, color=DIM).next_to(s2b, RIGHT, buff=0.12)
            align_baselines(s2a, s2b, s2c)
            sat_ro = VGroup(VGroup(s1a, s1b), VGroup(s2a, s2b, s2c)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            sat_ro.next_to(rail.out_hist.axis_line, DOWN, buff=0.22).align_to(rail.out_hist.axis_line, LEFT)
            gl_t = b.at("Goldilocks") - b.elapsed - 0.2
            d = float(np.clip(gl_t / feed_t, 0.0, 0.8))
            ro_in = lambda t: smooth(float(np.clip((t - 0.55) / 0.2, 0, 1)))   # readable well before b05
            self.play(feed, FadeIn(band, rate_func=delayed(d)), FadeIn(glow, rate_func=delayed(d)),
                      FadeIn(gold, shift=0.08 * UP, rate_func=delayed(d)), FadeIn(sat_ro, rate_func=ro_in),
                      run_time=feed_t)
            self.rail_mobs = [rail, in_hist, band, glow, gold, sat_ro]
            # (the finished rail holds still until the beat's min_dur)

        # ---------------------------------------------------------------------
        # b05  the formula unfolds into a compute graph; backprop flows through
        # ---------------------------------------------------------------------
        with self.beat("b05") as b:
            G = main_graph().move_to([0, -0.05, 0])
            F = self.formula
            self.wait(0.25)   # the finished rail (and its saturated readout) stays a moment longer
            self.play(*[FadeOut(m) for m in self.rail_mobs], run_time=0.6)
            self.play(F.animate.scale(1.15).move_to([0, 0.45, 0]), run_time=0.7)
            # break the formula into top-level glyphs so each can fly to its node
            self.remove(F)
            gl = list(F.submobjects)
            xh = VGroup(gl[0], gl[1])
            self.add(xh, *gl[2:])

            def cp(n, i):
                return G.node(n)[i].copy()

            self.sync(b, "Subtracting", lead=0.1)
            ph1 = [cp("x", 0), cp("minus", 0), cp("mean", 0), cp("mean", 1)]
            ar1 = [G.edge(a, c).copy() for a, c in (("x", "mean"), ("x", "minus"), ("mean", "minus"))]
            t_x, t_minus, t_mu = cp("x", 1), cp("minus", 1), cp("mean", 2)
            for m in ph1:
                m.set_opacity(0)
            self.add(*ph1)
            self.bring_to_front(gl[3], gl[5], gl[7])  # flying glyphs stay above the new boxes
            self.play(*[GrowArrow(a, rate_func=delayed(0.35)) for a in ar1], *[m.animate.set_opacity(1) for m in ph1],
                      ReplacementTransform(gl[3], t_x), ReplacementTransform(gl[5], t_minus),
                      ReplacementTransform(gl[7], t_mu), FadeOut(gl[2], rate_func=lambda t: smooth(min(1.0, t / 0.5))),
                      run_time=1.0)

            # phase 2 follows at once; the bar, sigma and x_hat travel the corridor between the rows
            self.sync(b, "dividing", lead=0.5)
            ph2 = [cp("square", 0), cp("square", 1), cp("var", 0), cp("var", 1), cp("var", 2), cp("eps", 0),
                   cp("eps", 1), cp("sqrt", 0), cp("sqrt", 1), cp("divide", 0), cp("xhat", 0)]
            ar2 = [G.edge(a, c).copy() for a, c in (("minus", "square"), ("square", "var"), ("var", "eps"),
                                                    ("eps", "sqrt"), ("sqrt", "divide"), ("minus", "divide"),
                                                    ("divide", "xhat"))]
            t_sig, t_div, t_xh = G.sig_tag.copy(), cp("divide", 1), cp("xhat", 1)
            for m in ph2:
                m.set_opacity(0)
            self.add(*ph2)
            self.bring_to_front(gl[6], gl[4], xh)
            yc = (G.node("square")[0].get_bottom()[1] + G.node("minus")[0].get_top()[1]) / 2

            def fly(src, dst, x_in, x_out, dy=0.0):
                S, E = src.get_center(), dst.get_center()
                y = yc + dy
                return ReplacementTransform(src, dst, path_func=corridor_path(S, E, [[x_in, y, 0], [x_out, y, 0]]))

            self.play(*[GrowArrow(a, rate_func=delayed(0.3)) for a in ar2],
                      *[m.animate(rate_func=delayed(0.25 + 0.06 * (i % 5))).set_opacity(1) for i, m in enumerate(ph2)],
                      fly(gl[6], t_sig, 1.2, t_sig.get_x() - 0.5, dy=0.06),
                      fly(gl[4], t_div, 1.05, t_div.get_x() - 0.75, dy=-0.14),
                      fly(xh, t_xh, -1.1, t_xh.get_x() - 0.75), run_time=1.4)
            self.remove(*ph1, *ar1, t_x, t_minus, t_mu, *ph2, *ar2, t_sig, t_div, t_xh)
            G.node("W").set_opacity(0)
            G.edge("W", "x").set_opacity(0)
            self.add(G)
            self.G = G

            self.sync(b, "ordinary", lead=0.1)
            self.play(node_wave(G, ["mean", "minus", "square", "var", "sqrt", "divide"], run_time=1.5))
            self.sync(b, "like", lead=0.05)
            self.play(G.node("W").animate.set_opacity(1), G.edge("W", "x").animate.set_opacity(1), run_time=0.5)
            self.play(G.pulse(backward=False, color=ACT, run_time=1.9))
            self.sync(b, "backprop", lead=0.3)
            self.play(G.pulse(backward=True, color=GRAD, run_time=1.5))
            # the gradient reaches W: a GRAD flash that settles to a bright slate halo
            wbox = G.node("W")[0]
            hal_c = interpolate_color(ManimColor(WEIGHT), ManimColor(INK), 0.5)
            halo = VGroup(*[RoundedRectangle(width=wbox.width + d, height=wbox.height + d,
                                             corner_radius=wbox.height / 2 * 0.6 + d / 2, stroke_color=GRAD,
                                             stroke_width=6, stroke_opacity=0).move_to(wbox) for d in (0.12, 0.22)])
            self.add(halo)
            self.bring_to_back(halo)
            self.halo = halo

            def halo_upd(m, a):
                op = smooth(min(1.0, a / 0.3))
                col = interpolate_color(ManimColor(GRAD), hal_c, smooth(float(np.clip((a - 0.45) / 0.55, 0, 1))))
                halo[0].set_stroke(col, opacity=0.6 * op)
                halo[1].set_stroke(col, opacity=0.28 * op)

            self.play(*[edge_of(G, a, c).animate.set_color(GRAD) for a, c in
                        (("divide", "xhat"), ("minus", "divide"), ("x", "minus"), ("W", "x"))],
                      wbox.animate.set_stroke(interpolate_color(ManimColor(WEIGHT), ManimColor(INK), 0.45), width=5),
                      ComponentAnimation(halo, halo_upd, run_time=0.6), run_time=0.6)

        # ---------------------------------------------------------------------
        # b06  the paths through the mean and the std; why it matters
        # ---------------------------------------------------------------------
        with self.beat("b06", min_dur=B06_MIN) as b:
            self.sync(b, "paths", lead=0.1)
            self.play(light_path(G, ["minus", "mean", "x"], run_time=0.9))
            boxA = dashed_box([G.node("mean")])
            labA = txt("also here", size=SIZE_SMALL, color=INK).next_to(boxA, UP, buff=0.1)
            self.play(Create(boxA), FadeIn(labA, shift=0.05 * UP), run_time=0.4)
            self.sync(b, "standard", lead=0.4)
            self.play(light_path(G, ["divide", "sqrt", "eps", "var", "square", "minus"], run_time=0.9))
            boxB = dashed_box([G.node(n) for n in ("square", "var", "eps", "sqrt")])
            labB = txt("also here", size=SIZE_SMALL, color=INK).next_to(boxB, UP, buff=0.14)
            self.play(Create(boxB), FadeIn(labB, shift=0.05 * UP), run_time=0.4)

            # "the paper shows why that matters" (both callouts stay up until 'matters')
            self.sync(b, "paper", lead=0.1)
            self.play(Circumscribe(self.card, color=INK, buff=0.06, time_width=0.6), run_time=0.8)
            pnl = RoundedRectangle(width=13.4, height=3.95, corner_radius=0.2, fill_color=PANEL, fill_opacity=0.92,
                                   stroke_color=GRID, stroke_width=1.5).move_to([0, -1.4, 0])
            div = DashedLine([0, 0.38, 0], [0, -3.18, 0], color=GRID, stroke_width=2, dash_length=0.1)
            tl = txt("normalize outside backprop", size=SIZE_SMALL, color=INK, weight=SEMIBOLD)
            tr = txt("normalize inside the graph", size=SIZE_SMALL, color=INK, weight=SEMIBOLD)
            tl.move_to([-6.35, 0.25, 0], aligned_edge=LEFT)
            tr.move_to([0.35, 0.25, 0], aligned_edge=LEFT)
            tag = schematic_tag(pnl, "illustration", corner=DR).shift(UP * 0.4 + LEFT * 0.2)
            self.sync(b, "matters", lead=0.05)
            self.play(FadeOut(boxA), FadeOut(labA), FadeOut(boxB), FadeOut(labB), FadeOut(self.halo),
                      G.animate.scale(0.78).move_to([-1.25, 1.78, 0]), run_time=0.9)
            self.play(FadeIn(pnl), Create(div), FadeIn(tl), FadeIn(tr), FadeIn(tag), run_time=0.5)

            # left: the mean is recomputed going forward but is a constant to backprop
            gL = place_mini(mini_graph(inside=False), -3.35)
            chipL = BiasChip().place_box_at([gL.node("addb")[0].get_x(), CHIP_Y, 0])
            hL = Histogram(_standardized_samples(P_WIDE, 8000), x_range=(-4, 4), bins=24, width=0.85, height=0.62,
                           color=XHAT, x_ticks=[])
            hL.shift(np.array([gL.node("xhat")[0].get_right()[0] + 0.12, gL.node("xhat")[0].get_bottom()[1], 0])
                     - hL.axis_line.get_start())
            hR = hL.copy()
            u1 = math(r"\hat{x}", font_size=SIZE_SMALL, color=XHAT)
            u2 = txt("unchanged", size=SIZE_SMALL, color=INK).next_to(u1, RIGHT, buff=0.1)
            align_baselines(u1, u2)
            unch = VGroup(u1, u2).next_to(hL, DOWN, buff=0.2).align_to(hL, RIGHT).set_opacity(0.35)
            self.sync(b, "normalize", lead=0.1)
            self.play(FadeIn(gL, lag_ratio=0.05), FadeIn(chipL), FadeIn(hL), FadeIn(unch), run_time=0.8)

            # gradient descent keeps pushing the bias (runs on its own, into b07, until the panel fades)
            xh_b, mi_b, ab_b = gL.node("xhat")[0], gL.node("minus")[0], gL.node("addb")[0]
            pts = [box_exit(xh_b, mi_b.get_center()), box_exit(mi_b, xh_b.get_center()),
                   box_exit(mi_b, ab_b.get_center()), box_exit(ab_b, mi_b.get_center()),
                   ab_b.get_bottom(), chipL.box.get_top()]
            t0 = b.at("gradient") - b.elapsed - 0.1
            stop_at = b.dur - b.elapsed + B07_HOLD
            starts, t, gap = [], t0, 0.82
            while t + 0.55 < stop_at - 0.1:
                starts.append(t)
                t += gap
                gap = max(0.6, gap - 0.04)
            chipL.unit = min(0.26, 3.3 / max(len(starts), 1))   # the bar never leaves its track
            self.remove(chipL, unch)
            loop = PushLoop(pts, chipL, starts, flash=unch)
            self.add(loop)
            self.loop = loop

            # right: the mean is in the graph
            self.sync(b, "Inside", lead=0.2)
            gR = place_mini(mini_graph(inside=True), 3.35)
            chipR = BiasChip().place_box_at([gR.node("addb")[0].get_x(), CHIP_Y, 0])
            hR.shift(np.array([gR.node("xhat")[0].get_right()[0] + 0.12, gR.node("xhat")[0].get_bottom()[1], 0])
                     - hR.axis_line.get_start())
            self.play(FadeIn(gR, lag_ratio=0.05), FadeIn(chipR), FadeIn(hR), run_time=0.5)

            # the gradient routes through the mean node too; '+ direct' and '- via mean' nudges are
            # held at +b, then meet and cancel. Two slow cycles, both done before b07 starts
            # (b06 runs past its audio for this: B06_MIN).
            avail = b.dur - b.elapsed - 0.05
            gap = max(0.0, (avail - 2 * RouteLoop.PERIOD) / 2)
            route = RouteLoop(gR, chipR, [0.0, RouteLoop.PERIOD + gap])
            self.add(route)
            self.route = route
            self.panel_mobs = [pnl, div, tl, tr, tag, gL, hL, gR, chipR, hR]

        # ---------------------------------------------------------------------
        # b07  a mean over which examples? the current batch of 32
        # ---------------------------------------------------------------------
        with self.beat("b07", min_dur=B07_MIN) as b:
            # the (now still) panel holds into "One question left", then clears
            self.sync(b, B07_HOLD)
            self.loop.stop()
            self.route.stop()
            G.generate_target()
            G.target.shift(RIGHT * 2.75 + DOWN * 0.08)
            for a in G.target.arrows:   # forward-pass statistics now: edges back to their resting colour
                a.set_color(MUTED).set_stroke(width=2.5)
            G.target.node("W").set_opacity(0)
            G.target.edge("W", "x").set_opacity(0)
            self.play(*[FadeOut(m) for m in self.panel_mobs], FadeOut(self.loop), FadeOut(self.route),
                      MoveToTarget(G), run_time=0.6)
            self.sync(b, "which", lead=0.1)
            q = txt("?", size=SIZE_H1, color=INK, weight=BOLD).next_to(G.node("mean"), LEFT, buff=0.25)
            self.play(G.node("mean")[0].animate(rate_func=there_and_back).set_stroke(width=6),
                      G.node("var")[0].animate(rate_func=there_and_back).set_stroke(width=6),
                      FadeIn(q, scale=0.6), run_time=0.8)

            # the whole training set: a tall faint column of rows
            n_lines, top_y, bot_y, cx = 160, 2.45, -3.35, -6.15
            pitch = (top_y - bot_y) / (n_lines - 1)
            col = VGroup(*[Line([cx - 0.36, top_y - i * pitch, 0], [cx + 0.36, top_y - i * pitch, 0],
                                stroke_width=1.6, color=MUTED, stroke_opacity=0.55) for i in range(n_lines)])
            ts1 = txt("training set", size=SIZE_SMALL, color=INK, weight=SEMIBOLD)
            ts2 = txt(f"{N_TRAIN:,} examples", size=SIZE_SMALL, color=DIM)
            ts = VGroup(ts1, ts2).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([cx + 0.6, top_y - 0.1, 0],
                                                                                      aligned_edge=UL)
            col_tag = schematic_tag(col, "schematic", corner=DR).shift(RIGHT * 0.5)
            self.sync(b, "whole", lead=0.15)
            self.play(Create(col, lag_ratio=0.01), FadeIn(ts, shift=0.1 * RIGHT), FadeIn(col_tag), run_time=0.9)

            # "far too slow": a scan crawls the column while training is stuck at step 1, waiting
            scan = Rectangle(width=0.86, height=0.3, stroke_width=0, fill_color=INK, fill_opacity=0.2)
            scan.move_to([cx, top_y - 0.1, 0])
            p1 = txt("one full pass ≈", size=SIZE_SMALL, color=DIM)
            p2 = txt(f"{N_BATCHES:,} batches of 32", size=SIZE_SMALL, color=DIM)
            pass_l = VGroup(p1, p2).arrange(DOWN, aligned_edge=LEFT, buff=0.1).next_to(ts, DOWN, buff=0.35,
                                                                                      aligned_edge=LEFT)
            strip = NetworkStrip().scale(0.84).move_to([0.95, -2.62, 0])
            st1 = txt("training step", size=SIZE_SMALL, color=DIM)
            st2 = LiveNumber(1, fmt="{:,.0f}", size=SIZE_SMALL, color=INK, font=SANS)
            st2.next_to(st1, RIGHT, buff=0.15).align_baseline(text_baseline(st1))
            step = VGroup(st1, st2).move_to([STEP_X, strip.get_top()[1] + 0.38, 0], aligned_edge=LEFT)
            wait_t = txt(f"waiting: μ over {N_TRAIN:,} examples…", size=SIZE_SMALL, color=DIM)
            two_dig = LiveNumber(40, fmt="{:,.0f}", size=SIZE_SMALL, font=SANS)   # room for the ticking count
            wait_t.move_to([st2.get_left()[0] + two_dig.width + 0.4, 0, 0], aligned_edge=LEFT)
            align_baselines(st1, wait_t)
            breathe = lambda t: float(np.sin(2 * np.pi * t) ** 2)   # two slow pulses: still reading...
            self.sync(b, "far", lead=0.1)
            self.play(FadeIn(scan), FadeIn(pass_l, shift=0.06 * UP), FadeIn(strip, lag_ratio=0.01),
                      FadeIn(step), FadeIn(wait_t, shift=0.06 * UP), run_time=0.45)
            crawl = max(1.0, b.at("so") - 0.05 - b.elapsed)
            self.play(scan.animate(rate_func=linear).shift(DOWN * 1.0),
                      G.node("mean")[0].animate(rate_func=breathe).set_stroke(width=6),
                      G.node("var")[0].animate(rate_func=breathe).set_stroke(width=6),
                      wait_t.animate(rate_func=breathe).set_opacity(0.4), run_time=crawl)

            # "so batch norm uses": the graph becomes one gold BN block, which flies into slot 1
            slot = strip.slots[0]
            gc = G.get_center()
            blk = bn_block(0.62, 1.0).move_to(gc)
            self.play(G.animate.scale(0.12).move_to(gc).set_opacity(0), FadeIn(blk, scale=0.3), FadeOut(scan),
                      FadeOut(q), FadeOut(pass_l), run_time=0.6)
            self.remove(G)
            tgt_blk = bn_block(0.44, 1.9 * 0.55).scale(0.84).move_to(slot)  # same proportions as the strip's
            ring = slot.copy().set_stroke(STAT, width=3, opacity=1)
            self.sync(b, "norm", lead=0.05)
            self.play(Transform(blk, tgt_blk, path_arc=-0.5), run_time=0.6)
            self.play(slot.animate.set_stroke(opacity=0), ring.animate.scale(1.6).set_stroke(opacity=0),
                      run_time=0.3, rate_func=linear)
            self.remove(ring)

            # "the current batch": 32 random rows light up, then gather into the batch
            rng = np.random.default_rng(32)
            pick = sorted(rng.choice(n_lines, 32, replace=False))
            M = BatchMatrix(np.asarray(BNM["x"], float), width=7.0)
            M.move_to([M_POS[0], M_POS[1], 0])
            left = M.frame.get_left()[0]
            stack_cx = left + 0.36
            rows_y = [M.cell_center(i, 0)[1] for i in range(32)]
            lit = [col[i].copy().set_stroke(STAT, width=2.6, opacity=1) for i in pick]
            self.sync(b, "current", lead=0.0)
            self.play(*[FadeIn(l_, rate_func=delayed(0.02 * k)) for k, l_ in enumerate(lit)], run_time=0.6)
            stack = [Line([stack_cx - 0.36, y, 0], [stack_cx + 0.36, y, 0], stroke_width=3.2, color=STAT)
                     for y in rows_y]
            blab = txt("the batch (32)", size=SIZE_SMALL, color=STAT, weight=SEMIBOLD)
            bsub = txt(f"32 of {N_TRAIN:,}", size=SIZE_SMALL, color=DIM)
            bl = VGroup(blab, bsub).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
            bl.next_to(VGroup(*stack), RIGHT, buff=0.3)
            self.play(*[ReplacementTransform(l_, s_, rate_func=delayed(0.012 * k)) for k, (l_, s_) in
                        enumerate(zip(lit, stack))], FadeIn(bl, rate_func=delayed(0.45)), run_time=0.8)
            t_label = b.elapsed   # the label is fully in from here

            # the 32 rows give mu_B at once: a STAT pulse into the BN block, and training moves on
            p0 = np.array([stack_cx, rows_y[-1] - 0.12, 0])
            p_end = blk.get_top() + UP * 0.02
            path = VMobject().set_points_smoothly([p0, [blk.get_x() + 0.25, (p0[1] + p_end[1]) / 2 + 0.25, 0], p_end])
            dot = Dot(p0, radius=0.075, color=STAT)
            dglow = Dot(p0, radius=0.19, color=STAT, fill_opacity=0.3)
            dglow.add_updater(lambda m: m.move_to(dot))
            self.add(dglow, dot)
            self.play(MoveAlongPath(dot, path), run_time=0.4, rate_func=smooth)
            dglow.clear_updaters()
            mu1 = math(r"\mu_{\mathcal{B}}", font_size=SIZE_SMALL, color=STAT)
            mu2 = txt("from this batch: instant", size=SIZE_SMALL, color=DIM)
            mu2.next_to(mu1, RIGHT, buff=0.12)
            mu1.align_baseline(text_baseline(mu2))
            got = VGroup(mu1, mu2)
            got.shift(RIGHT * (wait_t.get_left()[0] - got.get_left()[0]))
            got.shift(UP * (text_baseline(st1) - text_baseline(mu2)))
            self.play(FadeOut(dot, scale=1.8), FadeOut(dglow, scale=1.8),
                      blk[0].animate(rate_func=there_and_back).set_stroke(width=6),
                      FadeOut(wait_t, shift=0.06 * UP), FadeIn(got, shift=0.06 * UP), run_time=0.35)

            def ticker(n0: int, n1: int):
                def upd(m, a):
                    st2.set_value(n0 + int(round(a * (n1 - n0))))
                return upd

            tick_t = max(0.8, t_label + 1.9 - b.elapsed)   # the batch label stays readable ~1.9 s
            self.play(ComponentAnimation(step, ticker(1, 40)), run_time=tick_t)
            # label out completely, then the batch expands into the batch matrix (ch5)
            self.play(FadeOut(bl), FadeOut(step), FadeOut(got), run_time=0.35)
            wide = [Line([left, y, 0], [M.frame.get_right()[0], y, 0], stroke_width=3.2, color=STAT,
                         stroke_opacity=0) for y in rows_y]
            self.play(*[Transform(s_, w_) for s_, w_ in zip(stack, wide)], FadeIn(M, rate_func=delayed(0.2)),
                      run_time=0.9)
            self.remove(*stack)
            box = M.highlight_column(28, color=STAT)
            self.play(Create(box), run_time=0.45)
            # hold the matrix, then fade to BG inside the beat
            fade_t = 0.55
            self.wait(max(1.5, b.dur - b.elapsed - fade_t - 0.2))
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=fade_t)

        # b07 runs ~2.9 s past its audio; pad the audio track with silence to the video's end so
        # the chapter's audio and video streams have the same length (safe to concatenate)
        tail = AUDIO_DIR / self.chapter / "tail_silence.wav"   # 3.0 s of 24 kHz mono silence
        if tail.exists() and self.time > 3.0:
            self.add_narration(str(tail), time_offset=-3.0)
