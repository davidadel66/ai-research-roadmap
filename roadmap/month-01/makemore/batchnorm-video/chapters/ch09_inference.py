"""Chapter 9: Inference: no batch.

b01  Sampling feeds ONE context. Real row 0 of the ch5 batch ('..s', BN layer 1, trained model)
     drops into the BN block: one dot per column, the batch mean lands on it, x - mu = 0,
     x hat = 0, and the output is just beta (bn_mechanics.json); the DANGER pill is held.
     Labels swap out-then-in (never cross-faded in place); the row drops after the old label left.
b02  PyTorch refuses in training mode (jitter.json .batch_size_1_train_mode_error).
b03  Fix 1, calibration: a placeholder 'neuron 28: mu = ?, sigma^2 = ?'; the whole training set
     (182,625 rows) streams past and fills it in as a dashed INK line (running_stats.json
     .true). Both axes come in here, so the marker lands on the labelled 10,000 tick; the
     caption says these are the step-10,000 weights and that only the first 10k of 200k are plotted.
b04  Fix 2, PyTorch's running mean: the target is recomputed with each step's weights, so it
     drifts (caption, gone once the running-mean line starts); an EMA nudged a tenth of the way
     to each batch mean, step by step for 20 steps (the arithmetic dims on the fast steps and
     fades at the sweep), then a sweep to 10,000 with a step-30 callout (running_stats.json .series).
b05  m = 0.1 is a 10% vote for the new batch. Then the two conventions as coefficients, columns
     'past' and 'new': BN  mu_run <- 0.9 mu_run + 0.1 mu_B  (m = 0.1 boxed: names the NEW term)
     and SGD  buf <- 0.9 buf + 1 grad  (momentum 0.9 boxed: names the PAST term; the new gradient
     is added in full, so torch.optim.SGD is not a weighted average). running_var stores the
     UNBIASED variance (32/31).
b06  m = 0.001 (Karpathy's hand-written version), drawn bright over the dimmed m = 0.1 run:
     slower, steadier. A table (rows m = 0.1 / 0.001; columns 'val loss @ step 500' and
     '|mean error| @ step 10k') comes in at 'slower' and stays ~5 s; the better cell of each
     column is boxed on 'slower' / 'steadier'. Then the right column clears for the validation
     bars: running stats (m = 0.1, PyTorch default; that line re-brightens) vs exact calibration,
     the same 2.08 (full_training.json).
b07  model.train() / model.eval(): the switch; the ch8 jitter traces go flat (jitter.json).
     The 'model.eval()  one line' chip starts dim and lights up on 'model dot eval'.
b08  Forget eval: model.eval() struck out, the traces jitter again, running stats still updated.
b09  Parameters vs buffers: two drawers; the crossed-out gradient arrow shows at 'buffers'.
b10  The drawer contents fade out first; only the panels move (left -> notebook cell, right ->
     compact buffers drawer), then the new contents fade in. 47,024 = 270 + 45,700 + 1,054
     (gammas and betas); buffers count 0. Fade to BG; the audio is padded to the video length.

Render (from VD):
  uv run manim render -qm --media_dir media/ch09 chapters/ch09_inference.py Ch09Inference
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

# =================================================================================
# Real data (VD/precomputed)
# =================================================================================
MECH = load_precomputed("bn_mechanics")
RS = load_precomputed("running_stats")
JIT = load_precomputed("jitter")
FULL = load_precomputed("full_training")
INIT = load_precomputed("init_stats")

# ---- b01: one context through BN layer 1 (trained model, batch seed 7) ------------------
X = np.array(MECH["x"], float)                 # (32, 100) Linear output = BN input
MU_COL = np.array(MECH["mean"], float)         # per-column batch mean
SD_COL = np.array(MECH["std"], float)          # sqrt(biased var + eps)
BETA_V = np.array(MECH["beta"], float)         # learned beta, layer 1
X0 = X[0]                                      # row 0: context '..s' -> 'h'
CTX0 = MECH["contexts"][0]
assert CTX0 == "..s"
NCOL = X.shape[1]
ERR_MSG = JIT["batch_size_1_train_mode_error"]
assert ERR_MSG.startswith("ValueError: Expected more than 1 value per channel when training")

# ---- b03-b06: neuron 28 of BN layer 1, first 10k steps -------------------------------------
NI = 3
assert RS["neurons"][NI] == 28
_ser = RS["series"]
S_STEPS = np.array(_ser["steps"], float)
BM = np.array([np.nan if r is None else r[NI] for r in _ser["batch_mean"]], float)
BV = np.array([np.nan if r is None else r[NI] for r in _ser["batch_var_unbiased"]], float)
RM1 = np.array([r[NI] for r in _ser["running_mean_m0.1"]], float)
RM3 = np.array([r[NI] for r in _ser["running_mean_m0.001"]], float)
RV1 = np.array([r[NI] for r in _ser["running_var_m0.1"]], float)
T_STEPS = np.array(RS["true"]["steps"], float)
T_MEAN = np.array([r[NI] for r in RS["true"]["mean"]], float)
T_VAR = np.array([r[NI] for r in RS["true"]["var"]], float)
N_TRAIN = INIT["dataset"]["n_train_examples"]          # 182,625
assert N_TRAIN == 182625
TRUE_MEAN_END = float(T_MEAN[-1])                       # 1.52
TRUE_VAR_END = float(T_VAR[-1])                         # 2.03
i200 = int(np.where(S_STEPS == 200)[0][0])
RM3_200 = float(RM3[i200])                              # 0.17
TRUE_200 = float(np.interp(200, T_STEPS, T_MEAN))       # 0.95
DEV500 = RS["dev_loss_checkpoints"][0]
assert DEV500["step"] == 500
ERR_END = RS["end_of_run_error_vs_true_all100"]
DEV_RUN = float(FULL["runs"]["bn"]["final_eval_mode"]["dev"])          # 2.0800
DEV_CAL = float(FULL["runs"]["bn"]["final_calibrated_stats"]["dev"])   # 2.0785

# ---- b07-b08: jitter traces ('abe' -> 'l') ----------------------------------------------------
J1 = np.array([r[0] for r in JIT["bn_layer1"]["train_mode"]], float)   # BN1 neuron 69
J5 = np.array([r[0] for r in JIT["bn_layer5"]["train_mode"]], float)   # BN5 neuron 84
JP = np.array(JIT["p_true_train_mode"], float)
J1_EVAL = float(JIT["bn_layer1"]["eval"][0])
J5_EVAL = float(JIT["bn_layer5"]["eval"][0])
JP_EVAL = float(JIT["p_true_eval"])
assert JIT["bn_layer1"]["neurons"][0] == 69 and JIT["bn_layer5"]["neurons"][0] == 84
assert JIT["example"]["context"] == "abe" and JIT["example"]["target"] == "l"

# ---- b10: parameter count -------------------------------------------------------------------------
N_PARAMS = int(INIT["configs"]["bn_tanh_gain1.667"]["n_params"])
N_EMB = 27 * 10
N_LIN = 30 * 100 + 4 * 100 * 100 + 100 * 27
N_BN = 5 * 2 * 100 + 2 * 27
assert N_EMB + N_LIN + N_BN == N_PARAMS == 47024


def comma(v: float) -> str:
    return f"{int(round(v)):,}"


def win(t0: float, t1: float, f=smooth):
    """rate_func that runs f over [t0, t1] of the animation and holds 0 before / 1 after.
    Lets one play() fade an old label out and only then fade its replacement in."""
    return lambda t: f(float(np.clip((t - t0) / (t1 - t0), 0, 1)))


# =================================================================================
# Small chapter-local builders
# =================================================================================

def chip(parts, color, size=SIZE_SMALL, fill=0.12, buff_x=0.2, buff_y=0.12, dashed=False):
    """Rounded chip around a row of mobjects (text and math mixed)."""
    row = VGroup(*parts).arrange(RIGHT, buff=0.12) if len(parts) > 1 else VGroup(*parts)
    h = max(row.height, 0.28) + 2 * buff_y
    r = RoundedRectangle(width=row.width + 2 * buff_x, height=h, corner_radius=min(0.16, h / 2),
                         fill_color=color, fill_opacity=fill, stroke_color=color, stroke_width=1.6)
    r.move_to(row)
    if dashed:
        r = DashedVMobject(r, num_dashes=36, dashed_ratio=0.6)
    return VGroup(r, row)


def dashed_poly(points, color=INK, width=2.5, num_dashes=60, ratio=0.55):
    vm = VMobject().set_points_as_corners(points)
    d = DashedVMobject(vm, num_dashes=num_dashes, dashed_ratio=ratio)
    d.set_stroke(color, width=width)
    return d


def letter_tiles(ctx: str, size=0.42):
    g = VGroup()
    for ch in ctx:
        sq = RoundedRectangle(width=size, height=size, corner_radius=0.06, fill_color=PANEL_2, fill_opacity=1,
                              stroke_color=GRID, stroke_width=1.5)
        t = txt(ch if ch != "." else "·", size=SIZE_LABEL, color=INK, weight=SEMIBOLD).move_to(sq)
        g.add(VGroup(sq, t))
    return g.arrange(RIGHT, buff=0.06)


def cross(at, size=0.18, color=DANGER, width=4):
    c = np.array(at)
    return VGroup(Line(c + size * (UL), c + size * (DR), color=color, stroke_width=width),
                  Line(c + size * (UR), c + size * (DL), color=color, stroke_width=width))


# ---------------------------------------------------------------------------------
# Time-series panel for neuron 28's mean (b03-b06): broken step axis 0..30 | 30..10,000
# ---------------------------------------------------------------------------------
PX0, PXA, PXB, PX1 = -5.75, -2.85, -2.62, 1.45
VMIN, VMAX = -0.2, 2.45
PY0, PY1 = -2.55, 0.72
SPLIT = 30.0
STEP_END = 10000.0


def px(step):
    s = np.asarray(step, float)
    a = PX0 + np.clip(s, 0, SPLIT) / SPLIT * (PXA - PX0)
    b = PXB + (np.clip(s, SPLIT, STEP_END) - SPLIT) / (STEP_END - SPLIT) * (PX1 - PXB)
    return np.where(s <= SPLIT, a, b)


def step_of_x(x):
    if x <= PXA:
        return (x - PX0) / (PXA - PX0) * SPLIT
    if x < PXB:
        return SPLIT
    return SPLIT + (x - PXB) / (PX1 - PXB) * (STEP_END - SPLIT)


def py(v):
    return PY0 + (np.asarray(v, float) - VMIN) / (VMAX - VMIN) * (PY1 - PY0)


def P(step, v):
    return np.array([float(px(step)), float(py(v)), 0.0])


def series_points(steps, vals):
    return np.stack([px(steps), py(vals), np.zeros(len(steps))], axis=1)


def build_axes():
    """y axis (value of neuron 28), broken x axis (training step), ticks + titles."""
    yax = Line([PX0 - 0.14, PY0, 0], [PX0 - 0.14, PY1 + 0.05, 0], color=AXIS, stroke_width=2)
    yt = VGroup()
    for v in (0, 1, 2):
        y = float(py(v))
        yt.add(Line([PX0 - 0.2, y, 0], [PX0 - 0.14, y, 0], color=AXIS, stroke_width=2))
        yt.add(txt(str(v), size=SIZE_TINY, color=DIM).next_to([PX0 - 0.2, y, 0], LEFT, buff=0.1))
        yt.add(Line([PX0 - 0.1, y, 0], [PX1 + 0.1, y, 0], color=GRID, stroke_width=1).set_opacity(0.6))
    ytitle = txt("neuron 28: mean", size=SIZE_SMALL, color=DIM).rotate(PI / 2)
    ytitle.move_to([PX0 - 0.78, 0.5 * (PY0 + PY1), 0])
    xa = Line([PX0 - 0.14, PY0, 0], [PXA + 0.06, PY0, 0], color=AXIS, stroke_width=2)
    xb = Line([PXB - 0.06, PY0, 0], [PX1 + 0.12, PY0, 0], color=AXIS, stroke_width=2)
    brk = VGroup(*[Line([x - 0.05, PY0 - 0.1, 0], [x + 0.05, PY0 + 0.1, 0], color=AXIS, stroke_width=2)
                   for x in (PXA + 0.06, PXB - 0.06)])
    xt = VGroup()
    for s, lab in ((0, "0"), (10, "10"), (20, "20"), (30, "30"), (5000, "5,000"), (10000, "10,000")):
        x = float(px(s))
        xt.add(Line([x, PY0, 0], [x, PY0 - 0.07, 0], color=AXIS, stroke_width=2))
        xt.add(txt(lab, size=SIZE_TINY, color=DIM).next_to([x, PY0 - 0.07, 0], DOWN, buff=0.08))
    xtitle = txt("training step", size=SIZE_SMALL, color=DIM).move_to([0.5 * (PX0 + PX1), PY0 - 0.78, 0])
    seg_note = txt("one step at a time", size=SIZE_TINY, color=MUTED).move_to(
        [0.5 * (PX0 + PXA), PY0 - 0.78, 0])
    return VGroup(yax, yt, ytitle), VGroup(xa, xb, brk, xt, xtitle)


class RunChart:
    """Batch-mean dots (STAT), running mean line (RUN) and a step connector, all driven
    by set_state(dot_step, line_step). Mobjects are plain top-level VGroups."""

    def __init__(self, vals_run, color=RUN, width=3.5, dots=True):
        self.vals = vals_run
        self.pts = series_points(S_STEPS, vals_run)
        self.line = VMobject(stroke_color=color, stroke_width=width)
        self.line.set_points_as_corners([self.pts[0], self.pts[0] + 1e-4 * RIGHT])
        self.head = Dot(self.pts[0], radius=0.065, color=color)
        self.dot_steps = []
        self.dots = VGroup()
        if dots:
            for i, s in enumerate(S_STEPS):
                if s < 1 or np.isnan(BM[i]):
                    continue
                keep = s <= SPLIT or s % 20 == 0
                if not keep:
                    continue
                d = Dot(P(s, BM[i]), radius=0.05 if s <= SPLIT else 0.026, color=STAT)
                d.set_fill(opacity=0)
                d.base_op = 0.95 if s <= SPLIT else 0.4
                self.dots.add(d)
                self.dot_steps.append(s)
        self.dot_steps = np.array(self.dot_steps)
        self.conn = Line(ORIGIN, UP * 1e-3, color=STAT, stroke_width=2).set_stroke(opacity=0)

    def line_points(self, S):
        n = int(np.searchsorted(S_STEPS, S, side="right"))
        pts = list(self.pts[:max(n, 1)])
        if 0 < n < len(S_STEPS):
            s0, s1 = S_STEPS[n - 1], S_STEPS[n]
            f = (S - s0) / (s1 - s0)
            v = self.vals[n - 1] + f * (self.vals[n] - self.vals[n - 1])
            pts.append(P(S, v))
        if len(pts) < 2:
            pts.append(pts[0] + 1e-4 * RIGHT)
        return pts

    def set_state(self, dot_step, line_step, conn=None):
        for d, s in zip(self.dots, self.dot_steps):
            a = float(np.clip(dot_step - (s - 1), 0, 1))
            d.set_fill(opacity=a * d.base_op)
        pts = self.line_points(line_step)
        self.line.set_points_as_corners(pts)
        self.head.move_to(pts[-1])
        if conn is None:
            self.conn.set_stroke(opacity=0)
        else:
            a, b, op = conn
            self.conn.put_start_and_end_on(a, b if np.linalg.norm(b - a) > 1e-3 else a + 1e-3 * UP)
            self.conn.set_stroke(opacity=op)


# ---------------------------------------------------------------------------------
# Jitter traces (ch8 motif, chapter-local): 3 live strip charts, one point per batch
# ---------------------------------------------------------------------------------
class JitterTraces(VGroup):
    def __init__(self, rows, width=4.3, height=0.78, gap=0.62, window=26, rate=6.0):
        super().__init__()
        self.specs, self.W, self.H, self.window, self.rate = rows, width, height, window, rate
        self.mode, self.k, self.phase, self.vis = "train", window, 0.0, 1.0
        self.frames, self.lines, self.dots, self.heads, self.refs, self.labels, self.nums = (
            VGroup() for _ in range(7))
        for r, spec in enumerate(rows):
            fr = Rectangle(width=width, height=height, stroke_width=0, fill_opacity=0)
            fr.move_to(DOWN * r * (height + gap))
            base = Line(fr.get_corner(DL), fr.get_corner(DR), color=FAINT, stroke_width=1.5)
            lo, hi = spec["range"]
            y_ev = fr.get_bottom()[1] + (spec["eval"] - lo) / (hi - lo) * height
            ref = DashedLine([fr.get_left()[0], y_ev, 0], [fr.get_right()[0], y_ev, 0], color=RUN,
                             stroke_width=2, dash_length=0.08)
            lab = spec["label"].next_to(fr, UP, buff=0.06).align_to(fr, LEFT)
            num = LiveNumber(spec["train"][window - 1], fmt=spec["fmt"], size=SIZE_SMALL, color=spec["color"],
                             font=SANS)
            num.next_to(fr, RIGHT, buff=0.25)
            line = VMobject(stroke_color=spec["color"], stroke_width=2.5)
            dots = VGroup(*[Dot(radius=0.032, color=spec["color"]) for _ in range(window + 1)])
            head = Dot(radius=0.06, color=spec["color"])
            self.frames.add(VGroup(fr, base))
            self.refs.add(ref)
            self.labels.add(lab)
            self.nums.add(num)
            self.lines.add(line)
            self.dots.add(dots)
            self.heads.add(head)
        self.hist = [list(np.asarray(s["train"][:window], float)) for s in rows]
        self.add(self.frames, self.refs, self.lines, self.dots, self.heads, self.labels, self.nums)
        self.redraw()
        self.add_updater(lambda m, dt: m.tick(dt))

    def tick(self, dt):
        self.phase += dt * self.rate
        while self.phase >= 1.0:
            self.phase -= 1.0
            for r, s in enumerate(self.specs):
                v = s["train"][self.k % len(s["train"])] if self.mode == "train" else s["eval"]
                self.hist[r].append(float(v))
                self.hist[r] = self.hist[r][-(self.window + 1):]
            self.k += 1
        self.redraw()

    def redraw(self):
        dx = self.W / (self.window - 1)
        for r, s in enumerate(self.specs):
            fr = self.frames[r][0]
            xl, xr = fr.get_left()[0], fr.get_right()[0]
            yb = fr.get_bottom()[1]
            lo, hi = s["range"]
            vals = self.hist[r]
            n = len(vals)
            xs = np.array([xr - (n - 1 - i + self.phase) * dx for i in range(n)])
            ys = np.array([yb + (np.clip(v, lo, hi) - lo) / (hi - lo) * self.H for v in vals])
            pts = [np.array([x, y, 0]) for x, y in zip(xs, ys)]
            # clip at the left edge
            keep = [i for i in range(n) if xs[i] >= xl]
            if keep and keep[0] > 0:
                i = keep[0]
                f = (xl - xs[i - 1]) / (xs[i] - xs[i - 1])
                first = pts[i - 1] + f * (pts[i] - pts[i - 1])
                poly = [first] + [pts[j] for j in keep]
            else:
                poly = [pts[j] for j in keep]
            if len(poly) < 2:
                poly = [poly[0], poly[0] + 1e-3 * RIGHT]
            self.lines[r].set_points_as_corners(poly).set_stroke(opacity=self.vis)
            for j, d in enumerate(self.dots[r]):
                if j < n and xs[j] >= xl:
                    d.move_to(pts[j]).set_fill(opacity=self.vis * min(1.0, (xs[j] - xl) / (2 * dx)))
                else:
                    d.set_fill(opacity=0)
            self.heads[r].move_to(pts[-1]).set_fill(opacity=self.vis)
            self.nums[r].set_value(vals[-1])
            self.nums[r].set_opacity(self.vis)
            self.labels[r].set_opacity(self.vis)
            self.refs[r].set_stroke(opacity=self.vis)
            self.frames[r][1].set_stroke(opacity=self.vis)


# =================================================================================
# The scene
# =================================================================================
def fin(*mobs, **kw):
    """FadeIn each mobject separately (so each one is a top-level scene mobject)."""
    return [FadeIn(m, **kw) for m in mobs]


def fout(*mobs, **kw):
    return [FadeOut(m, **kw) for m in mobs]


class Ch09Inference(NarratedScene):
    chapter = "ch09"

    def drive(self, fn, **kw):
        """Play fn(alpha) on the driver: a point-less mobject kept at the bottom of the scene,
        so every mobject counts as moving and in-place changes are redrawn each frame."""
        kw.setdefault("rate_func", linear)
        self.play(UpdateFromAlphaFunc(self.driver, lambda m, a: fn(a)), **kw)

    def regroup(self, *mobs):
        """Swap top-level mobjects for one group of them (no duplicate references)."""
        self.remove(*mobs)
        g = VGroup(*mobs)
        self.add(g)
        return g

    def clear(self, run_time=0.6):
        self.fade_all(run_time=run_time, keep=[self.driver])

    def construct(self):
        self.driver = VMobject()
        self.add(self.driver)
        self.title_card(hold=0.5)
        self.b01_b02()
        self.b03_to_b06()
        self.b07_b08()
        self.b09_b10()

    # -----------------------------------------------------------------------------
    def b01_b02(self):
        XS = np.linspace(-5.94, 5.94, NCOL)
        Y0, SY, CLIP = -0.62, 0.232, 6.3

        def yv(v):
            return Y0 + SY * np.clip(v, -CLIP, CLIP)

        block = RoundedRectangle(width=12.75, height=4.05, corner_radius=0.22, stroke_color=STAT, stroke_width=3,
                                 fill_color=STAT, fill_opacity=0.05).move_to([0, Y0, 0])
        block_lab = mono("BatchNorm1d(100)", size=SIZE_SMALL, color=STAT)
        block_lab.next_to(block.get_corner(UL), DR, buff=0.14)
        zero = Line([XS[0] - 0.1, Y0, 0], [XS[-1] + 0.1, Y0, 0], color=FAINT, stroke_width=1.5)
        zero_lab = txt("0", size=SIZE_TINY, color=DIM).next_to(zero, LEFT, buff=0.1)
        mode32 = txt("training batch: 32 examples", size=SIZE_SMALL, color=DIM)
        mode32.next_to(block.get_corner(UR), DL, buff=0.14)
        mode1 = txt("sampling: a batch of 1", size=SIZE_SMALL, color=INK, weight=MEDIUM).move_to(mode32, aligned_edge=RIGHT)

        # 32 examples per column (the ch5 batch), their means and +-sigma
        dots32 = VGroup(*[Dot([XS[j], yv(X[i, j]), 0], radius=0.026, color=ACT, fill_opacity=0.5)
                          for i in range(X.shape[0]) for j in range(NCOL)])
        bars32 = VGroup(*[Line([XS[j], yv(MU_COL[j] - SD_COL[j]), 0], [XS[j], yv(MU_COL[j] + SD_COL[j]), 0],
                               color=STAT, stroke_width=1.6).set_stroke(opacity=0.45) for j in range(NCOL)])
        ticks32 = VGroup(*[Line([XS[j] - 0.05, yv(MU_COL[j]), 0], [XS[j] + 0.05, yv(MU_COL[j]), 0], color=STAT,
                                stroke_width=3) for j in range(NCOL)])
        leg32 = VGroup(
            VGroup(Dot(radius=0.05, color=ACT), txt("one example", size=SIZE_TINY, color=DIM)).arrange(RIGHT, buff=0.1),
            VGroup(Line(LEFT * 0.08, RIGHT * 0.08, color=STAT, stroke_width=3),
                   math(r"\mu_{\mathcal{B}}", font_size=SIZE_SMALL, color=STAT)).arrange(RIGHT, buff=0.1),
            VGroup(Line(DOWN * 0.12, UP * 0.12, color=STAT, stroke_width=1.6).set_stroke(opacity=0.6),
                   math(r"\pm\sigma_{\mathcal{B}}", font_size=SIZE_SMALL, color=STAT)).arrange(RIGHT, buff=0.1),
        ).arrange(RIGHT, buff=0.4)
        leg32.next_to(block.get_bottom(), UP, buff=0.14)

        # one context -> one row of 100 values
        tiles = letter_tiles(CTX0)
        ctx_lab = txt("context", size=SIZE_SMALL, color=DIM)
        row_lab = VGroup(math(r"x", font_size=SIZE_LABEL, color=ACT),
                         txt("Linear output: 100 numbers", size=SIZE_SMALL, color=DIM)).arrange(RIGHT, buff=0.15)
        top = VGroup(ctx_lab, tiles, Arrow(LEFT * 0.35, RIGHT * 0.35, color=DIM, stroke_width=3, buff=0,
                                            max_tip_length_to_length_ratio=0.35), row_lab).arrange(RIGHT, buff=0.25)
        top.move_to([0, 2.72, 0])
        row = BatchMatrix(X0[None, :], cell=0.1, gap=0.02, vmax=5.6, row_label=None, col_label=None, mode="vector")
        row.move_to([0, 2.12, 0])
        dots1 = VGroup(*[Dot([XS[j], yv(X0[j]), 0], radius=0.045, color=ACT) for j in range(NCOL)])
        ticks1 = VGroup(*[Line([XS[j] - 0.055, Y0 + 2.2, 0], [XS[j] + 0.055, Y0 + 2.2, 0], color=STAT, stroke_width=3)
                          for j in range(NCOL)]).set_stroke(opacity=0)
        sig0 = math(r"\sigma_{\mathcal{B}} = 0", font_size=SIZE_LABEL, color=STAT)
        mu_eq = math(r"\mu_{\mathcal{B}} = x", font_size=SIZE_LABEL, tex_to_color={r"\mu_{\mathcal{B}}": STAT, "x": ACT})
        stats1 = VGroup(mu_eq, sig0).arrange(RIGHT, buff=0.5)
        stats1.next_to(block.get_bottom(), UP, buff=0.16)
        eq0 = math(r"\mathrm{batch\ of\ 1} \;\Rightarrow\; x - \mu_{\mathcal{B}} = 0", font_size=SIZE_MATH,
                   tex_to_color={"x": ACT, r"\mu_{\mathcal{B}}": STAT})
        eq0.move_to([0, -3.25, 0])
        y_eq = math(r"y = \gamma \cdot 0 + \beta = \beta", font_size=SIZE_LABEL,
                    tex_to_color={r"\gamma": GAMMA, r"\beta": BETA})
        y_eq.move_to(stats1)
        warn = pill("output ignores the input", DANGER, size=SIZE_SMALL, filled=False)
        # x - mu = 0 on every column -> x hat = 0 / sqrt(eps) = 0 (label on the zero line)
        xh0 = math(r"\hat{x} = 0\,/\,\sqrt{\epsilon} = 0", font_size=SIZE_LABEL, color=XHAT)
        xh0.next_to([XS[0], Y0, 0], UP, buff=0.5).align_to([XS[0] + 0.1, 0, 0], LEFT)
        xh0_bg = BackgroundRectangle(xh0, color=PANEL, fill_opacity=0.85, buff=0.08)

        # ---------------------------------------------------------------- b01
        # gap: the beta move + DANGER pill land on "zero"; ~1.4 s of silence before b02 (b02's
        # first 0.8 s still shows the pill while it dims)
        with self.beat("b01", gap=1.1) as b:
            self.play(Create(block), FadeIn(block_lab), Create(zero), FadeIn(zero_lab), FadeIn(mode32),
                      run_time=0.6)
            self.play(FadeIn(bars32), FadeIn(dots32, lag_ratio=0.0), FadeIn(ticks32), FadeIn(leg32), run_time=0.8)
            b.wait_until("Sampling")
            self.play(FadeIn(top, shift=RIGHT * 0.2), run_time=0.7)
            self.play(FadeIn(row, shift=DOWN * 0.15, lag_ratio=0.0), run_time=0.6)
            b.wait_until("batch")
            # the 32-example cloud drains away and its label leaves first ...
            self.play(FadeOut(dots32, shift=DOWN * 0.3), *fout(bars32, ticks32, leg32),
                      FadeOut(mode32, rate_func=win(0, 0.6)), run_time=0.4)
            # ... then the one row drops in (one dot per column; the label's spot is empty now)
            self.play(TransformFromCopy(row.cells[0], dots1, lag_ratio=0.004), run_time=0.8)
            self.add(ticks1)
            b.wait_until("useful")
            # the new label comes in once the dots have landed (dots stay below y = 0.85)
            self.play(FadeIn(sig0, shift=UP * 0.1), FadeIn(mode1, shift=LEFT * 0.12), run_time=0.5)
            b.wait_until("each")

            # the batch mean of each column lands exactly on its one value

            def drop(m, a):
                for j, t in enumerate(m):
                    aj = float(np.clip((a - j * 0.006) / 0.4, 0, 1))
                    aj = aj * aj * (3 - 2 * aj)
                    y = (Y0 + 2.2) + (yv(X0[j]) - (Y0 + 2.2)) * aj
                    t.put_start_and_end_on([XS[j] - 0.055, y, 0], [XS[j] + 0.055, y, 0])
                    t.set_stroke(opacity=min(1.0, aj * 3))

            self.play(UpdateFromAlphaFunc(ticks1, drop), FadeIn(mu_eq, shift=UP * 0.1), run_time=1.4)
            b.wait_until("mean")
            self.play(Write(eq0), run_time=0.6)
            b.wait_until("ex")
            # x - mu = 0: everything collapses onto the zero line, x hat = 0 (lands on "zero")
            self.play(*[d.animate.move_to([XS[j], Y0, 0]).set_color(XHAT) for j, d in enumerate(dots1)],
                      *[t.animate.move_to([XS[j], Y0, 0]) for j, t in enumerate(ticks1)],
                      FadeIn(xh0_bg), FadeIn(xh0, shift=UP * 0.08), run_time=0.55)
            b.wait_until("zero")
            # y = gamma * 0 + beta: the output is beta, whatever the input was. x hat = 0 stays up
            # (it is the reason); the corner label leaves before the DANGER pill takes its place
            warn.next_to(block.get_corner(UR), DL, buff=0.18)
            self.play(*[d.animate(rate_func=win(0, 0.75)).move_to([XS[j], yv(BETA_V[j]), 0]).set_color(BETA)
                        for j, d in enumerate(dots1)],
                      FadeOut(ticks1, rate_func=win(0, 0.6)), *fout(mu_eq, sig0, rate_func=win(0, 0.4)),
                      FadeOut(mode1, rate_func=win(0, 0.35)), FadeIn(y_eq, rate_func=win(0.45, 0.95)),
                      FadeIn(warn, shift=LEFT * 0.15, rate_func=win(0.5, 1.0)), run_time=1.0)

        # ---------------------------------------------------------------- b02
        err_lines = VGroup(
            mono("model.train();  model(x)     # x: one context", size=SIZE_SMALL, color=DIM),
            mono("ValueError: Expected more than 1 value per channel", size=SIZE_SMALL, color=DANGER),
            mono("when training, got input size torch.Size([1, 100])", size=SIZE_SMALL, color=DANGER),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        assert ERR_MSG == ("ValueError: Expected more than 1 value per channel when training, "
                           "got input size torch.Size([1, 100])")
        err_box = panel(err_lines, buff=0.32, stroke=DANGER)
        err_box.set_stroke(DANGER, width=2.5)
        err = VGroup(err_box, err_lines).move_to([0, -0.6, 0])
        with self.beat("b02") as b:
            olds = [m for m in self.mobjects if m not in (self.driver, self.chapter_label)]
            self.play(*[m.animate.fade(0.82) for m in olds], FadeIn(err, shift=UP * 1.2), run_time=0.8)
            b.wait_until("won't")
            self.play(Indicate(err_lines[1], color=DANGER, scale_factor=1.04),
                      Indicate(err_lines[2], color=DANGER, scale_factor=1.04), run_time=0.8)

    # -----------------------------------------------------------------------------
    def b03_to_b06(self):
        yaxis, xaxis = build_axes()

        # the training set as a tall stream of rows (schematic): real layer-1 rows of the ch5
        # batch, tiled, for a window of 24 neurons around neuron 28
        rng = np.random.default_rng(9)
        C0, NC = 17, 24
        HERO = 28 - C0
        order = rng.permutation(np.tile(np.arange(X.shape[0]), 2))[:35]
        base_rows = X[order][:, C0:C0 + NC]                              # 35 rows x 24 neurons
        stream = BatchMatrix(base_rows, width=3.0, vmax=5.6, row_label=None, col_label=None, mode="image")
        stream.move_to([4.55, -0.45, 0])
        alpha0 = np.full(base_rows.shape, 0.4)
        alpha0[:, HERO] = 1.0
        stream._alpha = alpha0
        tex0 = stream._texture(base_rows).astype(float)                    # (H_px, W_px, 4)
        hpx = tex0.shape[0]
        yy = np.arange(hpx) / (hpx - 1)
        ramp = np.clip(np.minimum(yy, 1 - yy) / 0.16, 0, 1)[:, None]      # soft top / bottom edges
        stream.fade_k, stream.offset, stream.flow = 0.0, 0.0, 0.0

        def flow(m, dt):
            m.offset += dt * m.flow                                        # rows per second
            t = np.roll(tex0, int(m.offset * m.ppc) % hpx, axis=0)
            t[..., 3] *= ramp * m.fade_k
            m.image.pixel_array[:] = t.astype(np.uint8)

        flow(stream, 0)
        col_box = DashedVMobject(SurroundingRectangle(stream.column(HERO), buff=0.04, corner_radius=0.03),
                                 num_dashes=34).set_stroke(INK, width=2)
        st_title = txt("training set", size=SIZE_SMALL, color=INK, weight=MEDIUM)
        counter = LiveNumber(N_TRAIN, fmt=lambda v: comma(v), size=SIZE_SMALL, color=INK, font=SANS, align="right")
        ex_lab = txt("examples", size=SIZE_SMALL, color=DIM)
        cnt_row = VGroup(counter, ex_lab).arrange(RIGHT, buff=0.12)
        counter.align_baseline(text_baseline(ex_lab))
        st_head = VGroup(st_title, cnt_row).arrange(DOWN, buff=0.1).next_to(stream, UP, buff=0.2)
        counter.set_value(0)
        n28 = txt("neuron 28", size=SIZE_TINY, color=INK).next_to(col_box, DOWN, buff=0.08)
        st_tag = schematic_tag(stream, "schematic", corner=DR)
        st_tag.next_to(n28, DOWN, buff=0.06).align_to(stream, RIGHT)

        y_end = float(py(TRUE_MEAN_END))
        flat_vm = VMobject().set_points_as_corners([P(10000, TRUE_MEAN_END), P(0, TRUE_MEAN_END)])
        cal_steps = np.concatenate([[0.0, SPLIT], T_STEPS[T_STEPS > SPLIT]])
        cal_vals = np.interp(cal_steps, T_STEPS, T_MEAN)
        cal_pts = series_points(cal_steps, cal_vals)[::-1]               # right to left
        cal_curve_vm = VMobject().set_points_as_corners(cal_pts)
        flat = DashedVMobject(flat_vm, num_dashes=70, dashed_ratio=0.55).set_stroke(INK, width=2.6)
        cal_curve = DashedVMobject(cal_curve_vm, num_dashes=70, dashed_ratio=0.55).set_stroke(INK, width=2.6)
        marker = Dot(radius=0.07, color=INK)
        cal_read = VGroup(
            txt("training-set statistics", size=SIZE_TINY, color=INK),
            math(rf"\mu = {TRUE_MEAN_END:.2f},\ \ \sigma^2 = {TRUE_VAR_END:.2f}", font_size=SIZE_SMALL, color=INK),
        ).arrange(DOWN, buff=0.08, aligned_edge=RIGHT)
        cal_read.next_to([PX1, y_end, 0], UP, buff=0.2).align_to([PX1, 0, 0], RIGHT)
        # the x axis is already up here, so the marker sits on the labelled 10,000 tick
        step_note = VGroup(txt("using the weights at step 10,000", size=SIZE_TINY, color=MUTED),
                           txt("(we only plot the first 10k of 200k steps)", size=SIZE_TINY, color=MUTED)
                           ).arrange(DOWN, buff=0.06, aligned_edge=RIGHT)
        step_note.next_to([PX1, y_end, 0], DOWN, buff=0.18).align_to([PX1, 0, 0], RIGHT)
        # "fix N" slot: top right, the same place for fix 1 (b03) and fix 2 (b04)
        FIX_POS = np.array([4.2, 3.22, 0])
        fix1 = chip([txt("fix 1: calibrate once, after training", size=SIZE_SMALL, color=INK)], INK, fill=0.06,
                    buff_x=0.18, dashed=True)
        fix1.move_to(FIX_POS)
        # what inference needs, before we have it: a placeholder the marker fills in
        want_t = txt("neuron 28:", size=SIZE_LABEL, color=INK)
        want_m = math(r"\mu = ?,\ \ \sigma^2 = ?", font_size=SIZE_LABEL, color=INK)
        want_row = VGroup(want_t, want_m).arrange(RIGHT, buff=0.22)
        want_m.align_baseline(text_baseline(want_t))
        want = chip([want_row], INK, fill=0.04, buff_x=0.26, buff_y=0.16, dashed=True)
        want.move_to([0.5 * (PX0 + PX1), -1.0, 0])

        # ---------------------------------------------------------------- b03
        with self.beat("b03") as b:
            self.clear(run_time=0.5)
            b.wait_until("fixed")
            self.play(FadeIn(want, shift=UP * 0.12), run_time=0.6)
            b.wait_until("each")
            self.add(stream)
            stream.add_updater(flow)

            def appear(a):
                stream.fade_k, stream.flow = a, 9 * a

            self.play(UpdateFromAlphaFunc(self.driver, lambda m, a: appear(a)), *fin(st_head, st_tag), run_time=0.6)
            self.play(Create(col_box), FadeIn(n28), counter.animate_value(N_TRAIN, rate_func=smooth),
                      run_time=max(1.0, b.at("Karpathy's") - b.elapsed - 0.1))
            # the training-set statistics of neuron 28: one fixed pair of numbers
            marker.move_to(col_box.get_center())
            self.play(FadeIn(marker, scale=0.5), run_time=0.3)
            self.play(marker.animate.move_to([PX1, y_end, 0]), FadeIn(yaxis), FadeIn(xaxis), run_time=0.9,
                      rate_func=smooth)
            # the placeholder leaves, then the filled-in numbers arrive (no in-place text morph)
            self.play(Create(flat), FadeOut(want, rate_func=win(0, 0.4)),
                      FadeIn(cal_read, shift=UP * 0.08, rate_func=win(0.45, 1.0)),
                      FadeIn(step_note, rate_func=win(0.45, 1.0)), run_time=1.0)
            b.wait_until("once")

            def stop(a):
                stream.flow = 9 * (1 - a)

            self.play(FadeIn(fix1, shift=UP * 0.1), UpdateFromAlphaFunc(self.driver, lambda m, a: stop(a)),
                      run_time=0.9)
            self.play(Indicate(marker, color=INK, scale_factor=1.6), run_time=0.6)

        # ---------------------------------------------------------------- b04
        f_mean = math(BN_RUN_MEAN, font_size=SIZE_MATH,
                      tex_to_color={r"\mu_{\mathrm{run}}": RUN, r"\mu_{\mathcal{B}}": STAT})
        VAR_TEX = (r"\sigma^{2}_{\mathrm{run}} \leftarrow (1 - m)\,\sigma^{2}_{\mathrm{run}} + "
                   r"m\,\dfrac{32}{31}\,\sigma^{2}_{\mathcal{B}}")
        f_var = math(VAR_TEX, font_size=SIZE_MATH * 0.85,
                     tex_to_color={r"\sigma^{2}_{\mathrm{run}}": RUN, r"\sigma^{2}_{\mathcal{B}}": STAT,
                                   r"\dfrac{32}{31}": MUTED})
        f_mean.move_to([-2.15, 2.9, 0])
        f_var.next_to(f_mean, DOWN, buff=0.22)
        f_var.shift(RIGHT * (f_mean.get_part(r"\leftarrow")[0].get_center()[0]
                             - f_var.get_part(r"\leftarrow")[0].get_center()[0]))
        frac = list(f_var.get_part(r"\dfrac{32}{31}"))

        def leg_item(icon, label):
            return VGroup(icon, label).arrange(RIGHT, buff=0.12)

        def tsm_item():
            return leg_item(DashedLine(LEFT * 0.22, RIGHT * 0.22, color=INK, stroke_width=2.6, dash_length=0.07),
                            txt("training-set mean (at that step)", size=SIZE_TINY, color=DIM))

        leg = VGroup(
            leg_item(Dot(radius=0.05, color=STAT), txt("batch mean", size=SIZE_TINY, color=DIM)),
            leg_item(Line(LEFT * 0.2, RIGHT * 0.2, color=RUN, stroke_width=3.5),
                     mono("running_mean", size=SIZE_TINY, color=RUN)),
            tsm_item(),
        ).arrange(RIGHT, buff=0.32)
        leg.move_to([0, PY1 + 0.27, 0]).align_to([PX0 - 0.55, 0, 0], LEFT)   # clear of the 32/31 fraction

        chart = RunChart(RM1)
        start_lab = txt("starts at 0", size=SIZE_TINY, color=RUN).next_to(P(0, 0), UR, buff=0.12)

        # fix 2 takes fix 1's slot
        fix2 = chip([txt("fix 2: running average (PyTorch)", size=SIZE_SMALL, color=RUN)], RUN, fill=0.08,
                    buff_x=0.18)
        fix2.move_to(FIX_POS)
        # the dashed target moves from b04 on: say why, right above it
        drift = VGroup(txt("training-set mean, recomputed", size=SIZE_TINY, color=MUTED),
                       txt("with each step's weights:", size=SIZE_TINY, color=MUTED),
                       txt("it drifts as the network learns", size=SIZE_TINY, color=MUTED)
                       ).arrange(DOWN, buff=0.07, aligned_edge=LEFT)
        drift.next_to([PXB + 0.35, float(py(1.78)), 0], UP, buff=0).align_to([PXB + 0.35, 0, 0], LEFT)
        # step 30: close already (real numbers)
        i30 = int(np.where(S_STEPS == SPLIT)[0][0])
        RM1_30 = float(RM1[i30])
        TRUE_30 = float(np.interp(SPLIT, T_STEPS, T_MEAN))
        c30_line = Line(P(SPLIT, RM1_30) + RIGHT * 0.09, P(SPLIT, TRUE_30) + RIGHT * 0.09, color=INK, stroke_width=2)
        c30_lab = txt(f"step 30: {RM1_30:.2f} vs {TRUE_30:.2f}", size=SIZE_TINY, color=INK)
        c30_lab.move_to([0, float(py(0.12)), 0]).align_to([PXA - 0.12, 0, 0], RIGHT)
        c30_ptr = Line(c30_lab.get_corner(UR) + UP * 0.04 + LEFT * 0.1, P(SPLIT, RM1_30) + RIGHT * 0.06 + DOWN * 0.08,
                       color=INK, stroke_width=1.5)
        c30 = VGroup(c30_line, c30_ptr, c30_lab)

        # nudge diagram: old running mean --- 10 ticks --- batch mean, marker moves 1/10
        # (right column kept >= 0.4 units inside the frame edge)
        NL, NR = np.array([2.45, 1.9, 0]), np.array([6.25, 1.9, 0])
        n_track = Line(NL, NR, color=FAINT, stroke_width=5)
        n_ticks = VGroup(*[Line(NL + (NR - NL) * k / 10 + DOWN * 0.09, NL + (NR - NL) * k / 10 + UP * 0.09,
                                color=DIM if k in (0, 10) else FAINT, stroke_width=2) for k in range(11)])
        n_old = Dot(NL, radius=0.08, color=RUN)
        n_new = Dot(NR, radius=0.08, color=STAT)
        n_lab_old = mono("running_mean", size=SIZE_TINY, color=RUN).next_to(n_old, DOWN, buff=0.16).align_to(NL + LEFT * 0.1, LEFT)
        n_lab_new = txt("this batch's mean", size=SIZE_TINY, color=STAT).next_to(n_new, DOWN, buff=0.16).align_to(NR + RIGHT * 0.1, RIGHT)
        n_title = txt("every step: move 1/10 of the way", size=SIZE_SMALL, color=INK)
        n_title.move_to([0.5 * (NL[0] + NR[0]), 2.62, 0])
        n_mark = Dot(NL, radius=0.075, color=RUN)
        n_trail = Line(NL, NL + 1e-3 * RIGHT, color=RUN, stroke_width=5)

        # the arithmetic of the current step, with the real numbers (column addition)
        AX = NL[0] - 0.2                               # left edge of the operator column
        n_stepw = txt("step", size=SIZE_SMALL, color=DIM)
        n_stepn = LiveNumber(1, fmt="{:.0f}", size=SIZE_SMALL, color=INK, font=SANS)
        step_row = VGroup(n_stepw, n_stepn).arrange(RIGHT, buff=0.12)
        n_stepn.align_baseline(text_baseline(n_stepw))
        # above the numbers column, clear of the chart legend (same height, left of it)
        step_row.move_to([AX + 1.45, 1.05, 0], aligned_edge=LEFT)
        a_old = LiveNumber(RM1[0], fmt="{:.3f}", size=SIZE_LABEL, color=RUN)
        a_bm = LiveNumber(BM[1], fmt="{:.3f}", size=SIZE_LABEL, color=STAT)
        a_new = LiveNumber(RM1[1], fmt="{:.3f}", size=SIZE_LABEL, color=RUN)
        rows_y = (0.55, 0.08, -0.5)
        ops = [math(r"0.9\,\times", font_size=SIZE_LABEL), math(r"0.1\,\times", font_size=SIZE_LABEL)]
        plus = math("+", font_size=SIZE_LABEL)
        eqs = math("=", font_size=SIZE_LABEL)
        cx_op, cx_coef, cx_num, cx_lab = AX + 0.12, AX + 0.4, AX + 1.45, AX + 2.5
        arith_rows = []
        for k, (num, lab_t, lab_c) in enumerate(((a_old, "history", RUN), (a_bm, "this batch", STAT),
                                                 (a_new, "running_mean", RUN))):
            y = rows_y[k]
            if k < 2:
                ops[k].move_to([cx_coef, y, 0], aligned_edge=LEFT)
                base_y = ops[k].baseline
            else:
                base_y = y - 0.1
            num.move_to([cx_num, y, 0], aligned_edge=LEFT).align_baseline(base_y)
            lab = (mono if "_" in lab_t else txt)(lab_t, size=SIZE_TINY, color=lab_c)
            lab.move_to([cx_lab, 0, 0], aligned_edge=LEFT)
            lab.shift(UP * (base_y - text_baseline(lab)))
            arith_rows += ([ops[k]] if k < 2 else []) + [num, lab]
        plus.move_to([cx_op, 0, 0]).align_baseline(ops[1].baseline)
        eqs.move_to([cx_op, 0, 0]).align_baseline(a_new.baseline)
        rule = Line([AX, -0.2, 0], [AX + 2.4, -0.2, 0], color=DIM, stroke_width=1.5)
        arith_all = [step_row, plus, eqs, rule, *arith_rows]
        # on the fast steps the sums change every ~3 frames: dim them (the step counter stays)
        arith_dimmable = [plus, eqs, rule, *arith_rows]
        ARITH_DIM = 0.4

        NSTEP = 20
        # step k of the first 20 lasts DUR[k-1] seconds: slow enough to read the first ones
        DUR = np.array([0.8, 0.55, 0.4] + [0.09] * 17)
        T_ST = np.concatenate([[0.0], np.cumsum(DUR)])
        N_SLOW = 3

        def steps_update(a):
            t = a * T_ST[-1]
            k_ar = 1 - (1 - ARITH_DIM) * float(np.clip((t - T_ST[N_SLOW]) / 0.25, 0, 1))
            for m in arith_dimmable:
                if m is not a_new:
                    m.set_opacity(k_ar)
            s = int(min(np.searchsorted(T_ST, t, side="right"), NSTEP))
            f = float(np.clip((t - T_ST[s - 1]) / DUR[s - 1], 0, 1))
            fd = min(1.0, f / 0.3)
            fl = float(np.clip((f - 0.3) / 0.6, 0, 1))
            fl = fl * fl * (3 - 2 * fl)
            r_prev, bm = RM1[s - 1], BM[s]
            conn = (P(s, r_prev), P(s, bm), 0.9 * min(1.0, 4 * f) * (1 - max(0.0, (f - 0.9) / 0.1)))
            chart.set_state(s - 1 + fd, s - 1 + fl, conn)
            n_mark.move_to(NL + (NR - NL) * 0.1 * fl)
            n_trail.put_start_and_end_on(NL, NL + (NR - NL) * max(0.1 * fl, 1e-4))
            n_stepn.set_value(s)
            a_old.set_value(r_prev)
            a_bm.set_value(bm)
            # the result is the finished sum: it fades in as the line moves on the slow steps and
            # snaps with the other two numbers on the fast ones (a paused frame always adds up)
            a_new.set_value(RM1[s])
            a_new.set_opacity((fl if s <= N_SLOW else 1.0) * k_ar)

        X20 = float(px(NSTEP))
        A30 = (PXA - X20) / (PX1 - X20)          # sweep alpha at which the head reaches step 30

        def sweep_update(a):
            S = step_of_x(X20 + (PX1 - X20) * a)
            chart.set_state(S, S)
            # the arithmetic (still 'step 20') leaves as the fast-forward starts
            fa = 1 - float(np.clip(a / 0.1, 0, 1))
            for m in arith_dimmable:
                m.set_opacity(ARITH_DIM * fa)
            step_row.set_opacity(fa)
            c30.set_opacity(float(np.clip((a - A30) / 0.06, 0, 1)))

        with self.beat("b04", min_dur=10.3) as b:
            def vanish(a):
                stream.fade_k = 1 - a

            self.play(UpdateFromAlphaFunc(self.driver, lambda m, a: vanish(a)),
                      *fout(st_head, st_tag, col_box, n28, cal_read, step_note, marker),
                      FadeOut(fix1, rate_func=win(0, 0.45)), run_time=0.6)
            stream.clear_updaters()
            self.remove(stream)
            # the target is recomputed with each step's weights: the flat line becomes a curve
            self.play(FadeIn(fix2, shift=DOWN * 0.1), Transform(flat, cal_curve), FadeIn(drift, shift=DOWN * 0.08),
                      run_time=1.0)
            self.remove(flat)
            self.add(cal_curve)
            b.wait_until("what")
            self.play(Write(f_mean), FadeIn(leg[2]), run_time=0.8)
            self.play(FadeIn(f_var, shift=UP * 0.1), run_time=0.45)
            b.wait_until("keep")
            self.add(chart.line, chart.dots, chart.conn)
            self.bring_to_front(cal_curve)                # the dashed target stays visible on top
            self.play(FadeIn(chart.head, scale=0.5), FadeIn(start_lab), FadeIn(leg[1]), FadeOut(drift),
                      *fin(n_track, n_ticks, n_old, n_new, n_lab_old, n_lab_new, n_title), run_time=0.5)
            self.add(n_trail, n_mark)
            a_new.set_opacity(0)
            self.play(FadeOut(start_lab), FadeIn(leg[0]), *fin(*[m for m in arith_all if m is not a_new]),
                      run_time=0.3)
            self.add(a_new)
            self.drive(steps_update, run_time=T_ST[-1])
            chart.set_state(NSTEP, NSTEP, None)
            c30.set_opacity(0)
            self.add(c30)
            self.drive(sweep_update, run_time=max(2.0, min(2.4, b.remaining + 0.85)))
            self.remove(*arith_all)
        chart.set_state(STEP_END, STEP_END, None)
        c30.set_opacity(1)

        # ---------------------------------------------------------------- b05
        # the ten tenths of the nudge diagram become ten votes: 1 for the new batch, 9 for history
        cw = (NR - NL)[0] / 10
        cells = [RoundedRectangle(width=cw - 0.05, height=0.42, corner_radius=0.05,
                                  fill_color=STAT if k == 0 else RUN, fill_opacity=0.85 if k == 0 else 0.55,
                                  stroke_width=0).move_to(NL + (NR - NL) * (k + 0.5) / 10) for k in range(10)]
        v_head = txt("each step's vote", size=SIZE_SMALL, color=INK)
        m01 = math(r"m = 0.1", font_size=SIZE_LABEL, color=INK)
        VGroup(v_head, m01).arrange(RIGHT, buff=0.3).move_to(n_title)
        m01.align_baseline(text_baseline(v_head))
        lab_new = txt("new batch 10%", size=SIZE_TINY, color=STAT)
        lab_hist = txt("history 90%", size=SIZE_TINY, color=RUN)
        lab_new.next_to(cells[0], DOWN, buff=0.14).align_to(cells[0], LEFT)
        lab_hist.next_to(cells[9], DOWN, buff=0.14).align_to(cells[9], RIGHT)

        # the two 'momentum' conventions as coefficients, in aligned columns 'past' | 'new':
        #   BN   mu_run <- 0.9 mu_run + 0.1 mu_B   m = 0.1 is the weight on the NEW batch mean
        #   SGD  buf    <- 0.9 buf    + 1   grad   momentum 0.9 is the weight on the PAST; the new
        #   gradient is added in full (torch.optim.SGD, dampening 0), so it is not a weighted average
        CF = SIZE_SMALL

        def mrow(parts, colors):
            return [math(t, font_size=CF, color=c) for t, c in zip(parts, colors)]

        bn_p = mrow([r"\mu_{\mathrm{run}}", r"\leftarrow", "0.9", r"\mu_{\mathrm{run}}", "+", "0.1", r"\mu_{\mathcal{B}}"],
                    [RUN, INK, INK, RUN, INK, INK, STAT])
        sg_p = mrow([r"\mathrm{buf}", r"\leftarrow", "0.9", r"\mathrm{buf}", "+", "1", r"\mathrm{grad}"],
                    [INK, INK, INK, INK, INK, INK, GRAD])
        r_bn = txt("BN", size=SIZE_SMALL, color=RUN, weight=MEDIUM)
        r_sg = txt("SGD", size=SIZE_SMALL, color=DIM, weight=MEDIUM)
        CMP_L = 2.0                                 # left edge: 0.4 clear of the chart's right end
        Y_BN, Y_SG = 0.3, -0.5                      # row baselines (headers 0.55 below the vote labels)
        col_w = [max(a.width, c.width) for a, c in zip(bn_p, sg_p)]
        gaps = [0.1, 0.16, 0.14, 0.12, 0.16, 0.14]   # boxed coefficients get room on both sides
        x = CMP_L + max(r_bn.width, r_sg.width) + 0.22
        col_x = []                                  # (left, right) of each column
        for k, w in enumerate(col_w):
            col_x.append((x, x + w))
            x += w + (gaps[k] if k < len(gaps) else 0)
        assert x <= config.frame_x_radius - 0.42, x
        for row, base, lab in ((bn_p, Y_BN, r_bn), (sg_p, Y_SG, r_sg)):
            for k, m in enumerate(row):
                l, r = col_x[k]
                if k == 0:
                    m.move_to([r, 0, 0], aligned_edge=RIGHT)       # lhs: flush against the arrow
                elif k in (3, 6):
                    m.move_to([l, 0, 0], aligned_edge=LEFT)        # variables: left-aligned
                else:
                    m.move_to([0.5 * (l + r), 0, 0])               # arrow, '+', coefficients: centred
                m.align_baseline(base)
            lab.move_to([CMP_L, 0, 0], aligned_edge=LEFT)
            lab.shift(UP * (base - text_baseline(lab)))
        h_past = txt("past", size=SIZE_TINY, color=DIM)
        h_new = txt("new", size=SIZE_TINY, color=DIM)
        h_past.move_to([0.5 * (col_x[2][0] + col_x[3][1]), Y_BN + 0.5, 0])
        h_new.move_to([0.5 * (col_x[5][0] + col_x[6][1]), Y_BN + 0.5, 0])
        box_bn = SurroundingRectangle(bn_p[5], buff=0.05, corner_radius=0.05, color=STAT, stroke_width=2.2)
        box_sg = SurroundingRectangle(sg_p[2], buff=0.05, corner_radius=0.05, color=INK, stroke_width=2.2)
        tag_bn = math(r"m = 0.1", font_size=SIZE_TINY, color=STAT).next_to(box_bn, DOWN, buff=0.1)
        tag_sg = VGroup(txt("momentum", size=SIZE_TINY, color=INK), math(r"= 0.9", font_size=SIZE_TINY, color=INK))
        tag_sg.arrange(RIGHT, buff=0.1)
        tag_sg[1].align_baseline(text_baseline(tag_sg[0]))
        tag_sg.next_to(box_sg, DOWN, buff=0.1)
        cmp_bn = [r_bn, *bn_p]
        cmp_sg = [r_sg, *sg_p]
        cmp_all = [h_past, h_new, *cmp_bn, *cmp_sg, box_bn, box_sg, tag_bn, tag_sg]

        biased = chip([txt("training: biased, divide by 32", size=SIZE_TINY, color=STAT)], STAT, fill=0.08)
        unbiased = chip([mono("running_var", size=SIZE_TINY, color=RUN),
                         txt("unbiased, divide by 31", size=SIZE_TINY, color=RUN)], RUN, fill=0.08)
        VGroup(biased, unbiased).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([0.5 * (NL[0] + NR[0]), -1.65, 0])

        with self.beat("b05", min_dur=11.0) as b:
            self.play(*fout(n_ticks, n_old, n_new, n_mark, n_trail, n_lab_old, n_lab_new, n_track, fix2),
                      FadeOut(n_title, rate_func=win(0, 0.35)), FadeIn(v_head, rate_func=win(0.4, 0.8)),
                      LaggedStart(*[GrowFromEdge(c, LEFT) for c in cells], lag_ratio=0.08), run_time=1.2)
            self.play(Write(m01), *[Indicate(p, color=INK, scale_factor=1.3) for p in f_mean.get_part("m")],
                      run_time=0.9)
            b.wait_until("each")
            # BN: the 0.1 is the weight on the NEW batch mean
            self.play(FadeIn(lab_new, shift=UP * 0.08), Indicate(cells[0], color=STAT, scale_factor=1.15),
                      *fin(h_past, h_new, *cmp_bn, shift=UP * 0.06), run_time=0.7)
            self.play(FadeIn(lab_hist, shift=UP * 0.08), Create(box_bn), FadeIn(tag_bn, shift=UP * 0.05),
                      run_time=0.5)
            b.wait_until("reverse")
            # SGD: same 0.9 on the past, but its named number IS that 0.9; the new gradient gets 1
            self.play(*fin(*cmp_sg, shift=UP * 0.06), run_time=0.5)
            self.play(Create(box_sg), FadeIn(tag_sg, shift=UP * 0.05), run_time=0.45)
            # the reverse: each 'momentum' number boxes the term it names, in opposite columns
            self.play(Indicate(VGroup(box_bn, bn_p[5]), color=STAT, scale_factor=1.15),
                      Indicate(VGroup(box_sg, sg_p[2]), color=INK, scale_factor=1.15),
                      Indicate(h_new, color=STAT, scale_factor=1.2), Indicate(h_past, color=INK, scale_factor=1.2),
                      run_time=0.9)
            b.wait_until("stores")
            self.play(*[g.animate.set_fill(INK) for g in frac], Circumscribe(VGroup(*frac), color=INK, buff=0.06),
                      FadeIn(biased, shift=UP * 0.1), run_time=0.8)
            self.play(FadeIn(unbiased, shift=UP * 0.1), run_time=0.5)

        # ---------------------------------------------------------------- b06
        # m = 0.001 drawn bright and on top; the m = 0.1 line and the batch dots dim to ~25%
        RUN_LIGHT = interpolate_color(ManimColor(RUN), ManimColor(WHITE), 0.45)
        DIM1 = 0.25
        chart3 = RunChart(RM3, color=RUN_LIGHT, width=3.5, dots=False)
        self.remove(*leg)
        self.add(leg)
        leg3 = leg_item(Line(LEFT * 0.2, RIGHT * 0.2, color=RUN_LIGHT, stroke_width=3.5),
                        math(r"m = 0.001", font_size=SIZE_TINY, color=RUN_LIGHT))
        leg1 = leg_item(Line(LEFT * 0.2, RIGHT * 0.2, color=RUN, stroke_width=3.5).set_stroke(opacity=0.4),
                        math(r"m = 0.1", font_size=SIZE_TINY, color=RUN).set_opacity(0.6))
        leg_new = VGroup(leg1, leg3, tsm_item()).arrange(RIGHT, buff=0.36)
        leg_new.move_to(leg).align_to(leg, LEFT)
        m001 = math(r"m = 0.001", font_size=SIZE_LABEL, color=INK)
        m001.move_to(m01, aligned_edge=LEFT).align_baseline(m01)
        lab_new2 = txt("new batch 0.1%", size=SIZE_TINY, color=STAT).move_to(lab_new, aligned_edge=LEFT)
        lab_hist2 = txt("history 99.9%", size=SIZE_TINY, color=RUN).move_to(lab_hist, aligned_edge=RIGHT)
        cells_l = cells[0].get_left()[0]
        full_w = (NR - NL)[0]
        w0_end = cw * 0.01
        # the nine history cells merge into one continuous bar while the new-batch share shrinks
        hist_bar = RoundedRectangle(width=full_w - w0_end - 0.03, height=0.42, corner_radius=0.05, fill_color=RUN,
                                    fill_opacity=0, stroke_width=0)
        hist_bar.move_to([cells_l + w0_end + 0.03 + (full_w - w0_end - 0.03) / 2, cells[1].get_center()[1], 0])
        dot_ops = [d.base_op for d in chart.dots]

        def vote_shrink(a):
            w0 = cw * (1 - 0.99 * a)                     # 10% -> 0.1% of the bar
            cells[0].stretch_to_fit_width(max(w0 - 0.05 * (1 - a), 0.014)).align_to([cells_l, 0, 0], LEFT)
            rest = full_w - w0
            for k in range(1, 10):
                c = cells[k]
                c.stretch_to_fit_width(rest / 9 - 0.05 * (1 - a) + 1e-3 * a)
                c.move_to([cells_l + w0 + rest * (k - 0.5) / 9, c.get_center()[1], 0])
                c.set_fill(opacity=0.55 * (1 - a))
            hist_bar.set_fill(opacity=0.55 * a)
            # dim the m = 0.1 run
            k = 1 - (1 - DIM1) * a
            chart.line.set_stroke(opacity=k)
            chart.head.set_fill(opacity=k)
            for d, op in zip(chart.dots, dot_ops):
                d.set_fill(opacity=op * k)

        def sweep3(a):
            S = step_of_x(PX0 + (PX1 - PX0) * a)
            chart3.set_state(S, S)

        lag_line = Line(P(200, RM3_200) + RIGHT * 0.07, P(200, TRUE_200) + RIGHT * 0.07, color=INK, stroke_width=2)
        lag_lab = txt(f"step 200: {RM3_200:.2f} vs {TRUE_200:.2f}", size=SIZE_TINY, color=INK)
        lag_lab.next_to(P(200, -0.02), RIGHT, buff=0.35)
        lag_ptr = Line(lag_lab.get_left() + LEFT * 0.06, P(200, RM3_200) + RIGHT * 0.1 + DOWN * 0.04,
                       color=INK, stroke_width=1.5)

        # comparison table: rows m = 0.1 / m = 0.001; each column backs one claim
        # ('slower to lock on': val loss at step 500; 'steadier': |mean error| at step 10k)
        TS = SIZE_TINY
        t_rows = [math(r"m = 0.1", font_size=TS, color=RUN), math(r"m = 0.001", font_size=TS, color=RUN_LIGHT)]
        t_h = [VGroup(txt("val loss", size=TS, color=DIM), txt("@ step 500", size=TS, color=DIM)),
               VGroup(txt("|mean error|", size=TS, color=DIM), txt("@ step 10k", size=TS, color=DIM))]
        for h in t_h:
            h.arrange(DOWN, buff=0.05)
        t_v = [[txt(f"{DEV500['dev_loss_running_m0.1']:.3f}", size=SIZE_SMALL, color=INK),
                txt(f"{ERR_END['m0.1_mean_abs_err_median']:.3f}", size=SIZE_SMALL, color=INK)],
               [txt(f"{DEV500['dev_loss_running_m0.001']:.3f}", size=SIZE_SMALL, color=INK),
                txt(f"{ERR_END['m0.001_mean_abs_err_median']:.3f}", size=SIZE_SMALL, color=INK)]]
        # lower is better: m = 0.1 wins early (val loss), m = 0.001 wins later (error)
        assert DEV500['dev_loss_running_m0.1'] < DEV500['dev_loss_running_m0.001']
        assert ERR_END['m0.001_mean_abs_err_median'] < ERR_END['m0.1_mean_abs_err_median']
        TL = 2.1                                    # same left edge as b05's grid
        tw0 = max(m.width for m in t_rows)
        tx1 = TL + tw0 + 0.42 + t_h[0].width / 2
        tx2 = tx1 + t_h[0].width / 2 + 0.42 + t_h[1].width / 2
        assert tx2 + t_h[1].width / 2 <= config.frame_x_radius - 0.42
        TY_H, TY_R = 0.72, (0.16, -0.26)
        for h, hx in ((t_h[0], tx1), (t_h[1], tx2)):   # second header lines share one baseline
            h.move_to([hx, TY_H, 0])
            h.shift(UP * (TY_H - 0.13 - text_baseline(h[1])))
        t_rule = Line([TL, TY_H - 0.34, 0], [tx2 + t_h[1].width / 2, TY_H - 0.34, 0], color=GRID, stroke_width=1.5)
        for r, y in enumerate(TY_R):
            t_v[r][0].move_to([tx1, y, 0])
            t_v[r][1].move_to([tx2, y, 0])
            t_rows[r].move_to([TL, 0, 0], aligned_edge=LEFT)
            t_rows[r].align_baseline(text_baseline(t_v[r][0]))
        best = [SurroundingRectangle(t_v[0][0], buff=0.08, corner_radius=0.06, color=INK, stroke_width=2,
                                     fill_color=INK, fill_opacity=0.1),
                SurroundingRectangle(t_v[1][1], buff=0.08, corner_radius=0.06, color=INK, stroke_width=2,
                                     fill_color=INK, fill_opacity=0.1)]
        t_note = VGroup(txt("|mean error| = |running − true mean|,", size=TS, color=MUTED),
                        txt("median of 100 neurons; lower is better", size=TS, color=MUTED),
                        txt("his version tracked std, not var", size=TS, color=MUTED)).arrange(DOWN, buff=0.07,
                                                                                               aligned_edge=LEFT)
        t_note[2].shift(DOWN * 0.12)
        t_note.next_to([TL, TY_R[1] - 0.3, 0], DOWN, buff=0).align_to([TL, 0, 0], LEFT)
        assert t_note.get_right()[0] <= config.frame_x_radius - 0.42, t_note.get_right()[0]
        table_g = VGroup(*t_h, t_rule, *t_rows, *t_v[0], *t_v[1], t_note)

        # end bars: validation loss with running stats vs exact calibration (full 200k-step run);
        # they take the right column once the vote bar and table have gone. Labels sit above the
        # bars and say which running stats: PyTorch's m = 0.1 buffers (that line re-brightens)
        BL, BW = NL[0] - 0.1, 2.25
        bar_run = Rectangle(width=BW * DEV_RUN / 2.1, height=0.4, stroke_width=0, fill_color=RUN, fill_opacity=0.75)
        bar_cal = DashedVMobject(Rectangle(width=BW * DEV_CAL / 2.1, height=0.4), num_dashes=40,
                                 dashed_ratio=0.6).set_stroke(INK, width=2.2)
        bar_run.move_to([BL, 1.7, 0], aligned_edge=LEFT)
        bar_cal.move_to([BL, 0.78, 0], aligned_edge=LEFT)
        bl_run = VGroup(txt("running", size=SIZE_TINY, color=RUN), math(r"m = 0.1", font_size=SIZE_TINY, color=RUN),
                        txt("(PyTorch default)", size=SIZE_TINY, color=MUTED)).arrange(RIGHT, buff=0.14)
        bl_run[1].align_baseline(text_baseline(bl_run[0]))
        bl_run.next_to(bar_run, UP, buff=0.12).align_to(bar_run, LEFT)
        bl_cal = txt("exact calibration (fix 1)", size=SIZE_TINY, color=INK)
        bl_cal.next_to(bar_cal, UP, buff=0.12).align_to(bar_cal, LEFT)
        bv_run = txt(f"{DEV_RUN:.3f}", size=SIZE_LABEL, color=INK).next_to(bar_run, RIGHT, buff=0.14)
        bv_cal = txt(f"{DEV_CAL:.3f}", size=SIZE_LABEL, color=INK).next_to(bar_cal, RIGHT, buff=0.14)
        b_title = txt("validation loss, full 200k-step run", size=SIZE_SMALL, color=INK)
        b_title.move_to([0.5 * (NL[0] + NR[0]), 2.62, 0])
        assert max(bl_run.get_right()[0], bv_run.get_right()[0]) <= config.frame_x_radius - 0.42

        def rebright(a):
            k = DIM1 + (1 - DIM1) * a
            chart.line.set_stroke(opacity=k)
            chart.head.set_fill(opacity=k)
            leg1[0].set_stroke(opacity=0.4 + 0.6 * a)
            leg1[1].set_opacity(0.6 + 0.4 * a)

        vote_all = [cells[0], *cells[1:], hist_bar, lab_new2, lab_hist2, v_head, m001]

        with self.beat("b06", min_dur=13) as b:
            self.add(hist_bar)
            # value labels swap out-then-in (no in-place text morph)
            self.play(*fout(*cmp_all, biased, unbiased, c30),
                      *[g.animate.set_fill(MUTED) for g in frac],
                      *fout(m01, lab_new, lab_hist, rate_func=win(0, 0.4)),
                      *fin(m001, lab_new2, lab_hist2, rate_func=win(0.5, 1.0)),
                      UpdateFromAlphaFunc(self.driver, lambda m, a: vote_shrink(a)), run_time=1.2)
            self.add(chart3.line)
            self.bring_to_front(cal_curve)
            self.play(FadeOut(leg, rate_func=win(0, 0.45)), FadeIn(leg_new, rate_func=win(0.5, 1.0)),
                      FadeIn(chart3.head), run_time=0.6)
            self.drive(sweep3, run_time=max(2.0, b.at("slower") - b.elapsed - 0.1))
            # 'slower to lock on': the step-200 gap, and the table (in from here, ~5 s on screen);
            # m = 0.1 has the lower val loss at step 500
            self.play(Create(lag_line), FadeIn(lag_lab), Create(lag_ptr), FadeIn(table_g, shift=UP * 0.08),
                      run_time=0.7)
            self.play(Create(best[0]), Indicate(t_h[0], color=INK, scale_factor=1.1), run_time=0.5)
            b.wait_until("steadier")
            # steadier: a flash runs along the smooth m = 0.001 line; it has the lower error at 10k
            self.play(ShowPassingFlash(chart3.line.copy().set_stroke(INK, width=6), time_width=0.35),
                      Create(best[1]), Indicate(t_h[1], color=INK, scale_factor=1.1), run_time=1.0)
            b.wait_until(b.at("averages") - 0.05)
            # clear the right column, then the validation bars move into it
            self.play(*fout(*vote_all, table_g, *best), run_time=0.35)
            self.play(GrowFromEdge(bar_run, LEFT), FadeIn(bl_run), FadeIn(b_title, shift=DOWN * 0.08),
                      UpdateFromAlphaFunc(self.driver, lambda m, a: rebright(a)), run_time=0.6)
            b.wait_until("exact")
            self.play(Create(bar_cal), FadeIn(bl_cal), run_time=0.8)
            b.wait_until("same")
            self.play(FadeIn(bv_run), FadeIn(bv_cal), run_time=0.6)
            b.wait_until("two")
            self.play(Circumscribe(VGroup(bv_run, bv_cal), color=INK, buff=0.1), run_time=1.0)

    # -----------------------------------------------------------------------------
    def b07_b08(self):
        sw = TrainEvalSwitch(mode="train")
        sw.remove(sw.l_train, sw.l_eval)
        sw.src_train.remove(sw.src_train[2])            # captions rebuilt below with the code names
        sw.src_eval.remove(sw.src_eval[2])
        # the chapter's notation: calligraphic B for the batch (the shared switch uses an italic B)
        mu_sig = math(r"\mu_{\mathcal{B}},\ \sigma_{\mathcal{B}}", font_size=SIZE_LABEL, color=STAT)
        mu_sig.move_to(sw.src_train[0])
        sw.src_train.submobjects[1] = mu_sig
        sw.scale(0.78).move_to([-3.0, -0.15, 0])
        lt = mono("model.train()", size=SIZE_SMALL, color=STAT)
        le = mono("model.eval()", size=SIZE_SMALL, color=RUN)
        cap_t = VGroup(lt, txt("batch statistics", size=SIZE_TINY, color=DIM)).arrange(RIGHT, buff=0.2)
        cap_e = VGroup(le, txt("running statistics", size=SIZE_TINY, color=DIM)).arrange(RIGHT, buff=0.2)
        cap_t.next_to(sw.src_train[0], UP, buff=0.14).align_to(sw.src_train[0], LEFT)
        cap_e.next_to(sw.src_eval[0], DOWN, buff=0.14).align_to(sw.src_eval[0], LEFT)
        cap_t[1].align_to(lt, DOWN)
        cap_e[1].align_to(le, DOWN)
        vis = {"k": 0.0}

        def lever_t():
            p, e = sw.pivot.get_center(), sw.lever.get_end()
            return float(np.clip((e[1] - p[1] + 0.2) / 0.4, 0, 1))  # 1 at train, 0 at eval

        lt.add_updater(lambda m: m.set_opacity(vis["k"] * (0.35 + 0.65 * lever_t())))
        le.add_updater(lambda m: m.set_opacity(vis["k"] * (0.35 + 0.65 * (1 - lever_t()))))

        rows = [
            dict(train=J1, eval=J1_EVAL, color=XHAT, fmt="{:.2f}", range=(-4.4, -0.8),
                 label=txt("BN layer 1, neuron 69", size=SIZE_TINY, color=DIM)),
            dict(train=J5, eval=J5_EVAL, color=ACT, fmt="{:.2f}", range=(-3.3, 1.2),
                 label=txt("BN layer 5, neuron 84", size=SIZE_TINY, color=DIM)),
            dict(train=JP, eval=JP_EVAL, color=INK, fmt="{:.3f}", range=(0.3, 0.88),
                 label=txt("p('l' | 'abe')", size=SIZE_TINY, color=DIM)),
        ]
        tr = JitterTraces(rows)
        tr.move_to([3.95, -0.2, 0])
        ex = VGroup(txt("same example", size=SIZE_TINY, color=DIM), letter_tiles("abe", size=0.34),
                    txt("in 50 different batches", size=SIZE_TINY, color=DIM)).arrange(RIGHT, buff=0.15)
        # keep the traces and their header >= 0.4 units inside the right frame edge
        tr.shift(LEFT * max(0.0, max(ex.width + tr.get_left()[0], tr.get_right()[0]) - (config.frame_x_radius - 0.42)))
        tr.vis = 0.0
        tr.redraw()
        ex.next_to(tr, UP, buff=0.45).align_to(tr, LEFT)       # clear of b08's Circumscribe edge
        ev_tag = txt("dashed: eval-mode value", size=SIZE_TINY, color=RUN).next_to(tr.frames[2], DOWN, buff=0.32).align_to(tr.frames[2], RIGHT)
        wire = Line(sw.bn.get_right(), [tr.get_left()[0] - 0.2, sw.bn.get_center()[1], 0], color=FAINT, stroke_width=3)

        ux = sw.src_train[0].get_left()[0] + 0.4
        upd_arrow = Arrow([ux, sw.src_train[0].get_bottom()[1] - 0.04, 0], [ux, sw.src_eval[0].get_top()[1] + 0.04, 0],
                          buff=0, color=RUN, stroke_width=3, tip_length=0.14, max_tip_length_to_length_ratio=0.35)
        upd_lab = txt("update every step", size=SIZE_TINY, color=RUN).next_to(upd_arrow, RIGHT, buff=0.14)
        frozen = pill("frozen", RUN, size=SIZE_TINY).next_to(cap_e, RIGHT, buff=0.25)
        one_box = chip([mono("model.eval()", size=SIZE_BODY, color=INK)], INK, fill=0.06)
        one_box.move_to([-3.0, 2.55, 0])
        one_cap = txt("one line", size=SIZE_TINY, color=DIM).next_to(one_box, RIGHT, buff=0.2)
        # the chip is the eval() punchline: it waits dim (40%) until 'model dot eval'
        one_box_lit, one_cap_lit = one_box.copy(), one_cap.copy()
        one_box.fade(0.6)
        one_cap.fade(0.6)

        def pulse_dots(path, color, n=5, run_time=1.2):
            ds = [Dot(radius=0.06, color=color) for _ in range(n)]
            return LaggedStart(*[MoveAlongPath(d, path, rate_func=linear, remover=True) for d in ds],
                               lag_ratio=0.22, run_time=run_time)

        def show(a):
            vis["k"] = a
            tr.vis = a

        # ---------------------------------------------------------------- b07
        with self.beat("b07") as b:
            self.clear(run_time=0.6)
            self.add(lt, le, tr)
            self.play(*fin(sw, cap_t[1], cap_e[1], ex, ev_tag, one_box, one_cap), Create(wire),
                      UpdateFromAlphaFunc(self.driver, lambda m, a: show(a)), run_time=0.9)
            b.wait_until("Model dot train")
            self.play(Circumscribe(lt, color=STAT, buff=0.06), pulse_dots(sw.w_train, STAT, run_time=1.3), run_time=1.3)
            self.play(pulse_dots(sw.w_out, STAT, n=3, run_time=0.5))
            b.wait_until("updates")
            self.play(GrowArrow(upd_arrow), FadeIn(upd_lab), run_time=0.8)
            self.play(ShowPassingFlash(upd_arrow.copy().set_stroke(INK, width=5), time_width=0.5), run_time=0.7)
            b.wait_until("model dot eval")
            self.play(sw.flip("eval"), Transform(one_box, one_box_lit), Transform(one_cap, one_cap_lit), run_time=0.7)
            self.play(Indicate(one_box, color=INK, scale_factor=1.03), run_time=0.5)
            tr.mode = "eval"
            b.wait_until("frozen")
            self.play(FadeIn(frozen, shift=LEFT * 0.1), upd_arrow.animate.set_opacity(0.3),
                      upd_lab.animate.set_opacity(0.3), pulse_dots(sw.w_eval, RUN, run_time=1.2), run_time=1.2)
            b.wait_until("deterministic")
            self.play(Circumscribe(tr.nums[2], color=RUN, buff=0.08), run_time=1.0)

        # ---------------------------------------------------------------- b08
        # one-line DANGER tag where "update every step" was (clears both boxes)
        still_row = VGroup(txt("still updated", size=SIZE_TINY, color=DANGER, weight=SEMIBOLD),
                           txt("in train mode", size=SIZE_TINY, color=DANGER)).arrange(RIGHT, buff=0.1)
        still_row[1].shift(UP * (text_baseline(still_row[0]) - text_baseline(still_row[1])))
        still = VGroup(RoundedRectangle(width=still_row.width + 0.2, height=still_row.height + 0.08,
                                        corner_radius=0.08, fill_color=DANGER, fill_opacity=0.12,
                                        stroke_color=DANGER, stroke_width=1.4).move_to(still_row), still_row)
        still.next_to(upd_arrow, RIGHT, buff=0.14)
        still.set_y(0.5 * (sw.src_train[0].get_bottom()[1] + sw.src_eval[0].get_top()[1]))
        # the forgotten line: strike through model.eval() and tag it
        strike = Line(one_box.get_left() + RIGHT * 0.12, one_box.get_right() + LEFT * 0.12, color=DANGER,
                      stroke_width=4)
        forgot = pill("forgotten", DANGER, size=SIZE_SMALL).next_to(one_box, RIGHT, buff=0.25)
        with self.beat("b08", gap=1.0) as b:
            sw.lever.set_color(DANGER)
            self.play(sw.flip("train"), Circumscribe(VGroup(sw.c_train, sw.c_eval, sw.pivot), color=DANGER, buff=0.15),
                      FadeOut(frozen), upd_arrow.animate.set_opacity(1), FadeOut(upd_lab),
                      one_box.animate.fade(0.6), Create(strike), FadeOut(one_cap), FadeIn(forgot, shift=LEFT * 0.1),
                      run_time=0.7)
            tr.mode = "train"
            b.wait_until("predictions")
            self.play(ShowPassingFlash(upd_arrow.copy().set_stroke(DANGER, width=5), time_width=0.5),
                      FadeIn(still, shift=RIGHT * 0.1), run_time=0.8)
            self.play(Circumscribe(VGroup(tr.frames, tr.labels, tr.nums), color=DANGER, buff=0.15), run_time=0.9)
        tr.clear_updaters()
        lt.clear_updaters()
        le.clear_updaters()

    # -----------------------------------------------------------------------------
    def b09_b10(self):
        DW, DH, DC = 5.7, 4.15, -0.4
        dp = RoundedRectangle(width=DW, height=DH, corner_radius=0.2, fill_color=PANEL, fill_opacity=1,
                              stroke_color=GRID, stroke_width=1.5).move_to([-3.3, DC, 0])
        db = dp.copy().move_to([3.3, DC, 0])
        tp = mono("model.parameters()", size=SIZE_SMALL, color=INK).next_to(dp.get_top(), DOWN, buff=0.25)
        tb = mono("buffers (state_dict only)", size=SIZE_SMALL, color=INK).next_to(db.get_top(), DOWN, buff=0.25)

        def item(parts, color):
            return chip(parts, color, size=SIZE_SMALL, fill=0.14, buff_x=0.18, buff_y=0.1)

        p_emb = item([mono("emb.weight", size=SIZE_SMALL, color=WEIGHT), txt("27 × 10", size=SIZE_TINY, color=DIM)], WEIGHT)
        p_w = item([mono("Linear.weight", size=SIZE_SMALL, color=WEIGHT), txt("× 6", size=SIZE_TINY, color=DIM)], WEIGHT)
        p_g = item([math(r"\gamma", font_size=SIZE_LABEL, color=GAMMA),
                    mono("BatchNorm1d.weight", size=SIZE_SMALL, color=GAMMA), txt("× 6", size=SIZE_TINY, color=DIM)], GAMMA)
        p_b = item([math(r"\beta", font_size=SIZE_LABEL, color=BETA),
                    mono("BatchNorm1d.bias", size=SIZE_SMALL, color=BETA), txt("× 6", size=SIZE_TINY, color=DIM)], BETA)
        p_items = VGroup(p_emb, p_w, p_g, p_b).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        p_items.next_to(tp, DOWN, buff=0.35).align_to(dp, LEFT).shift(RIGHT * 0.45)
        b_items = VGroup(*[item([mono(n, size=SIZE_SMALL, color=RUN), txt("× 6", size=SIZE_TINY, color=DIM)], RUN)
                           for n in ("running_mean", "running_var", "num_batches_tracked")])
        b_items.arrange(DOWN, buff=0.22, aligned_edge=LEFT).next_to(tb, DOWN, buff=0.35).align_to(db, LEFT).shift(RIGHT * 0.45)

        # gradient arrows into every parameter
        gx = dp.get_right()[0] - 0.35
        g_arrows = [Arrow([gx, it.get_center()[1], 0], [it.get_right()[0] + 0.05, it.get_center()[1], 0],
                          buff=0, color=GRAD, stroke_width=3, max_tip_length_to_length_ratio=0.3,
                          tip_length=0.14) for it in p_items]
        g_lab = txt("gradients", size=SIZE_TINY, color=GRAD).next_to(VGroup(*g_arrows), UP, buff=0.12).align_to(g_arrows[0], RIGHT)
        opt = mono("optimizer.step()", size=SIZE_TINY, color=GRAD).next_to(VGroup(*g_arrows), DOWN, buff=0.25).align_to(g_arrows[0], RIGHT)
        # buffers: written by the forward pass, never by gradients
        fwd_src = txt("forward pass (train mode)", size=SIZE_TINY, color=ACT).move_to([3.3, DC + DH / 2 + 0.75, 0])
        fwd = Arrow(fwd_src.get_bottom() + DOWN * 0.04, tb.get_top() + UP * 0.12, buff=0, color=ACT, stroke_width=3,
                    tip_length=0.15)
        bgx = db.get_right()[0] - 0.35
        nog = Arrow([bgx, b_items[0].get_center()[1], 0], [b_items[0].get_right()[0] + 0.45, b_items[0].get_center()[1], 0],
                    buff=0, color=GRAD, stroke_width=3, tip_length=0.12, max_tip_length_to_length_ratio=0.4)
        nog_x = cross(nog.get_center() + LEFT * 0.02, size=0.13)
        nog_lab = txt("no gradients", size=SIZE_TINY, color=DANGER).next_to(nog_x, UP, buff=0.14).align_to(nog, RIGHT)
        sd_outline = DashedVMobject(RoundedRectangle(width=13.4, height=DH + 0.55, corner_radius=0.3).move_to([0, DC, 0]),
                                    num_dashes=90, dashed_ratio=0.55).set_stroke(INK, width=2)
        sd_lab = mono("model.state_dict()", size=SIZE_SMALL, color=INK)
        sd_lab.move_to([0, DC + (DH + 0.55) / 2, 0])
        sd_bg = BackgroundRectangle(sd_lab, color=BG, fill_opacity=1, buff=0.12)

        # the blocked gradient arrow is born dim and crossed out (never reads as "gradients flow")
        nog.set_opacity(0.4)
        with self.beat("b09", gap=1.2) as b:
            self.clear(run_time=0.5)
            self.play(*fin(dp, db, tp, tb), *fin(p_emb, p_w, shift=DOWN * 0.15), run_time=0.7)
            self.play(*fin(p_g, p_b, shift=DOWN * 0.3), run_time=0.7)
            b.wait_until("trained")
            self.play(LaggedStart(*[GrowArrow(a) for a in g_arrows], lag_ratio=0.15), FadeIn(g_lab), FadeIn(opt),
                      run_time=1.0)
            self.play(*[ShowPassingFlash(a.copy().set_stroke(INK, width=5), time_width=0.6) for a in g_arrows],
                      run_time=0.6)
            b.wait_until("running mean")
            self.play(LaggedStart(*[FadeIn(it, shift=DOWN * 0.3) for it in b_items[:2]], lag_ratio=0.3), run_time=0.8)
            self.play(FadeIn(b_items[2], shift=DOWN * 0.3), run_time=0.4)
            b.wait_until("buffers")
            self.play(GrowArrow(nog), Create(nog_x), FadeIn(nog_lab), run_time=0.6)
            b.wait_until("saved")
            self.play(Create(sd_outline), FadeIn(sd_bg), FadeIn(sd_lab), run_time=1.0)
            b.wait_until("written")
            self.play(FadeIn(fwd_src), GrowArrow(fwd), run_time=0.7)
            self.play(*[Indicate(it, color=RUN, scale_factor=1.05) for it in b_items], run_time=0.6)
            b.wait_until("never")
            self.play(Indicate(nog_x, color=DANGER, scale_factor=1.5), Indicate(nog_lab, color=DANGER, scale_factor=1.2),
                      run_time=0.8)

        # ---------------------------------------------------------------- b10
        code = mono("print(sum(p.numel() for p in model.parameters()))", size=SIZE_SMALL, color=DIM)
        out = mono(f"{N_PARAMS}", size=SIZE_H1, color=INK)
        nb = VGroup(code, out).arrange(DOWN, buff=0.25)
        nb_bg = panel(nb, buff=0.3)
        nb_g = VGroup(nb_bg, nb).move_to([0.6, 2.1, 0])
        nb_tag = txt("your notebook", size=SIZE_TINY, color=MUTED).next_to(nb_bg, LEFT, buff=0.25)

        # proportional bar: 270 | 45,700 | 1,054
        BW, BH, BY, GAP = 11.0, 0.62, 0.45, 0.035
        x0 = -BW / 2
        w_emb, w_lin, w_bn = (BW * n / N_PARAMS for n in (N_EMB, N_LIN, N_BN))
        r_emb = Rectangle(width=w_emb, height=BH, stroke_width=0, fill_color=WEIGHT, fill_opacity=1)
        r_lin = Rectangle(width=w_lin, height=BH, stroke_width=0, fill_color=WEIGHT, fill_opacity=0.5)
        r_g = Rectangle(width=w_bn / 2, height=BH, stroke_width=0, fill_color=GAMMA, fill_opacity=1)
        r_b = Rectangle(width=w_bn / 2, height=BH, stroke_width=0, fill_color=BETA, fill_opacity=1)
        r_emb.move_to([x0, BY, 0], aligned_edge=LEFT)
        r_lin.next_to(r_emb, RIGHT, buff=GAP)
        r_g.next_to(r_lin, RIGHT, buff=GAP)
        r_b.next_to(r_g, RIGHT, buff=0)
        pbar = VGroup(r_emb, r_lin, r_g, r_b)
        l_emb = VGroup(txt("embedding", size=SIZE_TINY, color=DIM), txt(comma(N_EMB), size=SIZE_SMALL, color=INK)).arrange(DOWN, buff=0.06)
        l_emb.next_to(r_emb, DOWN, buff=0.22).align_to(r_emb, LEFT)
        l_lin = VGroup(txt("Linear weights", size=SIZE_TINY, color=INK),
                       txt(comma(N_LIN), size=SIZE_SMALL, color=INK, weight=SEMIBOLD)).arrange(DOWN, buff=0.04)
        l_lin.move_to(r_lin)
        l_bn = VGroup(txt("gammas and betas", size=SIZE_TINY, color=GAMMA),
                      txt(comma(N_BN), size=SIZE_SMALL, color=INK)).arrange(DOWN, buff=0.06)
        l_bn.next_to(VGroup(r_g, r_b), DOWN, buff=0.22).align_to(r_b, RIGHT)
        pct = txt(f"{100 * N_BN / N_PARAMS:.1f}% of the model", size=SIZE_TINY, color=MUTED)
        pct.next_to(l_bn, DOWN, buff=0.08).align_to(l_bn, RIGHT)
        def mt(n):                                     # mathtext thousands separator, no space
            return f"{n:,}".replace(",", "{,}")

        eq = math(rf"{mt(N_EMB)} + {mt(N_LIN)} + {mt(N_BN)} = {mt(N_PARAMS)}", font_size=SIZE_MATH,
                  tex_to_color={mt(N_EMB): WEIGHT, mt(N_LIN): WEIGHT, mt(N_BN): GAMMA})
        eq.move_to([-1.5, -1.2, 0])
        eq_parts = [eq.get_part(mt(N_EMB)), eq.get_part("+", 0), eq.get_part(mt(N_LIN)), eq.get_part("+", 1),
                    eq.get_part(mt(N_BN)), eq.get_part("="), eq.get_part(mt(N_PARAMS))]
        zero_tag = pill("0 parameters", INK, size=SIZE_SMALL)

        # compact buffers drawer, lower right: same chips at 0.9 x SIZE_SMALL (>= 18 pt), no "x 6"
        cb_s = 0.9
        cb_title = mono("buffers", size=SIZE_SMALL * cb_s, color=INK)
        cb_items = VGroup(*[chip([mono(n, size=SIZE_SMALL * cb_s, color=RUN)], RUN, fill=0.14, buff_x=0.16, buff_y=0.06)
                            for n in ("running_mean", "running_var", "num_batches_tracked")])
        cb_items.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        cb_in = VGroup(cb_title, cb_items).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        cb_panel = RoundedRectangle(width=cb_in.width + 0.5, height=cb_in.height + 0.36, corner_radius=0.18,
                                    fill_color=PANEL, fill_opacity=1, stroke_color=GRID, stroke_width=1.5)
        cb_panel.move_to(cb_in)
        cb = VGroup(cb_panel, cb_in)
        cb.move_to([0, 0, 0]).align_to([config.frame_x_radius - 0.55, 0, 0], RIGHT)
        cb.align_to([0, -config.frame_y_radius + 0.45, 0], DOWN)

        with self.beat("b10", gap=0.7) as b:
            fades = [sd_outline, sd_bg, sd_lab, fwd, fwd_src, nog, nog_x, nog_lab, g_lab, opt, *g_arrows]
            # 1) the drawer contents leave (both drawers, every label and arrow)
            self.play(*fout(*fades, tp, p_emb, p_w, p_g, p_b, tb, *b_items), run_time=0.45)
            # 2) only the empty panels move: left -> notebook cell, right -> compact buffers drawer
            self.play(ReplacementTransform(dp, nb_bg), ReplacementTransform(db, cb_panel), run_time=0.6)
            # 3) the new contents arrive
            self.play(FadeIn(nb, shift=DOWN * 0.12), FadeIn(nb_tag),
                      *fin(cb_title, *cb_items, shift=DOWN * 0.08), run_time=0.5)
            keep_buf = VGroup(cb_panel, cb_title, *cb_items)
            self.play(Indicate(out, color=INK, scale_factor=1.12), run_time=0.6)
            b.wait_until("parameters")
            self.play(TransformFromCopy(out, pbar), run_time=0.9)
            self.play(FadeIn(l_lin), FadeIn(l_emb, shift=UP * 0.1), *[Write(p) for p in eq_parts[:4]], run_time=0.6)
            b.wait_until("one thousand")
            self.play(FadeIn(l_bn, shift=UP * 0.1), Write(eq_parts[4]), Indicate(r_g, color=GAMMA, scale_factor=1.3),
                      Indicate(r_b, color=BETA, scale_factor=1.3), run_time=0.9)
            b.wait_until("gammas")
            self.play(FadeIn(pct), *[Write(p) for p in eq_parts[5:]], run_time=0.8)
            b.wait_until("buffers")
            zero_tag.next_to(keep_buf, LEFT, buff=0.3)
            self.play(FadeIn(zero_tag, shift=RIGHT * 0.15), Circumscribe(keep_buf, color=INK, buff=0.1), run_time=0.9)
            b.wait_until(b.at("all", end=True) + 0.2)          # hold the punchline a moment
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        self.pad_audio_to_video()

    def pad_audio_to_video(self, extra: float = 0.0):
        """The final fade runs past the last narration sample; append silence so the audio
        stream ends with the video. The muxer ignores Manim's -shortest option, so pad to the
        clock exactly. Avoids A/V drift when chapters are joined by stream-copy concat.
        (The clock matches the frame count on a fresh render; cached plays advance it by the
        exact run_time while their frames were floored, so render finals from a clean cache.)"""
        from pydub import AudioSegment
        fw = self.renderer.file_writer
        if not getattr(fw, "includes_sound", False) or self._only is not None:
            return
        cur = fw.audio_segment.duration_seconds
        short = self.renderer.time + extra - cur
        if short > 0:
            fw.add_audio_segment(AudioSegment.silent(duration=int(np.ceil(short * 1000))), time=cur)
