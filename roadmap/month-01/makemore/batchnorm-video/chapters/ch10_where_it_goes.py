"""Chapter 10 - Where it goes.

b01  David's NetworkStrip: slots 2-5 fill with BN as a dot walks the forward pass;
     the notebook's MLP.__init__ loop lights up line by line in sync.
b02  Zoom into block 1: the tanh glyph opens into a tanh_rail fed by the real
     layer-1 BN output (init_stats.json, std 1.00) sitting in the Goldilocks zone.
b03  The block morphs into ResNet's conv -> BN -> ReLU, assembles a bottleneck
     block with a skip, bias=False code chips, then BatchNorm2d: one channel
     across a batch of feature maps plays the role of one MLP neuron (column).
     The bottleneck stays up, reduced and dimmed, in the top band; its BN flies
     out to become the channel column.
b04  The generic recipe: weights -> norm -> nonlinearity, plus the debated
     post-activation variant (ghost row travels solid, then turns dashed).
     Fade to BG after "better" (beat gap 0.5 s at chapter end).

Render (from VD):
    uv run manim render -qm --media_dir media/ch10 chapters/ch10_where_it_goes.py Ch10WhereItGoes
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import *

# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------
_INIT = load_precomputed("init_stats")
_L1 = _INIT["configs"]["bn_tanh_gain1.667"]["batches"]["1024"]["layers"][0]
_HC = _L1["preact"]["hist_common"]          # fixed [-8, 8], 80 bins
assert abs(_HC["edges"][10] + 6.0) < 1e-9 and abs(_HC["edges"][70] - 6.0) < 1e-9
PRE_COUNTS_80 = np.asarray(_HC["counts"], float)
PRE_COUNTS = PRE_COUNTS_80[10:70]           # [-6, 6], 60 bins of width 0.2 (no mass outside)
assert PRE_COUNTS.sum() == PRE_COUNTS_80.sum()
PRE_STD = float(_L1["preact"]["std"])        # 1.000 (BN output of layer 1 at init)
ACT_COUNTS = np.asarray(_L1["act"]["hist"]["counts"], float)   # tanh output, [-1, 1], 50 bins
SAT_PCT = float(_L1["act"]["sat_pct"])       # 2.645 % with |tanh| > 0.97

_NA = load_precomputed("norm_axes")
NA_X = np.asarray(_NA["x"], float)                       # 8 x 12 pre-BN values (bn_mechanics.sub)
NA_BN = np.asarray(_NA["batchnorm"]["out"], float)       # per-column normalised
NA_COL = 3                                               # neuron 28, the ch5 highlight column

MLP_INIT_SRC = '''
for _ in range(n_layers):
    layers += [nn.Linear(fan_in, n_hidden, bias=False),
               nn.BatchNorm1d(n_hidden),
               nn.Tanh()]
    fan_in = n_hidden
layers += [nn.Linear(n_hidden, vocab_size, bias=False),
           nn.BatchNorm1d(vocab_size)]
'''

CODE_FAINT = 0.42


# ---------------------------------------------------------------------------------------
# chapter helpers (local; common.py is read-only for chapters)
# ---------------------------------------------------------------------------------------
def hide(*mobs):
    """Store every family member's opacity and make it invisible (keeps structure)."""
    for m in mobs:
        for f in m.family_members_with_points():
            f._ch10_op = (f.get_fill_opacity(), f.get_stroke_opacity())
            f.set_fill(opacity=0)
            f.set_stroke(opacity=0)
    return mobs


def reveal(*mobs, invert=False, **kw):
    """One ComponentAnimation per mobject (each its own owner, so the renderer treats
    it as moving): fade family members back to their stored opacity (or out)."""
    anims = []
    for m in mobs:
        fam = m.family_members_with_points()
        for f in fam:
            if not hasattr(f, "_ch10_op"):
                f._ch10_op = (f.get_fill_opacity(), f.get_stroke_opacity())

        def upd(_m, a, fam=fam):
            a = float(np.clip(a, 0, 1))      # Manim does not clip alpha for short sub-animations
            e = 1 - a if invert else a
            for f in fam:
                fo, so = f._ch10_op
                f.set_fill(opacity=fo * e)
                f.set_stroke(opacity=so * e)

        anims.append(ComponentAnimation(m, upd, rate_func=kw.get("rate_func", smooth),
                                        run_time=kw.get("run_time", 0.6)))
    return anims


def wipe_in(m, soft=1.2, **kw):
    """Left-to-right reveal of every family member of m (keeps hidden parts hidden)."""
    fam = m.family_members_with_points()
    ops = [(f.get_fill_opacity(), f.get_stroke_opacity()) for f in fam]
    xs = np.array([f.get_center()[0] for f in fam])
    x0, x1 = xs.min(), xs.max()
    for f in fam:
        f.set_fill(opacity=0)
        f.set_stroke(opacity=0)

    def upd(_m, a):
        a = float(np.clip(a, 0, 1))
        front = x0 - soft + a * (x1 - x0 + 2 * soft)
        for f, (fo, so), x in zip(fam, ops, xs):
            e = smooth(float(np.clip((front - x) / soft, 0, 1)))
            f.set_fill(opacity=fo * e)
            f.set_stroke(opacity=so * e)
    return ComponentAnimation(m, upd, **kw)


def conceal(*mobs, **kw):
    return reveal(*mobs, invert=True, **kw)


def dip(m, lo=0.2):
    """Opacity-only there-and-back dimming of m (never touches points, so it can run
    alongside a move of the same mobject; list it AFTER the move in play())."""
    fam = m.family_members_with_points()
    base = [(f.get_fill_opacity(), f.get_stroke_opacity()) for f in fam]

    def upd(_m, a):
        e = 1 - (1 - lo) * there_and_back(float(np.clip(a, 0, 1)))
        for f, (fo, so) in zip(fam, base):
            f.set_fill(opacity=fo * e)
            f.set_stroke(opacity=so * e)
    return ComponentAnimation(m, upd)


def glow_overlay(m, color, width=6.0, halo=16.0):
    """Outline-only copy of m (plus a soft halo) for flashing; add it, then animate."""
    a = m.copy().set_fill(opacity=0).set_stroke(color, width=width, opacity=1)
    h = m.copy().set_fill(opacity=0).set_stroke(color, width=halo, opacity=0.22)
    g = VGroup(h, a)
    for f in g.family_members_with_points():
        f._peak = f.get_stroke_opacity()
        f.set_stroke(opacity=0)
    return g


def flash_anim(ov, run_time=0.8):
    def upd(m, a):
        e = there_and_back(a)
        for f in m.family_members_with_points():
            f.set_stroke(opacity=f._peak * e)
    return UpdateFromAlphaFunc(ov, upd, run_time=run_time, remover=True, rate_func=linear)


def glyph_range(text_mob, s, sub, nth=0):
    """Glyphs of `sub` inside a Text built from `s` (Text drops whitespace glyphs)."""
    idx = -1
    for _ in range(nth + 1):
        idx = s.index(sub, idx + 1)
    start = len(re.sub(r"\s", "", s[:idx]))
    n = len(re.sub(r"\s", "", sub))
    return VGroup(*text_mob[start:start + n])


def tidy_rail_labels(rail, gap=0.07):
    """Chapter-local layout fixes for the tanh rail: centre tanh(x) between the y-axis and
    the +2.09 threshold line, and nudge the x tick labels that the threshold lines (±2)
    or the zone edges (±6) cut through so they clear them by `gap`."""
    ax = rail.ax
    x0, x1 = ax.c2p(0, 0)[0], ax.c2p(TANH_SAT_X, 0)[0]
    lab = rail.curve_label
    lab.scale(0.88)
    lab.set_x(0.5 * (x0 + x1))
    xl = {-TANH_SAT_X: ax.c2p(-TANH_SAT_X, 0)[0], TANH_SAT_X: x1,
          -rail.x_max: ax.c2p(-rail.x_max, 0)[0], rail.x_max: ax.c2p(rail.x_max, 0)[0]}
    y_ax = ax.c2p(0, 0)[1]
    for t in ax.tick_labels:
        if abs(t.get_center()[1] - y_ax) > 0.5:     # y tick labels (−1, 1): leave alone
            continue
        cx = t.get_center()[0]
        v = (cx - x0) / (ax.c2p(1, 0)[0] - x0)
        if abs(abs(v) - 2) < 0.3:           # ±2: move toward 0, clear of the threshold line
            line = xl[np.sign(v) * TANH_SAT_X]
            if v > 0:
                t.shift(RIGHT * min(0.0, line - gap - t.get_right()[0]))
            else:
                t.shift(RIGHT * max(0.0, line + gap - t.get_left()[0]))
        elif abs(abs(v) - rail.x_max) < 0.3:   # ±6: move outward, off the zone edge
            edge = xl[np.sign(v) * rail.x_max]
            if v > 0:
                t.shift(RIGHT * max(0.0, edge + gap - t.get_left()[0]))
            else:
                t.shift(RIGHT * min(0.0, edge - gap - t.get_right()[0]))
    return rail


def feed_dimmed(rail, xs, radius=0.05, out_op=0.35, **kw):
    """TanhPlot.feed (common.py), chapter-local variant: a dot that did NOT saturate is
    dimmed to `out_op` while it slides out across the right-hand saturated zone, so a
    paused frame does not suggest that many inputs land in the red band."""
    xs = [float(x) for x in xs]
    n = len(xs)
    dots = [Dot(radius=radius, fill_opacity=0) for _ in xs]
    clip = lambda x: float(np.clip(x, -rail.x_max, rail.x_max))
    starts = [rail.in_hist.x_to_point(clip(x)) + UP * 0.06 for x in xs]
    mids = [rail.point_on_curve(x) for x in xs]
    ends = [rail.out_hist.x_to_point(float(np.tanh(x))) + RIGHT * 0.05 for x in xs]
    sat = [abs(x) > rail.thresh_x for x in xs]
    cols = [DANGER if s else ACT for s in sat]
    x_zone = rail.c2p(rail.thresh_x, 0)[0]
    x_end = rail.c2p(rail.x_max, 0)[0]
    life = 0.45
    out_h1 = rail.out_hist.heights.copy()

    def update(m, a):
        landed = 0
        for k, (d, p0, p1, p2, c, s) in enumerate(zip(dots, starts, mids, ends, cols, sat)):
            s0 = (1 - life) * k / max(n - 1, 1)
            t = (a - s0) / life
            if t <= 0 or t >= 1:
                d.set_fill(c, opacity=0)
                landed += t >= 1
                continue
            if t < 0.5:
                q = smooth(t / 0.5)
                pos = p0 + (p1 - p0) * q
            else:
                q = smooth((t - 0.5) / 0.5)
                pos = p1 + (p2 - p1) * q
            op = min(1.0, t / 0.08, (1 - t) / 0.06)
            if not s and t > 0.5:
                inside = float(np.clip((pos[0] - x_zone) / 0.12, 0, 1)) * float(np.clip((x_end - pos[0]) / 0.12, 0, 1))
                op *= 1 - (1 - out_op) * inside
            d.move_to(pos).set_fill(c, opacity=op)
        rail.out_hist._apply(out_h1 * (landed / max(n, 1)), *rail._out_stats())

    def finish(m):
        rail.out_hist._apply(out_h1, *rail._out_stats())

    return ComponentAnimation(rail, update, temps=dots, on_finish=finish, **kw)


def code_chip(s, size=20, paren_pad=0.18):
    """Code chip; the ')' right after 'False' gets `paren_pad` extra room so a focus box
    around 'bias=False' does not crowd it."""
    t = mono(s, size=size, color="#D7DCE6")
    if paren_pad and "False)" in s:
        k = s.count(")") - 1
        glyph_range(t, s, ")", k).shift(RIGHT * paren_pad)
    for tok, col in (("nn.Conv2d", "#8FC7D9"), ("nn.Linear", "#8FC7D9"), ("False", "#E7C98A")):
        if tok in s:
            glyph_range(t, s, tok).set_color(col)
    for tok in ("(", ")", ",", "=", "..."):
        k = 0
        while True:
            try:
                glyph_range(t, s, tok, k).set_color("#A0A8B8")
            except ValueError:
                break
            k += 1
    if "False" in s:
        glyph_range(t, s, "False").set_color("#E7C98A")
    bg = panel(t, buff=0.2, color=PANEL)
    g = VGroup(bg, t)
    g.text, g.src = t, s
    return g


def relu_curve(size, color=INK, stroke=3.5, n=60):
    s = size
    return ParametricFunction(lambda t: np.array([t, 1.2 * max(0.0, t) - 0.3 * s, 0.0]),
                              t_range=[-0.5 * s, 0.5 * s, s / n], use_smoothing=False,
                              color=color, stroke_width=stroke)


def tanh_curve(size, color=INK, stroke=3.5, n=60):
    s = size
    return ParametricFunction(lambda t: np.array([t, 0.3 * s * np.tanh(7.0 * t / s), 0.0]),
                              t_range=[-0.5 * s, 0.5 * s, s / n], use_smoothing=False,
                              color=color, stroke_width=stroke)


def conv_block(size=1.0, n=5, k=3, seed=0, step=0.32):
    """Conv layer icon: WEIGHT block holding an n x n feature map with a k x k kernel
    that keeps sliding (raster order). Parts: box, grid, kernel."""
    rng = np.random.default_rng(seed)
    box = RoundedRectangle(width=size, height=size, corner_radius=0.1 * size, stroke_color=WEIGHT,
                           stroke_width=2.5, fill_color=WEIGHT, fill_opacity=0.14)
    area = size * 0.74
    pitch = area / n
    cell = pitch * 0.8
    grid = VGroup()
    for r in range(n):
        for c in range(n):
            sq = Square(cell, stroke_width=0, fill_color=value_color(rng.normal(0.2, 1.0)), fill_opacity=0.9)
            sq.move_to(box.get_center() + np.array([(c - (n - 1) / 2) * pitch, ((n - 1) / 2 - r) * pitch, 0]))
            grid.add(sq)
    side = (k - 1) * pitch + cell + 0.06 * size
    kernel = Square(side, stroke_color=INK, stroke_width=2.5, fill_color=INK, fill_opacity=0.10)
    g = VGroup(box, grid, kernel)
    g.box, g.grid, g.kernel, g.n, g.k = box, grid, kernel, n, k
    positions = [(r, c) for r in range(n - k + 1) for c in range(n - k + 1)]
    state = {"t": rng.random() * len(positions) * step}

    def place(m, dt):
        state["t"] += dt
        P = len(positions)
        u = state["t"] / step
        i = int(u) % P
        j = (i + 1) % P
        f = smooth(min(1.0, (u - int(u)) / 0.55))
        if j == 0:          # wrap to the start: jump, don't sweep across
            f = 0.0
        def ctr(rc):
            r, c = rc
            a = grid[r * n + c].get_center()
            b = grid[(r + k - 1) * n + (c + k - 1)].get_center()
            return 0.5 * (a + b)
        p = ctr(positions[i]) * (1 - f) + ctr(positions[j]) * f
        pt = np.linalg.norm(grid[1].get_center() - grid[0].get_center())
        want = (k - 1) * pt + grid[0].width * (1 + 0.075 / 0.8)
        if abs(m.width - want) > 1e-4:
            m.width = want
        m.move_to(p)

    kernel.add_updater(place)
    place(kernel, 0)
    return g


def add_node(r=0.2):
    c = Circle(radius=r, stroke_color=INK, stroke_width=2.5, fill_color=PANEL, fill_opacity=1)
    p = VGroup(Line(LEFT * r * 0.55, RIGHT * r * 0.55), Line(DOWN * r * 0.55, UP * r * 0.55)).set_stroke(INK, 2.5)
    return VGroup(c, p.move_to(c))


def feature_tensor(B=4, C=5, H=4, W=4, cell=0.17, gap_in=0.035, gap_grid=0.2, gap_row=0.2, seed=5):
    """B x C grid of H x W feature maps (rows = examples, columns = channels).
    Each channel has its own offset/scale so per-channel normalisation is visible."""
    rng = np.random.default_rng(seed)
    mus = [0.3, -0.8, 0.5, 1.7, -0.3][:C]      # channel 3 (the highlighted one) sits well above 0
    sds = [0.8, 0.7, 1.1, 1.2, 0.9][:C]
    vals = np.stack([rng.normal(mus[c], sds[c], size=(B, H, W)) for c in range(C)], axis=1)  # B,C,H,W
    pitch = cell + gap_in
    gw = W * pitch - gap_in
    gh = H * pitch - gap_in
    maps = VGroup()
    for b in range(B):
        row = VGroup()
        for c in range(C):
            g = VGroup()
            for i in range(H):
                for j in range(W):
                    sq = Square(cell, stroke_width=0, fill_color=value_color(vals[b, c, i, j]), fill_opacity=1)
                    sq.move_to(np.array([j * pitch, -i * pitch, 0]))
                    g.add(sq)
            g.move_to(np.array([c * (gw + gap_grid), -b * (gh + gap_row), 0]))
            row.add(g)
        maps.add(row)
    maps.center()
    maps.vals = vals
    return maps


# ---------------------------------------------------------------------------------------
# scene
# ---------------------------------------------------------------------------------------
class Ch10WhereItGoes(NarratedScene):
    chapter = "ch10"

    def until(self, b, t):
        b.wait_until(float(t))

    def rt(self, b, t_end, lo=0.2, hi=None):
        r = max(lo, float(t_end) - b.elapsed)
        return min(r, hi) if hi else r

    def construct(self):
        self.title_card(hold=0.5)
        self.beat01()
        self.beat02()
        self.beat03()
        self.beat04()

    # -----------------------------------------------------------------------------------
    def beat01(self):
        """Time-driven: the dot, the block flashes, the BN fill and the code highlight
        are pure functions of beat time (dt-updaters), so they land on the words."""
        with self.beat("b01") as b:
            T = b.at
            net = NetworkStrip().move_to(UP * 1.72)
            for bn, sl in zip(net.bns, net.slots):
                bn.move_to(sl)
            saved = [bn.copy() for bn in net.bns]
            net.add(net.bns)
            for k in (1, 2, 3, 4):
                fade_to(net.bns[k], saved[k], 0.0)
            for k in (0, 5):
                net.slots[k].set_stroke(opacity=0)
            self.net = net

            br = net.brackets(color=DIM)
            y_lab = br.get_bottom()[1] - 0.26
            lab5 = txt("[ Linear → BN → tanh ] × 5", size=SIZE_SMALL, color=DIM)
            lab5.move_to([0.5 * (br[0].get_left()[0] + br[4].get_right()[0]), y_lab, 0])
            lab6 = txt("Linear → BN", size=SIZE_SMALL, color=DIM).move_to([br[5].get_center()[0], y_lab, 0])
            align_baselines(lab5, lab6)

            code = code_block(MLP_INIT_SRC, size=18)
            code.next_to(lab5, DOWN, buff=0.5).set_x(0)
            for ln in code.code_lines:
                ln.set_opacity(CODE_FAINT)
            code_tag = txt("MLP.__init__ in your notebook", size=SIZE_TINY, color=MUTED)
            code_tag.next_to(code, DOWN, buff=0.12).align_to(code, RIGHT)
            self.code = code

            # ---- timeline (seconds from beat start, from the word timestamps) ----------
            t_lin, t_tanh = T("linear"), T("tanh")
            t1, t2, t3 = T("linear", 2) + 0.02, T("batch") + 0.02, T("nonlinearity") + 0.04
            t_on = t1 - 0.45
            t4, t5 = T("five") - 0.3, T("plus")
            t6, t7, t8 = t5 + 0.42, T("batch", 2) + 0.02, T("logits") + 0.05
            t_off = t8 + 0.45
            P = lambda m: m.get_center().copy()
            steps = [(t_on, P(net.emb)), (t1, P(net.linears[0])), (t2, P(net.bns[0])), (t3, P(net.tanhs[0])),
                     (t4, P(net.tanhs[0]))]
            run_pts = [P(net.tanhs[0])]
            for k in range(1, 5):
                run_pts += [P(net.linears[k]), P(net.slots[k]), P(net.tanhs[k])]
            run_path = VMobject().set_points_as_corners(run_pts)
            steps2 = [(t5, P(net.tanhs[4])), (t6, P(net.linears[5])), (t7, P(net.bns[5])), (t8, P(net.logits))]

            def keyed(t, keys):
                if t <= keys[0][0]:
                    return keys[0][1]
                for (ta, pa), (tb, pb) in zip(keys[:-1], keys[1:]):
                    if t <= tb:
                        f = smooth((t - ta) / max(tb - ta, 1e-6))
                        return pa + (pb - pa) * f
                return keys[-1][1]

            def dot_pos(t):
                if t < t4:
                    return keyed(t, steps)
                if t < t5:
                    return run_path.point_from_proportion(float(np.clip((t - t4) / (t5 - t4), 0, 1)))
                return keyed(t, steps2)

            def dot_alpha(t):
                return float(np.clip((t - t_on) / 0.25, 0, 1) * np.clip((t_off - t) / 0.35, 0, 1))

            def bump(u, rise=0.12, fall=0.5):
                if u < -rise or u > fall:
                    return 0.0
                return smooth(1 + u / rise) if u < 0 else smooth(1 - u / fall)

            bt = lambda: self.time - b.start

            # flashes: (overlay, peak time)
            flashes = []
            for k, l in enumerate(net.linears[:5]):
                flashes.append((glow_overlay(l, INK, width=4), t_lin + 0.1 * k))
            for k, tg in enumerate(net.tanhs):
                flashes.append((glow_overlay(tg, ACT, width=6, halo=14), t_tanh + 0.1 * k))
            for j, k in enumerate((1, 2, 3, 4)):
                flashes.append((glow_overlay(net.slots[k], STAT, width=3, halo=10), t_tanh + 0.35 + 0.1 * j))
            flashes += [(glow_overlay(net.linears[0], INK, width=5), t1), (glow_overlay(net.bns[0][0], STAT, width=5), t2),
                        (glow_overlay(net.tanhs[0], ACT, width=6, halo=14), t3),
                        (glow_overlay(net.bns[5][0], STAT, width=5), t7),
                        (glow_overlay(net.logits, ACT, width=2.5, halo=8), t8)]
            ring6 = net.bns[5][0].copy().set_fill(opacity=0).set_stroke(STAT, width=3, opacity=0)
            ring6_src = ring6.copy()

            def flash_upd(m, dt, tp=0.0):
                e = bump(bt() - tp)
                for f in m.family_members_with_points():
                    f.set_stroke(opacity=f._peak * e)
            for ov, tp in flashes:
                ov.add_updater(lambda m, dt, tp=tp: flash_upd(m, dt, tp))

            def ring_upd(m, dt):
                u = bt() - t7
                if 0 <= u <= 0.7:
                    q = u / 0.7
                    m.become(ring6_src.copy().scale(1 + 0.6 * rush_from(q))).set_stroke(STAT, width=3, opacity=1 - q)
                else:
                    m.set_stroke(opacity=0)
            ring6.add_updater(ring_upd)

            dot = Dot(P(net.emb), radius=0.09, color=ACT, fill_opacity=0)
            halo = Dot(P(net.emb), radius=0.24, color=ACT, fill_opacity=0)

            def dot_upd(m, dt, peak=1.0):
                t = bt()
                m.move_to(dot_pos(t)).set_fill(opacity=peak * dot_alpha(t))
            dot.add_updater(lambda m, dt: dot_upd(m, dt, 1.0))
            halo.add_updater(lambda m, dt: dot_upd(m, dt, 0.25))

            # BN blocks 2-5 snap in as the dot passes their slot
            fill_idx = (1, 2, 3, 4)
            slot_x = {k: net.slots[k].get_center()[0] for k in fill_idx}
            rings = {k: net.slots[k].copy().set_stroke(STAT, width=3, opacity=0) for k in fill_idx}
            ring_src = {k: r.copy() for k, r in rings.items()}

            def net_upd(m, dt):
                t = bt()
                x = dot_pos(t)[0] if t >= t4 else -99.0
                for k in fill_idx:
                    u = float(np.clip((x - (slot_x[k] - 0.3)) / 0.75, 0, 1))
                    e = smooth(min(1.0, u / 0.6))
                    fade_to(net.bns[k], saved[k].copy().scale(1.35 - 0.35 * e), e)
                    net.slots[k].set_stroke(opacity=1 - e)
                    pulse = max(0.0, 1 - abs(u - 0.7) / 0.3) if u > 0.4 else 0.0
                    rings[k].become(ring_src[k].copy().scale(1 + 0.5 * max(0, u - 0.4))).set_stroke(
                        STAT, width=3, opacity=pulse)

            # code highlight follows the narration: line(s) for each spoken part
            sched = [(t1 - 0.06, [1]), (t2 - 0.06, [2]), (t3 - 0.06, [3]), (t4 + 0.05, [0, 1, 2, 3, 4]),
                     (t5, [5, 6]), (t_off + 0.1, [])]
            bars = []
            for ts, lines in sched:
                g = code_highlight(code, lines) if lines else VGroup()
                for f in g.family_members_with_points():
                    f._base = f.get_fill_opacity()
                    f.set_fill(opacity=0)
                bars.append(g)

            def ramp(u, w=0.22):
                return smooth(float(np.clip(u / w, 0, 1)))

            def code_upd(m, dt):
                t = bt()
                lit = np.zeros(len(code.code_lines))
                for k, ((ts, lines), g) in enumerate(zip(sched, bars)):
                    nxt = sched[k + 1][0] if k + 1 < len(sched) else 1e9
                    w = ramp(t - ts) * (1 - ramp(t - nxt))
                    for f in g.family_members_with_points():
                        f.set_fill(opacity=f._base * w)
                    for i in lines:
                        lit[i] = max(lit[i], w)
                for i, ln in enumerate(code.code_lines):
                    ln.set_opacity(CODE_FAINT + (1 - CODE_FAINT) * lit[i])

            # ---- 0 - 1.3  strip (slot 1 already filled, slot 6 shown as BN) + faint code
            self.play(wipe_in(net), FadeIn(code, shift=0.15 * UP), FadeIn(code_tag), run_time=1.3)
            self.add(*bars, *[ov for ov, _ in flashes], *rings.values(), ring6, halo, dot)
            net.add_updater(net_upd)
            code.add_updater(code_upd)
            self.timeline = [net, code, dot, halo, ring6] + [ov for ov, _ in flashes]

            # "five times": brackets stamp under the five blocks as the dot runs
            self.until(b, t4 + 0.05)
            self.play(LaggedStart(*[Create(x) for x in br[:5]], lag_ratio=0.3),
                      run_time=self.rt(b, t5 - 0.1, lo=0.6, hi=1.3))
            self.play(FadeIn(lab5, shift=0.08 * UP), Create(br[5]), run_time=0.45)
            self.until(b, t7 - 0.2)
            self.play(FadeIn(lab6, shift=0.08 * UP), run_time=0.4)
            self.b01_extra = VGroup(br, lab5, lab6, code_tag, *bars, *rings.values())

        for m in self.timeline:
            m.clear_updaters()
        for k in (1, 2, 3, 4):
            net.bns[k].become(saved[k])
            net.slots[k].set_stroke(opacity=0)
        net.has_bn = True
        self.remove(dot, halo, ring6, *[m for m in self.timeline[5:]])

    # -----------------------------------------------------------------------------------
    def beat02(self):
        net, code = self.net, self.code
        with self.beat("b02") as b:
            T = b.at
            # copies of block 1 that survive the zoom
            L = net.linears[0].copy()
            Bn = net.bns[0].copy()
            G = net.tanhs[0].copy()
            self.add(L, Bn, G)

            # the rail: real layer-1 BN output (= tanh input) at init, batch 1024
            rng = np.random.default_rng(10)
            pidx = rng.choice(len(PRE_COUNTS_80), size=5000, p=PRE_COUNTS_80 / PRE_COUNTS_80.sum())
            samples = -8.0 + 0.2 * pidx + 0.2 * rng.random(5000)
            in_y = PRE_COUNTS.max() / PRE_COUNTS.sum() / 0.2 * 1.12
            out_y = ACT_COUNTS.max() / ACT_COUNTS.sum() / 0.04 * 1.08
            rail = TanhPlot(x_max=6, width=7.0, height=2.8, inputs=samples, in_color=XHAT, out_bins=50,
                            in_y_max=in_y, out_y_max=out_y, in_height=0.85)
            rail.in_hist.set_data(counts=PRE_COUNTS)
            rail.out_hist.set_data(counts=ACT_COUNTS)
            rail.shift(np.array([1.05, 0.55, 0]) - rail.ax.get_center())
            tidy_rail_labels(rail)
            hide(*rail.submobjects)
            self.add(rail)
            self.rail = rail

            L_t = L.copy().scale(1.5).move_to([-5.75, 0.55, 0])
            Bn_t = Bn.copy().scale(1.5).move_to([-4.75, 0.55, 0])
            curve_t = rail.curve.copy().set_stroke(opacity=1)
            c = net.groups[0].get_center()
            wire_t = Line(L_t.get_right(), Bn_t.get_left(), color=FAINT, stroke_width=2.5)

            # 0 - 1.6  zoom: the strip blows up and fades; block 1 lands left; tanh opens up
            # (own run_times: the old scene clears fast, the new one settles over 1.6 s)
            self.play(net.animate(run_time=0.85, rate_func=rush_into).scale(1.9, about_point=c).set_opacity(0),
                      FadeOut(code, shift=0.4 * DOWN, run_time=0.6),
                      FadeOut(self.b01_extra, shift=0.3 * DOWN, run_time=0.6),
                      Transform(L, L_t, run_time=1.6), Transform(Bn, Bn_t, run_time=1.6),
                      Transform(G, curve_t, run_time=1.6),
                      *reveal(rail.ax, rail.guides, run_time=1.6,
                              rate_func=lambda t: smooth(float(np.clip((t - 0.3) / 0.7, 0, 1)))))
            self.remove(net, G)
            rail.curve.set_stroke(opacity=1)
            rail.curve._ch10_op = (0, 1)
            self.add(wire_t)
            self.L, self.Bn, self.wire_LB = L, Bn, wire_t

            paper = txt("Ioffe & Szegedy, 2015", size=SIZE_SMALL, color=DIM)
            paper.next_to(VGroup(L, Bn), DOWN, buff=0.4)
            self.play(FadeIn(paper, shift=0.1 * UP), run_time=self.rt(b, T("paper") + 0.3, hi=0.6))

            # "right before the nonlinearity": BN output wired into tanh's input; tails flagged
            self.until(b, T("before") - 0.1)
            a0 = Bn.get_right() + RIGHT * 0.08
            # lands on the left flank of the (real) input histogram, not the empty x = -6 end;
            # bows down-left so it passes under the left saturated zone
            a1 = rail.in_hist.x_to_point(-1.85, 0.1) + LEFT * 0.1
            wire = CurvedArrow(a0, a1, angle=0.85, color=XHAT, stroke_width=3, tip_length=0.16)
            ov = glow_overlay(Bn[0], STAT, width=5)
            self.add(ov)
            sat_labs = VGroup(*[txt("saturated", size=SIZE_TINY, color=DANGER).next_to(z, UP, buff=0.1)
                                for z in rail.zones])
            align_baselines(*sat_labs)
            self.play(Create(wire), flash_anim(ov, 0.9), FadeIn(sat_labs),
                      *reveal(rail.zones, rail.thresh_lines, rail.curve_label, run_time=0.9),
                      run_time=0.9)

            # "so what enters tanh": the real distribution grows in, then rides the curve
            self.until(b, T("so") - 0.2)
            in_lab = txt("BN output = tanh input", size=SIZE_SMALL, color=XHAT)
            in_lab.next_to(rail.in_hist.axis_line, DOWN, buff=0.22)
            sd = Readout(r"\sigma", PRE_STD, fmt="{:.2f}", color=XHAT, size=SIZE_SMALL)
            sd.move_to(rail.in_hist.x_to_point(4.2, 0.18))
            rail.in_hist.set_data(counts=np.zeros(60))
            self.play(rail.in_hist.animate_data(counts=PRE_COUNTS, run_time=0.8),
                      *reveal(rail.in_hist.axis_line, run_time=0.4),
                      FadeIn(in_lab, shift=0.1 * UP), FadeIn(sd),
                      run_time=0.8)
            xs = rng.choice(samples, 64, replace=False)
            feed = feed_dimmed(rail, xs, run_time=self.rt(b, T("zone") + 0.25, lo=1.5))
            rail.out_hist.set_data(counts=np.zeros(50))
            out_lab = txt("tanh output", size=SIZE_SMALL, color=DIM)
            out_lab.next_to(rail.out_hist.axis_line, DOWN, buff=0.22)
            sat = txt(f"{SAT_PCT:.1f}% saturated", size=SIZE_TINY, color=DIM)
            sat.next_to(out_lab, DOWN, buff=0.12)

            # "Goldilocks zone": the band between the tails lights up
            ax = rail.ax
            band = Rectangle(width=ax.c2p(TANH_SAT_X, 0)[0] - ax.c2p(-TANH_SAT_X, 0)[0],
                             height=ax.c2p(0, 1.15)[1] - rail.in_hist.axis_line.get_start()[1],
                             stroke_width=0, fill_color=INK, fill_opacity=0.07)
            band.move_to([ax.c2p(0, 0)[0], 0.5 * (ax.c2p(0, 1.15)[1] + rail.in_hist.axis_line.get_start()[1]), 0])
            gold = txt("Goldilocks zone", size=SIZE_LABEL, color=INK, weight=MEDIUM)
            gold.next_to(band, UP, buff=0.1)
            align_baselines(gold, *sat_labs)
            t_gold = T("Goldilocks") - 0.1 - b.elapsed

            def band_in(t):
                return smooth(np.clip((t * feed.run_time - t_gold) / 0.5, 0, 1))
            self.add(band)
            band.set_fill(opacity=0)
            self.play(feed, *reveal(rail.out_hist.axis_line, run_time=0.4),
                      band.animate(rate_func=band_in).set_fill(opacity=0.07),
                      FadeIn(gold, shift=0.1 * DOWN, rate_func=band_in),
                      FadeIn(out_lab, rate_func=lambda t: smooth(np.clip(t * 3, 0, 1))),
                      FadeIn(sat, rate_func=lambda t: smooth(np.clip((t - 0.6) / 0.4, 0, 1))),
                      run_time=feed.run_time)
            self.b02_extra = VGroup(paper, wire, in_lab, sd, out_lab, sat, band, gold, sat_labs)
            self.band = band

    # -----------------------------------------------------------------------------------
    def beat03(self):
        L, Bn, rail = self.L, self.Bn, self.rail
        with self.beat("b03", min_dur=17) as b:
            T = b.at
            Y = 0.55
            # ---- the bottleneck layout (final positions) --------------------------------
            kinds = ["c1", "bn", "relu", "c3", "bn", "relu", "c1", "bn", "add", "relu"]
            widths = {"c1": 1.0, "c3": 1.0, "bn": 0.5, "relu": 0.58, "add": 0.42}
            gap = 0.44
            total = sum(widths[k] for k in kinds) + gap * (len(kinds) - 1)
            x = -total / 2 + 0.35
            xs = []
            for k in kinds:
                xs.append(x + widths[k] / 2)
                x += widths[k] + gap
            blocks = []
            for i, (k, cx) in enumerate(zip(kinds, xs)):
                if k == "c1":
                    m = conv_block(1.0, n=4, k=1, seed=20 + i)
                elif k == "c3":
                    m = conv_block(1.0, n=5, k=3, seed=7)
                elif k == "bn":
                    m = bn_block(0.5, 0.95)
                elif k == "relu":
                    m = VGroup(relu_curve(0.58))
                else:
                    m = add_node()
                m.move_to([cx, Y, 0])
                blocks.append(m)
            conv3 = blocks[3]
            bnB = blocks[4]
            reluB = blocks[5]

            # ---- 0 - 1.6  the rail folds back into a tanh glyph; block 1 re-forms centre
            TRI = {"w": np.array([-1.9, Y, 0]), "n": np.array([0.0, Y, 0]), "f": np.array([1.8, Y, 0])}
            C = rail.curve.copy()
            self.add(C)
            rail.curve.set_stroke(opacity=0)
            G = tanh_curve(1.15).move_to(TRI["f"])
            L_t = L.copy().move_to(TRI["w"])
            Bn_t = Bn.copy().move_to(TRI["n"])
            hold = {"w": L, "n": Bn, "f": C}

            def wire_between(a, bkey):
                w = Line(LEFT, RIGHT, color=FAINT, stroke_width=2.5)

                def upd(m):
                    p0 = hold[a].get_right() + RIGHT * 0.06
                    p1 = hold[bkey].get_left() + LEFT * 0.06
                    if p1[0] - p0[0] < 0.05:
                        p1 = p0 + RIGHT * 0.05
                    m.put_start_and_end_on(p0, p1)
                w.add_updater(upd)
                return w

            labs = VGroup(*[txt(s, size=SIZE_LABEL, color=DIM) for s in ("Linear", "BN", "tanh")])
            for lab, key in zip(labs, ("w", "n", "f")):
                lab.move_to(TRI[key] + DOWN * 1.95)
            align_baselines(*labs)
            head = txt("your MLP block", size=SIZE_LABEL, color=DIM).move_to(UP * 2.75)

            later = lambda t: smooth(float(np.clip((t - 0.45) / 0.55, 0, 1)))
            self.play(FadeOut(rail, run_time=0.6), FadeOut(self.b02_extra, run_time=0.5),
                      FadeOut(self.wire_LB, run_time=0.3),
                      Transform(C, G, run_time=1.4), Transform(L, L_t, run_time=1.4), Transform(Bn, Bn_t, run_time=1.4),
                      FadeIn(labs, run_time=1.6, rate_func=later), FadeIn(head, shift=0.1 * DOWN, run_time=0.6))
            w1, w2 = wire_between("w", "n"), wire_between("n", "f")
            self.add(w1, w2)
            self.play(Create(w1), Create(w2), run_time=0.35)

            # "in ResNet, a real vision model"
            self.until(b, T("ResNet") - 0.15)
            head2 = txt("ResNet", size=SIZE_H2, color=INK, weight=SEMIBOLD).move_to(UP * 2.85)
            sub = txt("a real vision model  ·  He et al., 2015", size=SIZE_SMALL, color=DIM)
            sub.next_to(head2, DOWN, buff=0.16)
            self.play(Succession(FadeOut(head, shift=0.2 * UP, run_time=0.3),
                                 FadeIn(head2, shift=0.2 * UP, run_time=0.35)))
            self.until(b, T("real") - 0.05)
            self.play(FadeIn(sub, shift=0.1 * UP), run_time=0.6)

            # "convolution": Linear column -> conv block with a sliding 3x3 kernel
            self.until(b, T("convolution") - 0.3)
            bigc = conv_block(1.6, n=5, k=3, seed=7).move_to(TRI["w"])
            lab_conv = txt("conv 3×3", size=SIZE_LABEL, color=DIM).move_to(labs[0])
            align_baselines(lab_conv, labs[1])
            self.play(Transform(L, bigc.box.copy()), FadeTransform(labs[0], lab_conv), run_time=0.7)
            self.remove(L)
            hide(bigc.grid, bigc.kernel)
            self.add(bigc)
            hold["w"] = bigc
            self.play(*reveal(bigc.grid, bigc.kernel, run_time=0.4))

            # "batch norm": the BN block stays put and pulses
            self.until(b, T("batch") - 0.05)
            ov = glow_overlay(Bn[0], STAT, width=5)
            ring = Bn[0].copy().set_fill(opacity=0).set_stroke(STAT, width=3)
            self.add(ov, ring)
            self.play(flash_anim(ov, 0.7), ring.animate(rate_func=rush_from).scale(1.5).set_stroke(opacity=0),
                      run_time=0.7)
            self.remove(ring)

            # "ReLU": tanh glyph -> hinge
            self.until(b, T("ReLU") - 0.2)
            H = relu_curve(1.15).move_to(TRI["f"])
            lab_relu = txt("ReLU", size=SIZE_LABEL, color=DIM).move_to(labs[2])
            align_baselines(lab_relu, labs[1])
            self.play(Transform(C, H), FadeTransform(labs[2], lab_relu), run_time=0.6)

            # assemble the bottleneck around the morphed triple (conv3x3 -> BN -> ReLU)
            w1.clear_updaters(); w2.clear_updaters()
            others = [m for i, m in enumerate(blocks) if i not in (3, 4, 5)]
            for m in others:
                hide(m)
            self.add(*others)
            wires = VGroup()
            for a, c_ in zip(blocks[:-1], blocks[1:]):
                wires.add(Line(a.get_right() + RIGHT * 0.05, c_.get_left() + LEFT * 0.05, color=AXIS, stroke_width=2.5))
            x_in = blocks[0].get_left()[0] - 0.85
            stub = Arrow([x_in, Y, 0], blocks[0].get_left() + LEFT * 0.03, buff=0, color=AXIS, stroke_width=2.5,
                         tip_length=0.14, max_tip_length_to_length_ratio=0.4)
            x_lab = math("x", color=ACT, font_size=SIZE_LABEL).next_to(stub, LEFT, buff=0.1)
            out_arrow = Arrow(blocks[-1].get_right() + RIGHT * 0.03, blocks[-1].get_right() + RIGHT * 0.65, buff=0,
                              color=AXIS, stroke_width=2.5, tip_length=0.14, max_tip_length_to_length_ratio=0.4)
            addn = blocks[8]
            y_top = Y + 1.05
            xs0 = x_in + 0.35
            skip = VMobject(stroke_color=INK, stroke_width=2.5).set_points_as_corners(
                [[xs0, Y, 0], [xs0, y_top, 0], [addn.get_center()[0], y_top, 0], addn.get_top() + UP * 0.2])
            skip_tip = Triangle(fill_color=INK, fill_opacity=1, stroke_width=0).scale(0.07).rotate(PI)
            skip_tip.next_to(addn, UP, buff=0.02)
            skip_lab = txt("skip connection", size=SIZE_TINY, color=DIM)
            skip_lab.next_to(skip, UP, buff=0.08)
            blabs = VGroup()
            for k, m in zip(kinds, blocks):
                s = {"c1": "conv 1×1", "c3": "conv 3×3", "relu": "ReLU"}.get(k)
                if s:
                    blabs.add(txt(s, size=SIZE_TINY, color=DIM).next_to(m, DOWN, buff=0.2))
            align_baselines(*blabs)

            # code chips (built now so chip 1 can land on "like your code")
            chip1 = code_chip("nn.Linear(fan_in, n_hidden, bias=False)")
            chip2 = code_chip("nn.Conv2d(..., kernel_size=3, ..., bias=False)")
            cl1 = txt("your MLP", size=SIZE_SMALL, color=DIM)
            cl2 = txt("ResNet", size=SIZE_SMALL, color=DIM)
            chip2.next_to(chip1, DOWN, buff=0.22).align_to(chip1, LEFT)
            cl1.next_to(chip1, LEFT, buff=0.3)
            cl2.next_to(chip2, LEFT, buff=0.3)
            grp = VGroup(cl1, chip1, cl2, chip2).move_to([0, -2.45, 0])

            def bias_box(chip):
                g = glyph_range(chip.text, chip.src, "bias=False")
                return focus_box(g, buff=0.12, width=2.5)
            fb1, fb2 = bias_box(chip1), bias_box(chip2)

            # triple shrinks into its slot of the bottleneck; "like your code" -> chip 1
            t_like = T("like") - 0.1
            d_shrink = 0.9
            lag = max(0.0, (t_like - b.elapsed) / d_shrink)
            late = lambda t, lag=lag: smooth(float(np.clip((t - min(lag, 0.6)) / 0.4, 0, 1)))
            self.play(bigc.animate.scale(1 / 1.6).move_to(conv3),
                      Transform(Bn, bnB.copy()),
                      C.animate.scale(0.58 / 1.15).move_to(reluB),
                      FadeOut(labs[1]), FadeOut(lab_conv), FadeOut(lab_relu), FadeOut(w1), FadeOut(w2),
                      FadeIn(cl1, rate_func=late), FadeIn(chip1, shift=0.15 * UP, rate_func=late),
                      *reveal(*others, run_time=d_shrink),
                      run_time=d_shrink)
            # (each animation carries its own run_time; play(run_time=) would stretch the Succession)
            ra = self.rt(b, T("no") - 0.15, lo=0.6, hi=1.0)
            d2 = max(0.0, T("no") - 0.3 - b.elapsed)
            self.play(LaggedStart(*[Create(w) for w in wires], lag_ratio=0.08, run_time=ra),
                      GrowArrow(stub, run_time=ra), FadeIn(x_lab, run_time=ra),
                      Create(skip, run_time=ra), FadeIn(skip_tip, run_time=ra), GrowArrow(out_arrow, run_time=ra),
                      FadeIn(skip_lab, run_time=ra), FadeIn(blabs, lag_ratio=0.1, run_time=ra),
                      Succession(Wait(max(d2, 1 / 60)),
                                 AnimationGroup(FadeIn(cl2), FadeIn(chip2, shift=0.15 * UP), run_time=0.45)))
            convs = [blocks[0], bigc, blocks[6]]
            bneck_labels = VGroup(x_lab, skip_lab, blabs)

            # "no bias on the convolutions": bias=False boxed in both chips (on "bias"), convs flash
            self.until(b, T("bias") - 0.1)
            self.play(Create(fb1), Create(fb2), run_time=self.rt(b, T("convolutions"), lo=0.3, hi=0.5))
            ovc = [glow_overlay(cv.box, INK, width=5) for cv in convs]
            self.add(*ovc)
            self.play(LaggedStart(*[flash_anim(o, 0.8) for o in ovc], lag_ratio=0.2), run_time=1.1)

            # ---- "Here each channel plays the role of a neuron" -------------------------
            self.until(b, T("Here") - 0.55)
            ft = feature_tensor().move_to([-3.15, -0.25, 0])
            B, Cn = len(ft), len(ft[0])
            CH = 3
            ft_title = mono("nn.BatchNorm2d", size=SIZE_SMALL, color=INK)
            ft_title.next_to(ft, UP, buff=0.62)
            ft_sub = txt("ResNet", size=SIZE_TINY, color=DIM).next_to(ft_title, RIGHT, buff=0.2)
            align_baselines(ft_sub, ft_title)
            ch_lab = txt("channels →", size=SIZE_SMALL, color=DIM).next_to(ft, UP, buff=0.16).align_to(ft, LEFT)
            bt_lab = txt("batch", size=SIZE_SMALL, color=DIM).rotate(PI / 2).next_to(ft, LEFT, buff=0.22)
            tag = schematic_tag(ft, "illustration", corner=DL)
            ft_group = VGroup(ft_title, ft_sub, ch_lab, bt_lab, ft, tag)
            # the bottleneck stays on screen: a dimmed, reduced copy parks in the top band
            # (replacing the ResNet heading) while a copy of its BN flies out to become
            # the channel column, so the 2d picture visibly comes from that block
            for cv in convs:
                cv.kernel.clear_updaters()
            mini = VGroup(*[blocks[i] for i in (0, 1, 2, 6, 7, 8, 9)], bigc, Bn, wires, stub, out_arrow,
                          skip, skip_tip, C)
            mini_t = mini.copy().scale(0.48).move_to([0, 3.2, 0])
            keep = set(mini_t[8].family_members_with_points())     # the BN that flies out stays brighter
            for f in mini_t.family_members_with_points():
                k = 0.85 if f in keep else 0.5
                f.set_fill(opacity=f.get_fill_opacity() * k)
                f.set_stroke(width=f.get_stroke_width() * 0.7, opacity=f.get_stroke_opacity() * k)
            kb_box, kb_txt = Bn[0].copy(), Bn[1].copy()
            self.add(kb_box, kb_txt)
            self.play(Transform(mini, mini_t, run_time=0.8),
                      FadeOut(bneck_labels, run_time=0.4), FadeOut(VGroup(grp, fb1, fb2), run_time=0.5),
                      FadeOut(VGroup(head2, sub), shift=0.25 * UP, run_time=0.35),
                      VGroup(kb_box, kb_txt).animate(run_time=0.8).scale(1.3).move_to([0.35, 0.3, 0]))
            self.play(LaggedStart(*[FadeIn(r, shift=0.15 * DOWN) for r in ft], lag_ratio=0.15),
                      FadeIn(ft_title), FadeIn(ft_sub), FadeIn(ch_lab), FadeIn(bt_lab), FadeIn(tag),
                      run_time=self.rt(b, T("each") - 0.05, lo=0.4, hi=0.8))

            # "each channel": the BN block becomes the STAT outline of one channel column
            col = VGroup(*[ft[r][CH] for r in range(B)])
            col_box = SurroundingRectangle(col, color=STAT, buff=0.08, stroke_width=3, corner_radius=0.06)
            dims = [ft[r][c].animate.set_opacity(0.28) for r in range(B) for c in range(Cn) if c != CH]
            self.play(ReplacementTransform(kb_box, col_box), FadeOut(kb_txt, scale=0.6), *dims, run_time=0.7)

            # "plays the role of a neuron": the MLP's batch matrix, one neuron column
            M = BatchMatrix(NA_X, cell=0.3, row_label="batch", col_label="neurons →")
            M.move_to([3.95, -0.25, 0])
            M.col_label.align_to(M.frame, LEFT).shift(RIGHT * 4.6 * M.pitch)
            M_title = mono("nn.BatchNorm1d", size=SIZE_SMALL, color=INK)
            M_sub = txt("your MLP", size=SIZE_TINY, color=DIM).next_to(M_title, RIGHT, buff=0.2)
            VGroup(M_title, M_sub).set_x(M.frame.get_center()[0])
            align_baselines(M_title, M_sub, y=text_baseline(ft_title))
            self.play(FadeIn(M), FadeIn(M_title), FadeIn(M_sub), run_time=self.rt(b, T("neuron") - 0.1, lo=0.4, hi=0.7))
            m_box = M.highlight_column(NA_COL, buff=0.06)
            link = DashedVMobject(ArcBetweenPoints(col_box.get_top() + UP * 0.05, m_box.get_top() + UP * 0.05,
                                                   angle=-0.55, color=STAT, stroke_width=2.5), num_dashes=40)
            self.play(M.focus_column(NA_COL, others=0.3), Create(m_box), Create(link), run_time=0.7)
            M.focus_box.set_stroke(opacity=0)

            # "normalized": both columns are standardised (conv: over 4 maps x 16 pixels)
            self.until(b, T("normalized") - 0.1)
            v = ft.vals[:, CH]                                  # B, H, W
            vn = (v - v.mean()) / np.sqrt(v.var() + 1e-5)
            Hh, Ww = v.shape[1:]
            recol = [ft[r][CH][i * Ww + j].animate.set_fill(value_color(vn[r, i, j]))
                     for r in range(B) for i in range(Hh) for j in range(Ww)]
            target = M.values.copy()
            target[:, NA_COL] = NA_BN[:, NA_COL]
            mu_pill = pill("one μ, σ per channel", color=STAT, size=SIZE_TINY)
            mu_pill.next_to(col_box, DOWN, buff=0.18)
            self.play(*recol, M.recolor(target), FadeIn(mu_pill, shift=0.1 * UP), run_time=0.9)

            # "over the batch": a scan bar sweeps down the channel column
            self.until(b, T("batch", 2) - 0.25)
            scan = Rectangle(width=col_box.width - 0.04, height=0.05, stroke_width=0, fill_color=STAT,
                             fill_opacity=0.9).move_to(col_box.get_top() + DOWN * 0.06)
            self.add(scan)
            self.play(scan.animate.move_to(col_box.get_bottom() + UP * 0.06), Indicate(bt_lab, color=STAT, scale_factor=1.15),
                      run_time=self.rt(b, T("pixel") - 0.05, lo=0.5, hi=0.9))
            self.remove(scan)

            # "and every pixel": every pixel of the channel flashes in raster order
            pix = [ft[r][CH][i * Ww + j] for r in range(B) for i in range(Hh) for j in range(Ww)]
            ovp = [glow_overlay(p, STAT, width=2.5, halo=6) for p in pix]
            self.add(*ovp)
            foot = txt("BatchNorm2d: one mean and variance per channel, over batch × height × width",
                       size=SIZE_SMALL, color=MUTED).to_edge(DOWN, buff=0.24)
            self.play(LaggedStart(*[flash_anim(o, 0.45) for o in ovp], lag_ratio=0.04),
                      FadeIn(foot, shift=0.1 * UP), run_time=1.2)
            self.b03 = dict(ft_group=ft_group, col_box=col_box, M=M, M_title=M_title, M_sub=M_sub, m_box=m_box,
                            link=link, mu_pill=mu_pill, foot=foot, mini=mini)

    # -----------------------------------------------------------------------------------
    def beat04(self):
        S = self.b03
        with self.beat("b04", gap=0.5) as b:      # chapter end: let the fade breathe
            T = b.at
            Yt, Yg = 0.95, -2.05
            X = [-3.7, 0.0, 3.7]
            head = txt("The recipe", size=SIZE_H2, color=INK, weight=SEMIBOLD).move_to(UP * 2.75)

            def outline(op):
                return RoundedRectangle(width=2.1, height=1.45, corner_radius=0.16, stroke_color=STAT,
                                        stroke_width=3, stroke_opacity=op).move_to([X[1], Yt, 0])
            # both STAT column outlines go straight to the (still empty) norm slot and wait
            # there dimmed, one on top of the other, so they read as one quiet placeholder
            self.play(FadeOut(S["ft_group"]), FadeOut(S["M"]), FadeOut(S["M_title"]), FadeOut(S["M_sub"]),
                      FadeOut(S["link"]), FadeOut(S["mu_pill"]), FadeOut(S["foot"]), FadeOut(S["mini"]),
                      FadeIn(head, shift=0.15 * DOWN, rate_func=lambda t: smooth(float(np.clip((t - 0.45) / 0.55, 0, 1)))),
                      Transform(S["col_box"], outline(0.45)), Transform(S["m_box"], outline(0.45)),
                      run_time=self.rt(b, T("weights") - 0.1, hi=0.9))

            def slot(color, w=2.1, h=1.45, op=1.0):
                r = RoundedRectangle(width=w, height=h, corner_radius=0.16, stroke_color=color, stroke_width=3,
                                     fill_color=color, fill_opacity=0.08 * op)
                r.set_stroke(opacity=op)
                return r

            s_w = slot(WEIGHT).move_to([X[0], Yt, 0])
            s_n = slot(STAT).move_to([X[1], Yt, 0])
            s_f = slot(INK).move_to([X[2], Yt, 0])
            i_w = math("W", color=WEIGHT, font_size=SIZE_MATH_BIG).move_to(s_w)
            i_n = txt("BN", size=SIZE_H2, color=STAT, weight=BOLD).move_to(s_n)
            glyph = tanh_curve(1.0, stroke=4.5).move_to(s_f)
            P_t = tanh_curve(1.0, stroke=4.5).move_to(s_f).points.copy()
            P_r = relu_curve(1.0, stroke=4.5).move_to(s_f).points.copy()
            clock = {"t": 0.0}

            def morph(m, dt):
                clock["t"] += dt
                a = 0.5 - 0.5 * np.cos(2 * PI * clock["t"] / 2.8)
                m.set_points(P_t * (1 - a) + P_r * a)
            glyph.add_updater(morph)

            def labels(s, name, small, color=INK):
                t1 = txt(name, size=SIZE_LABEL, color=color).next_to(s, DOWN, buff=0.22)
                t2 = txt(small, size=SIZE_TINY, color=DIM).next_to(t1, DOWN, buff=0.1)
                return t1, t2

            lw, lw2 = labels(s_w, "weights", "Linear · conv")
            ln, ln2 = labels(s_n, "normalization", "batch norm")
            lf, lf2 = labels(s_f, "nonlinearity", "tanh · ReLU")
            align_baselines(lw, ln, lf)
            align_baselines(lw2, ln2, lf2)

            # "weights"
            self.play(GrowFromCenter(s_w), FadeIn(i_w, scale=0.8), FadeIn(lw, shift=0.1 * UP), FadeIn(lw2),
                      run_time=0.6)
            # "normalization": the placeholder fills in as the norm slot, with one STAT pulse
            self.until(b, T("normalization") - 0.2)
            ov_n = glow_overlay(s_n, STAT, width=6, halo=16)
            self.add(ov_n)
            self.play(ReplacementTransform(S["col_box"], s_n), FadeOut(S["m_box"]), flash_anim(ov_n, 0.8),
                      FadeIn(i_n, scale=0.8), FadeIn(ln, shift=0.1 * UP), FadeIn(ln2), run_time=0.8)
            # "nonlinearity"
            self.until(b, T("nonlinearity") - 0.15)
            arr = VGroup(
                Arrow([X[0] - 2.0, Yt, 0], s_w.get_left(), buff=0.08, color=AXIS, stroke_width=3, tip_length=0.16),
                Arrow(s_w.get_right(), s_n.get_left(), buff=0.08, color=AXIS, stroke_width=3, tip_length=0.16),
                Arrow(s_n.get_right(), s_f.get_left(), buff=0.08, color=AXIS, stroke_width=3, tip_length=0.16),
                Arrow(s_f.get_right(), [X[2] + 2.0, Yt, 0], buff=0.08, color=AXIS, stroke_width=3, tip_length=0.16))
            self.play(GrowFromCenter(s_f), Create(glyph), FadeIn(lf, shift=0.1 * UP), FadeIn(lf2),
                      LaggedStart(*[GrowArrow(a) for a in arr], lag_ratio=0.2), run_time=0.8)

            # a forward pass runs through the recipe
            dot = Dot([X[0] - 2.0, Yt, 0], radius=0.09, color=ACT)
            halo = Dot([X[0] - 2.0, Yt, 0], radius=0.24, color=ACT, fill_opacity=0.25)
            path = Line([X[0] - 2.0, Yt, 0], [X[2] + 2.0, Yt, 0])
            self.add(halo, dot)
            ovs = [glow_overlay(s, c, width=5) for s, c in ((s_w, INK), (s_n, STAT), (s_f, INK))]
            self.add(*ovs)
            tp = self.rt(b, T("You'll") - 0.05, lo=0.8, hi=1.3)
            # (each animation carries its own run_time; play(run_time=) would stretch the Successions)
            self.play(MoveAlongPath(dot, path, run_time=tp, rate_func=linear),
                      MoveAlongPath(halo, path, run_time=tp, rate_func=linear),
                      Succession(Wait(0.14 * tp), flash_anim(ovs[0], 0.3 * tp)),
                      Succession(Wait(0.36 * tp), flash_anim(ovs[1], 0.3 * tp)),
                      Succession(Wait(0.58 * tp), flash_anim(ovs[2], 0.3 * tp)))
            self.remove(dot, halo, *ovs)

            # "You'll also see batch norm after the nonlinearity": a ghost variant below.
            # The copies travel as SOLID stand-ins (a solid -> dashed Transform shreds the
            # outline into a basket weave), then the dashes cross-fade in once they land.
            gs = [slot(MUTED, w=1.8, h=1.16, op=0.9).move_to([x_, Yg, 0]) for x_ in X]
            gd = []
            for g_ in gs:
                d_ = DashedVMobject(g_.copy().set_fill(opacity=0), num_dashes=40)
                d_.set_stroke(MUTED, width=3, opacity=0)
                gd.append(d_)
            g_w, g_n, g_f = [VGroup(a_, d_) for a_, d_ in zip(gs, gd)]
            gi_w = math("W", color=MUTED, font_size=SIZE_MATH).move_to(g_w)
            gi_n = txt("BN", size=SIZE_BODY, color=MUTED, weight=BOLD).move_to(g_n)
            gi_f = tanh_curve(0.85, color=MUTED, stroke=4).move_to(g_f)
            gl_w = txt("weights", size=SIZE_SMALL, color=MUTED).next_to(g_w, DOWN, buff=0.16)
            gl_n = txt("normalization", size=SIZE_SMALL, color=MUTED).next_to(g_n, DOWN, buff=0.16)
            gl_f = txt("nonlinearity", size=SIZE_SMALL, color=MUTED).next_to(g_f, DOWN, buff=0.16)
            align_baselines(gl_w, gl_n, gl_f)
            ga = dict(buff=0.08, color=MUTED, stroke_width=2.5, tip_length=0.14)
            garr = VGroup(Arrow([X[0] - 1.8, Yg, 0], g_w.get_left(), **ga), Arrow(g_w.get_right(), g_n.get_left(), **ga),
                          Arrow(g_n.get_right(), g_f.get_left(), **ga), Arrow(g_f.get_right(), [X[2] + 1.8, Yg, 0], **ga))
            seen = txt("(also seen)", size=SIZE_SMALL, color=MUTED)
            seen.next_to(g_w, UP, buff=0.14).align_to(g_w, LEFT)
            gN = VGroup(g_n, gi_n, gl_n)
            gF = VGroup(g_f, gi_f, gl_f)
            glyph_now = glyph.copy().clear_updaters()
            self.play(*[TransformFromCopy(a_, b_) for a_, b_ in
                        ((s_w, gs[0]), (s_n, gs[1]), (s_f, gs[2]), (i_w, gi_w), (i_n, gi_n), (glyph_now, gi_f),
                         (lw, gl_w), (ln, gl_n), (lf, gl_f), (arr, garr))],
                      run_time=self.rt(b, T("batch") - 0.05, lo=0.5, hi=0.8))
            self.add(*gd)
            self.play(*[g_.animate.set_stroke(opacity=0) for g_ in gs],
                      *[d_.animate.set_stroke(opacity=0.9) for d_ in gd], run_time=0.25)
            # the swap: normalization lifts up and over, nonlinearity dips under; both arcs are
            # shallow enough to stay in frame. The two middle arrows and the two travelling
            # labels dim while the ghosts cross (the arrows are valid again after the trade)
            self.until(b, T("after") - 0.3)
            pF, pN = gF.get_center().copy(), gN.get_center().copy()
            self.play(gN.animate(path_arc=-PI * 0.5).move_to([pF[0], pN[1], 0]),
                      gF.animate(path_arc=-PI * 0.54).move_to([pN[0], pF[1], 0]),
                      dip(garr[1], 0.12), dip(garr[2], 0.12), dip(gl_n, 0.25), dip(gl_f, 0.25),
                      run_time=self.rt(b, T("nonlinearity", 2) + 0.4, lo=0.6, hi=1.0))
            self.play(FadeIn(seen, shift=0.1 * RIGHT), run_time=0.4)

            # "people still argue about which is better": the focus hops between the two
            self.until(b, T("people") - 0.1)
            # (each box wraps a whole row: slots, labels, sublabels, and the '(also seen)' tag)
            box_top = focus_box(VGroup(s_w, s_n, s_f, lw, lw2, lf, lf2), buff=0.2)
            box_bot = focus_box(VGroup(g_w, g_n, g_f, gl_w, gl_n, gl_f, seen), buff=0.2)
            box_both = focus_box(VGroup(box_top, box_bot), buff=0.0)
            q = txt("?", size=SIZE_H2, color=MUTED, weight=SEMIBOLD)
            q.move_to([0.5 * (box_both.get_right()[0] + 7.1), 0.5 * (Yt + Yg), 0])
            self.play(Create(box_top), run_time=0.35)
            self.play(Transform(box_top, box_bot), run_time=self.rt(b, T("argue") + 0.15, lo=0.3, hi=0.5))
            self.play(Transform(box_top, box_both), FadeIn(q, scale=0.7),
                      run_time=self.rt(b, T("which") + 0.05, lo=0.3, hi=0.45))

            # fade to BG once the punchline ("better") has been spoken
            self.until(b, max(b.elapsed, T("better", end=True)))
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
            glyph.clear_updaters()
