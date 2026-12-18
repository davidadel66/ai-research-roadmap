"""Style test: exercises every common.py component and math feature.

Render all scenes (from VD):
    uv run manim render -qm --media_dir media/style_test style_test.py -a
One scene, last frame only (fast check):
    uv run manim render -qm -s --media_dir media/style_test style_test.py StyleMath
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F403

rng = np.random.default_rng(7)


class StylePalette(Scene):
    def construct(self):
        self.add(ChapterLabel(0, "Style test"))
        title = headline("Palette and type")
        names = ["INK", "MUTED", "ACT", "XHAT", "GRAD", "STAT", "RUN", "GAMMA", "BETA", "DANGER", "WEIGHT", "DATA_NEG"]
        roles = ["text, curves", "footnotes, dimmed", "activations", "normalized", "gradients", "batch stats",
                 "running stats", "gamma", "beta", "saturation", "linear layers", "matrix < 0"]
        sw = VGroup()
        for n, r in zip(names, roles):
            sq = RoundedRectangle(width=0.62, height=0.46, corner_radius=0.08, fill_color=PALETTE[n],
                                  fill_opacity=1, stroke_width=0)
            lab = VGroup(txt(n, size=SIZE_SMALL, color=TEXT, weight=SEMIBOLD), txt(r, size=SIZE_TINY, color=DIM))
            lab.arrange(DOWN, buff=0.05, aligned_edge=LEFT).next_to(sq, RIGHT, buff=0.15)
            sw.add(VGroup(sq, lab))
        sw.arrange_in_grid(rows=3, cols=4, buff=(0.45, 0.25), cell_alignment=LEFT)
        sw.next_to(title, DOWN, buff=0.45)
        sizes = VGroup(*[txt(f"{nm} {sz}  Batch norm", size=sz, weight=SEMIBOLD if sz >= 38 else NORMAL)
                         for nm, sz in [("H1", SIZE_H1), ("H2", SIZE_H2), ("BODY", SIZE_BODY),
                                        ("LABEL", SIZE_LABEL), ("SMALL", SIZE_SMALL), ("TINY", SIZE_TINY)]])
        sizes.arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        weights = VGroup(*[txt(f"Avenir Next {w}", size=SIZE_LABEL, weight=w) for w in (NORMAL, MEDIUM, SEMIBOLD, BOLD)])
        weights.arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        monos = mono("nn.BatchNorm1d(100)  # Menlo", size=SIZE_CODE, color=ACT)
        right = VGroup(weights, monos).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        bottom = VGroup(sizes, right).arrange(RIGHT, buff=1.2, aligned_edge=UP).next_to(sw, DOWN, buff=0.5)
        self.play(FadeIn(title), LaggedStart(*[FadeIn(s, shift=0.1 * UP) for s in sw], lag_ratio=0.05), run_time=1.5)
        self.play(LaggedStart(*[Write(s) for s in sizes], lag_ratio=0.1), FadeIn(weights), FadeIn(monos), run_time=2)
        self.wait(1.0)


class StyleMath(Scene):
    def construct(self):
        self.add(ChapterLabel(0, "Style test"))
        title = headline("Math without LaTeX")
        eqs = bn_equations(font_size=SIZE_MATH)
        eqs.next_to(title, DOWN, buff=0.5).to_edge(LEFT, buff=0.9)
        self.play(FadeIn(title))
        self.play(LaggedStart(*[Write(e) for e in eqs], lag_ratio=0.35), run_time=4)
        # feature zoo
        feats = VGroup(
            math(r"\sum_{i=1}^{m} x_i^2 \quad \sqrt{\frac{1}{m-1}} \quad \bar{x} \approx 0"),
            math(r"W \sim \mathcal{N}\left(0, \frac{(5/3)^2}{\mathrm{fan_{in}}}\right)", tex_to_color={r"W": ACT}),
            math(r"\alpha\ \beta\ \gamma\ \epsilon\ \mu\ \sigma\ \lambda\ \theta\ \nabla", tex_to_color=BN_COLORS),
            math(r"\tanh(x) \in (-1, 1) \quad \ln 27 = 3.30", tex_to_color={r"\tanh": ACT}),
            math(r"\mathrm{running} \leftarrow 0.9 \cdot \mathrm{running} + 0.1 \cdot \mu_B", tex_to_color=BN_COLORS),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38)
        feats.next_to(eqs, RIGHT, buff=1.0).align_to(eqs, UP)
        self.play(LaggedStart(*[FadeIn(f, shift=0.15 * RIGHT) for f in feats], lag_ratio=0.2), run_time=2)
        self.play(Indicate(eqs[2].get_part(r"\mu_{\mathcal{B}}"), color=STAT), Indicate(eqs[2].get_part(r"\sigma_{\mathcal{B}}^{2}"), color=STAT))
        self.wait(0.5)
        self.play(FadeOut(feats), FadeOut(eqs))
        # morphs: x -> x - mu -> (x - mu)/sigma -> x_hat equation
        a = math(r"x", font_size=SIZE_MATH_BIG, tex_to_color={"x": ACT})
        b = math(r"x - \mu", font_size=SIZE_MATH_BIG, tex_to_color={"x": ACT, r"\mu": MU})
        c = math(r"\frac{x - \mu}{\sigma}", font_size=SIZE_MATH_BIG, tex_to_color={"x": ACT, r"\mu": MU, r"\sigma": SIGMA})
        d = math(BN_XHAT, font_size=SIZE_MATH_BIG, tex_to_color=BN_COLORS)
        for m in (a, b, c, d):
            m.move_to(UP * 0.6)
        cap = txt("TransformMatchingGlyphs", size=SIZE_SMALL, color=DIM).move_to(UP * 2.2)
        self.play(Write(a), FadeIn(cap))
        self.play(TransformMatchingGlyphs(a, b), run_time=1.2)
        self.play(TransformMatchingGlyphs(b, c), run_time=1.2)
        self.play(TransformMatchingGlyphs(c, d), run_time=1.4)
        self.wait(0.4)
        # TransformMatchingShapes + ReplacementTransform + math_row
        y = math(BN_Y, font_size=SIZE_MATH_BIG, tex_to_color=BN_COLORS).move_to(UP * 0.6)
        cap2 = txt("TransformMatchingShapes", size=SIZE_SMALL, color=DIM).move_to(cap)
        self.play(TransformMatchingShapes(d, y), Transform(cap, cap2), run_time=1.4)
        row = math_row(math(r"y", font_size=SIZE_MATH_BIG), math("=", font_size=SIZE_MATH_BIG),
                       math(r"\gamma", color=GAMMA, font_size=SIZE_MATH_BIG),
                       math(r"\hat{x}", color=ACT, font_size=SIZE_MATH_BIG),
                       math("+", font_size=SIZE_MATH_BIG), math(r"\beta", color=BETA, font_size=SIZE_MATH_BIG))
        row.move_to(DOWN * 1.6)
        cap3 = txt("math_row (baseline aligned) + ReplacementTransform", size=SIZE_SMALL, color=DIM).next_to(row, DOWN, buff=0.5)
        self.play(ReplacementTransform(y.copy(), row), FadeIn(cap3), run_time=1.2)
        self.play(row[2].animate.scale(1.3), row[5].animate.shift(0.15 * UP), run_time=0.8)
        self.wait(0.6)


class StyleTanh(Scene):
    def construct(self):
        self.add(ChapterLabel(2, "The Goldilocks zone"))
        base = rng.standard_normal(6000)
        rail = TanhPlot(inputs=base, width=7.4, height=2.9).shift(LEFT * 1.2 + UP * 0.35)
        std_r = Readout(r"\mathrm{std}", 1.0, fmt="{:.2f}", color=ACT, size=SIZE_BODY).to_corner(UR, buff=0.7)
        self.play(Create(rail.ax), Create(rail.curve), run_time=1.2)
        self.play(FadeIn(rail.zones), Create(rail.thresh_lines), FadeIn(rail.zone_label), FadeIn(rail.guides))
        self.play(FadeIn(rail.in_hist), FadeIn(std_r))
        self.play(rail.feed(base[:70]), run_time=4)
        self.play(rail.animate_inputs(base * 3), std_r.number.animate_value(3.0), run_time=2)
        self.play(rail.animate_inputs(base * 0.5), std_r.number.animate_value(0.5), run_time=2)
        tag = schematic_tag(rail.ax, "illustration")
        self.play(FadeIn(tag))
        self.wait(0.5)


class StyleTanhGrad(Scene):
    def construct(self):
        self.add(ChapterLabel(4, "The big idea"))
        plot = TanhPlot(x_max=4, width=6.6, height=3.2, show_grad=True).to_edge(LEFT, buff=0.9).shift(DOWN * 0.2)
        self.play(FadeIn(plot))
        xs = rng.normal(0, 1.67, 60)
        dots = plot.sample_dots(xs)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.02), run_time=1)
        self.play(plot.project(dots, xs), run_time=1.5)
        rows = [("0.5", "100%", "0%"), ("1", "95.4%", "3.6%"), ("1.67", "77.0%", "20.9%"),
                ("3", "49.5%", "48.6%"), ("5.5", "28.4%", "70.4%")]
        head = VGroup(txt("std", size=SIZE_SMALL, color=DIM), txt("within ±2", size=SIZE_SMALL, color=DIM),
                      txt("saturated", size=SIZE_SMALL, color=DANGER))
        table = VGroup(head)
        for sd, w, sat in rows:
            table.add(VGroup(txt(sd, size=SIZE_LABEL, color=ACT), txt(w, size=SIZE_LABEL),
                             txt(sat, size=SIZE_LABEL, color=DANGER if float(sat[:-1]) > 5 else INK)))
        table.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        for r in table:
            for k, x in enumerate([0, 1.1, 3.0]):
                r[k].set_x(table.get_left()[0] + x, LEFT)
        table.next_to(plot, RIGHT, buff=0.9).align_to(plot, UP)
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * LEFT) for r in table], lag_ratio=0.12), run_time=1.5)
        self.wait(0.5)


class StyleHist(Scene):
    def construct(self):
        self.add(ChapterLabel(0, "Style test"))
        title = headline("Histogram morphs (pre-activations)")
        base = rng.standard_normal(20000)
        h = Histogram(base * 0.5, x_range=(-6, 6), bins=60, width=8, height=3.2, gaussian=True, stats=True,
                      mean_line=True, sat_x=TANH_SAT_X, sat_readout=True, y_max=0.85,
                      label="pre-activation value")
        h.next_to(title, DOWN, buff=0.9)
        std_r = Readout(r"\mathrm{std}", 0.5, fmt="{:.2f}", color=SIGMA, size=SIZE_BODY).to_corner(DR, buff=0.6)
        self.play(FadeIn(title), FadeIn(h), FadeIn(std_r))
        for s in (1.0, 1.67, 3.0, 5.5):
            self.play(h.animate_data(base * s + 0.3 * (s > 2)), std_r.number.animate_value(s), run_time=1.6)
            self.wait(0.3)
        self.play(h.sweep([base * 3.0, base * 1.67, base * 1.0 + 0.5, base]), run_time=3)
        self.play(h.animate.scale(0.6).to_edge(LEFT, buff=0.8), run_time=1)
        self.play(h.animate_data(np.tanh(base * 1.67)), run_time=1.2)
        self.wait(0.5)


class StyleMatrix(Scene):
    def construct(self):
        self.add(ChapterLabel(5, "The mechanics"))
        B, N = 8, 10
        v = rng.standard_normal((B, N)) * rng.uniform(0.4, 2.6, N) + rng.normal(0, 1.5, N)
        M = BatchMatrix(v, cell=0.42, gap=0.08, vmax=3.0, row_label="batch", col_label="neurons")
        M.to_edge(LEFT, buff=1.2).shift(UP * 0.4)
        means = M.column_stats("mean")
        stds = M.column_stats("std")
        for j in range(N):
            stds[j].next_to(means[j], DOWN, buff=0.12)
        lab_mu = math(r"\mu", color=STAT, font_size=SIZE_SMALL).next_to(means, LEFT, buff=0.25)
        lab_sd = math(r"\sigma", color=STAT, font_size=SIZE_SMALL).next_to(stds, LEFT, buff=0.25)
        self.play(FadeIn(M, lag_ratio=0.01), run_time=1.2)
        self.play(FadeIn(means), FadeIn(stds), FadeIn(lab_mu), FadeIn(lab_sd))
        box = M.highlight_column(3)
        self.play(Create(box))
        self.play(ReplacementTransform(box, M.highlight_row(5, color=INK)))
        self.play(FadeOut(self.mobjects[-1]))
        anim, xhat = M.normalize_columns(run_time=3)
        mu1, sd1 = xhat.mean(0), xhat.std(0)
        self.play(anim, *[means[j].animate_value(mu1[j]) for j in range(N)],
                  *[stds[j].animate_value(sd1[j]) for j in range(N)], run_time=3)
        eq = math(BN_XHAT, tex_to_color=BN_COLORS).next_to(M, RIGHT, buff=1.0)
        self.play(Write(eq), Create(M.mark(np.abs(np.tanh(v)) > TANH_SAT)))
        self.wait(0.5)


class StyleMatrixBig(Scene):
    def construct(self):
        self.add(ChapterLabel(5, "The mechanics"))
        B, N = 32, 100
        v = rng.standard_normal((B, N)) * rng.uniform(0.3, 2.5, N) + rng.normal(0, 1.2, N)
        M = BatchMatrix(v, width=11.0, vmax=3.0).to_edge(UP, buff=1.0)
        self.play(FadeIn(M), run_time=1)
        rows = M.add_stat_rows()
        self.play(FadeIn(rows))
        self.play(M.focus_column(7), run_time=1)
        self.play(M.unfocus(), run_time=0.6)
        anim, xhat = M.normalize_columns()
        self.play(anim, run_time=2.5)
        self.play(Create(M.highlight_row(0, color=STAT)))
        self.wait(0.5)


class StyleStrip(Scene):
    def construct(self):
        self.add(ChapterLabel(1, "Deep nets break"))
        net = NetworkStrip().to_edge(UP, buff=1.0)
        self.play(FadeIn(net, lag_ratio=0.02), run_time=1.5)
        stds = [1.6, 1.3, 1.1, 1.0, 0.9]
        data = [np.tanh(rng.standard_normal(4000) * s) for s in stds]
        row = HistogramRow(data, readout="both").align_under(net, buff=0.7)
        dial = GainDial(5 / 3).to_corner(DR, buff=0.6)
        self.play(FadeIn(row), FadeIn(dial))
        self.play(net.pulse(), run_time=2.0)
        data2 = [np.tanh(rng.standard_normal(4000) * s * 2.2) for s in stds]
        self.play(dial.animate_to(3.0), row.animate_data(data2), run_time=2)
        self.play(net.fill_bn(), run_time=1.6)
        br = net.brackets()
        self.play(Create(br))
        data3 = [np.tanh(rng.standard_normal(4000) * 0.8) for s in stds]
        self.play(row.animate_data(data3), dial.animate_to(5 / 3), run_time=1.5)
        self.play(net.pulse(backward=True), run_time=2.0)
        self.wait(0.5)


class StyleDots(Scene):
    def construct(self):
        self.add(ChapterLabel(5, "The mechanics"))
        col = rng.normal(2.1, 1.8, 32)
        nl = DotPlot(col, x_range=(-6, 6), width=10).shift(DOWN * 0.5)
        title = headline("number_line: shift, then squeeze", size=SIZE_H2)
        self.play(FadeIn(title), FadeIn(nl))
        ghost = nl.ghost()
        self.add(ghost)
        self.play(nl.shift_to_zero(), run_time=1.5)
        self.play(nl.squeeze(), run_time=1.5)
        nl.highlight(0)
        self.wait(0.3)
        self.play(nl.animate_values(rng.normal(0, 1, 32)), run_time=1.2)
        self.wait(0.5)


class StyleGraph(Scene):
    def construct(self):
        self.add(ChapterLabel(4, "The big idea"))
        g = bn_compute_graph().to_edge(UP, buff=1.2)
        self.play(FadeIn(g, lag_ratio=0.05), run_time=1.2)
        self.play(g.pulse(backward=True), run_time=3)
        self.play(g.pulse(["xhat", "divide", "sqrt", "eps", "var"], color=GRAD), run_time=2)
        sw = TrainEvalSwitch().scale(0.85).to_edge(DOWN, buff=0.6)
        self.play(FadeIn(sw))
        self.play(sw.flip(), run_time=1)
        self.play(sw.flip(), run_time=1)
        self.wait(0.5)


class StyleCards(Scene):
    def construct(self):
        card = TitleCard(3, "Why careful init isn't enough", "Kaiming gets layer 1 right. Then what?")
        self.play(card.intro(), run_time=1.6)
        self.wait(0.8)
        lab = ChapterLabel(3, "Why careful init isn't enough")
        self.play(card.outro(), FadeIn(lab, shift=0.1 * RIGHT), run_time=0.9)
        code = code_block('''
class BatchNorm1d:
    def __call__(self, x):
        if self.training:
            xmean = x.mean(0, keepdim=True)   # batch mean
            xvar = x.var(0, keepdim=True)     # batch variance
        else:
            xmean, xvar = self.running_mean, self.running_var
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        return self.gamma * xhat + self.beta
''')
        code.to_edge(LEFT, buff=0.6).shift(UP * 0.4)
        hl = code_highlight(code, [3, 4])
        self.play(FadeIn(code, shift=0.2 * UP))
        self.play(FadeIn(hl))
        tags = VGroup(pill("training", STAT), pill("eval", RUN), pill("saturated", DANGER, filled=True)).arrange(RIGHT, buff=0.3)
        tags.next_to(code, DOWN, buff=0.45).align_to(code, LEFT)
        bl = bullets(["normalise with batch stats", "track running mean / var", "learn gamma and beta"], size=SIZE_LABEL)
        bl.next_to(tags, RIGHT, buff=1.0).align_to(tags, UP)
        self.play(FadeIn(tags, lag_ratio=0.2), FadeIn(bl, lag_ratio=0.2))
        fb = focus_box(code.code_lines[7])
        self.play(Create(fb))
        co = callout("eval uses running stats", tags[1], direction=DOWN, color=RUN, buff=0.3)
        self.play(FadeOut(bl), FadeIn(co))
        self.wait(0.6)


class StyleNarrated(NarratedScene):
    """Narration sync: b01/b02 have real audio (generated on first render), b03 has none."""
    chapter = "ch99"

    def setup(self):
        man = AUDIO_DIR / "ch99" / "manifest.json"
        if not man.exists():
            import tts
            tts.synthesize_beats("ch99", [
                {"beat": "b01", "text": "Here is a tanh curve. Watch the tails: that is where units saturate."},
                {"beat": "b02", "text": "Batch normalization subtracts the mean mu and divides by sigma."},
            ])
        super().setup()

    def construct(self):
        self.title_card(number=99, title="Narration sync", subtitle="beats, words and fallbacks", hold=0.5)
        with self.beat("b01") as b:
            plot = TanhPlot(width=6, height=3).shift(DOWN * 0.3)
            self.play(Create(plot.ax), Create(plot.curve), run_time=min(1.5, 0.3 * b.dur))
            b.wait_until("tails")
            self.play(FadeIn(plot.zones), FadeIn(plot.zone_label), run_time=0.6)
            b.wait_until("saturate")
            self.play(Indicate(plot.zone_label, color=DANGER))
        with self.beat("b02") as b:
            self.play(plot.animate.scale(0.6).to_edge(LEFT), run_time=0.6)
            eq = math(r"\frac{x - \mu}{\sigma}", font_size=SIZE_MATH_BIG,
                      tex_to_color={"x": ACT, r"\mu": MU, r"\sigma": SIGMA}).shift(RIGHT * 2.5)
            self.play(Write(eq.get_part("x")), run_time=0.5)
            b.wait_until("mu")
            self.play(Write(eq.get_part(r"\mu")), Write(eq.get_part("-")), run_time=0.5)
            b.wait_until("sigma")
            self.play(Write(eq.get_part(r"\sigma")), GrowFromCenter(eq.rules()), run_time=0.5)
            self.add(eq)
        with self.beat("b03") as b:  # no audio -> estimated 3 s
            self.play(Circumscribe(eq, color=HILITE), run_time=1)
        self.fade_all()


class StyleStoryMath(Scene):
    """Every 'math' string from script/storyboard.json, paged 8 at a time."""
    def construct(self):
        import json as _json
        sb = _json.loads(STORYBOARD.read_text())
        exprs = [m for c in sb["chapters"] for b in c["beats"] for m in b.get("math", [])]
        for k in range(0, len(exprs), 8):
            page = VGroup(*[math(e, tex_to_color=BN_COLORS, font_size=SIZE_LABEL + 4) for e in exprs[k:k + 8]])
            page.arrange(DOWN, buff=0.28, aligned_edge=LEFT)
            if page.height > 7.2:
                page.scale_to_fit_height(7.2)
            if page.width > 13:
                page.scale_to_fit_width(13)
            self.add(page)
            self.wait(0.5)
            self.remove(page)
