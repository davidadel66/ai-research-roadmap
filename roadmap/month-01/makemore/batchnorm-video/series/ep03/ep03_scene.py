"""Episode 3 (YouTube standalone): Building Batch Normalization From Scratch (~9.5 min).

Strictly respects the no-spoil rule: shows that gradients flow through mean/var and
b1.grad ≈ 0, never derives or displays BatchNorm backward-pass formulas.

Render (from batchnorm-video/):
    uv run manim render -qh --fps 30 --disable_caching --media_dir media/ep03_full series/ep03/ep03_scene.py Ep03Full
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

VD = Path(__file__).resolve().parents[2]
if str(VD) not in sys.path:
    sys.path.insert(0, str(VD))

from common import *  # noqa: F401,F403

DATA = json.loads((VD / "series" / "ep03" / "ep03_data.json").read_text())


def _wait(b: Beat, phrase: str, nth: int = 1):
    t = b.at(phrase, nth=nth)
    dt = t - b.elapsed
    if dt > 0.02:
        b.scene.wait(dt)


def _pill(label: str, color=DIM, fill=PANEL, stroke=GRID, size: float = 16) -> VGroup:
    t = txt(label, size=size, color=color, weight=MEDIUM)
    r = RoundedRectangle(
        width=t.width + 0.30, height=t.height + 0.18, corner_radius=0.14,
        fill_color=fill, fill_opacity=0.96, stroke_color=stroke, stroke_width=1.2,
    )
    t.move_to(r)
    return VGroup(r, t)


def _section_badge(num: str, label: str) -> VGroup:
    n = mono(num, size=16, color=ACT)
    t = txt(label, size=18, color=DIM, weight=MEDIUM)
    row = VGroup(n, t).arrange(RIGHT, buff=0.16)
    row.to_edge(UP, buff=0.35).to_edge(LEFT, buff=0.55)
    return row


class Ep03Full(NarratedScene):
    chapter = "ep03_full"
    beat_gap = 0.20

    def construct(self):
        # =====================================================================
        # e00 · Welcome back, roadmap & real 0..2000 training drift curve
        # =====================================================================
        with self.beat("e00") as b:
            tag = txt("INSIDE NEURAL NETWORKS  ·  EPISODE 3", size=17, color=STAT, weight=SEMIBOLD)
            title = txt("Building Batch Normalization From Scratch", size=42, color=INK, weight=SEMIBOLD)
            hdr = VGroup(tag, title).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            hdr.to_edge(UP, buff=0.52).to_edge(LEFT, buff=0.75)
            self.play(FadeIn(hdr, shift=UP * 0.14), run_time=0.8)

            # Real 0 -> 2000 step saturation drift chart (Layer 4, gain 5/3)
            ax = make_axes((0, 2000, 500), (0, 20, 5), width=9.2, height=3.8, x_labels=[0, 500, 1000, 1500, 2000])
            ax.move_to([-0.2, -0.75, 0])
            ylabs = VGroup(*[mono(f"{v}%", size=16, color=DIM).next_to(ax.c2p(0, v), LEFT, buff=0.16) for v in (0, 5, 10, 15, 20)])
            x_lbl = txt("training steps (5-layer tanh net, Kaiming gain 5/3)", size=17, color=DIM).next_to(ax, DOWN, buff=0.45)
            y_lbl = txt("Layer 4 % saturated", size=17, color=DIM).rotate(PI / 2).next_to(ylabs, LEFT, buff=0.18)

            steps = DATA["drift_steps"]
            nobn_pts = [ax.c2p(s, v) for s, v in zip(steps, DATA["nobn_sat_l4"])]
            bn_pts = [ax.c2p(s, v) for s, v in zip(steps, DATA["bn_sat_l4"])]
            nobn_line = VMobject(color=DANGER, stroke_width=4.0).set_points_as_corners(nobn_pts)
            bn_line = VMobject(color=ACT, stroke_width=4.0).set_points_as_corners(bn_pts)

            nobn_tag = _pill(f"Kaiming only: {DATA['nobn_sat_l4'][0]:.1f}% → {DATA['nobn_sat_l4'][-1]:.1f}%",
                             color=DANGER, stroke=DANGER, size=17).next_to(nobn_pts[-1], UP + LEFT, buff=0.14)
            bn_tag = _pill(f"with BatchNorm: ~{DATA['bn_sat_l4'][-1]:.1f}% (steady)",
                           color=ACT, stroke=ACT, size=17).next_to(bn_pts[-1], UP + LEFT, buff=0.14)

            _wait(b, "two thousand steps")
            self.play(FadeIn(ax, ylabs, x_lbl, y_lbl), run_time=0.65)
            self.play(Create(nobn_line), run_time=1.8)
            self.play(FadeIn(nobn_tag, shift=UP * 0.08), run_time=0.5)

            _wait(b, "Batch Normalization")
            self.play(Create(bn_line), FadeIn(bn_tag, shift=UP * 0.08), run_time=1.0)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e01 · Z-score on 5 skewed numbers (proves shape does NOT become Gaussian!)
        # =====================================================================
        with self.beat("e01") as b:
            badge = _section_badge("01", "Standardizing (z-score) — and a crucial myth")
            eq_z = math(r"\hat{x} = \frac{x - \mu}{\sigma}", font_size=54, color=INK).move_to([0, 2.25, 0])
            self.play(FadeIn(badge), FadeIn(eq_z, shift=UP * 0.1), run_time=0.7)

            # Top number line: raw skewed values [1.0, 1.2, 1.5, 2.0, 9.3]
            nl = NumberLine(x_range=[-3, 10, 1], length=11.0, color=AXIS, stroke_width=2.5).move_to([0, 0.25, 0])
            nl_ticks = VGroup(*[mono(str(v), size=16, color=DIM).next_to(nl.n2p(v), DOWN, buff=0.18) for v in (-2, 0, 2, 4, 6, 8, 10)])
            raw_vals = DATA["skew_raw"]
            z_vals = DATA["skew_z"]

            dots = VGroup(*[Dot(nl.n2p(v), radius=0.13, color=ACT, stroke_color=INK, stroke_width=1.5) for v in raw_vals])
            mu_line = DashedLine(nl.n2p(DATA["skew_mu"]) + UP * 0.85, nl.n2p(DATA["skew_mu"]) + DOWN * 0.45, color=STAT, stroke_width=2.6)
            mu_lbl = mono(f"μ = {DATA['skew_mu']}   σ = {DATA['skew_std']}", size=19, color=STAT).next_to(mu_line, UP, buff=0.12)

            _wait(b, "five skewed numbers")
            self.play(Create(nl), FadeIn(nl_ticks), LaggedStart(*[FadeIn(d, scale=1.3) for d in dots], lag_ratio=0.08), run_time=0.8)
            self.play(Create(mu_line), FadeIn(mu_lbl), run_time=0.6)

            # Animate shift & squeeze onto standardized positions
            _wait(b, "Subtract three")
            z_dots = VGroup(*[Dot(nl.n2p(v), radius=0.13, color=XHAT, stroke_color=INK, stroke_width=1.5) for v in z_vals])
            z_mu_line = DashedLine(nl.n2p(0) + UP * 0.85, nl.n2p(0) + DOWN * 0.45, color=XHAT, stroke_width=2.6)
            z_mu_lbl = mono("x̂:  mean = 0,  std = 1", size=19, color=XHAT).next_to(z_mu_line, UP, buff=0.12)
            self.play(
                *[Transform(d, zd) for d, zd in zip(dots, z_dots)],
                Transform(mu_line, z_mu_line),
                Transform(mu_lbl, z_mu_lbl),
                run_time=1.3,
            )

            _wait(b, "never changes the shape")
            myth_card = VGroup(
                RoundedRectangle(width=10.8, height=1.35, corner_radius=0.15,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=STAT, stroke_width=2.0),
                VGroup(
                    txt("Myth busted: standardizing does NOT make data Gaussian!", size=22, color=STAT, weight=SEMIBOLD),
                    txt("It only shifts & rescales — 4 dots stay bunched on the left, 1 outlier stays far right.", size=18, color=INK),
                ).arrange(DOWN, buff=0.12),
            )
            myth_card[1].move_to(myth_card[0])
            myth_card.move_to([0, -2.05, 0])
            self.play(FadeIn(myth_card, shift=UP * 0.14), run_time=0.7)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e02 · Across the Batch (32, 100) + Broadcasting + 71.1% -> 2.1% Drop
        # =====================================================================
        with self.beat("e02") as b:
            badge = _section_badge("02", "Standardizing across the batch & broadcasting")
            self.play(FadeIn(badge), run_time=0.4)

            # Left: stylized (32, 100) matrix -> (1, 100) mean row -> stretched broadcast
            mat = Rectangle(width=4.4, height=2.4, fill_color=PANEL, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.0).move_to([-3.6, 0.85, 0])
            mat_lbl = mono("hpreact  (32, 100)", size=19, color=INK).next_to(mat, UP, buff=0.16)
            col_hi = Rectangle(width=0.38, height=2.32, fill_color=ACT, fill_opacity=0.35, stroke_color=ACT, stroke_width=2.0).move_to(mat.get_left() + RIGHT * 0.7)
            col_arr = Arrow(col_hi.get_top() + DOWN * 0.15, col_hi.get_bottom() + UP * 0.15, color=STAT, stroke_width=3.0)
            mu_row = Rectangle(width=4.4, height=0.44, fill_color=STAT, fill_opacity=0.25, stroke_color=STAT, stroke_width=2.2).next_to(mat, DOWN, buff=0.42)
            mu_row_t = mono("mu = mean(0)  →  (1, 100)", size=16, color=STAT).move_to(mu_row)

            # Right: clean PyTorch code
            bn_code = (
                "mu  = hpreact.mean(0, keepdim=True)      # (1, 100)\n"
                "var = hpreact.var(0, keepdim=True, correction=0)\n"
                "xhat = (hpreact - mu) / torch.sqrt(var + 1e-5)\n"
                "h = torch.tanh(xhat)"
            )
            cb = code_block(bn_code, size=17, max_width=7.2).move_to([2.85, 0.95, 0])

            _wait(b, "thirty-two by one hundred")
            self.play(FadeIn(mat, mat_lbl, col_hi), run_time=0.7)

            _wait(b, "dimension zero")
            self.play(GrowArrow(col_arr), FadeIn(mu_row, mu_row_t, shift=DOWN * 0.12), FadeIn(cb, shift=UP * 0.1), run_time=0.85)

            _wait(b, "broadcasting")
            bcast_pill = _pill("broadcasting: (1, 100) stretches across all 32 rows!", color=STAT, stroke=STAT, size=18)
            bcast_pill.move_to([-3.6, -1.60, 0])
            self.play(FadeIn(bcast_pill, shift=UP * 0.08), run_time=0.6)

            _wait(b, "Saturation plummets")
            drop_card = VGroup(
                RoundedRectangle(width=11.4, height=1.25, corner_radius=0.14,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.2),
                VGroup(
                    mono(f"Before: {DATA['h_raw_sat']}% saturated (2,274 / 3,200)", size=20, color=DANGER),
                    txt("→", size=26, color=INK),
                    mono(f"After: {DATA['h_bn_sat']}% ({DATA['h_bn_sat_count']} / 3,200)!", size=20, color=ACT),
                ).arrange(RIGHT, buff=0.35),
            )
            drop_card[1].move_to(drop_card[0])
            drop_card.move_to([0, -2.85, 0])
            self.play(FadeIn(drop_card, scale=1.04), run_time=0.75)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e03 · Edge Case Break: Zero Variance -> nan -> Fixed by Epsilon!
        # =====================================================================
        with self.beat("e03") as b:
            badge = _section_badge("03", "Edge case: zero variance & epsilon")
            self.play(FadeIn(badge), run_time=0.4)

            c_bad = code_block(
                "c = torch.full((32,), 2.0)           # constant neuron\n"
                "(c - c.mean()) / c.std()             # 0 / 0 !",
                size=20, max_width=10.6,
            ).move_to([0, 1.55, 0])
            out_nan = _pill("tensor([nan, nan, nan, ...])   ← poisons the whole network!", color=DANGER, stroke=DANGER, size=20)
            out_nan.next_to(c_bad, DOWN, buff=0.24)

            c_good = code_block(
                "eps = 1e-5\n"
                "(c - c.mean()) / torch.sqrt(c.var(correction=0) + eps)",
                size=20, max_width=10.6,
            ).move_to([0, -1.15, 0])
            out_ok = _pill("tensor([0.0000, 0.0000, ...])   ← safe & clean!", color=ACT, stroke=ACT, size=20)
            out_ok.next_to(c_good, DOWN, buff=0.24)

            _wait(b, "two point zero")
            self.play(FadeIn(c_bad, shift=UP * 0.1), run_time=0.65)

            _wait(b, "Not a number")
            self.play(FadeIn(out_nan, scale=1.08), run_time=0.6)

            _wait(b, "epsilon")
            self.play(FadeIn(c_good, shift=UP * 0.1), run_time=0.7)
            _wait(b, "zero point zero")
            self.play(FadeIn(out_ok, shift=UP * 0.08), run_time=0.6)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e04 · Gamma (stretch) & Beta (shift) — Giving Freedom Back
        # =====================================================================
        with self.beat("e04") as b:
            badge = _section_badge("04", "Gamma (stretch) & Beta (shift)")
            eq_gb = math(r"y = \gamma\,\hat{x} + \beta", font_size=52, color=INK,
                         tex_to_color={r"\gamma": GAMMA, r"\hat{x}": XHAT, r"\beta": BETA}).move_to([-3.3, 1.95, 0])
            self.play(FadeIn(badge), FadeIn(eq_gb, shift=UP * 0.1), run_time=0.75)

            # Left: mnemonic pills; Right: live Gaussian curve being stretched (gamma) & shifted (beta)
            g_pill = _pill("γ (gamma):  green stretch dial  (starts at 1)", color=GAMMA, stroke=GAMMA, size=18)
            b_pill = _pill("β (beta):   violet shift slider (starts at 0)", color=BETA, stroke=BETA, size=18)
            mnem = VGroup(g_pill, b_pill).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([-3.3, -0.05, 0])

            ax = make_axes((-5, 5, 1), (0, 0.55, 0.2), width=5.6, height=2.9, x_labels=[-4, -2, 0, 2, 4])
            ax.move_to([3.3, 0.25, 0])
            gam_t = ValueTracker(1.0)
            bet_t = ValueTracker(0.0)
            dist_curve = always_redraw(lambda: ax.plot(
                lambda x: float(np.exp(-0.5 * ((x - bet_t.get_value()) / gam_t.get_value()) ** 2) / (gam_t.get_value() * np.sqrt(2 * np.pi))),
                x_range=[-5, 5, 0.05], color=XHAT, stroke_width=4.0,
            ))
            readout = always_redraw(lambda: mono(
                f"γ = {gam_t.get_value():.1f}   β = {bet_t.get_value():+.1f}", size=19, color=INK
            ).next_to(ax, UP, buff=0.14))

            _wait(b, "gamma")
            self.play(FadeIn(g_pill, shift=RIGHT * 0.12), FadeIn(ax, dist_curve, readout), run_time=0.75)
            self.play(gam_t.animate.set_value(1.8), run_time=0.9)
            self.play(gam_t.animate.set_value(1.0), run_time=0.6)

            _wait(b, "beta")
            self.play(FadeIn(b_pill, shift=RIGHT * 0.12), run_time=0.5)
            self.play(bet_t.animate.set_value(1.6), run_time=0.9)
            self.play(bet_t.animate.set_value(0.0), run_time=0.6)

            _wait(b, "original unnormalized")
            rec_code = code_block(
                "gamma = torch.sqrt(var + eps);  beta = mu\n"
                f"torch.allclose(gamma * xhat + beta, hpreact, atol=1e-5)  # -> True  (max diff {DATA['recover_max_diff']})",
                size=17, max_width=12.0,
            ).move_to([0, -2.45, 0])
            self.play(FadeIn(rec_code, shift=UP * 0.12), run_time=0.7)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e05 · Naming Batch Normalization + Where It Goes + Origin Story
        # =====================================================================
        with self.beat("e05") as b:
            badge = _section_badge("05", "Batch Normalization (Ioffe & Szegedy, 2015)")
            self.play(FadeIn(badge), run_time=0.4)

            # Pipeline inserting gold BatchNorm block between Linear and Tanh
            lin_b = VGroup(
                RoundedRectangle(width=2.6, height=1.65, corner_radius=0.14, fill_color=PANEL, fill_opacity=1, stroke_color=WEIGHT, stroke_width=2.2),
                VGroup(txt("Linear", size=24, color=INK, weight=SEMIBOLD), mono("x @ W1", size=18, color=WEIGHT)).arrange(DOWN, buff=0.10),
            )
            lin_b[1].move_to(lin_b[0])

            bn_b = VGroup(
                RoundedRectangle(width=3.2, height=1.90, corner_radius=0.16, fill_color=PANEL_2, fill_opacity=1, stroke_color=STAT, stroke_width=3.0),
                VGroup(txt("BatchNorm", size=24, color=STAT, weight=BOLD), mono("μ, σ² → γx̂ + β", size=18, color=INK)).arrange(DOWN, buff=0.12),
            )
            bn_b[1].move_to(bn_b[0])

            th_b = VGroup(
                RoundedRectangle(width=2.3, height=1.65, corner_radius=0.14, fill_color=PANEL, fill_opacity=1, stroke_color=ACT, stroke_width=2.2),
                VGroup(tanh_glyph(size=0.55, color=ACT, stroke=3.4), mono("tanh", size=20, color=ACT)).arrange(DOWN, buff=0.10),
            )
            th_b[1].move_to(th_b[0])

            pipe = VGroup(lin_b, Arrow(ORIGIN, RIGHT * 0.9, color=DIM), bn_b, Arrow(ORIGIN, RIGHT * 0.9, color=DIM), th_b)
            pipe.arrange(RIGHT, buff=0.20).move_to([0, 0.95, 0])

            self.play(FadeIn(lin_b), FadeIn(th_b), run_time=0.65)
            _wait(b, "Batch Normalization")
            self.play(FadeIn(bn_b, scale=1.08), GrowArrow(pipe[1]), GrowArrow(pipe[3]), run_time=0.8)

            # Paper card
            paper = VGroup(
                RoundedRectangle(width=10.8, height=1.45, corner_radius=0.15,
                                 fill_color=PANEL, fill_opacity=1.0, stroke_color=STAT, stroke_width=1.8),
                VGroup(
                    txt("Sergey Ioffe & Christian Szegedy  (Google, ICML 2015)", size=20, color=STAT, weight=SEMIBOLD),
                    txt("“Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift”", size=17, color=INK),
                ).arrange(DOWN, buff=0.12),
            )
            paper[1].move_to(paper[0])
            paper.move_to([0, -1.25, 0])
            self.play(FadeIn(paper, shift=UP * 0.12), run_time=0.7)

            _wait(b, "gradients flow backward")
            grad_arr = Arrow(th_b.get_bottom() + DOWN * 0.18, lin_b.get_bottom() + DOWN * 0.18, color=GRAD, stroke_width=3.6)
            grad_lbl = txt("differentiable: gradients flow back through γ, β, μ, and σ²", size=18, color=GRAD, weight=MEDIUM)
            grad_lbl.next_to(paper, DOWN, buff=0.35)
            self.play(GrowArrow(grad_arr), FadeIn(grad_lbl), run_time=0.8)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e06 · Why the Linear Bias Disappears (bias=False!)
        # =====================================================================
        with self.beat("e06") as b:
            badge = _section_badge("06", "Why the linear bias cancels out (bias=False)")
            self.play(FadeIn(badge), run_time=0.4)

            eq_cancel = math(r"(x + b_1) - (\mu + b_1) = x - \mu", font_size=46, color=INK,
                             tex_to_color={r"b_1": DANGER, r"\mu": STAT}).move_to([0, 2.05, 0])

            _wait(b, "add ten")
            self.play(FadeIn(eq_cancel, shift=UP * 0.1), run_time=0.75)

            code_c = code_block(
                "hp_shift = hpreact + 10.0\n"
                f"(bn(hp_shift) - bn(hpreact)).abs().max()   # -> {DATA['shift_max_diff']}  (unchanged!)",
                size=19, max_width=11.4,
            ).move_to([0, 0.35, 0])
            _wait(b, "cancel out")
            self.play(FadeIn(code_c, shift=UP * 0.1), run_time=0.7)

            _wait(b, "autograd")
            grad_cards = VGroup(
                _pill(f"b1.grad max  =  {DATA['b1_grad_max']}  (≈ 0, dead!)", color=DANGER, stroke=DANGER, size=19),
                _pill(f"gamma.grad  =  {DATA['gamma_grad_max']}  (learns!)", color=GAMMA, stroke=GAMMA, size=19),
                _pill(f"beta.grad   =  {DATA['beta_grad_max']}  (replaces b1!)", color=BETA, stroke=BETA, size=19),
            ).arrange(DOWN, buff=0.22).move_to([0, -1.85, 0])
            self.play(LaggedStart(*[FadeIn(g, shift=UP * 0.08) for g in grad_cards], lag_ratio=0.18), run_time=0.95)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e07 · Matching PyTorch's nn.BatchNorm1d (correction=1 bug -> correction=0!)
        # =====================================================================
        with self.beat("e07") as b:
            badge = _section_badge("07", "Verifying against PyTorch's nn.BatchNorm1d")
            self.play(FadeIn(badge), run_time=0.4)

            c_test = code_block(
                "bn = nn.BatchNorm1d(100, eps=1e-5)\n"
                "(ours - bn(hpreact)).abs().max()",
                size=21, max_width=10.6,
            ).move_to([0, 1.85, 0])
            self.play(FadeIn(c_test, shift=UP * 0.1), run_time=0.65)

            # Bug card (correction=1 -> 0.0596) vs Fixed card (correction=0 -> 4.8e-7)
            bug_card = VGroup(
                RoundedRectangle(width=5.4, height=2.55, corner_radius=0.15,
                                 fill_color=PANEL, fill_opacity=1.0, stroke_color=DANGER, stroke_width=2.4),
                VGroup(
                    txt("Default: correction=1", size=22, color=DANGER, weight=SEMIBOLD),
                    mono("divides by N - 1 = 31", size=18, color=DIM),
                    mono(f"max diff = {DATA['diff_unbiased']}", size=24, color=DANGER),
                    txt("Real mismatch!", size=18, color=DANGER),
                ).arrange(DOWN, buff=0.16),
            )
            bug_card[1].move_to(bug_card[0])

            fix_card = VGroup(
                RoundedRectangle(width=5.4, height=2.55, corner_radius=0.15,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.6),
                VGroup(
                    txt("Fixed: correction=0", size=22, color=ACT, weight=SEMIBOLD),
                    mono("divides by N = 32 (biased var)", size=18, color=DIM),
                    mono(f"max diff = {DATA['diff_biased']}", size=24, color=ACT),
                    mono("torch.allclose(..., atol=1e-6) -> True", size=16, color=ACT),
                ).arrange(DOWN, buff=0.16),
            )
            fix_card[1].move_to(fix_card[0])

            arr_bf = Arrow(ORIGIN, RIGHT * 0.9, color=ACT, stroke_width=3.5)
            pair = VGroup(bug_card, arr_bf, fix_card).arrange(RIGHT, buff=0.28).move_to([0, -1.15, 0])

            _wait(b, "zero point zero five")
            self.play(FadeIn(bug_card, shift=UP * 0.12), run_time=0.7)

            _wait(b, "correction equals zero")
            self.play(GrowArrow(arr_bf), FadeIn(fix_card, shift=UP * 0.12), run_time=0.8)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e08 · Recap & Episode 4 Cliffhanger (Batch size = 1 at inference?!)
        # =====================================================================
        with self.beat("e08") as b:
            h1 = txt("Episode 3 recap: BatchNorm by hand", size=36, color=INK, weight=SEMIBOLD).to_edge(UP, buff=0.68)
            self.play(FadeIn(h1, shift=UP * 0.1), run_time=0.6)

            def rcard(step: str, head: str, body_s: str, col):
                bg = RoundedRectangle(width=3.65, height=2.25, corner_radius=0.15,
                                      fill_color=PANEL, fill_opacity=1.0, stroke_color=col, stroke_width=2.0)
                inner = VGroup(
                    mono(step, size=15, color=col),
                    txt(head, size=22, color=INK, weight=SEMIBOLD),
                    txt(body_s, size=17, color=DIM, line_spacing=1.0),
                ).arrange(DOWN, buff=0.16).move_to(bg)
                return VGroup(bg, inner)

            c1 = rcard("1. STANDARDIZE", "(x - μ) / √(σ² + ε)", "zero mean, unit std\nper neuron (+ ε safety)", STAT)
            c2 = rcard("2. SCALE & SHIFT", "y = γ x̂ + β", "keeps expressiveness;\nlinear bias cancels out", GAMMA)
            c3 = rcard("3. VERIFIED", "Matches PyTorch", "correction=0 (divide by N)\nmax diff 4.8e-7", ACT)
            cards = VGroup(c1, c2, c3).arrange(RIGHT, buff=0.55).move_to([0, 0.75, 0])
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cards], lag_ratio=0.15), run_time=0.9)

            _wait(b, "batch of size one")
            next_card = VGroup(
                RoundedRectangle(width=12.4, height=1.70, corner_radius=0.16,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=RUN, stroke_width=2.4),
                VGroup(
                    txt("NEXT · EPISODE 4 (FINALE)", size=17, color=RUN, weight=BOLD),
                    txt("What is the standard deviation of ONE example at inference?", size=23, color=INK, weight=SEMIBOLD),
                    txt("Batch coupling · running stats · train vs eval · LayerNorm teaser", size=17, color=DIM),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.10),
            )
            next_card[1].move_to(next_card[0])
            next_card.move_to([0, -2.15, 0])
            self.play(FadeIn(next_card, shift=UP * 0.16), run_time=0.8)

            self.wait(max(0.1, b.remaining - 0.85))
            self.fade_all(run_time=0.8)
