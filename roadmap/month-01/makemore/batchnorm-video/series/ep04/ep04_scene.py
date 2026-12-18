"""Episode 4 (Series Finale): BatchNorm in Practice — Coupling, Running Stats, Eval & LayerNorm (~8.3 min).

Render (from batchnorm-video/):
    uv run manim render -qh --fps 30 --disable_caching --media_dir media/ep04_full series/ep04/ep04_scene.py Ep04Full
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

DATA = json.loads((VD / "series" / "ep04" / "ep04_data.json").read_text())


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
    n = mono(num, size=16, color=RUN)
    t = txt(label, size=18, color=DIM, weight=MEDIUM)
    row = VGroup(n, t).arrange(RIGHT, buff=0.16)
    row.to_edge(UP, buff=0.35).to_edge(LEFT, buff=0.55)
    return row


class Ep04Full(NarratedScene):
    chapter = "ep04_full"
    beat_gap = 0.20

    def construct(self):
        # =====================================================================
        # e00 · Finale welcome, 4-episode strip & the batch-of-one paradox
        # =====================================================================
        with self.beat("e00") as b:
            tag = txt("INSIDE NEURAL NETWORKS  ·  EPISODE 4 (FINALE)", size=17, color=RUN, weight=SEMIBOLD)
            title = txt("BatchNorm in Practice & Beyond", size=44, color=INK, weight=SEMIBOLD)
            hdr = VGroup(tag, title).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            hdr.to_edge(UP, buff=0.55).to_edge(LEFT, buff=0.75)
            self.play(FadeIn(hdr, shift=UP * 0.14), run_time=0.8)

            def ep_card(num: str, name: str, sub: str, today: bool = False):
                col = RUN if today else DIM
                bg = RoundedRectangle(
                    width=2.95, height=2.15, corner_radius=0.15,
                    fill_color=PANEL_2 if today else PANEL, fill_opacity=1.0,
                    stroke_color=col, stroke_width=2.6 if today else 1.4,
                )
                inner = VGroup(
                    mono(num, size=15, color=RUN if today else MUTED),
                    txt(name, size=20, color=INK if today else DIM, weight=SEMIBOLD),
                    txt(sub, size=15, color=DIM if today else MUTED, line_spacing=1.0),
                ).arrange(DOWN, buff=0.14).move_to(bg)
                g = VGroup(bg, inner)
                if not today:
                    g.set_opacity(0.45)
                return g

            cards = VGroup(
                ep_card("EP 1 ✓", "Activations", "tanh & saturation"),
                ep_card("EP 2 ✓", "Initialization", "Kaiming init"),
                ep_card("EP 3 ✓", "BatchNorm", "built from scratch"),
                ep_card("EPISODE 4", "In Practice", "coupling, eval,\nLayerNorm", today=True),
            ).arrange(RIGHT, buff=0.28).move_to([0, 0.35, 0])
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in cards], lag_ratio=0.10), run_time=0.9)

            _wait(b, "batch of size one")
            paradox = VGroup(
                RoundedRectangle(width=11.0, height=1.45, corner_radius=0.16,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=DANGER, stroke_width=2.2),
                VGroup(
                    txt("The Inference Paradox", size=20, color=DANGER, weight=SEMIBOLD),
                    mono("Batch size = 1   →   std(single number) = ???", size=24, color=INK),
                ).arrange(DOWN, buff=0.14),
            )
            paradox[1].move_to(paradox[0])
            paradox.move_to([0, -2.15, 0])
            self.play(FadeIn(paradox, shift=UP * 0.14), run_time=0.75)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e01 · Batch Coupling: 'abe' -> 'l' jitters from 37% to 82%!
        # =====================================================================
        with self.beat("e01") as b:
            badge = _section_badge("01", "Side effect: batch coupling & jitter")
            h1 = txt("Same input 'abe', 40 different random batches of 31 batchmates", size=27, color=INK, weight=SEMIBOLD)
            h1.to_edge(UP, buff=0.82)
            self.play(FadeIn(badge), FadeIn(h1, shift=UP * 0.08), run_time=0.65)

            ax = make_axes((0, 40, 10), (0.2, 1.0, 0.2), width=10.2, height=3.9, x_labels=[0, 10, 20, 30, 40])
            ax.move_to([0.2, -0.65, 0])
            ylabs = VGroup(*[mono(f"{int(v*100)}%", size=16, color=DIM).next_to(ax.c2p(0, v), LEFT, buff=0.16)
                             for v in (0.2, 0.4, 0.6, 0.8, 1.0)])
            x_lbl = txt("random minibatch # (example 0 is always 'abe')", size=17, color=DIM).next_to(ax, DOWN, buff=0.45)
            y_lbl = txt("P(next = 'l')", size=17, color=ACT).rotate(PI / 2).next_to(ylabs, LEFT, buff=0.18)

            probs = DATA["jitter_prob_l"]
            pts = [ax.c2p(i + 1, p) for i, p in enumerate(probs)]
            trace = VMobject(color=ACT, stroke_width=3.2).set_points_as_corners(pts)
            dots = VGroup(*[Dot(pt, radius=0.055, color=ACT) for pt in pts])

            _wait(b, "next letter")
            self.play(FadeIn(ax, ylabs, x_lbl, y_lbl), run_time=0.6)
            self.play(Create(trace), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.02), run_time=1.8)

            _wait(b, "thirty-seven percent")
            band = _pill(f"swings from {int(DATA['jitter_min']*100)}% to {int(DATA['jitter_max']*100)}% — just from swapping batchmates!",
                         color=DANGER, stroke=DANGER, size=19).move_to([0.2, 1.55, 0])
            self.play(FadeIn(band, scale=1.06), run_time=0.6)

            _wait(b, "regularizer")
            reg_pill = _pill("Bonus during training: slight noise acts like mild regularization",
                             color=STAT, stroke=STAT, size=18).move_to([0.2, -3.45, 0])
            self.play(FadeIn(reg_pill, shift=UP * 0.08), run_time=0.6)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e02 · Batch-of-1 Crash & Running Statistics (90/10 Moving Average)
        # =====================================================================
        with self.beat("e02") as b:
            badge = _section_badge("02", "The batch-of-one crash & running statistics")
            self.play(FadeIn(badge), run_time=0.4)

            c_err = code_block("bn = nn.BatchNorm1d(100);  bn.train();  bn(torch.randn(1, 100))", size=19, max_width=11.6).move_to([0, 2.25, 0])
            err_pill = _pill(DATA["bn1_err"], color=DANGER, stroke=DANGER, size=16).next_to(c_err, DOWN, buff=0.18)

            self.play(FadeIn(c_err, shift=UP * 0.08), run_time=0.65)
            _wait(b, "Immediate crash")
            self.play(FadeIn(err_pill, scale=1.04), run_time=0.55)

            # Real running_mean trace (noisy gold batch_mean vs smooth cyan running_mean vs dashed true mean)
            _wait(b, "moving average")
            self.play(FadeOut(c_err, err_pill), run_time=0.4)

            ax = make_axes((0, 10000, 2500), (0.0, 2.6, 0.5), width=7.6, height=3.5, x_labels=[0, 2500, 5000, 7500, 10000])
            ax.move_to([-2.0, -0.35, 0])
            ylabs = VGroup(*[mono(f"{v:.1f}", size=15, color=DIM).next_to(ax.c2p(0, v), LEFT, buff=0.14) for v in (0.0, 1.0, 2.0)])
            xlbl = txt("training steps (neuron 28)", size=16, color=DIM).next_to(ax, DOWN, buff=0.42)

            b_pts = [ax.c2p(s, v) for s, v in zip(DATA["rs_steps"], DATA["rs_batch"])]
            r_pts = [ax.c2p(s, v) for s, v in zip(DATA["rs_steps"], DATA["rs_run"])]
            b_line = VMobject(color=STAT, stroke_width=1.8, stroke_opacity=0.60).set_points_as_corners(b_pts)
            r_line = VMobject(color=RUN, stroke_width=4.0).set_points_as_corners(r_pts)
            true_line = DashedLine(ax.c2p(0, DATA["rs_true_end"]), ax.c2p(10000, DATA["rs_true_end"]),
                                   color=INK, stroke_width=2.0, dash_length=0.10)

            leg = VGroup(
                _pill("batch mean (noisy)", color=STAT, stroke=STAT, size=15),
                _pill("running_mean (smooth)", color=RUN, stroke=RUN, size=15),
                _pill(f"true mean ({DATA['rs_true_end']})", color=INK, stroke=GRID, size=15),
            ).arrange(RIGHT, buff=0.22).next_to(ax, UP, buff=0.20)

            # Right panel: 90/10 momentum bar + learned vs counted comparison
            bar_90 = Rectangle(width=3.6, height=0.42, fill_color=RUN, fill_opacity=0.82, stroke_width=0)
            bar_10 = Rectangle(width=0.4, height=0.42, fill_color=STAT, fill_opacity=0.90, stroke_width=0)
            vbar = VGroup(bar_90, bar_10).arrange(RIGHT, buff=0.04).move_to([4.35, 1.10, 0])
            vt = VGroup(
                mono("running = 0.9·running + 0.1·batch", size=14, color=INK),
                txt("90% history (cyan) · 10% new batch (gold)", size=14, color=DIM),
            ).arrange(DOWN, buff=0.08).next_to(vbar, UP, buff=0.18)

            self.play(FadeIn(ax, ylabs, xlbl, leg), Create(true_line), Create(b_line), Create(r_line), run_time=1.6)
            self.play(FadeIn(vbar, vt), run_time=0.65)

            _wait(b, "learned by gradient descent")
            drawers = VGroup(
                _pill("Learned (optimizer):  γ, β", color=GAMMA, stroke=GAMMA, size=16),
                _pill("Counted (saved):  running_mean, var", color=RUN, stroke=RUN, size=16),
                _pill(f"Manual vs PyTorch diff: {DATA['rm_diff']} ✓", color=ACT, stroke=ACT, size=16),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.35, -1.05, 0])
            self.play(LaggedStart(*[FadeIn(d, shift=UP * 0.08) for d in drawers], lag_ratio=0.18), run_time=0.9)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e03 · Train Mode vs. Eval Mode (the classic PyTorch bug)
        # =====================================================================
        with self.beat("e03") as b:
            badge = _section_badge("03", "model.train()  vs.  model.eval()")
            self.play(FadeIn(badge), run_time=0.4)

            # Side-by-side mode cards on top
            tr_card = VGroup(
                RoundedRectangle(width=5.7, height=2.25, corner_radius=0.15,
                                 fill_color=PANEL, fill_opacity=1.0, stroke_color=STAT, stroke_width=2.4),
                VGroup(
                    mono("model.train()", size=24, color=STAT),
                    txt("• Uses live minibatch μ, σ²", size=18, color=INK),
                    txt("• Updates running stats (0.9 / 0.1)", size=18, color=DIM),
                    txt("• Examples coupled to batchmates", size=18, color=DANGER),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.14),
            )
            tr_card[1].move_to(tr_card[0])

            ev_card = VGroup(
                RoundedRectangle(width=5.7, height=2.25, corner_radius=0.15,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=RUN, stroke_width=2.6),
                VGroup(
                    mono("model.eval()", size=24, color=RUN),
                    txt("• Freezes running_mean & running_var", size=18, color=INK),
                    txt("• Independent per example (no jitter)", size=18, color=ACT),
                    txt("• Batch size = 1 works cleanly!", size=18, color=ACT),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.14),
            )
            ev_card[1].move_to(ev_card[0])
            cards = VGroup(tr_card, ev_card).arrange(RIGHT, buff=0.55).move_to([0, 1.45, 0])

            _wait(b, "training mode")
            self.play(FadeIn(tr_card, shift=UP * 0.12), run_time=0.7)

            _wait(b, "eval")
            self.play(FadeIn(ev_card, shift=UP * 0.12), run_time=0.7)

            # Bottom mini trace comparing jittering train vs flat eval 69.1%
            _wait(b, "sixty-nine point one")
            ax = make_axes((0, 40, 10), (0.3, 0.9, 0.3), width=9.6, height=2.1, x_labels=[0, 10, 20, 30, 40])
            ax.move_to([0, -1.75, 0])
            pts = [ax.c2p(i + 1, p) for i, p in enumerate(DATA["jitter_prob_l"])]
            tr_line = VMobject(color=STAT, stroke_width=2.2, stroke_opacity=0.65).set_points_as_corners(pts)
            ev_line = Line(ax.c2p(0, DATA["eval_prob_l"]), ax.c2p(40, DATA["eval_prob_l"]), color=RUN, stroke_width=4.0)
            ev_tag = _pill(f"eval mode: rock-steady {DATA['eval_prob_l']*100:.1f}%", color=RUN, stroke=RUN, size=17)
            ev_tag.next_to(ax, UP, buff=0.14).align_to(ax, RIGHT)
            self.play(FadeIn(ax), Create(tr_line), Create(ev_line), FadeIn(ev_tag), run_time=1.0)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e04 · Full nn.Sequential Model & Honest Dev Loss Comparison
        # =====================================================================
        with self.beat("e04") as b:
            badge = _section_badge("04", "Full 5-layer PyTorch model & honest results")
            self.play(FadeIn(badge), run_time=0.4)

            model_code = (
                "model = nn.Sequential(\n"
                "    # 5 blocks × [Linear(bias=False) -> BatchNorm1d -> Tanh]\n"
                "    nn.Linear(30, 100, bias=False), nn.BatchNorm1d(100), nn.Tanh(),\n"
                "    # ... 4 more hidden blocks (100 -> 100) ...\n"
                "    nn.Linear(100, 27, bias=False), nn.BatchNorm1d(27),\n"
                ")  # 47,024 learnable parameters"
            )
            cb_m = code_block(model_code, size=17, max_width=11.8).move_to([0, 1.85, 0])
            self.play(FadeIn(cb_m, shift=UP * 0.1), run_time=0.8)

            _wait(b, "dev loss")
            # Real loss curves (first 100k steps) + honest dev loss pills
            ax = make_axes((0, 100, 25), (1.9, 3.3, 0.5), width=6.4, height=2.9, x_labels=[0, 25, 50, 75, 100])
            ax.move_to([-2.4, -1.65, 0])
            xlbl = txt("training steps (×1,000)", size=15, color=DIM).next_to(ax, DOWN, buff=0.35)
            bn_pts = [ax.c2p(i + 1, min(3.3, v)) for i, v in enumerate(DATA["bn_curve"])]
            nb_pts = [ax.c2p(i + 1, min(3.3, v)) for i, v in enumerate(DATA["nobn_curve"])]
            nb_ln = VMobject(color=WEIGHT, stroke_width=2.8).set_points_as_corners(nb_pts)
            bn_ln = VMobject(color=ACT, stroke_width=3.2).set_points_as_corners(bn_pts)

            honest = VGroup(
                _pill(f"With BatchNorm dev loss:   {DATA['bn_dev_loss']:.3f}", color=ACT, stroke=ACT, size=18),
                _pill(f"Kaiming-only dev loss:     {DATA['nobn_dev_loss']:.3f}", color=WEIGHT, stroke=WEIGHT, size=18),
                _pill("True superpower: wildly forgiving to bad init!", color=STAT, stroke=STAT, size=17),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.55, -1.55, 0])

            self.play(FadeIn(ax, xlbl), Create(nb_ln), Create(bn_ln),
                      LaggedStart(*[FadeIn(h, shift=UP * 0.08) for h in honest], lag_ratio=0.18), run_time=1.3)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e05 · Why Does BatchNorm Really Work? (Still Debated!)
        # =====================================================================
        with self.beat("e05") as b:
            badge = _section_badge("05", "Why does BatchNorm work? (Still debated)")
            self.play(FadeIn(badge), run_time=0.4)

            c_old = VGroup(
                RoundedRectangle(width=5.7, height=2.25, corner_radius=0.15,
                                 fill_color=PANEL, fill_opacity=1.0, stroke_color=WEIGHT, stroke_width=2.0),
                VGroup(
                    txt("2015 · Ioffe & Szegedy (Google)", size=18, color=DIM, weight=SEMIBOLD),
                    txt("Internal Covariate Shift", size=24, color=INK, weight=SEMIBOLD),
                    txt("Claim: pinning layer input distributions\nsteadies deeper layers during training.", size=17, color=DIM, line_spacing=1.0),
                ).arrange(DOWN, buff=0.14),
            )
            c_old[1].move_to(c_old[0])

            c_new = VGroup(
                RoundedRectangle(width=5.7, height=2.25, corner_radius=0.15,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.4),
                VGroup(
                    txt("2018 · Santurkar et al. (MIT)", size=18, color=ACT, weight=SEMIBOLD),
                    txt("Smoother Optimization Landscape", size=24, color=ACT, weight=SEMIBOLD),
                    txt("Experiment: even with noise injected,\nBN makes the loss curve smoother to walk.", size=17, color=INK, line_spacing=1.0),
                ).arrange(DOWN, buff=0.14),
            )
            c_new[1].move_to(c_new[0])
            top_cards = VGroup(c_old, c_new).arrange(RIGHT, buff=0.55).move_to([0, 1.45, 0])

            _wait(b, "internal covariate shift")
            self.play(FadeIn(c_old, shift=UP * 0.12), run_time=0.75)

            _wait(b, "twenty eighteen")
            self.play(FadeIn(c_new, shift=UP * 0.12), run_time=0.75)

            # Visual: jagged cliff vs smooth bowl
            _wait(b, "smoother")
            ax_j = Axes(x_range=[-3, 3], y_range=[0, 3], x_length=4.6, y_length=1.7,
                        axis_config={"stroke_opacity": 0}).move_to([-3.1, -1.75, 0])
            jag = ax_j.plot(lambda x: 0.32 * x * x + 0.35 * np.sin(6 * x) + 0.25 * np.cos(11 * x) + 0.7,
                            x_range=[-2.8, 2.8, 0.04], color=DANGER, stroke_width=3.2)
            jag_l = txt("without BN: choppy cliffs", size=18, color=DANGER).next_to(ax_j, DOWN, buff=0.15)

            ax_s = Axes(x_range=[-3, 3], y_range=[0, 3], x_length=4.6, y_length=1.7,
                        axis_config={"stroke_opacity": 0}).move_to([3.1, -1.75, 0])
            smo = ax_s.plot(lambda x: 0.28 * x * x + 0.5, x_range=[-2.8, 2.8, 0.04], color=ACT, stroke_width=3.8)
            smo_l = txt("with BN: smooth, predictable steps", size=18, color=ACT).next_to(ax_s, DOWN, buff=0.15)

            self.play(Create(jag), FadeIn(jag_l), Create(smo), FadeIn(smo_l), run_time=1.0)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e06 · Beyond BatchNorm: LayerNorm & RMSNorm (90° Rotation!)
        # =====================================================================
        with self.beat("e06") as b:
            badge = _section_badge("06", "Why modern Transformers use LayerNorm & RMSNorm")
            self.play(FadeIn(badge), run_time=0.4)

            def norm_grid(title_s: str, sub_s: str, vertical: bool, col, cx: float):
                cells = VGroup()
                n_r, n_c = 6, 8
                for r in range(n_r):
                    for c in range(n_c):
                        hi = (c == 2) if vertical else (r == 2)
                        sq = Rectangle(
                            width=0.44, height=0.36,
                            fill_color=col if hi else PANEL_2,
                            fill_opacity=0.75 if hi else 0.9,
                            stroke_color=col if hi else GRID,
                            stroke_width=1.6 if hi else 0.9,
                        )
                        sq.move_to([c * 0.46, -r * 0.38, 0])
                        cells.add(sq)
                cells.move_to([cx, 0.25, 0])
                t = txt(title_s, size=26, color=col, weight=SEMIBOLD).next_to(cells, UP, buff=0.35)
                s = txt(sub_s, size=17, color=DIM, line_spacing=1.0).next_to(cells, DOWN, buff=0.32)
                rl = txt("examples (B)", size=15, color=DIM).rotate(PI / 2).next_to(cells, LEFT, buff=0.14)
                cl = txt("features / neurons", size=15, color=DIM).next_to(cells, UP, buff=0.08)
                t.next_to(cl, UP, buff=0.14)
                return VGroup(t, cl, rl, cells, s)

            g_bn = norm_grid("BatchNorm (columns)", "normalizes across batch\n• batch coupling · train ≠ eval", True, STAT, -3.25)
            g_ln = norm_grid("LayerNorm (rows)", "normalizes per example\n• zero coupling · batch size 1 ok!", False, ACT, 3.25)
            rot_arr = Arrow([-0.9, 0.25, 0], [0.9, 0.25, 0], color=INK, stroke_width=3.2)
            rot_lbl = txt("rotate 90°", size=16, color=INK).next_to(rot_arr, UP, buff=0.10)

            _wait(b, "vertically")
            self.play(FadeIn(g_bn, shift=UP * 0.1), run_time=0.8)

            _wait(b, "horizontally")
            self.play(GrowArrow(rot_arr), FadeIn(rot_lbl), FadeIn(g_ln, shift=UP * 0.1), run_time=0.9)

            _wait(b, "RMSNorm")
            rms_pill = _pill("Ba, Kiros & Hinton (2016) · Modern LLMs (GPT, Claude, Llama) → LayerNorm / RMSNorm",
                             color=ACT, stroke=ACT, size=18).move_to([0, -2.85, 0])
            self.play(FadeIn(rms_pill, shift=UP * 0.1), run_time=0.7)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e07 · Series Finale Recap & Backprop Ninja Challenge!
        # =====================================================================
        with self.beat("e07") as b:
            h1 = txt("Series complete: from one neuron to BatchNorm", size=36, color=INK, weight=SEMIBOLD).to_edge(UP, buff=0.65)
            self.play(FadeIn(h1, shift=UP * 0.1), run_time=0.65)

            def fcard(ep: str, name: str, take: str, col):
                bg = RoundedRectangle(width=2.95, height=2.35, corner_radius=0.15,
                                      fill_color=PANEL, fill_opacity=1.0, stroke_color=col, stroke_width=2.2)
                inner = VGroup(
                    mono(ep, size=15, color=col),
                    txt(name, size=20, color=INK, weight=SEMIBOLD),
                    txt(take, size=15, color=DIM, line_spacing=1.0),
                ).arrange(DOWN, buff=0.16).move_to(bg)
                return VGroup(bg, inner)

            journey = VGroup(
                fcard("EPISODE 1 ✓", "Saturation", "flat tanh tails\nkill gradients", DANGER),
                fcard("EPISODE 2 ✓", "Kaiming Init", "std = gain / √fan_in\ntames step zero", WEIGHT),
                fcard("EPISODE 3 ✓", "BatchNorm", "shift, squeeze,\nγx̂ + β by hand", STAT),
                fcard("EPISODE 4 ✓", "In Practice", "running stats, eval,\n→ LayerNorm", RUN),
            ).arrange(RIGHT, buff=0.28).move_to([0, 0.70, 0])
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in journey], lag_ratio=0.14), run_time=1.0)

            _wait(b, "legendary exercise")
            chal = VGroup(
                RoundedRectangle(width=12.2, height=1.80, corner_radius=0.16,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=GRAD, stroke_width=2.6),
                VGroup(
                    txt("YOUR CHALLENGE · BACKPROP NINJA", size=17, color=GRAD, weight=BOLD),
                    txt("Derive BatchNorm's backward pass by hand — no .backward() allowed!", size=24, color=INK, weight=SEMIBOLD),
                    txt("Once you compute dL/dx through the batch mean & variance yourself, backprop clicks forever.", size=17, color=DIM),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.12),
            )
            chal[1].move_to(chal[0])
            chal.move_to([0, -2.15, 0])
            self.play(FadeIn(chal, shift=UP * 0.16), run_time=0.85)

            self.wait(max(0.1, b.remaining - 0.85))
            self.fade_all(run_time=0.8)
