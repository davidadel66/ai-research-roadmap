"""Episode 2 (YouTube standalone): Why Random Sums Explode & Kaiming Initialization (~10.5 min).

Render (from batchnorm-video/):
    uv run manim render -qh --fps 30 --disable_caching --media_dir media/ep02_full series/ep02/ep02_scene.py Ep02Full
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

DATA = json.loads((VD / "series" / "ep02" / "ep02_data.json").read_text())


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


def _build_hist_bars(densities: list[float], edges: list[float], ax: Axes, y_max: float,
                     color=ACT, danger_abs: float | None = None) -> VGroup:
    """Crisp bar-chart VGroup from real histogram bin densities."""
    bars = VGroup()
    for i, d in enumerate(densities):
        x0, x1 = edges[i], edges[i + 1]
        xc = 0.5 * (x0 + x1)
        h_val = min(float(d), y_max)
        p_bl = ax.c2p(x0, 0)
        p_tr = ax.c2p(x1, h_val)
        w = max(0.01, (p_tr[0] - p_bl[0]) * 0.86)
        h = max(0.004, p_tr[1] - p_bl[1])
        col = DANGER if (danger_abs is not None and abs(xc) >= danger_abs) else color
        rect = Rectangle(width=w, height=h, fill_color=col, fill_opacity=0.82, stroke_width=0)
        rect.move_to([0.5 * (p_bl[0] + p_tr[0]), p_bl[1], 0], aligned_edge=DOWN)
        bars.add(rect)
    return bars


class Ep02Full(NarratedScene):
    chapter = "ep02_full"
    beat_gap = 0.20

    def construct(self):
        # =====================================================================
        # e00 · Welcome back, Episode 1 recap & Episode 2 roadmap
        # =====================================================================
        with self.beat("e00") as b:
            tag = txt("INSIDE NEURAL NETWORKS  ·  EPISODE 2", size=17, color=ACT, weight=SEMIBOLD)
            title = txt("Why Random Sums Explode & Kaiming Init", size=42, color=INK, weight=SEMIBOLD)
            hdr = VGroup(tag, title).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            hdr.to_edge(UP, buff=0.60).to_edge(LEFT, buff=0.75)
            self.play(FadeIn(hdr, shift=UP * 0.14), run_time=0.8)

            # Recap strip from Ep 1
            recap_pills = VGroup(
                _pill("Ep 1: raw sums up to 11.5", color=WEIGHT, stroke=WEIGHT, size=19),
                txt("→", size=24, color=DIM),
                _pill("71% saturated", color=DANGER, stroke=DANGER, size=19),
                txt("→", size=24, color=DIM),
                _pill("119× smaller gradients", color=GRAD, stroke=GRAD, size=19),
            ).arrange(RIGHT, buff=0.22).move_to([0, 0.85, 0])

            _wait(b, "Last episode")
            self.play(FadeIn(recap_pills, shift=UP * 0.10), run_time=0.75)

            # 4-episode roadmap row (Ep 1 done, Ep 2 TODAY)
            def ep_card(num: str, name: str, sub: str, state: str = "future"):
                col = ACT if state == "today" else (DIM if state == "done" else GRID)
                bg = RoundedRectangle(
                    width=2.95, height=2.25, corner_radius=0.15,
                    fill_color=PANEL_2 if state == "today" else PANEL, fill_opacity=1.0,
                    stroke_color=col, stroke_width=2.6 if state == "today" else 1.5,
                )
                n_t = mono(num, size=15, color=ACT if state == "today" else MUTED)
                h_t = txt(name, size=20, color=INK if state == "today" else DIM, weight=SEMIBOLD)
                s_t = txt(sub, size=15, color=DIM if state == "today" else MUTED, line_spacing=1.0)
                inner = VGroup(n_t, h_t, s_t).arrange(DOWN, buff=0.15).move_to(bg)
                grp = VGroup(bg, inner)
                if state != "today":
                    grp.set_opacity(0.45)
                return grp

            cards = VGroup(
                ep_card("EP 1 ✓", "Activations", "saturation &\nvanishing grads", state="done"),
                ep_card("EPISODE 2", "Initialization", "why sums explode,\nKaiming init", state="today"),
                ep_card("EPISODE 3", "BatchNorm", "building it by hand\nfrom scratch"),
                ep_card("EPISODE 4", "In Practice", "running stats, eval,\nLayerNorm teaser"),
            ).arrange(RIGHT, buff=0.28).move_to([0, -1.35, 0])
            today_pill = _pill("TODAY", color=ACT, stroke=ACT, size=14).next_to(cards[1], UP, buff=0.14)

            _wait(b, "initialization")
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in cards], lag_ratio=0.10),
                      FadeIn(today_pill), run_time=0.9)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e01 · Taking the forward line apart: (32, 30) @ (30, 100) + (100,)
        # =====================================================================
        with self.beat("e01") as b:
            badge = _section_badge("01", "Dissecting the matrix multiply")
            cb_line = code_block("hpreact = emb.view(32, 30) @ W1 + b1", size=24, max_width=10.5).move_to([0, 2.35, 0])
            self.play(FadeIn(badge), FadeIn(cb_line, shift=UP * 0.1), run_time=0.7)

            # Visual matrix shapes: (32, 30) @ (30, 100) + (100,) = (32, 100)
            m_x = Rectangle(width=1.7, height=1.8, fill_color=ACT, fill_opacity=0.18, stroke_color=ACT, stroke_width=2.2)
            m_x_t = VGroup(mono("emb.view", size=16, color=INK), mono("(32, 30)", size=18, color=ACT)).arrange(DOWN, buff=0.08).move_to(m_x)
            g_x = VGroup(m_x, m_x_t)

            at_s = mono("@", size=30, color=DIM)

            m_w = Rectangle(width=2.7, height=1.8, fill_color=WEIGHT, fill_opacity=0.16, stroke_color=WEIGHT, stroke_width=2.2)
            m_w_t = VGroup(mono("W1", size=18, color=INK), mono("(30, 100)", size=18, color=WEIGHT)).arrange(DOWN, buff=0.08).move_to(m_w)
            g_w = VGroup(m_w, m_w_t)

            plus_s = mono("+", size=28, color=DIM)

            m_b = Rectangle(width=2.2, height=0.45, fill_color=WEIGHT, fill_opacity=0.22, stroke_color=WEIGHT, stroke_width=2.0)
            m_b_t = mono("b1 (100,)", size=15, color=INK).move_to(m_b)
            g_b = VGroup(m_b, m_b_t)

            eq_s = mono("=", size=28, color=DIM)

            m_o = Rectangle(width=2.3, height=1.8, fill_color=PANEL_2, fill_opacity=1.0, stroke_color=INK, stroke_width=2.2)
            m_o_t = VGroup(mono("hpreact", size=17, color=INK), mono("(32, 100)", size=18, color=ACT)).arrange(DOWN, buff=0.08).move_to(m_o)
            g_o = VGroup(m_o, m_o_t)

            row = VGroup(g_x, at_s, g_w, plus_s, g_b, eq_s, g_o).arrange(RIGHT, buff=0.22).move_to([0, 0.25, 0])

            _wait(b, "shapes")
            self.play(FadeIn(row, shift=UP * 0.12), run_time=0.8)

            _wait(b, "columns")
            col0 = Rectangle(width=0.24, height=1.72, fill_color=ACT, fill_opacity=0.45, stroke_color=ACT, stroke_width=2.2)
            col0.move_to(m_w.get_left() + RIGHT * 0.22)
            col_note = _pill("1 column = 1 neuron (30 weights)  →  100 neurons total", color=ACT, stroke=ACT, size=18)
            col_note.next_to(row, DOWN, buff=0.35)
            self.play(FadeIn(col0), FadeIn(col_note, shift=UP * 0.08), run_time=0.65)

            _wait(b, "flip the order")
            err_code = code_block("emb.view(-1, emb.shape[0]) @ W1   # (30, 32) @ (30, 100)", size=18, max_width=10.0)
            err_msg = _pill(DATA["wrong_view_err"], color=DANGER, stroke=DANGER, size=16)
            err_grp = VGroup(err_code, err_msg).arrange(DOWN, buff=0.14).move_to([0, -2.45, 0])
            self.play(FadeOut(col_note), FadeIn(err_code, shift=UP * 0.08), run_time=0.55)

            _wait(b, "real error")
            self.play(FadeIn(err_msg, shift=UP * 0.08), run_time=0.55)

            _wait(b, "plus b1")
            b_hi = SurroundingRectangle(g_b, color=ACT, buff=0.08, corner_radius=0.08, stroke_width=2.5)
            self.play(FadeOut(err_grp), Create(b_hi), run_time=0.55)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e02 · Quick refresher: Mean, Variance, Std & Standard Gaussian
        # =====================================================================
        with self.beat("e02") as b:
            badge = _section_badge("02", "Quick refresher: spread & the Gaussian")
            self.play(FadeIn(badge), run_time=0.4)

            # Part A: 3 dots (-2, 0, +2) on a number line
            nl = NumberLine(x_range=[-3.5, 3.5, 1], length=8.4, color=AXIS, stroke_width=2.5).move_to([0, 0.85, 0])
            nl_ticks = VGroup(*[mono(str(v), size=18, color=DIM).next_to(nl.n2p(v), DOWN, buff=0.20) for v in (-3, -2, -1, 0, 1, 2, 3)])
            pts = VGroup(*[Dot(nl.n2p(v), radius=0.15, color=ACT, stroke_color=INK, stroke_width=1.8) for v in (-2, 0, 2)])

            mean_line = DashedLine(nl.n2p(0) + UP * 1.1, nl.n2p(0) + DOWN * 0.5, color=STAT, stroke_width=2.6)
            mean_lbl = _pill("mean = 0  (center)", color=STAT, stroke=STAT, size=18).next_to(mean_line, UP, buff=0.12)

            d_left = DoubleArrow(nl.n2p(-2) + UP * 0.45, nl.n2p(0) + UP * 0.45, buff=0.04, color=GRAD, stroke_width=2.8)
            d_right = DoubleArrow(nl.n2p(0) + UP * 0.45, nl.n2p(2) + UP * 0.45, buff=0.04, color=GRAD, stroke_width=2.8)
            var_pill = _pill("variance = avg(distance²) = (4 + 0 + 4) / 3 ≈ 2.67", color=GRAD, stroke=GRAD, size=18).move_to([0, -0.70, 0])
            std_pill = _pill("std = √variance ≈ 1.63   (typical distance from center)", color=ACT, stroke=ACT, size=19).next_to(var_pill, DOWN, buff=0.24)

            _wait(b, "number line")
            self.play(Create(nl), FadeIn(nl_ticks), LaggedStart(*[FadeIn(p, scale=1.3) for p in pts], lag_ratio=0.12), run_time=0.8)

            _wait(b, "center")
            self.play(Create(mean_line), FadeIn(mean_lbl), run_time=0.6)

            _wait(b, "variance")
            self.play(GrowFromCenter(d_left), GrowFromCenter(d_right), FadeIn(var_pill, shift=UP * 0.08), run_time=0.7)

            _wait(b, "standard deviation")
            self.play(FadeIn(std_pill, shift=UP * 0.08), run_time=0.6)

            # Part B: Standard Gaussian N(0, 1) with shaded ±2σ ≈ 95%
            _wait(b, "standard Gaussian")
            self.play(FadeOut(VGroup(nl, nl_ticks, pts, mean_line, mean_lbl, d_left, d_right, var_pill, std_pill)), run_time=0.45)

            g_ax = make_axes((-4, 4, 1), (0, 0.48, 0.2), width=9.4, height=3.8, x_labels=[-3, -2, -1, 0, 1, 2, 3])
            g_ax.move_to([0, -0.45, 0])
            gauss = lambda x: float(np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi))
            g_curve = g_ax.plot(gauss, x_range=[-4, 4, 0.03], color=INK, stroke_width=4.0)
            g_area = g_ax.get_area(g_curve, x_range=[-2, 2], color=ACT, opacity=0.25)
            g_title = mono("torch.randn  ~  N(mean = 0, std = 1)", size=24, color=INK).next_to(g_ax, UP, buff=0.35)
            g_95 = _pill("~95% inside [-2σ, +2σ]  (not 100%!)", color=ACT, stroke=ACT, size=20).move_to(g_ax.c2p(0, 0.16))

            self.play(FadeIn(g_ax, g_title), Create(g_curve), run_time=0.8)

            _wait(b, "ninety-five percent")
            self.play(FadeIn(g_area), FadeIn(g_95, scale=1.08), run_time=0.7)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e03 · Intuition Scene: Random Walk & Why Variances Add (√n envelope!)
        # =====================================================================
        with self.beat("e03") as b:
            badge = _section_badge("03", "Why adding random terms makes the spread grow")
            h1 = txt("Adding n independent terms  →  variances add!", size=32, color=INK, weight=SEMIBOLD)
            h1.to_edge(UP, buff=0.82)
            self.play(FadeIn(badge), FadeIn(h1, shift=UP * 0.1), run_time=0.65)

            rw_ax = make_axes((0, 30, 5), (-14, 14, 5), width=9.8, height=4.4, x_labels=[0, 5, 10, 15, 20, 25, 30])
            rw_ax.move_to([-0.3, -0.55, 0])
            x_cap = txt("number of terms added (n)", size=18, color=DIM).next_to(rw_ax, DOWN, buff=0.45)
            y_cap = txt("running sum", size=18, color=DIM).rotate(PI / 2).next_to(rw_ax, LEFT, buff=0.25)

            # 16 seeded random walks (sum of x_i * w_i)
            rng = np.random.default_rng(42)
            walks = VGroup()
            for _ in range(16):
                steps = rng.standard_normal(30) * rng.standard_normal(30)
                ys = np.concatenate([[0.0], np.cumsum(steps)])
                ys = np.clip(ys, -13.8, 13.8)
                pts = [rw_ax.c2p(i, float(ys[i])) for i in range(31)]
                path = VMobject(color=WEIGHT, stroke_width=1.8, stroke_opacity=0.52).set_points_as_corners(pts)
                walks.add(path)

            # Theoretical ±√n envelope + ±2√n envelope
            env_p1 = rw_ax.plot(lambda n: np.sqrt(max(n, 0)), x_range=[0, 30, 0.2], color=ACT, stroke_width=3.6)
            env_m1 = rw_ax.plot(lambda n: -np.sqrt(max(n, 0)), x_range=[0, 30, 0.2], color=ACT, stroke_width=3.6)
            env_p2 = DashedVMobject(rw_ax.plot(lambda n: 2 * np.sqrt(max(n, 0)), x_range=[0, 30, 0.2], color=DANGER, stroke_width=2.4), num_dashes=26)
            env_m2 = DashedVMobject(rw_ax.plot(lambda n: -2 * np.sqrt(max(n, 0)), x_range=[0, 30, 0.2], color=DANGER, stroke_width=2.4), num_dashes=26)

            lbl_1s = mono("+√n  (≈ 5.5)", size=18, color=ACT).next_to(rw_ax.c2p(30, np.sqrt(30)), RIGHT, buff=0.14)
            lbl_2s = mono("+2√n (≈ 11.0)", size=18, color=DANGER).next_to(rw_ax.c2p(30, 2 * np.sqrt(30)), RIGHT, buff=0.14)

            _wait(b, "random walk")
            self.play(FadeIn(rw_ax, x_cap, y_cap), run_time=0.6)
            self.play(LaggedStart(*[Create(w) for w in walks], lag_ratio=0.05), run_time=2.0)

            _wait(b, "variances add")
            eq_var = _pill("Var(sum of n) = n   ⇒   std = √n", color=ACT, stroke=ACT, size=22)
            eq_var.move_to([-2.4, 1.35, 0])
            self.play(FadeIn(eq_var, scale=1.08), Create(env_p1), Create(env_m1), FadeIn(lbl_1s), run_time=1.0)

            _wait(b, "eleven and a half")
            self.play(Create(env_p2), Create(env_m2), FadeIn(lbl_2s), run_time=0.8)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e04 · PyTorch Experiment: Widening Histograms (n = 1, 4, 30, 100)
        # =====================================================================
        with self.beat("e04") as b:
            badge = _section_badge("04", "Testing √n in PyTorch (10,000 trials)")
            code_exp = (
                "for n in [1, 4, 30, 100]:\n"
                "    s = (torch.randn(10000, n) * torch.randn(10000, n)).sum(dim=1)\n"
                "    print(f'n={n:3d}  std={s.std():.2f}  (theory √n={n**0.5:.2f})')"
            )
            cb_e = code_block(code_exp, size=18, max_width=11.6).move_to([0, 2.25, 0])
            self.play(FadeIn(badge), FadeIn(cb_e, shift=UP * 0.08), run_time=0.7)

            # Left: live results table; Right: live widening histogram on [-15, +15]
            rows_grp = VGroup()
            for n_s in ("1", "4", "30", "100"):
                r = DATA["sum_exp"][n_s]
                row_t = mono(f"n={r['n']:3d}  std={r['emp_std']:4.2f}  (√n={r['theory_std']:4.2f})", size=19,
                             color=DANGER if r["n"] >= 30 else ACT)
                rows_grp.add(row_t)
            rows_grp.arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([-3.65, -0.85, 0])

            h_ax = make_axes((-15, 15, 5), (0, 0.52, 0.2), width=6.6, height=3.4, x_labels=[-15, -10, -5, 0, 5, 10, 15])
            h_ax.move_to([2.95, -0.95, 0])
            safe_l = DashedLine(h_ax.c2p(-2, 0), h_ax.c2p(-2, 0.50), color=DANGER, stroke_width=2.0, dash_length=0.08)
            safe_r = DashedLine(h_ax.c2p(2, 0), h_ax.c2p(2, 0.50), color=DANGER, stroke_width=2.0, dash_length=0.08)
            safe_lbl = mono("tanh safe ±2", size=15, color=DANGER).next_to(safe_r, UP, buff=0.08)

            edges = DATA["sum_hist_edges"]
            bars_1 = _build_hist_bars(DATA["sum_exp"]["1"]["hist_density"], edges, h_ax, 0.50, color=ACT, danger_abs=2.0)
            bars_4 = _build_hist_bars(DATA["sum_exp"]["4"]["hist_density"], edges, h_ax, 0.50, color=ACT, danger_abs=2.0)
            bars_30 = _build_hist_bars(DATA["sum_exp"]["30"]["hist_density"], edges, h_ax, 0.50, color=ACT, danger_abs=2.0)
            bars_100 = _build_hist_bars(DATA["sum_exp"]["100"]["hist_density"], edges, h_ax, 0.50, color=ACT, danger_abs=2.0)
            n_badge = _pill("n = 1  (std = 0.99)", color=ACT, stroke=ACT, size=18).next_to(h_ax, UP, buff=0.18).align_to(h_ax, LEFT)

            _wait(b, "Let's run it")
            self.play(FadeIn(h_ax, safe_l, safe_r, safe_lbl), FadeIn(bars_1), FadeIn(n_badge), FadeIn(rows_grp[0]), run_time=0.75)

            _wait(b, "For four")
            self.play(
                Transform(bars_1, bars_4),
                Transform(n_badge, _pill("n = 4  (std = 2.04)", color=ACT, stroke=ACT, size=18).move_to(n_badge)),
                FadeIn(rows_grp[1]),
                run_time=0.75,
            )

            _wait(b, "For thirty")
            self.play(
                Transform(bars_1, bars_30),
                Transform(n_badge, _pill("n = 30  (std = 5.39)", color=DANGER, stroke=DANGER, size=18).move_to(n_badge)),
                FadeIn(rows_grp[2]),
                run_time=0.8,
            )

            _wait(b, "one hundred")
            self.play(
                Transform(bars_1, bars_100),
                Transform(n_badge, _pill("n = 100  (std = 9.91)", color=DANGER, stroke=DANGER, size=18).move_to(n_badge)),
                FadeIn(rows_grp[3]),
                run_time=0.85,
            )

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e05 · The 1 / sqrt(fan_in) Fix & Real Before/After Drop
        # =====================================================================
        with self.beat("e05") as b:
            badge = _section_badge("05", "Scaling by 1 / √fan_in")
            self.play(FadeIn(badge), run_time=0.4)

            # Top visual: 30 fan-in wires -> 1 neuron
            neuron_c = Circle(radius=0.44, fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.6).move_to([-1.8, 1.55, 0])
            neuron_t = txt("Σ", size=30, color=INK, weight=SEMIBOLD).move_to(neuron_c)
            in_strip = VGroup(*[Dot(radius=0.055, color=ACT).move_to([-5.6, 2.75 - i * 0.16, 0]) for i in range(16)])
            fan_wires = VGroup(*[Line(d.get_center(), neuron_c.get_left(), color=WEIGHT, stroke_width=1.1, stroke_opacity=0.6) for d in in_strip])
            fan_lbl = _pill("fan_in = 30 inputs fanning into 1 neuron", color=ACT, stroke=ACT, size=18).move_to([2.4, 1.55, 0])

            _wait(b, "fan")
            self.play(FadeIn(in_strip), Create(fan_wires), FadeIn(neuron_c, neuron_t), FadeIn(fan_lbl), run_time=0.85)

            # Code fix
            fix_code = code_block("W1 = torch.randn((30, 100), generator=g) / (30 ** 0.5)", size=22, max_width=11.4).move_to([0, -0.25, 0])
            _wait(b, "divide every weight")
            self.play(FadeIn(fix_code, shift=UP * 0.1), run_time=0.7)

            # Real Before vs After cards
            def stat_card(hdr_s: str, std_s: str, sat_s: str, col):
                bg = RoundedRectangle(width=5.4, height=1.85, corner_radius=0.15,
                                      fill_color=PANEL, fill_opacity=1.0, stroke_color=col, stroke_width=2.2)
                inner = VGroup(
                    txt(hdr_s, size=20, color=col, weight=SEMIBOLD),
                    mono(std_s, size=22, color=INK),
                    mono(sat_s, size=21, color=col),
                ).arrange(DOWN, buff=0.14).move_to(bg)
                return VGroup(bg, inner)

            c_before = stat_card("Before  (raw randn)", f"hpreact std = {DATA['raw_preact_std']}",
                                 f"saturated: {DATA['raw_sat_count']}/3200 ({DATA['raw_sat_pct']}%)", DANGER)
            c_after = stat_card("After  (W1 / √30)", f"hpreact std = {DATA['sqrt_preact_std']}",
                                f"saturated: {DATA['sqrt_sat_count']}/3200 ({DATA['sqrt_sat_pct']}%)", ACT)
            arr_ba = Arrow(ORIGIN, RIGHT * 1.1, color=ACT, stroke_width=3.5)
            ba_row = VGroup(c_before, arr_ba, c_after).arrange(RIGHT, buff=0.30).move_to([0, -2.35, 0])

            _wait(b, "numbers drop")
            self.play(FadeIn(c_before, shift=UP * 0.1), GrowArrow(arr_ba), FadeIn(c_after, shift=UP * 0.1), run_time=0.85)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e06 · Stacking 5 Layers at gain = 1.0 (watching tanh squeeze!)
        # =====================================================================
        with self.beat("e06") as b:
            badge = _section_badge("06", "5-layer tanh stack at 1 / √fan_in (gain = 1.0)")
            h1 = txt("Why 1 / √fan_in alone isn't enough in deep networks", size=30, color=INK, weight=SEMIBOLD).to_edge(UP, buff=0.80)
            self.play(FadeIn(badge), FadeIn(h1, shift=UP * 0.08), run_time=0.65)

            # Build 5 side-by-side real histograms from DATA["stack"]["1.0"]
            act_edges = DATA["act_hist_edges"]
            panels = VGroup()
            panel_axes = []
            panel_bars = []
            panel_stds = []
            panel_sats = []
            xs_centers = [-5.1, -2.55, 0.0, 2.55, 5.1]

            for li in range(5):
                lay = DATA["stack"]["1.0"][li]
                ax = make_axes((-1.0, 1.0, 1.0), (0, 3.2, 1.0), width=2.15, height=2.40, x_labels=[-1, 0, 1])
                ax.move_to([xs_centers[li], -0.45, 0])
                lbl = mono(f"Layer {li + 1}", size=19, color=INK).next_to(ax, UP, buff=0.18)
                bars = _build_hist_bars(lay["hist_density"], act_edges, ax, 3.2, color=ACT, danger_abs=0.97)
                s_txt = mono(f"std {lay['std']:.2f}", size=18, color=ACT if lay["std"] > 0.45 else DIM).next_to(ax, DOWN, buff=0.40)
                sat_txt = mono(f"sat {lay['sat_pct']:.1f}%", size=16, color=DANGER if lay["sat_pct"] >= 20 else DIM).next_to(s_txt, DOWN, buff=0.08)
                panel_axes.append(ax); panel_bars.append(bars); panel_stds.append(s_txt); panel_sats.append(sat_txt)
                panels.add(VGroup(ax, lbl, bars, s_txt, sat_txt))

            _wait(b, "layer one through layer five")
            self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.14) for p in panels], lag_ratio=0.12), run_time=1.3)

            _wait(b, "shrinking")
            shrink_arr = Arrow([-5.1, -3.12, 0], [5.1, -3.12, 0], color=GRAD, stroke_width=3.2)
            shrink_lbl = txt("tanh squeezes the tails inward at every layer  (0.63 → 0.33)", size=20, color=GRAD, weight=MEDIUM)
            shrink_lbl.next_to(shrink_arr, DOWN, buff=0.10)
            self.play(GrowArrow(shrink_arr), FadeIn(shrink_lbl), run_time=0.8)

            # Keep panels on screen into e07! Fade only header & shrink note
            self.wait(max(0.1, b.remaining - 0.55))
            self.play(FadeOut(badge, h1, shrink_arr, shrink_lbl), run_time=0.45)

        # =====================================================================
        # e07 · Live Gain Sweep: 0.5 -> 1.0 -> 5/3 -> 3.0 across all 5 layers!
        # =====================================================================
        with self.beat("e07") as b:
            badge = _section_badge("07", "Sweeping the gain across 5 layers")
            dial = GainDial(1.0, vmin=0.0, vmax=3.0, radius=0.56).to_edge(UP, buff=0.22).to_edge(RIGHT, buff=0.55)
            gain_pill = _pill("gain = 1.0   (shrinking)", color=DIM, stroke=GRID, size=22).move_to([-0.4, 2.35, 0])
            self.play(FadeIn(badge), FadeIn(dial), FadeIn(gain_pill), run_time=0.65)

            def morph_to_gain(g_key: str, g_val: float, pill_text: str, pill_col):
                anims = [dial.animate_to(g_val)]
                new_p = _pill(pill_text, color=pill_col, stroke=pill_col, size=22).move_to(gain_pill)
                anims.append(Transform(gain_pill, new_p))
                for li in range(5):
                    lay = DATA["stack"][g_key][li]
                    ymax = 6.0 if g_key == "0.5" else 3.2
                    nb = _build_hist_bars(lay["hist_density"], act_edges, panel_axes[li], ymax,
                                          color=ACT if g_key != "0.5" else MUTED, danger_abs=0.97)
                    ns = mono(f"std {lay['std']:.2f}", size=18,
                              color=ACT if g_key == "5/3" else (DANGER if g_key == "3.0" else DIM)).move_to(panel_stds[li])
                    nsat = mono(f"sat {lay['sat_pct']:.1f}%", size=16,
                                color=DANGER if lay["sat_pct"] >= 20 else DIM).move_to(panel_sats[li])
                    anims.extend([Transform(panel_bars[li], nb), Transform(panel_stds[li], ns), Transform(panel_sats[li], nsat)])
                self.play(*anims, run_time=1.0)

            _wait(b, "zero point five")
            morph_to_gain("0.5", 0.5, "gain = 0.5   (collapses to zero!)", MUTED)

            _wait(b, "gain one")
            morph_to_gain("1.0", 1.0, "gain = 1.0   (slowly shrinks)", DIM)

            _wait(b, "five thirds")
            morph_to_gain("5/3", 5 / 3, "gain = 5/3 ≈ 1.67   (Goldilocks! steady ~0.66)", ACT)

            _wait(b, "gain three")
            morph_to_gain("3.0", 3.0, "gain = 3.0   (saturated red horns > 40%!)", DANGER)

            _wait(b, "Goldilocks")
            morph_to_gain("5/3", 5 / 3, "gain = 5/3   (the Goldilocks sweet spot)", ACT)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e08 · Kaiming Initialization: The Rule, PyTorch Check & Origin Story
        # =====================================================================
        with self.beat("e08") as b:
            badge = _section_badge("08", "Kaiming initialization")
            self.play(FadeIn(badge), run_time=0.4)

            eq = math(r"\mathrm{std}(W) = \frac{\mathrm{gain}}{\sqrt{\mathrm{fan\_in}}}", font_size=62, color=INK)
            eq.move_to([0, 1.75, 0])
            self.play(FadeIn(eq, scale=0.95), run_time=0.85)

            job1 = _pill("÷ √fan_in  →  undoes summing inputs", color=WEIGHT, stroke=WEIGHT, size=20)
            job2 = _pill("× gain     →  undoes tanh's squeeze", color=ACT, stroke=ACT, size=20)
            jobs = VGroup(job1, job2).arrange(RIGHT, buff=0.55).move_to([0, 0.20, 0])

            _wait(b, "Divide by")
            self.play(FadeIn(job1, shift=UP * 0.1), run_time=0.6)
            _wait(b, "multiply by the gain")
            self.play(FadeIn(job2, shift=UP * 0.1), run_time=0.6)

            _wait(b, "calculate gain")
            pt_code = code_block("torch.nn.init.calculate_gain('tanh')   # -> 1.6667  (5/3)", size=21, max_width=10.8)
            pt_code.move_to([0, -1.05, 0])
            self.play(FadeIn(pt_code, shift=UP * 0.1), run_time=0.65)

            _wait(b, "famous name")
            cite = VGroup(
                RoundedRectangle(width=11.4, height=1.55, corner_radius=0.15,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=1.8),
                VGroup(
                    txt("Kaiming Initialization  (He et al., ICCV 2015 — Microsoft Research)", size=21, color=ACT, weight=SEMIBOLD),
                    txt("“Delving Deep into Rectifiers” (ReLU gain = √2)  ·  building on LeCun et al. (1998) & Glorot & Bengio (2010)", size=16, color=DIM),
                ).arrange(DOWN, buff=0.14),
            )
            cite[1].move_to(cite[0])
            cite.move_to([0, -2.65, 0])
            self.play(FadeIn(cite, shift=UP * 0.14), run_time=0.75)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e09 · Recap, Pause & Try, and Episode 3 Cliffhanger (BatchNorm!)
        # =====================================================================
        with self.beat("e09") as b:
            h1 = txt("Episode 2 recap: taming step zero", size=36, color=INK, weight=SEMIBOLD).to_edge(UP, buff=0.68)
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

            c1 = rcard("1. VARIANCES ADD", "Divide by √fan_in", "undoes the √n growth\nwhen summing inputs", WEIGHT)
            c2 = rcard("2. TANH SQUEEZES", "Multiply by gain", "5/3 keeps all 5 layers\nsteady around std 0.66", ACT)
            c3 = rcard("3. KAIMING INIT", "std = gain / √fan_in", "balanced activations\nright at step zero", GRAD)
            cards = VGroup(c1, c2, c3).arrange(RIGHT, buff=0.55).move_to([0, 0.85, 0])
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cards], lag_ratio=0.15), run_time=0.9)

            _wait(b, "Pause and try")
            try_card = _pill("Pause & try: predict std of a sum of 400 random products, then check in PyTorch!",
                             color=STAT, stroke=STAT, size=18).move_to([0, -0.85, 0])
            self.play(FadeIn(try_card, shift=UP * 0.08), run_time=0.6)

            _wait(b, "step zero")
            next_card = VGroup(
                RoundedRectangle(width=12.4, height=1.55, corner_radius=0.16,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.4),
                VGroup(
                    txt("NEXT · EPISODE 3", size=17, color=ACT, weight=BOLD),
                    txt("Init only fixes step zero. Let's build Batch Normalization from scratch.", size=22, color=INK, weight=SEMIBOLD),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.12),
            )
            next_card[1].move_to(next_card[0])
            next_card.move_to([0, -2.45, 0])
            self.play(FadeIn(next_card, shift=UP * 0.16), run_time=0.8)

            self.wait(max(0.1, b.remaining - 0.85))
            self.fade_all(run_time=0.8)
