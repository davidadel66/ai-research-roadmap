"""Full Episode 1 (YouTube standalone): Activations, Saturation & Why Neurons Stop Learning (~12 min).

Karpathy-style top-down structure (zero prior prerequisites assumed):
  e00  Hello & high-level 4-episode roadmap
  e01  The task & Names dataset (32,033 names, 3-char context window -> 228,146 examples)
  e02  Exact network shape (X [32,3] -> C (27,10) -> [32,30] -> W1 (30,100)+b1 -> tanh -> W2 (100,27) -> [32,27])
  e03  Live PyTorch notebook: step zero forward pass
  e04  The surprise inside h[0, :8] (7 of 8 pinned at ±1.0)
  e05  Zooming into one 3-input toy neuron (weighted sum + bias -> tanh)
  e06  Saturation intuition: volume dial hitting hard 1.0 ceiling -> TanhPlot
  e07  Checking hpreact[0, :8] -> dropping all 8 real sums onto TanhPlot
  e08  Why saturation kills learning: blindfolded hiker -> tanh + slope (1 - tanh^2)
  e09  PyTorch proof: 10x weights -> 119x gradient collapse & vanishing gradients
  e10  Whole layer: real 32 x 100 saturation map (71.1% stuck, neuron 96 = 31/32)
  e11  Visual chain reaction recap & Episode 2 bridge (Kaiming initialization)

Render (from batchnorm-video/):
    uv run manim render -qh --fps 30 --disable_caching --media_dir media/ep01_full series/ep01/ep01_scene.py Ep01Full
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
from series.notebook_ui import NotebookStage

DATA = json.loads((VD / "series" / "ep01" / "ep01_data.json").read_text())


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


class Ep01Full(NarratedScene):
    chapter = "ep01_full"
    beat_gap = 0.20

    def construct(self):
        # =====================================================================
        # e00 · Hello & high-level 4-episode roadmap
        # =====================================================================
        with self.beat("e00") as b:
            series_tag = txt("INSIDE NEURAL NETWORKS  ·  FROM SCRATCH", size=17, color=ACT, weight=SEMIBOLD)
            title = txt("Activations, Gradients & BatchNorm", size=44, color=INK, weight=SEMIBOLD)
            hdr = VGroup(series_tag, title).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            hdr.to_edge(UP, buff=0.62).to_edge(LEFT, buff=0.75)
            self.play(FadeIn(hdr, shift=UP * 0.14), run_time=0.8)

            # Black-box -> Glass-box visual teaser while explaining the series
            bb_box = RoundedRectangle(
                width=4.6, height=1.7, corner_radius=0.16,
                fill_color=PANEL, fill_opacity=1.0, stroke_color=GRID, stroke_width=2.0,
            ).move_to([0, 0.25, 0])
            bb_txt = txt("Neural Network (black box?)", size=24, color=DIM, weight=MEDIUM).move_to(bb_box)
            bb_grp = VGroup(bb_box, bb_txt)

            _wait(b, "black box")
            self.play(FadeIn(bb_grp, scale=0.94), run_time=0.65)

            _wait(b, "quietly break")
            warn_pill = _pill("71% of neurons stuck before step 1!", color=DANGER, stroke=DANGER, size=20)
            warn_pill.next_to(bb_box, DOWN, buff=0.30)
            self.play(
                bb_box.animate.set_stroke(DANGER, width=2.4),
                FadeIn(warn_pill, shift=UP * 0.10),
                run_time=0.65,
            )

            # 4-episode roadmap row
            _wait(b, "four episodes")
            self.play(FadeOut(bb_grp, warn_pill), run_time=0.45)

            def ep_card(num: str, name: str, sub: str, active: bool = False):
                col = ACT if active else GRID
                bg = RoundedRectangle(
                    width=2.95, height=2.55, corner_radius=0.15,
                    fill_color=PANEL_2 if active else PANEL, fill_opacity=1.0,
                    stroke_color=col, stroke_width=2.6 if active else 1.6,
                )
                n_t = mono(num, size=16, color=ACT if active else MUTED)
                h_t = txt(name, size=21, color=INK if active else DIM, weight=SEMIBOLD)
                s_t = txt(sub, size=15, color=DIM if active else MUTED, line_spacing=1.0)
                inner = VGroup(n_t, h_t, s_t).arrange(DOWN, buff=0.18).move_to(bg)
                return VGroup(bg, inner)

            cards = VGroup(
                ep_card("EPISODE 1", "Activations", "tanh, saturation,\nvanishing gradients", active=True),
                ep_card("EPISODE 2", "Initialization", "why sums explode,\nKaiming init"),
                ep_card("EPISODE 3", "BatchNorm", "building it by hand\nfrom scratch"),
                ep_card("EPISODE 4", "In Practice", "running stats, eval,\nLayerNorm teaser"),
            ).arrange(RIGHT, buff=0.28).move_to([0, -0.35, 0])

            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.16) for c in cards], lag_ratio=0.12), run_time=1.0)

            _wait(b, "episode one")
            today_pill = _pill("TODAY", color=ACT, stroke=ACT, size=15).next_to(cards[0], UP, buff=0.18)
            self.play(
                FadeIn(today_pill, shift=DOWN * 0.08),
                *[cards[i].animate.set_opacity(0.42) for i in (1, 2, 3)],
                run_time=0.65,
            )

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e01 · The task & Names dataset (32,033 names -> sliding 3-char window)
        # =====================================================================
        with self.beat("e01") as b:
            badge = _section_badge("01", "The task & dataset")
            h1 = txt("Character-level name generator", size=34, color=INK, weight=SEMIBOLD)
            h1.to_edge(UP, buff=0.82)
            self.play(FadeIn(badge), FadeIn(h1, shift=UP * 0.1), run_time=0.65)

            file_bg = RoundedRectangle(
                width=4.0, height=4.7, corner_radius=0.16,
                fill_color=PANEL, fill_opacity=1.0, stroke_color=GRID, stroke_width=1.6,
            ).move_to([-4.2, -0.55, 0])
            file_hdr = mono("names.txt", size=20, color=ACT).next_to(file_bg.get_top(), DOWN, buff=0.22).align_to(file_bg.get_left() + RIGHT * 0.25, LEFT)
            file_cnt = _pill("32,033 names", color=DIM, size=14).next_to(file_bg.get_top(), DOWN, buff=0.18).align_to(file_bg.get_right() + LEFT * 0.20, RIGHT)
            names_list = VGroup(*[
                mono(nm, size=22, color=INK if i == 0 else DIM)
                for i, nm in enumerate(DATA["sample_names"][:8])
            ]).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
            names_list.next_to(file_hdr, DOWN, buff=0.32).align_to(file_hdr, LEFT)
            ellipsis = mono("⋮", size=22, color=MUTED).next_to(names_list, DOWN, buff=0.14).align_to(file_hdr, LEFT)
            file_card = VGroup(file_bg, file_hdr, file_cnt, names_list, ellipsis)

            _wait(b, "thirty-two thousand")
            self.play(FadeIn(file_card, shift=RIGHT * 0.2), run_time=0.8)

            chars = [".", ".", ".", "e", "m", "m", "a", "."]
            char_boxes = VGroup()
            for ch in chars:
                sq = RoundedRectangle(
                    width=0.74, height=0.82, corner_radius=0.10,
                    fill_color=PANEL_2, fill_opacity=1.0, stroke_color=GRID, stroke_width=1.6,
                )
                ct = mono(ch, size=30, color=MUTED if ch == "." else INK).move_to(sq)
                char_boxes.add(VGroup(sq, ct))
            char_boxes.arrange(RIGHT, buff=0.10).move_to([2.45, 0.95, 0])
            dot_note = txt("'.' = start / stop token", size=17, color=DIM).next_to(char_boxes, UP, buff=0.20)

            win_box = SurroundingRectangle(VGroup(*char_boxes[:3]), color=ACT, buff=0.07, stroke_width=3.0, corner_radius=0.10)
            tgt_box = SurroundingRectangle(char_boxes[3], color=GRAD, buff=0.07, stroke_width=3.0, corner_radius=0.10)
            win_lbl = txt("context (3)", size=16, color=ACT).next_to(win_box, DOWN, buff=0.12)
            tgt_lbl = txt("target", size=16, color=GRAD).next_to(tgt_box, DOWN, buff=0.12)

            _wait(b, "context window")
            self.play(
                names_list[0].animate.set_color(ACT),
                FadeIn(char_boxes, shift=UP * 0.1), FadeIn(dot_note),
                run_time=0.75,
            )

            puzzles = [("...", "e"), ("..e", "m"), (".em", "m"), ("emm", "a"), ("mma", ".")]
            puz_rows = VGroup()
            for inp, out in puzzles:
                puz_rows.add(VGroup(
                    mono(f"'{inp}'", size=22, color=ACT),
                    txt("→", size=22, color=DIM),
                    mono(f"'{out}'", size=22, color=GRAD),
                ).arrange(RIGHT, buff=0.22))
            puz_rows.arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([1.25, -1.55, 0])

            def step_window(k: int, first: bool = False):
                nb_win = SurroundingRectangle(VGroup(*char_boxes[k:k + 3]), color=ACT, buff=0.07, stroke_width=3.0, corner_radius=0.10)
                nb_tgt = SurroundingRectangle(char_boxes[k + 3], color=GRAD, buff=0.07, stroke_width=3.0, corner_radius=0.10)
                if first:
                    self.play(Create(win_box), Create(tgt_box), FadeIn(win_lbl), FadeIn(tgt_lbl),
                              FadeIn(puz_rows[0], shift=UP * 0.08), run_time=0.6)
                else:
                    self.play(
                        Transform(win_box, nb_win), Transform(tgt_box, nb_tgt),
                        win_lbl.animate.next_to(nb_win, DOWN, buff=0.12),
                        tgt_lbl.animate.next_to(nb_tgt, DOWN, buff=0.12),
                        FadeIn(puz_rows[k], shift=UP * 0.08),
                        run_time=0.45,
                    )

            _wait(b, "predict e")
            step_window(0, first=True)
            _wait(b, "predict m", nth=1)
            step_window(1)
            _wait(b, "predict m", nth=2)
            step_window(2)
            _wait(b, "predict a")
            step_window(3)
            _wait(b, "predict dot")
            step_window(4)

            _wait(b, "two hundred")
            tot_card = VGroup(
                RoundedRectangle(width=3.5, height=1.25, corner_radius=0.14,
                                 fill_color=PANEL, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.0),
                VGroup(
                    mono("228,146", size=34, color=ACT),
                    txt("training examples", size=19, color=INK),
                ).arrange(DOWN, buff=0.10),
            )
            tot_card[1].move_to(tot_card[0])
            tot_card.move_to([4.55, -1.60, 0])
            self.play(FadeIn(tot_card, scale=0.92), run_time=0.6)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e02 · Exact network shape (tensor dimensions left -> right)
        # =====================================================================
        with self.beat("e02") as b:
            badge = _section_badge("02", "The exact network shape")
            h1 = txt("One-hidden-layer MLP  (no BatchNorm yet)", size=34, color=INK, weight=SEMIBOLD)
            h1.to_edge(UP, buff=0.82)
            self.play(FadeIn(badge), FadeIn(h1, shift=UP * 0.1), run_time=0.65)

            # 4 crisp architectural blocks with explicit tensor shape pills underneath/between!
            def stage_box(title_s: str, param_s: str, shape_s: str, col, w=2.25, h=2.55):
                bg = RoundedRectangle(width=w, height=h, corner_radius=0.15,
                                      fill_color=PANEL, fill_opacity=1.0, stroke_color=col, stroke_width=2.2)
                t1 = txt(title_s, size=20, color=INK, weight=SEMIBOLD)
                t2 = mono(param_s, size=17, color=col)
                t3 = mono(shape_s, size=16, color=DIM)
                body = VGroup(t1, t2, t3).arrange(DOWN, buff=0.22).move_to(bg)
                return VGroup(bg, body)

            # Block 1: Input X (32, 3)
            b_in = stage_box("Input X", "3 indices", "(32, 3)", INK, w=2.05, h=2.35).move_to([-5.50, -0.15, 0])
            # Block 2: Embedding C (27, 10) -> flatten (32, 30)
            b_emb = stage_box("Embed C", "C: (27, 10)", "(32, 3, 10)", WEIGHT, w=2.20, h=2.50).move_to([-2.70, -0.15, 0])
            # Block 3: Hidden Layer (W1, b1, tanh) — Hero!
            b_hid_bg = RoundedRectangle(
                width=3.20, height=3.10, corner_radius=0.16,
                fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=3.0,
            ).move_to([1.35, -0.15, 0])
            hid_inner = VGroup(
                txt("Hidden Layer", size=22, color=INK, weight=SEMIBOLD),
                mono("W1: (30, 100) + b1", size=17, color=WEIGHT),
                mono("hpreact: (32, 100)", size=16, color=DIM),
                VGroup(tanh_glyph(size=0.36, color=ACT, stroke=3.2), mono("tanh", size=18, color=ACT)).arrange(RIGHT, buff=0.14),
                mono("h: (32, 100)", size=17, color=ACT),
            ).arrange(DOWN, buff=0.16).move_to(b_hid_bg)
            b_hid = VGroup(b_hid_bg, hid_inner)
            hid_note = txt("100 neurons in parallel · each reads 30 inputs", size=17, color=ACT).next_to(b_hid, DOWN, buff=0.26)

            # Block 4: Output Layer -> 27 logits
            b_out = stage_box("Output Layer", "W2: (100, 27)", "logits: (32, 27)", GRAD, w=2.45, h=2.50).move_to([5.35, -0.15, 0])

            ar1 = Arrow(b_in.get_right(), b_emb.get_left(), buff=0.08, color=DIM, stroke_width=2.4)
            ar2 = Arrow(b_emb.get_right(), b_hid.get_left(), buff=0.08, color=ACT, stroke_width=2.6)
            flat_pill = VGroup(
                txt("flatten", size=15, color=DIM),
                mono("(32, 30)", size=16, color=ACT),
            ).arrange(DOWN, buff=0.06).next_to(ar2, UP, buff=0.16)
            ar3 = Arrow(b_hid.get_right(), b_out.get_left(), buff=0.08, color=DIM, stroke_width=2.4)

            _wait(b, "Input X")
            self.play(FadeIn(b_in, shift=RIGHT * 0.14), run_time=0.65)

            _wait(b, "embedding table")
            self.play(GrowArrow(ar1), FadeIn(b_emb, shift=RIGHT * 0.14), run_time=0.75)

            _wait(b, "flatten")
            self.play(GrowArrow(ar2), FadeIn(flat_pill, shift=UP * 0.08), run_time=0.65)

            _wait(b, "hidden layer")
            self.play(FadeIn(b_hid, scale=0.95), run_time=0.8)

            _wait(b, "one hundred neurons")
            self.play(FadeIn(hid_note, shift=UP * 0.08), run_time=0.55)

            _wait(b, "twenty-seven logits")
            self.play(GrowArrow(ar3), FadeIn(b_out, shift=RIGHT * 0.14), run_time=0.75)

            _wait(b, "inside this hidden layer")
            spot = SurroundingRectangle(b_hid_bg, color=ACT, buff=0.14, corner_radius=0.20, stroke_width=3.5)
            self.play(
                b_in.animate.set_opacity(0.30), ar1.animate.set_opacity(0.30),
                b_emb.animate.set_opacity(0.30), b_out.animate.set_opacity(0.30), ar3.animate.set_opacity(0.30),
                Create(spot),
                run_time=0.75,
            )

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e03 · Live PyTorch Notebook: step zero forward pass
        # =====================================================================
        nb = NotebookStage(self, filename="ep01_activations.ipynb")
        with self.beat("e03") as b:
            nb.show_chrome("Episode 1: our network at step zero", run_time=0.75)

            code1 = (
                "import torch\n"
                "from makemore_data import load_splits\n"
                "Xtr, Ytr, Xdev, Ydev, Xte, Yte = load_splits()  # 32,033 names"
            )
            c1 = nb.add_cell(code1, exec_num=1, paste=True, run_time=0.5)
            _wait(b, "thirty-two thousand")
            nb.run_cell(c1, reveal_time=0.35)

            code2 = (
                "g = torch.Generator().manual_seed(42)\n"
                "C  = torch.randn((27, 10), generator=g)   # embedding table\n"
                "W1 = torch.randn((30, 100), generator=g)  # hidden weights\n"
                "b1 = torch.randn(100, generator=g)        # hidden biases"
            )
            c2 = nb.add_cell(code2, exec_num=2, paste=False, run_time=0.35)
            _wait(b, "fixed random seed")
            nb.type_line(c2, 0, run_time=0.85)
            _wait(b, "C is")
            nb.type_line(c2, 1, run_time=0.95)
            _wait(b, "W1")
            nb.type_line(c2, 2, run_time=0.95)
            _wait(b, "b1")
            nb.type_line(c2, 3, run_time=0.75)
            nb.run_cell(c2, reveal_time=0.35)

            code3 = (
                "ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)\n"
                "emb = C[Xtr[ix]]                         # (32, 3, 10)\n"
                "hpreact = emb.view(32, 30) @ W1 + b1     # pre-activations\n"
                "h = torch.tanh(hpreact)                  # neuron outputs\n"
                "h.shape"
            )
            c3 = nb.add_cell(code3, exec_num=3, output="torch.Size([32, 100])", paste=False, run_time=0.35)
            _wait(b, "minibatch")
            nb.type_line(c3, 0, run_time=1.0)
            nb.type_line(c3, 1, run_time=0.85)
            _wait(b, "h pre act")
            nb.type_line(c3, 2, run_time=1.0)
            _wait(b, "tanh")
            nb.type_line(c3, 3, run_time=0.8)
            nb.type_line(c3, 4, run_time=0.35)
            _wait(b, "Let's run it")
            nb.run_cell(c3, reveal_time=0.45)

        # =====================================================================
        # e04 · The surprise inside h[0, :8] (7 of 8 pinned at ±1.0)
        # =====================================================================
        with self.beat("e04") as b:
            nb.dim_all_previous(run_time=0.35)
            out_h = "tensor([ 1.0000,  0.2235, -0.9834,  1.0000,  0.9841,  0.9999, -0.9998, -0.9999])"
            c4 = nb.add_cell("h[0, :8]", exec_num=4, output=out_h, paste=False, run_time=0.35)
            _wait(b, "zero colon eight")
            nb.type_line(c4, 0, run_time=0.6)

            _wait(b, "Let's see")
            nb.run_cell(c4, reveal_time=0.45)

            _wait(b, "One point zero")
            b_f = c4.char_slice_box(c4.out_text, "1.0000", color=DANGER, occurrence=1)
            nb.add_overlay(b_f, run_time=0.28)
            _wait(b, "Minus zero point")
            b_l = c4.char_slice_box(c4.out_text, "-0.9999", color=DANGER)
            nb.add_overlay(b_l, run_time=0.28)

            _wait(b, "Seven out of")
            ext_specs = [
                ("1.0000", 1), ("-0.9834", 1), ("1.0000", 2),
                ("0.9841", 1), ("0.9999", 1), ("-0.9998", 1), ("-0.9999", 1),
            ]
            ulines = VGroup(*[
                c4.char_slice_box(c4.out_text, s, color=DANGER, underline=True, occurrence=occ)
                for s, occ in ext_specs
            ]).set_z_index(5)
            self.play(FadeOut(b_f), FadeOut(b_l), run_time=0.2)
            nb.overlays.remove(b_f, b_l)
            nb.overlays.add(ulines)
            self.play(LaggedStart(*[Create(u) for u in ulines], lag_ratio=0.05), run_time=0.6)

            _wait(b, "zero point two two")
            b_mid = c4.char_slice_box(c4.out_text, "0.2235", color=ACT, fill_opacity=0.20)
            nb.add_overlay(b_mid, run_time=0.35)

            _wait(b, "goes past one")
            bounds_pill = _pill("all inside [-1, +1]", color=INK, size=16)
            bounds_pill.next_to(c4.output_group, DOWN, buff=0.22).align_to(c4.output_group, RIGHT)
            nb.add_overlay(bounds_pill, run_time=0.35)

            # Scroll up cleanly and show the 2 core questions
            _wait(b, "genuinely weird")
            if c4.output_group.get_bottom()[1] < 0.05:
                nb._shift_all(0.05 - c4.output_group.get_bottom()[1], run_time=0.5)

            q1 = VGroup(
                RoundedRectangle(width=9.2, height=0.68, corner_radius=0.12,
                                 fill_color=PANEL, fill_opacity=0.98, stroke_color=ACT, stroke_width=2.0),
                txt("1.  Why did random numbers slam against +1 and -1?", size=24, color=INK, weight=MEDIUM),
            )
            q1[1].next_to(q1[0].get_left(), RIGHT, buff=0.30)
            q2 = VGroup(
                RoundedRectangle(width=9.2, height=0.68, corner_radius=0.12,
                                 fill_color=PANEL, fill_opacity=0.98, stroke_color=GRID, stroke_width=1.6),
                txt("2.  Does that actually hurt us?  (Nothing crashed.)", size=24, color=INK, weight=MEDIUM),
            )
            q2[1].next_to(q2[0].get_left(), RIGHT, buff=0.30)
            qbox = VGroup(q1, q2).arrange(DOWN, buff=0.22).move_to([0.35, -1.95, 0]).set_z_index(6)

            self.play(FadeIn(q1, shift=UP * 0.12), run_time=0.45)
            _wait(b, "hurt us")
            self.play(FadeIn(q2, shift=UP * 0.12), run_time=0.45)
            _wait(b, "first question")
            self.play(q2.animate.set_opacity(0.32), q1[0].animate.set_fill(ACT, opacity=0.12), run_time=0.45)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e05 · Zooming into one toy neuron (3 inputs -> sum + bias -> tanh)
        # =====================================================================
        with self.beat("e05") as b:
            badge = _section_badge("03", "Inside a single neuron")
            toy_tag = _pill("toy example · 3 inputs", color=DIM).to_edge(UP, buff=0.35).to_edge(RIGHT, buff=0.55)
            self.play(FadeIn(badge), FadeIn(toy_tag), run_time=0.5)

            in_x, sum_x, tanh_x, out_x = -4.8, -1.2, 2.0, 4.7
            ys = [1.85, 0.0, -1.85]
            in_vals = ["1.0", "-2.0", "3.0"]
            w_vals = ["× 0.5", "× 0.25", "× 0.1"]
            p_vals = ["0.5", "-0.5", "0.3"]

            in_nodes = VGroup()
            for y, val in zip(ys, in_vals):
                c = Circle(radius=0.52, fill_color=PANEL, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.8).move_to([in_x, y, 0])
                t = mono(val, size=24, color=ACT).move_to(c)
                in_nodes.add(VGroup(c, t))
            x_lbl = txt("inputs (x)", size=20, color=ACT, weight=MEDIUM).next_to(in_nodes, UP, buff=0.28)

            sum_circ = Circle(radius=0.68, fill_color=PANEL, fill_opacity=1.0, stroke_color=INK, stroke_width=2.8).move_to([sum_x, 0, 0])
            sum_lbl = txt("Σ", size=44, color=INK, weight=SEMIBOLD).move_to(sum_circ)

            wires, w_lbls, p_lbls = VGroup(), VGroup(), VGroup()
            for i, (y, wv, pv) in enumerate(zip(ys, w_vals, p_vals)):
                p0 = np.array([in_x + 0.54, y, 0])
                p1 = sum_circ.get_left() + UP * (0.24 * (1 - i))
                ln = Line(p0, p1, color=WEIGHT, stroke_width=2.8)
                wires.add(ln)
                mid = ln.point_from_proportion(0.46)
                w_lbls.add(mono(wv, size=21, color=WEIGHT).move_to(mid + UP * 0.30))
                p_lbls.add(mono(pv, size=22, color=ACT).move_to(mid + UP * 0.30))

            bias_box = VGroup(
                RoundedRectangle(width=1.45, height=0.52, corner_radius=0.14,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=WEIGHT, stroke_width=2.0),
                mono("+ 0.2", size=22, color=WEIGHT),
            )
            bias_box[1].move_to(bias_box[0])
            bias_box.next_to(sum_circ, UP, buff=0.65)
            bias_arr = Arrow(bias_box.get_bottom(), sum_circ.get_top(), buff=0.06, color=WEIGHT, stroke_width=2.4)
            bias_lbl = txt("bias (b)", size=18, color=DIM).next_to(bias_box, UP, buff=0.12)
            bias_grp = VGroup(bias_box, bias_arr, bias_lbl)

            _wait(b, "three inputs")
            self.play(FadeIn(x_lbl), LaggedStart(*[FadeIn(n, scale=0.85) for n in in_nodes], lag_ratio=0.1), run_time=0.75)

            _wait(b, "weight")
            self.play(Create(wires), FadeIn(w_lbls), FadeIn(sum_circ), FadeIn(sum_lbl), run_time=0.8)

            _wait(b, "bias term")
            self.play(FadeIn(bias_grp, shift=DOWN * 0.15), run_time=0.65)

            _wait(b, "clean sum")
            new_sum = mono("0.5", size=30, color=ACT).move_to(sum_circ)
            s_sub = mono("sum = 0.5", size=20, color=ACT).next_to(sum_circ, DOWN, buff=0.30)
            self.play(
                FadeOut(w_lbls, shift=UP * 0.08), FadeIn(p_lbls, shift=UP * 0.08),
                sum_circ.animate.set_stroke(ACT, width=3.2).set_fill(ACT, opacity=0.14),
                Transform(sum_lbl, new_sum), FadeIn(s_sub),
                run_time=0.8,
            )

            _wait(b, "tanh")
            t_box = RoundedRectangle(
                width=1.55, height=1.35, corner_radius=0.16,
                fill_color=PANEL, fill_opacity=1.0, stroke_color=INK, stroke_width=2.6,
            ).move_to([tanh_x, 0, 0])
            t_glyph = tanh_glyph(size=0.72, color=INK, stroke=3.8).move_to(t_box)
            t_name = mono("tanh", size=24, color=INK).next_to(t_box, UP, buff=0.18)
            t_rng = mono("squashes to [-1, +1]", size=17, color=DIM).next_to(t_box, DOWN, buff=0.22)
            arr_st = Arrow(sum_circ.get_right(), t_box.get_left(), buff=0.08, color=ACT, stroke_width=2.8)
            self.play(GrowArrow(arr_st), FadeIn(t_box, t_glyph, t_name, t_rng, shift=RIGHT * 0.15), run_time=0.8)

            _wait(b, "zero point four six")
            out_pill = VGroup(
                RoundedRectangle(width=1.65, height=0.82, corner_radius=0.16,
                                 fill_color=ACT, fill_opacity=0.18, stroke_color=ACT, stroke_width=3.0),
                mono("0.4621", size=28, color=ACT),
            )
            out_pill[1].move_to(out_pill[0])
            out_pill.move_to([out_x, 0, 0])
            out_lbl = txt("neuron output", size=18, color=ACT).next_to(out_pill, UP, buff=0.20)
            arr_to = Arrow(t_box.get_right(), out_pill.get_left(), buff=0.08, color=ACT, stroke_width=2.8)
            self.play(GrowArrow(arr_to), FadeIn(out_pill, out_lbl, shift=RIGHT * 0.15), run_time=0.7)

            _wait(b, "entire neuron")
            formula = txt("weighted sum  +  bias  →  tanh", size=26, color=INK, weight=MEDIUM).to_edge(DOWN, buff=0.45)
            self.play(FadeIn(formula, shift=UP * 0.1), run_time=0.6)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e06 · Saturation intuition: volume dial hitting hard 1.0 ceiling -> TanhPlot
        # =====================================================================
        with self.beat("e06") as b:
            badge = _section_badge("04", "Why outputs pile up at ±1")
            self.play(FadeIn(badge), run_time=0.4)

            dial_c = np.array([-3.95, -0.20, 0])
            dial_r = 1.50
            dial_ring = Circle(radius=dial_r, fill_color=PANEL, fill_opacity=1.0, stroke_color=GRID, stroke_width=3.0).move_to(dial_c)
            dial_hub = Dot(dial_c, radius=0.13, color=INK)
            dial_title = txt("Input Sum (Volume Dial)", size=23, color=INK, weight=SEMIBOLD).next_to(dial_ring, UP, buff=0.60)

            def dial_angle(val: float) -> float:
                return np.deg2rad(140 - val * 44)

            ticks = VGroup()
            for v in range(0, 6):
                ang = dial_angle(v)
                u = np.array([np.cos(ang), np.sin(ang), 0])
                tline = Line(dial_c + u * (dial_r - 0.15), dial_c + u * (dial_r + 0.04), color=DIM, stroke_width=2.4)
                tlbl = mono(str(v), size=19, color=DANGER if v >= 3 else INK).move_to(dial_c + u * (dial_r + 0.32))
                ticks.add(tline, tlbl)

            dial_val = ValueTracker(1.0)
            needle = always_redraw(lambda: Line(
                dial_c,
                dial_c + np.array([np.cos(dial_angle(dial_val.get_value())), np.sin(dial_angle(dial_val.get_value())), 0]) * (dial_r - 0.25),
                color=ACT if dial_val.get_value() < 2.2 else DANGER, stroke_width=5.5,
            ))
            dial_readout = always_redraw(lambda: mono(
                f"sum = {dial_val.get_value():.1f}", size=24,
                color=ACT if dial_val.get_value() < 2.2 else DANGER,
            ).next_to(dial_ring, DOWN, buff=0.72))

            m_left, m_bot, m_w, m_h = 0.15, -1.95, 1.40, 3.55
            meter_frame = Rectangle(width=m_w, height=m_h, fill_color=PANEL, fill_opacity=1.0,
                                    stroke_color=GRID, stroke_width=2.2)
            meter_frame.move_to([m_left + m_w / 2, m_bot + m_h / 2, 0])
            meter_title = txt("Speaker Output (tanh)", size=23, color=INK, weight=SEMIBOLD).next_to(meter_frame, UP, buff=0.60)

            ceil_bar = DashedLine(
                [m_left - 0.45, m_bot + m_h, 0], [m_left + m_w + 0.85, m_bot + m_h, 0],
                color=DANGER, stroke_width=2.6, dash_length=0.12,
            )
            ceil_txt = mono("CEILING = 1.0", size=16, color=DANGER).next_to(ceil_bar, UP, buff=0.08).align_to(ceil_bar, RIGHT)

            meter_fill = always_redraw(lambda: Rectangle(
                width=m_w - 0.16,
                height=max(0.05, float(np.tanh(dial_val.get_value())) * (m_h - 0.10)),
                fill_color=ACT if dial_val.get_value() < 2.2 else DANGER,
                fill_opacity=0.82, stroke_width=0,
            ).move_to([m_left + m_w / 2, m_bot + 0.05, 0], aligned_edge=DOWN))

            meter_readout = always_redraw(lambda: mono(
                f"{np.tanh(dial_val.get_value()):.4f}", size=26,
                color=ACT if dial_val.get_value() < 2.2 else DANGER,
            ).next_to(meter_frame, DOWN, buff=0.52))

            speaker_grp = VGroup(dial_ring, ticks, dial_hub, dial_title, meter_frame, meter_title, ceil_bar, ceil_txt)

            _wait(b, "speaker")
            self.play(FadeIn(speaker_grp), FadeIn(needle, dial_readout, meter_fill, meter_readout), run_time=0.85)

            _wait(b, "from one to two")
            delta1 = _pill("1 → 2 :  +0.2024  (big jump!)", color=ACT, stroke=ACT, size=17)
            delta1.move_to([4.55, 0.45, 0])
            self.play(dial_val.animate.set_value(2.0), run_time=1.2)
            self.play(FadeIn(delta1, shift=UP * 0.1), run_time=0.45)

            _wait(b, "from four to five")
            self.play(dial_val.animate.set_value(4.0), run_time=0.8)
            self.play(dial_val.animate.set_value(5.0), run_time=1.1)

            _wait(b, "less than one thousandth")
            delta2 = _pill("4 → 5 :  +0.0006  (barely moves!)", color=DANGER, stroke=DANGER, size=17)
            delta2.next_to(delta1, DOWN, buff=0.35).align_to(delta1, LEFT)
            self.play(FadeIn(delta2, shift=UP * 0.1), run_time=0.5)

            _wait(b, "drawn as a curve")
            self.play(
                FadeOut(speaker_grp), FadeOut(needle), FadeOut(dial_readout),
                FadeOut(meter_fill), FadeOut(meter_readout), FadeOut(delta1), FadeOut(delta2),
                run_time=0.55,
            )

            rail = TanhPlot(x_max=6.0, width=9.6, height=4.4, show_zones=True, zone_label=False, show_grad=False)
            rail.move_to([0, -0.35, 0])
            rail.zones.set_opacity(0)
            rail.thresh_lines.set_opacity(0)

            dots5 = VGroup(*[Dot(rail.point_on_curve(x), radius=0.09, color=ACT) for x in (1.0, 2.0, 3.0, 4.0, 5.0)])
            lbl_steep = txt("steep & responsive", size=22, color=ACT, weight=MEDIUM).move_to(rail.c2p(0.0, 1.32))
            self.play(FadeIn(rail.ax, rail.guides, rail.curve, rail.curve_label), run_time=0.75)
            self.play(LaggedStart(*[FadeIn(d, scale=1.4) for d in dots5], lag_ratio=0.08), FadeIn(lbl_steep), run_time=0.7)

            _wait(b, "completely flat")
            self.play(
                FadeOut(lbl_steep),
                rail.zones.animate.set_opacity(0.26),
                rail.thresh_lines.animate.set_opacity(0.85),
                *[dots5[i].animate.set_color(DANGER) for i in (2, 3, 4)],
                run_time=0.75,
            )

            _wait(b, "saturated")
            sat_r = txt("SATURATED", size=24, color=DANGER, weight=BOLD).move_to(rail.c2p(4.05, 0.25))
            sat_l = txt("SATURATED", size=24, color=DANGER, weight=BOLD).move_to(rail.c2p(-4.05, -0.25))
            self.play(FadeIn(sat_r, scale=1.1), FadeIn(sat_l, scale=1.1), run_time=0.6)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e07 · Back to hpreact[0, :8] -> drop 8 real sums onto TanhPlot
        # =====================================================================
        with self.beat("e07") as b:
            badge = _section_badge("05", "Checking the raw sums in our real network")
            self.play(FadeIn(badge), run_time=0.4)

            nb2 = NotebookStage(self, filename="ep01_activations.ipynb")
            nb2.show_chrome("Back to our network: inspecting hpreact", run_time=0.55)
            out_pre = "tensor([11.5260,  0.2273, -2.3915,  6.0882,  2.4129,  5.0073, -4.7169, -4.8658])"
            c5 = nb2.add_cell("hpreact[0, :8]", exec_num=5, output=out_pre, paste=False, run_time=0.35)
            nb2.type_line(c5, 0, run_time=0.75)

            _wait(b, "Let's check")
            nb2.run_cell(c5, reveal_time=0.45)

            _wait(b, "Eleven")
            nb2.add_overlay(c5.char_slice_box(c5.out_text, "11.5260", color=DANGER), run_time=0.25)
            _wait(b, "Six")
            nb2.add_overlay(c5.char_slice_box(c5.out_text, "6.0882", color=DANGER), run_time=0.25)
            _wait(b, "Minus four")
            nb2.add_overlay(c5.char_slice_box(c5.out_text, "-4.8658", color=DANGER), run_time=0.25)
            _wait(b, "zero point two three")
            nb2.add_overlay(c5.char_slice_box(c5.out_text, "0.2273", color=ACT, fill_opacity=0.20), run_time=0.3)

            _wait(b, "Drop all eight")
            self.fade_all(run_time=0.45)

            badge2 = _section_badge("05", "Our 8 real neurons on the tanh curve")
            rail = TanhPlot(x_max=6.0, width=10.2, height=4.6, show_zones=True, zone_label=True, show_grad=False)
            rail.move_to([0, -0.35, 0])
            self.play(FadeIn(badge2), FadeIn(rail), run_time=0.65)

            xs8 = DATA["hpreact_row0_8"]
            dots8 = VGroup(*[
                Dot(rail.point_on_curve(x), radius=0.11,
                    color=DANGER if abs(x) > TANH_SAT_X else ACT,
                    stroke_color=INK, stroke_width=1.4)
                for x in xs8
            ])
            self.play(LaggedStart(*[FadeIn(d, shift=DOWN * 0.4, scale=1.3) for d in dots8], lag_ratio=0.10), run_time=1.2)

            _wait(b, "so huge")
            cl1 = _pill("11.5 →", color=DANGER, stroke=DANGER, size=16).next_to(rail.point_on_curve(6.0), UP + LEFT, buff=0.12)
            cl2 = _pill("6.1 →", color=DANGER, stroke=DANGER, size=16).next_to(cl1, DOWN, buff=0.10).align_to(cl1, RIGHT)
            ok_lbl = _pill("0.23 (healthy)", color=ACT, stroke=ACT, size=16).next_to(rail.point_on_curve(0.2273), DOWN + RIGHT, buff=0.20)
            self.play(FadeIn(cl1), FadeIn(cl2), FadeIn(ok_lbl), run_time=0.6)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e08 · Why saturation kills learning (blindfolded hiker + slope curve)
        # =====================================================================
        with self.beat("e08") as b:
            badge = _section_badge("06", "Why saturation kills learning")
            self.play(FadeIn(badge), run_time=0.4)

            left_card = RoundedRectangle(width=5.8, height=4.5, corner_radius=0.16,
                                         fill_color=PANEL, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.0).move_to([-3.25, -0.25, 0])
            right_card = RoundedRectangle(width=5.8, height=4.5, corner_radius=0.16,
                                          fill_color=PANEL, fill_opacity=1.0, stroke_color=DANGER, stroke_width=2.0).move_to([3.25, -0.25, 0])

            l_title = txt("Steep Hillside", size=26, color=ACT, weight=SEMIBOLD).next_to(left_card.get_top(), DOWN, buff=0.26)
            r_title = txt("Dead-Flat Plateau", size=26, color=DANGER, weight=SEMIBOLD).next_to(right_card.get_top(), DOWN, buff=0.26)

            l_ax = Axes(x_range=[0, 4], y_range=[0, 3], x_length=4.8, y_length=2.3,
                        axis_config={"stroke_opacity": 0}).move_to([-3.25, -0.35, 0])
            l_hill = l_ax.plot(lambda x: 2.6 * np.exp(-0.65 * x), color=INK, stroke_width=4.0)
            l_hiker_x = ValueTracker(0.7)
            l_hiker = always_redraw(lambda: Dot(
                l_ax.c2p(l_hiker_x.get_value(), 2.6 * np.exp(-0.65 * l_hiker_x.get_value()) + 0.14),
                radius=0.16, color=ACT, stroke_color=INK, stroke_width=2.0,
            ))
            l_arr = Arrow(l_ax.c2p(0.9, 1.45), l_ax.c2p(2.2, 0.55), color=GRAD, stroke_width=5.0)
            l_cap = txt("clear slope  →  fast learning", size=20, color=GRAD, weight=MEDIUM).next_to(left_card.get_bottom(), UP, buff=0.30)

            r_ax = Axes(x_range=[0, 4], y_range=[0, 3], x_length=4.8, y_length=2.3,
                        axis_config={"stroke_opacity": 0}).move_to([3.25, -0.35, 0])
            r_flat = r_ax.plot(lambda x: 1.5 + 0.015 * np.sin(x), color=INK, stroke_width=4.0)
            r_hiker = Dot(r_ax.c2p(2.0, 1.66), radius=0.16, color=DANGER, stroke_color=INK, stroke_width=2.0)
            r_q = txt("?  slope ≈ 0  ?", size=22, color=DANGER, weight=SEMIBOLD).next_to(r_hiker, UP, buff=0.25)
            r_cap = txt("zero feedback  →  stuck!", size=20, color=DANGER, weight=MEDIUM).next_to(right_card.get_bottom(), UP, buff=0.30)

            _wait(b, "blindfolded hiker")
            self.play(FadeIn(left_card, l_title, l_hill), run_time=0.65)
            self.play(FadeIn(l_hiker), GrowArrow(l_arr), FadeIn(l_cap), run_time=0.65)

            _wait(b, "steep hillside")
            self.play(l_hiker_x.animate.set_value(2.4), run_time=1.3)

            _wait(b, "plateau")
            self.play(FadeIn(right_card, r_title, r_flat, r_hiker), run_time=0.65)
            self.play(r_hiker.animate.shift(LEFT * 0.35), run_time=0.35)
            self.play(r_hiker.animate.shift(RIGHT * 0.70), run_time=0.45)
            self.play(r_hiker.animate.shift(LEFT * 0.35), FadeIn(r_q), FadeIn(r_cap), run_time=0.4)

            _wait(b, "derivative")
            self.play(FadeOut(VGroup(left_card, l_title, l_hill, l_hiker, l_arr, l_cap,
                                     right_card, r_title, r_flat, r_hiker, r_q, r_cap)), run_time=0.5)

            top_ax = make_axes((-6, 6, 2), (-1.15, 1.15, 1), width=9.6, height=2.3, x_labels=[])
            top_ax.move_to([0, 1.45, 0])
            top_curve = top_ax.plot(np.tanh, x_range=[-6, 6, 0.03], color=INK, stroke_width=4.0)
            top_lbl = math(r"\tanh(x)", font_size=26, color=INK).next_to(top_ax, LEFT, buff=0.25)

            bot_ax = make_axes((-6, 6, 2), (-0.05, 1.15, 0.5), width=9.6, height=2.3, x_labels=[-4, -2, 0, 2, 4])
            bot_ax.move_to([0, -1.55, 0])
            bot_curve = bot_ax.plot(lambda x: 1 - np.tanh(x) ** 2, x_range=[-6, 6, 0.03], color=GRAD, stroke_width=4.2)
            bot_lbl = math(r"\mathrm{slope} = 1-\tanh^2(x)", font_size=22, color=GRAD).next_to(bot_ax, UP, buff=0.14).align_to(bot_ax, LEFT)

            tail_zones = VGroup()
            for ax_i, ylo, yhi in ((top_ax, -1.15, 1.15), (bot_ax, 0.0, 1.15)):
                for sgn in (-1, 1):
                    x0, x1 = sorted([sgn * TANH_SAT_X, sgn * 6.0])
                    tail_zones.add(Polygon(
                        ax_i.c2p(x0, ylo), ax_i.c2p(x1, ylo), ax_i.c2p(x1, yhi), ax_i.c2p(x0, yhi),
                        stroke_width=0, fill_color=DANGER, fill_opacity=0.20,
                    ))

            probe_x = ValueTracker(0.0)
            probe_line = always_redraw(lambda: DashedLine(
                top_ax.c2p(probe_x.get_value(), 1.15),
                bot_ax.c2p(probe_x.get_value(), 0.0),
                color=ACT if abs(probe_x.get_value()) < TANH_SAT_X else DANGER, stroke_width=2.2,
            ))
            dot_top = always_redraw(lambda: Dot(
                top_ax.c2p(probe_x.get_value(), float(np.tanh(probe_x.get_value()))), radius=0.10, color=INK,
            ))
            dot_bot = always_redraw(lambda: Dot(
                bot_ax.c2p(probe_x.get_value(), float(1 - np.tanh(probe_x.get_value()) ** 2)), radius=0.11, color=GRAD,
            ))
            slope_read = always_redraw(lambda: _pill(
                f"x = {probe_x.get_value():.1f}   ·   slope = {1 - np.tanh(probe_x.get_value())**2:.4f}",
                color=GRAD if abs(probe_x.get_value()) < TANH_SAT_X else DANGER,
                stroke=GRAD if abs(probe_x.get_value()) < TANH_SAT_X else DANGER,
                size=20,
            ).to_edge(UP, buff=0.32).to_edge(RIGHT, buff=0.55))

            self.play(FadeIn(tail_zones, top_ax, top_curve, top_lbl, bot_ax, bot_curve, bot_lbl), run_time=0.8)

            _wait(b, "slope is one")
            self.play(FadeIn(probe_line, dot_top, dot_bot, slope_read), run_time=0.5)

            _wait(b, "collapses straight to zero")
            self.play(probe_x.animate.set_value(5.0), run_time=2.2)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e09 · PyTorch proof: 10x weights -> 119x gradient collapse
        # =====================================================================
        with self.beat("e09") as b:
            badge = _section_badge("07", "Proof in PyTorch: the 119× gradient collapse")
            self.play(FadeIn(badge), run_time=0.4)

            code_a = (
                "x = torch.tensor([1.0, -2.0, 3.0])\n"
                "w = torch.tensor([0.5, 0.25, 0.1], requires_grad=True)\n"
                "out = torch.tanh((w * x).sum() + 0.2)   # s = 0.50\n"
                "out.backward()\n"
                "w.grad"
            )
            cb_a = code_block(code_a, size=18, max_width=7.4).move_to([-2.9, 1.45, 0])
            out_a = _pill("tensor([ 0.7864, -1.5729,  2.3593])", color=GRAD, stroke=GRAD, size=18)
            out_a.next_to(cb_a, DOWN, buff=0.14).align_to(cb_a, LEFT)

            code_b = (
                "# Same inputs, weights 10x bigger:\n"
                "w = torch.tensor([5.0, 2.5, 1.0], requires_grad=True)\n"
                "out = torch.tanh((w * x).sum() + 0.2)   # s = 3.20\n"
                "out.backward()\n"
                "w.grad"
            )
            cb_b = code_block(code_b, size=18, max_width=7.4).move_to([-2.9, -1.60, 0])
            out_b = _pill("tensor([ 0.0066, -0.0132,  0.0199])", color=DANGER, stroke=DANGER, size=18)
            out_b.next_to(cb_b, DOWN, buff=0.14).align_to(cb_b, LEFT)

            bar_base_y = -1.65
            bar_xs = [2.6, 4.1, 5.6]
            bar_max_h = 3.6
            g_healthy = [abs(v) for v in DATA["toy_grad"]]
            g_crushed = [abs(v) for v in DATA["toy10_grad"]]
            max_g = max(g_healthy)

            chart_title = txt("Gradient Magnitude  |w.grad|", size=22, color=INK, weight=SEMIBOLD).move_to([4.1, 2.55, 0])
            base_line = Line([1.8, bar_base_y, 0], [6.4, bar_base_y, 0], color=AXIS, stroke_width=2.0)
            w_names = VGroup(*[mono(f"w{i}", size=19, color=DIM).move_to([x, bar_base_y - 0.30, 0]) for i, x in enumerate(bar_xs)])

            bars, bar_vals = VGroup(), VGroup()
            for x, g in zip(bar_xs, g_healthy):
                h = (g / max_g) * bar_max_h
                r = Rectangle(width=0.78, height=h, fill_color=GRAD, fill_opacity=0.88, stroke_width=0)
                r.move_to([x, bar_base_y, 0], aligned_edge=DOWN)
                t = mono(f"{g:.2f}", size=18, color=GRAD).next_to(r, UP, buff=0.10)
                bars.add(r); bar_vals.add(t)

            _wait(b, "small weights")
            self.play(FadeIn(cb_a, shift=UP * 0.1), FadeIn(chart_title, base_line, w_names), run_time=0.7)

            _wait(b, "Run it")
            self.play(
                FadeIn(out_a, shift=DOWN * 0.08),
                LaggedStart(*[GrowFromEdge(r, DOWN) for r in bars], lag_ratio=0.12),
                FadeIn(bar_vals),
                run_time=0.85,
            )

            _wait(b, "scale those weights")
            self.play(FadeIn(cb_b, shift=UP * 0.1), run_time=0.7)

            _wait(b, "Watch what happens")
            new_bars, new_vals = VGroup(), VGroup()
            for x, g in zip(bar_xs, g_crushed):
                h = max(0.05, (g / max_g) * bar_max_h)
                r = Rectangle(width=0.78, height=h, fill_color=DANGER, fill_opacity=0.95, stroke_width=0)
                r.move_to([x, bar_base_y, 0], aligned_edge=DOWN)
                t = mono(f"{g:.4f}", size=16, color=DANGER).next_to(r, UP, buff=0.10)
                new_bars.add(r); new_vals.add(t)
            self.play(
                FadeIn(out_b, shift=DOWN * 0.08),
                *[Transform(old, new) for old, new in zip(bars, new_bars)],
                *[Transform(old, new) for old, new in zip(bar_vals, new_vals)],
                run_time=0.95,
            )

            _wait(b, "nineteen times smaller")
            collapse_badge = _pill("119× smaller gradient!", color=DANGER, stroke=DANGER, size=22)
            collapse_badge.move_to([4.1, 0.55, 0])
            self.play(FadeIn(collapse_badge, scale=1.15), run_time=0.55)

            _wait(b, "vanishing gradient problem")
            cite = VGroup(
                RoundedRectangle(width=5.1, height=1.25, corner_radius=0.14,
                                 fill_color=PANEL_2, fill_opacity=0.96, stroke_color=GRAD, stroke_width=1.8),
                VGroup(
                    txt("Vanishing Gradient Problem", size=21, color=GRAD, weight=SEMIBOLD),
                    txt("Hochreiter (1991) · Bengio, Simard & Frasconi (1994)", size=15, color=DIM),
                ).arrange(DOWN, buff=0.10),
            )
            cite[1].move_to(cite[0])
            cite.move_to([4.1, -2.90, 0])
            self.play(FadeIn(cite, shift=UP * 0.12), run_time=0.65)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e10 · Whole layer: real 32 x 100 saturation map (71.1% saturated!)
        # =====================================================================
        with self.beat("e10") as b:
            badge = _section_badge("08", "Damage across the entire hidden layer")
            self.play(FadeIn(badge), run_time=0.4)

            code_sat = "(h.abs() > 0.97).float().mean()"
            cb_s = code_block(code_sat, size=20, max_width=6.4).move_to([-2.45, 2.35, 0])
            res_s = _pill("tensor(0.7106)  →  71.1% saturated!", color=DANGER, stroke=DANGER, size=19)
            res_s.next_to(cb_s, RIGHT, buff=0.28)

            _wait(b, "One line of code")
            self.play(FadeIn(cb_s, shift=UP * 0.08), run_time=0.6)

            _wait(b, "Seventy-one percent")
            self.play(FadeIn(res_s, scale=1.08), run_time=0.6)

            sat_mat = np.array(DATA["sat_matrix"], dtype=np.uint8)
            rgb = np.zeros((32, 100, 3), dtype=np.uint8)
            rgb[sat_mat == 0] = [29, 46, 62]
            rgb[sat_mat == 1] = [239, 71, 111]
            cell_px = 10
            H, W = 32 * cell_px, 100 * cell_px
            canvas = np.full((H, W, 3), [15, 20, 28], dtype=np.uint8)
            for r in range(32):
                for c in range(100):
                    canvas[r * cell_px + 1:(r + 1) * cell_px, c * cell_px + 1:(c + 1) * cell_px] = rgb[r, c]

            heatmap = ImageMobject(canvas)
            heatmap.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            heatmap.width = 11.4
            heatmap.move_to([0.2, -0.75, 0])
            hm_border = SurroundingRectangle(heatmap, color=GRID, buff=0.04, stroke_width=1.8)
            hm_top = txt("100 neurons (columns 0 → 99)", size=18, color=DIM).next_to(hm_border, UP, buff=0.14)
            hm_left = txt("32 examples", size=18, color=DIM).rotate(PI / 2).next_to(hm_border, LEFT, buff=0.18)

            leg_red = VGroup(Square(side_length=0.22, fill_color=DANGER, fill_opacity=1, stroke_width=0),
                             txt("saturated (2,274)", size=17, color=DANGER)).arrange(RIGHT, buff=0.10)
            leg_ok = VGroup(Square(side_length=0.22, fill_color="#1D2E3E", fill_opacity=1, stroke_color=ACT, stroke_width=1.2),
                            txt("healthy (926)", size=17, color=ACT)).arrange(RIGHT, buff=0.10)
            legend = VGroup(leg_red, leg_ok).arrange(RIGHT, buff=0.55).next_to(hm_border, DOWN, buff=0.22).align_to(hm_border, LEFT)

            _wait(b, "exact thirty-two")
            self.play(FadeIn(heatmap), Create(hm_border), FadeIn(hm_top, hm_left, legend), run_time=0.9)

            _wait(b, "neuron ninety-six")
            col_w = heatmap.width / 100.0
            col96_x = heatmap.get_left()[0] + (DATA["worst_col"] + 0.5) * col_w
            col96_box = Rectangle(width=col_w + 0.08, height=heatmap.height + 0.14,
                                  color=INK, stroke_width=2.8, fill_opacity=0)
            col96_box.move_to([col96_x, heatmap.get_center()[1], 0])
            col96_lbl = _pill("neuron 96:  31 / 32 stuck!", color=INK, stroke=DANGER, size=18)
            col96_lbl.next_to(hm_border, DOWN, buff=0.20).align_to(hm_border, RIGHT)
            self.play(Create(col96_box), FadeIn(col96_lbl, shift=UP * 0.08), run_time=0.7)

            self.wait(max(0.1, b.remaining - 0.65))
            self.fade_all(run_time=0.55)

        # =====================================================================
        # e11 · Recap story chain & Episode 2 cliffhanger (Kaiming init)
        # =====================================================================
        with self.beat("e11") as b:
            h1 = txt("The chain reaction at step zero", size=36, color=INK, weight=SEMIBOLD).to_edge(UP, buff=0.75)
            self.play(FadeIn(h1, shift=UP * 0.1), run_time=0.6)

            def story_card(step_num: str, heading: str, stat: str, col):
                bg = RoundedRectangle(width=3.65, height=2.65, corner_radius=0.16,
                                      fill_color=PANEL, fill_opacity=1.0, stroke_color=col, stroke_width=2.2)
                s_t = mono(step_num, size=16, color=col)
                h_t = txt(heading, size=24, color=INK, weight=SEMIBOLD)
                v_t = txt(stat, size=19, color=DIM, line_spacing=1.0)
                body = VGroup(s_t, h_t, v_t).arrange(DOWN, buff=0.22).move_to(bg)
                return VGroup(bg, body)

            c_a = story_card("STEP 1", "Huge Raw Sums", "hpreact up to 11.5\nfrom Gaussian weights", WEIGHT)
            c_b = story_card("STEP 2", "Flat Tanh Tails", "71% of the layer\npinned near ±1", DANGER)
            c_c = story_card("STEP 3", "Vanishing Gradients", "slope ≈ 0  →  119×\nsmaller learning signal", GRAD)

            cards = VGroup(c_a, c_b, c_c).arrange(RIGHT, buff=0.70).move_to([0, 0.35, 0])
            ar1 = Arrow(c_a.get_right(), c_b.get_left(), buff=0.10, color=DIM, stroke_width=2.8)
            ar2 = Arrow(c_b.get_right(), c_c.get_left(), buff=0.10, color=DIM, stroke_width=2.8)

            _wait(b, "chain reaction")
            self.play(FadeIn(c_a, shift=UP * 0.14), run_time=0.65)
            _wait(b, "seventy-one percent")
            self.play(GrowArrow(ar1), FadeIn(c_b, shift=UP * 0.14), run_time=0.65)
            _wait(b, "crushing their slopes")
            self.play(GrowArrow(ar2), FadeIn(c_c, shift=UP * 0.14), run_time=0.65)

            _wait(b, "eleven and a half")
            next_card = VGroup(
                RoundedRectangle(width=12.4, height=1.55, corner_radius=0.16,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.4),
                VGroup(
                    txt("NEXT · EPISODE 2", size=17, color=ACT, weight=BOLD),
                    txt("Why did small random weights explode into sums of 11.5?  (Kaiming Init)", size=22, color=INK, weight=SEMIBOLD),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.12),
            )
            next_card[1].move_to(next_card[0])
            next_card.move_to([0, -2.35, 0])
            self.play(FadeIn(next_card, shift=UP * 0.18), run_time=0.8)

            self.wait(max(0.1, b.remaining - 0.85))
            self.fade_all(run_time=0.8)
