"""Episode 1 pilot: what comes out of a neuron? (beats b01-b12, ~5:53).

Render (from batchnorm-video/):
    uv run manim render -qh --fps 30 --media_dir media/ep01_pilot series/ep01/pilot_scene.py Ep01Pilot
Quick preview (480p):
    uv run manim render -ql --media_dir media/ep01_pilot series/ep01/pilot_scene.py Ep01Pilot
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

VD = Path(__file__).resolve().parents[2]
if str(VD) not in sys.path:
    sys.path.insert(0, str(VD))

from common import *  # noqa: F401,F403
from series.notebook_ui import NotebookStage, CHROME_Y

SCRIPT = json.loads((VD / "series" / "ep01" / "pilot-script.json").read_text())
BEATS = {b["id"]: b for b in SCRIPT}


def _wait_and_fit(b: Beat, phrase: str, nth: int = 1):
    """Wait until `phrase` is spoken, without ever blocking past the beat end."""
    t = b.at(phrase, nth=nth)
    dt = t - b.elapsed
    if dt > 0.02:
        b.scene.wait(dt)


def _tag_pill(label: str, color=DIM) -> VGroup:
    t = txt(label, size=15, color=color, weight=MEDIUM)
    r = RoundedRectangle(
        width=t.width + 0.28,
        height=0.32,
        corner_radius=0.14,
        fill_color=PANEL,
        fill_opacity=0.95,
        stroke_color=GRID,
        stroke_width=1.1,
    )
    t.move_to(r)
    return VGroup(r, t)


class Ep01Pilot(NarratedScene):
    chapter = "ep01_pilot"
    beat_gap = 0.25

    def construct(self):
        nb = NotebookStage(self, filename="pilot.ipynb")

        # =====================================================================
        # b01 · Cold open: show the real pinned outputs first!
        # =====================================================================
        with self.beat("b01") as b:
            ep_tag = txt("EPISODE 1", size=19, color=DIM, weight=SEMIBOLD)
            title = txt("What comes out of a neuron?", size=42, color=INK, weight=SEMIBOLD)
            header = VGroup(ep_tag, title).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
            header.to_edge(UP, buff=0.65).to_edge(LEFT, buff=0.85)
            self.play(FadeIn(header, shift=UP * 0.15), run_time=0.9)

            vals = ["1.0000", "0.2235", "-0.9834", "1.0000", "0.9841", "0.9999", "-0.9998", "-0.9999"]
            extreme = [True, False, True, True, True, True, True, True]

            tiles = VGroup()
            tile_bgs = []
            tile_txts = []
            for idx, v in enumerate(vals):
                bg = RoundedRectangle(
                    width=1.42, height=1.15, corner_radius=0.14,
                    fill_color=PANEL, fill_opacity=1.0,
                    stroke_color=GRID, stroke_width=1.8,
                )
                num = mono(v, size=22, color=INK)
                num.move_to(bg.get_center() + UP * 0.08)
                sub = mono(f"n{idx}", size=14, color=MUTED)
                sub.next_to(bg.get_bottom(), UP, buff=0.12)
                tile_bgs.append(bg)
                tile_txts.append(num)
                tiles.add(VGroup(bg, num, sub))
            tiles.arrange(RIGHT, buff=0.14).move_to([0, -0.15, 0])

            cap = _tag_pill("h[0, :8]  ·  step 0 (untrained)", color=DIM)
            cap.next_to(tiles, UP, buff=0.35).align_to(tiles, LEFT)

            # Ceiling (+1) and floor (-1) crisp rails
            ceil_line = DashedLine(
                tiles.get_left() + UP * 0.78, tiles.get_right() + UP * 0.78,
                color=DANGER, stroke_width=2.0, dash_length=0.14,
            ).set_opacity(0.85)
            ceil_lbl = mono("+1.0 ceiling", size=16, color=DANGER)
            ceil_lbl.next_to(ceil_line, UP, buff=0.10).align_to(tiles, RIGHT)
            floor_line = DashedLine(
                tiles.get_left() + DOWN * 0.78, tiles.get_right() + DOWN * 0.78,
                color=DANGER, stroke_width=2.0, dash_length=0.14,
            ).set_opacity(0.85)
            floor_lbl = mono("-1.0 floor", size=16, color=DANGER)
            floor_lbl.next_to(floor_line, DOWN, buff=0.10).align_to(tiles, RIGHT)

            _wait_and_fit(b, "eight numbers")
            self.play(
                FadeIn(cap, shift=UP * 0.08),
                LaggedStart(*[FadeIn(t, shift=UP * 0.14) for t in tiles], lag_ratio=0.07),
                run_time=1.2,
            )

            _wait_and_fit(b, "slammed")
            color_anims = []
            for bg, num, is_ext in zip(tile_bgs, tile_txts, extreme):
                col = DANGER if is_ext else ACT
                color_anims.append(bg.animate.set_stroke(col, width=2.8).set_fill(col, opacity=0.14 if is_ext else 0.12))
                color_anims.append(num.animate.set_color(col))
            self.play(*color_anims, run_time=0.9)

            _wait_and_fit(b, "pinned")
            self.play(
                Create(ceil_line), FadeIn(ceil_lbl),
                Create(floor_line), FadeIn(floor_lbl),
                run_time=0.8,
            )

            _wait_and_fit(b, "open the notebook")
            cold_objs = VGroup(header, cap, tiles, ceil_line, ceil_lbl, floor_line, floor_lbl)
            self.play(FadeOut(cold_objs, shift=UP * 0.25), run_time=0.7)
            nb.show_chrome("Episode 1: what comes out of a neuron?", run_time=0.8)

        # =====================================================================
        # b02 · Setup Cell 1 (pasted)
        # =====================================================================
        with self.beat("b02") as b:
            nb.add_heading("Setup from last time", run_time=0.4)
            c1 = nb.add_cell(BEATS["b02"]["paste"], exec_num=1, paste=True, run_time=0.55)

            _wait_and_fit(b, "PyTorch")
            hi = c1.make_line_highlight([0, 1], color=INK, opacity=0.12)
            self.play(FadeIn(hi), run_time=0.3)

            _wait_and_fit(b, "dark theme")
            hi2 = c1.make_line_highlight([3], color=INK, opacity=0.12)
            self.play(Transform(hi, hi2), run_time=0.35)

            _wait_and_fit(b, "data helper")
            hi3 = c1.make_line_highlight([2, 4], color=ACT, opacity=0.12)
            self.play(Transform(hi, hi3), run_time=0.35)

            _wait_and_fit(b, "Run that")
            self.play(FadeOut(hi), run_time=0.25)
            nb.run_cell(c1, reveal_time=0.35)

        # =====================================================================
        # b03 · Cell 2: step-zero random weights (typed line by line)
        # =====================================================================
        with self.beat("b03") as b:
            c2 = nb.add_cell(BEATS["b03"]["type"], exec_num=2, paste=False, run_time=0.4)

            _wait_and_fit(b, "fixed random seed")
            nb.type_line(c2, 0, run_time=1.1)

            _wait_and_fit(b, "letter table")
            nb.type_line(c2, 1, run_time=1.1)

            _wait_and_fit(b, "W1")
            nb.type_line(c2, 2, run_time=0.95)

            _wait_and_fit(b, "b1")
            nb.type_line(c2, 3, run_time=0.8)

            _wait_and_fit(b, "fresh random noise")
            hi = c2.make_line_highlight([1, 2, 3], color=WEIGHT, opacity=0.14)
            self.play(FadeIn(hi), run_time=0.35)

            _wait_and_fit(b, "step zero")
            self.play(FadeOut(hi), run_time=0.25)
            nb.run_cell(c2, reveal_time=0.35)

        # =====================================================================
        # b04 · Cell 3: minibatch + embedding lookup
        # =====================================================================
        with self.beat("b04") as b:
            c3 = nb.add_cell(BEATS["b04"]["type"], exec_num=3, output=BEATS["b04"]["output"],
                             paste=False, run_time=0.4)

            _wait_and_fit(b, "thirty-two")
            nb.type_line(c3, 0, run_time=1.3)

            _wait_and_fit(b, "look up")
            nb.type_line(c3, 1, run_time=0.8)

            _wait_and_fit(b, "Check the shape")
            nb.type_line(c3, 2, run_time=0.45)
            nb.run_cell(c3, reveal_time=0.4)

            _wait_and_fit(b, "Thirty-two", nth=2)
            u32 = c3.char_slice_box(c3.out_text, "32", color=ACT, underline=True)
            nb.add_overlay(u32, run_time=0.25)

            _wait_and_fit(b, "three letters", nth=2)
            u3 = c3.char_slice_box(c3.out_text, "3,", color=INK, underline=True)
            # trim underline slightly to just '3'
            u3 = c3.char_slice_box(c3.out_text, " 3", color=INK, underline=True)
            nb.add_overlay(u3, run_time=0.25)

            _wait_and_fit(b, "ten numbers")
            u10 = c3.char_slice_box(c3.out_text, "10", color=WEIGHT, underline=True)
            nb.add_overlay(u10, run_time=0.25)

        # =====================================================================
        # b05 · Cell 4: hpreact + tanh -> h.shape
        # =====================================================================
        with self.beat("b05") as b:
            nb.clear_overlays(run_time=0.25)
            c4 = nb.add_cell(BEATS["b05"]["type"], exec_num=4, output=BEATS["b05"]["output"],
                             paste=False, run_time=0.4)

            _wait_and_fit(b, "Flatten")
            nb.type_line(c4, 0, run_time=1.6)

            _wait_and_fit(b, "tanh")
            nb.type_line(c4, 1, run_time=0.9)

            _wait_and_fit(b, "Run that")
            nb.type_line(c4, 2, run_time=0.35)
            nb.run_cell(c4, reveal_time=0.4)

            _wait_and_fit(b, "Thirty-two")
            u32 = c4.char_slice_box(c4.out_text, "32", color=ACT, underline=True)
            nb.add_overlay(u32, run_time=0.25)

            _wait_and_fit(b, "hundred")
            u100 = c4.char_slice_box(c4.out_text, "100", color=INK, underline=True)
            nb.add_overlay(u100, run_time=0.25)

        # =====================================================================
        # b06 · Cell 5: h[0, :8] — the reveal!
        # =====================================================================
        with self.beat("b06") as b:
            nb.clear_overlays(run_time=0.25)
            nb.dim_all_previous(run_time=0.45)
            nb.add_heading("A peek inside", run_time=0.4)
            c5 = nb.add_cell(BEATS["b06"]["type"], exec_num=5, output=BEATS["b06"]["output"],
                             paste=False, run_time=0.4)

            _wait_and_fit(b, "Row zero")
            nb.type_line(c5, 0, run_time=0.7)

            _wait_and_fit(b, "Let's see")
            nb.run_cell(c5, reveal_time=0.45)

            _wait_and_fit(b, "One point zero")
            b_first = c5.char_slice_box(c5.out_text, "1.0000", color=DANGER, occurrence=1)
            nb.add_overlay(b_first, run_time=0.3)

            _wait_and_fit(b, "Minus zero point")
            b_last = c5.char_slice_box(c5.out_text, "-0.9999", color=DANGER)
            nb.add_overlay(b_last, run_time=0.3)

            _wait_and_fit(b, "Seven out of eight")
            ext_specs = [
                ("1.0000", 1), ("-0.9834", 1), ("1.0000", 2),
                ("0.9841", 1), ("0.9999", 1), ("-0.9998", 1), ("-0.9999", 1),
            ]
            ulines = VGroup(*[
                c5.char_slice_box(c5.out_text, s, color=DANGER, underline=True, occurrence=occ)
                for s, occ in ext_specs
            ]).set_z_index(5)
            self.play(FadeOut(b_first), FadeOut(b_last), run_time=0.2)
            nb.overlays.remove(b_first, b_last)
            nb.overlays.add(ulines)
            self.play(LaggedStart(*[Create(u) for u in ulines], lag_ratio=0.06), run_time=0.65)

            _wait_and_fit(b, "zero point two two")
            b_mid = c5.char_slice_box(c5.out_text, "0.2235", color=ACT, fill_opacity=0.20)
            nb.add_overlay(b_mid, run_time=0.35)

            _wait_and_fit(b, "crosses past one")
            bounds_pill = _tag_pill("all inside [-1, +1]", color=INK)
            bounds_pill.next_to(c5.output_group, DOWN, buff=0.22).align_to(c5.output_group, RIGHT)
            nb.add_overlay(bounds_pill, run_time=0.35)

        # =====================================================================
        # b07 · Two questions — sit with the evidence
        # =====================================================================
        with self.beat("b07") as b:
            # Scroll cell 5 up slightly so the lower space below Out[5] is clean and open
            target_bottom = 0.05
            cur_bottom = c5.output_group.get_bottom()[1]
            if cur_bottom < target_bottom:
                nb._shift_all(target_bottom - cur_bottom, run_time=0.55)

            q1_t = txt("1.  Why did random noise slam against ±1?", size=25, color=INK, weight=MEDIUM)
            q1_bg = RoundedRectangle(
                width=9.2, height=0.72, corner_radius=0.12,
                fill_color=PANEL, fill_opacity=0.98, stroke_color=ACT, stroke_width=1.8,
            )
            q1_t.next_to(q1_bg.get_left(), RIGHT, buff=0.30)
            q1 = VGroup(q1_bg, q1_t)

            q2_t = txt("2.  Should we even care?  (Nothing crashed.)", size=25, color=INK, weight=MEDIUM)
            q2_bg = RoundedRectangle(
                width=9.2, height=0.72, corner_radius=0.12,
                fill_color=PANEL, fill_opacity=0.98, stroke_color=GRID, stroke_width=1.6,
            )
            q2_t.next_to(q2_bg.get_left(), RIGHT, buff=0.30)
            q2 = VGroup(q2_bg, q2_t)

            qbox = VGroup(q1, q2).arrange(DOWN, buff=0.22)
            qbox.move_to([0.35, -1.95, 0])
            qbox.set_z_index(6)

            _wait_and_fit(b, "First")
            self.play(FadeIn(q1, shift=UP * 0.12), run_time=0.45)

            _wait_and_fit(b, "Second")
            self.play(FadeIn(q2, shift=UP * 0.12), run_time=0.45)

            _wait_and_fit(b, "first mystery")
            self.play(
                q2.animate.set_opacity(0.32),
                q1_bg.animate.set_stroke(ACT, width=2.8).set_fill(ACT, opacity=0.12),
                run_time=0.5,
            )

            self.wait(max(0.1, b.remaining - 0.55))
            self.play(FadeOut(qbox, shift=DOWN * 0.15), run_time=0.45)

        # =====================================================================
        # b08 · Split screen: 32 x 100 `h` matrix schematic (neuron refresh)
        # =====================================================================
        with self.beat("b08") as b:
            nb.to_split(run_time=0.7)

            # Right panel center x = 4.45
            panel_cx = 4.45
            tag = _tag_pill("schematic", color=DIM).move_to([5.95, 3.60, 0]).set_z_index(15)

            # Draw stylized 8x10 matrix representing 32 x 100 `h`
            n_rows, n_cols = 8, 10
            cw, ch = 0.34, 0.28
            cells_grid = VGroup()
            grid_lookup = {}
            for r in range(n_rows):
                for c in range(n_cols):
                    sq = Rectangle(
                        width=cw, height=ch,
                        fill_color=PANEL_2, fill_opacity=0.95,
                        stroke_color=GRID, stroke_width=0.9,
                    )
                    sq.move_to([c * cw, -r * ch, 0])
                    cells_grid.add(sq)
                    grid_lookup[(r, c)] = sq
            cells_grid.move_to([panel_cx + 0.25, 0.75, 0])

            mat_title = mono("h  (32 × 100)", size=22, color=INK)
            mat_title.next_to(cells_grid, UP, buff=0.55)
            col_lbl = txt("100 neurons  →", size=17, color=ACT).next_to(cells_grid, UP, buff=0.16)
            row_lbl = txt("32 examples", size=17, color=DIM).rotate(PI / 2).next_to(cells_grid, LEFT, buff=0.20)
            dots_r = mono("...", size=18, color=MUTED).next_to(cells_grid, RIGHT, buff=0.10)
            dots_d = mono("⋮", size=18, color=MUTED).next_to(cells_grid, DOWN, buff=0.06)

            grid_grp = VGroup(tag, mat_title, col_lbl, row_lbl, cells_grid, dots_r, dots_d)
            self.play(FadeIn(grid_grp, shift=LEFT * 0.2), run_time=0.75)

            _wait_and_fit(b, "different neuron")
            ext8 = [True, False, True, True, True, True, True, True]
            row0_anims = []
            for idx, is_ext in enumerate(ext8):
                col = DANGER if is_ext else ACT
                row0_anims.append(grid_lookup[(0, idx)].animate.set_fill(col, opacity=0.88).set_stroke(col, width=1.4))
            self.play(LaggedStart(*row0_anims, lag_ratio=0.06), run_time=0.7)

            _wait_and_fit(b, "column")
            col0_cells = VGroup(*[grid_lookup[(r, 0)] for r in range(n_rows)])
            col0_box = SurroundingRectangle(col0_cells, color=ACT, buff=0.04, stroke_width=2.6, corner_radius=0.04)
            col0_tag = txt("1 neuron = 1 column", size=17, color=ACT, weight=MEDIUM)
            col0_tag.next_to(col0_box, DOWN, buff=0.35).align_to(cells_grid, LEFT)
            self.play(
                Create(col0_box),
                FadeIn(col0_tag, shift=UP * 0.08),
                *[grid_lookup[(r, 0)].animate.set_fill(ACT, opacity=0.55) for r in range(1, n_rows)],
                run_time=0.65,
            )

            _wait_and_fit(b, "thirty numbers")
            # Compact 30-number strip below feeding wires into column 0
            strip_cells = VGroup(*[
                Rectangle(width=0.13, height=0.26, fill_color=ACT, fill_opacity=0.30,
                          stroke_color=ACT, stroke_width=0.8)
                for _ in range(30)
            ]).arrange(RIGHT, buff=0.0)
            strip_cells.move_to([panel_cx + 0.15, -2.25, 0])
            strip_lbl = txt("example 0: 30 numbers", size=17, color=DIM).next_to(strip_cells, DOWN, buff=0.16)
            target_pt = col0_box.get_bottom() + DOWN * 0.04
            wires = VGroup(*[
                Line(strip_cells[i].get_top(), target_pt, color=WEIGHT, stroke_width=0.9, stroke_opacity=0.45)
                for i in range(0, 30, 2)
            ])
            self.play(
                FadeOut(col0_tag),
                FadeIn(strip_cells, shift=UP * 0.1),
                FadeIn(strip_lbl),
                LaggedStart(*[Create(w) for w in wires], lag_ratio=0.03),
                run_time=0.85,
            )

            self.wait(max(0.1, b.remaining - 0.65))
            self.play(FadeOut(VGroup(grid_grp, col0_box, strip_cells, strip_lbl, wires)), run_time=0.55)

        # =====================================================================
        # b09 · Toy neuron setup (split screen, cell 6 + live schematic)
        # =====================================================================
        with self.beat("b09") as b:
            nb.clear_overlays(run_time=0.2)
            nb.dim_all_previous(run_time=0.35)
            nb.add_heading("One neuron", run_time=0.35)
            c6 = nb.add_cell(BEATS["b09"]["type"], exec_num=6, paste=False, run_time=0.35)

            toy_tag = _tag_pill("toy example", color=DIM).move_to([5.95, 3.60, 0]).set_z_index(15)
            self.play(FadeIn(toy_tag), run_time=0.3)

            # Toy neuron geometry (right panel x in [2.0, 6.85])
            in_x = 2.50
            sum_x = 4.35
            ys = [1.45, 0.10, -1.25]
            in_vals = ["1.0", "-2.0", "3.0"]
            w_vals = ["0.5", "0.25", "0.1"]

            in_nodes = VGroup()
            for y, val in zip(ys, in_vals):
                circ = Circle(radius=0.36, fill_color=PANEL, fill_opacity=1.0, stroke_color=ACT, stroke_width=2.4)
                circ.move_to([in_x, y, 0])
                lbl = mono(val, size=18, color=ACT).move_to(circ)
                in_nodes.add(VGroup(circ, lbl))
            x_hdr = mono("x (inputs)", size=16, color=ACT).next_to(in_nodes, UP, buff=0.24)

            sum_circ = Circle(radius=0.48, fill_color=PANEL, fill_opacity=1.0, stroke_color=INK, stroke_width=2.4)
            sum_circ.move_to([sum_x, 0.10, 0])
            sum_lbl = txt("Σ", size=34, color=INK, weight=SEMIBOLD).move_to(sum_circ)
            sum_node = VGroup(sum_circ, sum_lbl)

            wires_w = VGroup()
            w_labels = VGroup()
            for i, (y, wv) in enumerate(zip(ys, w_vals)):
                p0 = np.array([in_x + 0.38, y, 0])
                p1 = sum_circ.get_left() + UP * (0.18 * (1 - i))
                ln = Line(p0, p1, color=WEIGHT, stroke_width=2.2)
                wires_w.add(ln)
                mid = ln.point_from_proportion(0.45)
                wl = mono(f"×{wv}", size=16, color=WEIGHT).move_to(mid + UP * 0.22)
                w_labels.add(wl)

            bias_pill = VGroup(
                RoundedRectangle(width=1.05, height=0.40, corner_radius=0.14,
                                 fill_color=PANEL_2, fill_opacity=1.0, stroke_color=WEIGHT, stroke_width=1.8),
                mono("+ 0.2", size=17, color=WEIGHT),
            )
            bias_pill[1].move_to(bias_pill[0])
            bias_pill.next_to(sum_circ, UP, buff=0.42)
            bias_arrow = Arrow(bias_pill.get_bottom(), sum_circ.get_top(), buff=0.05,
                               color=WEIGHT, stroke_width=2.0, max_tip_length_to_length_ratio=0.28)
            bias_tag = txt("bias", size=14, color=DIM).next_to(bias_pill, UP, buff=0.08)
            bias_grp = VGroup(bias_pill, bias_arrow, bias_tag)

            _wait_and_fit(b, "three inputs")
            nb.type_line(c6, 0, run_time=0.95)
            self.play(FadeIn(x_hdr), LaggedStart(*[FadeIn(n, scale=0.85) for n in in_nodes], lag_ratio=0.1), run_time=0.65)

            _wait_and_fit(b, "weight")
            nb.type_line(c6, 1, run_time=0.95)
            self.play(Create(wires_w), FadeIn(w_labels), FadeIn(sum_node, scale=0.9), run_time=0.7)

            _wait_and_fit(b, "bias")
            nb.type_line(c6, 2, run_time=0.45)
            self.play(FadeIn(bias_grp, shift=DOWN * 0.12), run_time=0.55)
            nb.run_cell(c6, reveal_time=0.35)

        # =====================================================================
        # b10 · Weighted sum (cell 7, 4s mental math pause, reveal 0.5)
        # =====================================================================
        with self.beat("b10") as b:
            c7 = nb.add_cell(BEATS["b10"]["type"], exec_num=7, output=BEATS["b10"]["output"],
                             paste=False, run_time=0.35)

            _wait_and_fit(b, "Multiply")
            nb.type_line(c7, 0, run_time=0.95)

            _wait_and_fit(b, "micrograd")
            nb.type_line(c7, 1, run_time=0.3)

            # Hold silently during the 4s mental-math pause!
            _wait_and_fit(b, "Okay, let's check")
            nb.run_cell(c7, reveal_time=0.4)

            # Cleanly replace weight labels with the computed products (no overlapping text!)
            prod_vals = ["0.5", "-0.5", "0.3"]
            prods = VGroup()
            for wl, pv in zip(w_labels, prod_vals):
                t = mono(pv, size=17, color=ACT).move_to(wl)
                prods.add(t)

            new_sum_lbl = mono("0.5", size=24, color=ACT).move_to(sum_circ)
            s_cap = mono("s = 0.5", size=17, color=ACT).next_to(sum_circ, DOWN, buff=0.32)
            self.play(
                FadeOut(w_labels, shift=UP * 0.06),
                FadeIn(prods, shift=UP * 0.06),
                sum_circ.animate.set_stroke(ACT, width=3.0).set_fill(ACT, opacity=0.14),
                Transform(sum_lbl, new_sum_lbl),
                FadeIn(s_cap),
                run_time=0.65,
            )

        # =====================================================================
        # b11 · tanh refresh (cell 8, schematic grows tanh box -> 0.4621)
        # =====================================================================
        with self.beat("b11") as b:
            c8 = nb.add_cell(BEATS["b11"]["type"], exec_num=8, output=BEATS["b11"]["output"],
                             paste=False, run_time=0.35)

            _wait_and_fit(b, "tanh")
            nb.type_line(c8, 0, run_time=0.65)

            # Compact existing neuron slightly toward left of right-panel so tanh + output fit cleanly
            neuron_left = VGroup(x_hdr, in_nodes, wires_w, prods, sum_node, bias_grp, s_cap)
            self.play(neuron_left.animate.scale(0.84, about_point=[2.10, 0.10, 0]), run_time=0.55)

            tanh_box = RoundedRectangle(
                width=0.90, height=0.82, corner_radius=0.14,
                fill_color=PANEL, fill_opacity=1.0, stroke_color=INK, stroke_width=2.2,
            )
            tanh_box.next_to(sum_circ, RIGHT, buff=0.44)
            glyph = tanh_glyph(size=0.42, color=INK, stroke=3.2).move_to(tanh_box)
            tanh_name = mono("tanh", size=16, color=INK).next_to(tanh_box, UP, buff=0.14)
            rng_lbl = mono("-1 to +1", size=14, color=DIM).next_to(tanh_box, DOWN, buff=0.14)
            arr1 = Arrow(sum_circ.get_right(), tanh_box.get_left(), buff=0.05,
                         color=ACT, stroke_width=2.2, max_tip_length_to_length_ratio=0.32)
            tanh_grp = VGroup(arr1, tanh_box, glyph, tanh_name, rng_lbl)
            self.play(FadeIn(tanh_grp, shift=RIGHT * 0.15), run_time=0.65)

            _wait_and_fit(b, "Watch what happens")
            nb.run_cell(c8, reveal_time=0.4)

            out_pill_bg = RoundedRectangle(
                width=0.98, height=0.48, corner_radius=0.12,
                fill_color=ACT, fill_opacity=0.18, stroke_color=ACT, stroke_width=2.4,
            )
            out_pill_bg.next_to(tanh_box, RIGHT, buff=0.38)
            out_pill_t = mono("0.4621", size=16, color=ACT).move_to(out_pill_bg)
            arr2 = Arrow(tanh_box.get_right(), out_pill_bg.get_left(), buff=0.05,
                         color=ACT, stroke_width=2.2, max_tip_length_to_length_ratio=0.36)
            out_grp = VGroup(arr2, out_pill_bg, out_pill_t)
            self.play(GrowArrow(arr2), FadeIn(out_pill_bg, out_pill_t, shift=RIGHT * 0.12), run_time=0.55)

            _wait_and_fit(b, "whole neuron")
            whole_schem = VGroup(neuron_left, tanh_grp, out_grp)
            wrap = DashedVMobject(
                SurroundingRectangle(whole_schem, color=INK, buff=0.22, corner_radius=0.18, stroke_width=2.0),
                num_dashes=42,
            )
            self.play(Create(wrap), run_time=0.55)

            self.wait(max(0.1, b.remaining - 1.15))
            self.play(FadeOut(VGroup(toy_tag, whole_schem, wrap)), run_time=0.5)
            nb.to_full(run_time=0.6)

        # =====================================================================
        # b12 · Bigger sums: [1, 2, 3, 4, 5] cliffhanger!
        # =====================================================================
        with self.beat("b12") as b:
            nb.clear_overlays(run_time=0.2)
            nb.dim_all_previous(run_time=0.4)
            nb.add_heading("Bigger sums", run_time=0.35)
            c9 = nb.add_cell(BEATS["b12"]["type"], exec_num=9, output=BEATS["b12"]["output"],
                             paste=False, run_time=0.35)
            # Lift cell 9 so there's generous open space below Out[9] for the jump arcs & bracket
            if c9.output_group.get_bottom()[1] < -0.95:
                nb._shift_all(-0.95 - c9.output_group.get_bottom()[1], run_time=0.45)

            _wait_and_fit(b, "five even steps")
            nb.type_line(c9, 0, run_time=1.3)

            _wait_and_fit(b, "Same push")
            nb.type_line(c9, 1, run_time=0.65)

            # Hold through the 3s prediction pause!
            _wait_and_fit(b, "Let's run it")
            nb.run_cell(c9, reveal_time=0.45)

            _wait_and_fit(b, "From one to two")
            b1 = c9.char_slice_box(c9.out_text, "0.7616", color=ACT, fill_opacity=0.18).set_z_index(5)
            b2 = c9.char_slice_box(c9.out_text, "0.9640", color=ACT, fill_opacity=0.18).set_z_index(5)
            jump1 = CurvedArrow(
                b1.get_bottom() + DOWN * 0.04, b2.get_bottom() + DOWN * 0.04,
                angle=0.55, color=ACT, stroke_width=2.6, tip_length=0.16,
            ).set_z_index(5)
            jump1_lbl = mono("+0.20", size=19, color=ACT).next_to(jump1, DOWN, buff=0.10).set_z_index(5)
            self.play(FadeIn(b1), FadeIn(b2), Create(jump1), FadeIn(jump1_lbl), run_time=0.65)

            _wait_and_fit(b, "From four to five")
            b4 = c9.char_slice_box(c9.out_text, "0.9993", color=DANGER, fill_opacity=0.20).set_z_index(5)
            b5 = c9.char_slice_box(c9.out_text, "0.9999", color=DANGER, fill_opacity=0.20).set_z_index(5)
            jump4 = CurvedArrow(
                b4.get_bottom() + DOWN * 0.04, b5.get_bottom() + DOWN * 0.04,
                angle=0.55, color=DANGER, stroke_width=2.6, tip_length=0.16,
            ).set_z_index(5)
            jump4_lbl = mono("+0.0006", size=19, color=DANGER).next_to(jump4, DOWN, buff=0.10).set_z_index(5)
            self.play(FadeIn(b4), FadeIn(b5), Create(jump4), FadeIn(jump4_lbl), run_time=0.65)

            _wait_and_fit(b, "ignoring you")
            x_l = c9.char_slice_box(c9.out_text, "0.9640").get_left()[0]
            x_r = c9.char_slice_box(c9.out_text, "0.9999").get_right()[0]
            y_b = jump4_lbl.get_bottom()[1] - 0.18
            pile_bracket = VMobject(color=DANGER, stroke_width=2.6).set_z_index(5)
            pile_bracket.set_points_as_corners([
                [x_l, y_b + 0.14, 0],
                [x_l, y_b, 0],
                [x_r, y_b, 0],
                [x_r, y_b + 0.14, 0],
            ])
            pile_lbl = txt("piling up at 1.0", size=19, color=DANGER, weight=MEDIUM).set_z_index(5)
            pile_lbl.next_to(pile_bracket, DOWN, buff=0.10)
            self.play(Create(pile_bracket), FadeIn(pile_lbl, shift=UP * 0.06), run_time=0.55)

            self.wait(max(0.1, b.remaining - 0.8))
            # Clean fade to black
            all_vis = [m for m in self.mobjects]
            if all_vis:
                self.play(*[FadeOut(m) for m in all_vis], run_time=0.75)
