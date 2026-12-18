"""Dark Jupyter-style notebook component for Manim teaching videos.

Built on batchnorm-video/common.py's palette and typography. Designed for:
- Pasting boilerplate cells with sweeping line highlights
- Typing code line-by-line in sync with narration (`AddTextLetterByLetter`)
- Running cells (`In [ ]` -> `In [*]` -> `In [N]`) and revealing real outputs
- Smooth auto-scrolling under a fixed top notebook chrome bar
- Seamless full-width <-> split-screen transitions for side-by-side schematics
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

VD = Path(__file__).resolve().parents[1]
if str(VD) not in sys.path:
    sys.path.insert(0, str(VD))

from common import *  # noqa: F401,F403

CHROME_Y = 3.62
CHROME_H = 0.50
CONTENT_TOP = 3.12
CONTENT_BOTTOM = -3.35

FULL_LEFT = -6.40
FULL_RIGHT = 6.40
FULL_WIDTH = FULL_RIGHT - FULL_LEFT      # 12.80

SPLIT_SCALE = 0.64
SPLIT_SHIFT_X = -2.35


class NotebookCell(VGroup):
    """One Jupyter code cell: gutter (`In [ ]:`), rounded code box, syntax-highlighted lines,
    and an optional output block revealed when the cell executes."""

    def __init__(
        self,
        code: str,
        exec_num: int,
        output: str = "",
        *,
        width: float = FULL_WIDTH,
        code_size: float = 23,
        out_size: float = 21,
        paste: bool = False,
    ):
        super().__init__()
        self.raw_code = code.strip("\n")
        self.exec_num = exec_num
        self.raw_output = output
        self.total_width = width
        self.gutter_w = 1.25
        self.box_w = width - self.gutter_w - 0.15

        # Syntax-highlighted code block (no built-in background; we draw our own Jupyter card)
        self.code_mob = code_block(
            self.raw_code,
            language="python",
            size=code_size,
            background=False,
            max_width=self.box_w - 0.55,
        )
        self.code_lines = self.code_mob.code_lines
        # Detach the invisible Code background so height/bounds reflect the actual code lines
        self.code_mob = self.code_lines

        box_h = max(0.70, self.code_lines.height + 0.36)
        self.box = RoundedRectangle(
            width=self.box_w,
            height=box_h,
            corner_radius=0.12,
            fill_color=PANEL,
            fill_opacity=1.0,
            stroke_color=GRID,
            stroke_width=1.6,
        )
        # Position code cleanly inside box
        self.code_lines.next_to(self.box.get_left(), RIGHT, buff=0.28)
        self.code_lines.set_y(self.box.get_center()[1])

        # Left active accent bar (visible while cell is active)
        self.accent = Rectangle(
            width=0.055,
            height=box_h - 0.12,
            fill_color=ACT,
            fill_opacity=0.85,
            stroke_width=0,
        )
        self.accent.move_to(self.box.get_left() + RIGHT * 0.03)

        # Gutter label `In [ ]:` aligned with first line of code
        first_y = self.code_lines[0].get_center()[1] if len(self.code_lines) else self.box.get_center()[1]
        self.gutter = mono("In [ ]:", size=18, color=MUTED)
        self.gutter.next_to(self.box, LEFT, buff=0.18)
        self.gutter.set_y(first_y)

        # If typing line-by-line, start every character glyph invisible
        if not paste:
            for ln in self.code_lines:
                for ch in ln:
                    ch.set_opacity(0)

        self.output_group: VGroup | None = None
        self.out_text: Text | None = None
        if output:
            out_t = mono(output, size=out_size, color=INK)
            max_out_w = self.box_w - 0.45
            if out_t.width > max_out_w:
                out_t.scale_to_fit_width(max_out_w)
            out_bg = RoundedRectangle(
                width=self.box_w,
                height=max(0.56, out_t.height + 0.26),
                corner_radius=0.10,
                fill_color="#111722",
                fill_opacity=0.95,
                stroke_color=FAINT,
                stroke_width=1.0,
            )
            out_bg.next_to(self.box, DOWN, buff=0.10)
            out_t.next_to(out_bg.get_left(), RIGHT, buff=0.26)
            out_t.set_y(out_bg.get_center()[1])

            out_gut = mono(f"Out[{exec_num}]:", size=17, color=DIM)
            out_gut.next_to(out_bg, LEFT, buff=0.16)
            out_gut.set_y(out_bg.get_center()[1])

            self.out_text = out_t
            self.output_group = VGroup(out_bg, out_gut, out_t)
            self.output_group.set_opacity(0)

        # Explicit z-order so code and outputs ALWAYS render above cell backgrounds
        self.box.set_z_index(1)
        self.accent.set_z_index(2)
        self.gutter.set_z_index(2)
        self.code_lines.set_z_index(4)
        if self.output_group is not None:
            self.output_group[0].set_z_index(1)
            self.output_group[1].set_z_index(2)
            self.output_group[2].set_z_index(4)

        # Group order: box, accent, gutter, code_mob (+ output_group if present)
        self.add(self.box, self.accent, self.gutter, self.code_mob)
        if self.output_group is not None:
            self.add(self.output_group)

        self._line_hi: Mobject | None = None

    def make_line_highlight(self, line_indices: Sequence[int], color=INK, opacity: float = 0.12) -> VGroup:
        g = VGroup()
        left = self.box.get_left()[0] + 0.10
        right = self.box.get_right()[0] - 0.10
        for i in line_indices:
            ln = self.code_lines[i]
            h = max(0.30, ln.height + 0.12)
            r = Rectangle(
                width=right - left,
                height=h,
                fill_color=color,
                fill_opacity=opacity,
                stroke_width=0,
            )
            r.move_to([0.5 * (left + right), ln.get_center()[1], 0])
            bar = Rectangle(width=0.045, height=h, fill_color=color, fill_opacity=0.85, stroke_width=0)
            bar.next_to(r, LEFT, buff=0)
            g.add(VGroup(r, bar))
        return g

    def char_slice_box(self, text_mob: Text, sub: str, color=ACT, buff: float = 0.05,
                       fill_opacity: float = 0.16, stroke_width: float = 2.0,
                       underline: bool = False, occurrence: int = 1) -> Mobject:
        """Highlight the nth occurrence of a substring inside a monospace Text."""
        full = text_mob.original_text
        idx, start = -1, 0
        for _ in range(occurrence):
            idx = full.find(sub, start)
            if idx < 0:
                break
            start = idx + len(sub)
        if idx < 0:
            target = text_mob
        else:
            # Manim Text strips whitespace from submobjects! Map non-space char indices.
            non_ws_before = len(re.sub(r"\s+", "", full[:idx]))
            non_ws_sub = len(re.sub(r"\s+", "", sub))
            submobs = text_mob[non_ws_before : non_ws_before + non_ws_sub]
            target = submobs if len(submobs) else text_mob

        if underline:
            ln = Line(
                target.get_left() + DOWN * (target.height * 0.5 + 0.06),
                target.get_right() + DOWN * (target.height * 0.5 + 0.06),
                color=color,
                stroke_width=3.2,
            )
            return ln
        return SurroundingRectangle(
            target,
            color=color,
            buff=buff,
            corner_radius=0.06,
            fill_color=color,
            fill_opacity=fill_opacity,
            stroke_width=stroke_width,
        )


class NotebookStage:
    """Manages a live scrolling dark Jupyter notebook on a Manim Scene."""

    def __init__(self, scene: Scene, filename: str = "pilot.ipynb"):
        self.scene = scene
        self.filename = filename
        self.items: list[Mobject] = []       # headings + cells in vertical order
        self.content = VGroup()              # everything that scrolls
        self.overlays = VGroup()             # transient highlights attached to content
        self.is_split = False
        self.cur_scale = 1.0
        self.cur_left = FULL_LEFT

        # Top mask hides scrolled content cleanly behind the chrome bar
        self.top_mask = Rectangle(
            width=15.0,
            height=1.2,
            fill_color=BG,
            fill_opacity=1.0,
            stroke_width=0,
        ).move_to([0, CHROME_Y + 0.35, 0])
        self.top_mask.set_z_index(10)

        # Chrome bar
        self.chrome_bg = Rectangle(
            width=FULL_WIDTH + 0.4,
            height=CHROME_H,
            fill_color=PANEL,
            fill_opacity=1.0,
            stroke_color=GRID,
            stroke_width=1.2,
        ).move_to([0, CHROME_Y, 0])
        dots = VGroup(*[Dot(radius=0.055, color=FAINT) for _ in range(3)]).arrange(RIGHT, buff=0.11)
        dots.next_to(self.chrome_bg.get_left(), RIGHT, buff=0.22)
        fname = mono(filename, size=18, color=INK)
        fname.next_to(dots, RIGHT, buff=0.26)
        pill_txt = txt("Python 3 · PyTorch", size=15, color=DIM)
        pill_bg = RoundedRectangle(
            width=pill_txt.width + 0.28,
            height=0.30,
            corner_radius=0.14,
            fill_color=PANEL_2,
            fill_opacity=1.0,
            stroke_color=GRID,
            stroke_width=1.0,
        )
        pill_txt.move_to(pill_bg)
        pill = VGroup(pill_bg, pill_txt)
        pill.next_to(self.chrome_bg.get_right(), LEFT, buff=0.22)

        self.chrome = VGroup(self.chrome_bg, dots, fname, pill)
        self.chrome.set_z_index(12)

    def show_chrome(self, title: str, run_time: float = 0.8):
        h = txt(title, size=32, color=INK, weight=SEMIBOLD)
        h.move_to([FULL_LEFT + 1.40, CONTENT_TOP - 0.08, 0], aligned_edge=LEFT)
        rule = Line(
            [FULL_LEFT + 1.40, h.get_bottom()[1] - 0.14, 0],
            [FULL_RIGHT, h.get_bottom()[1] - 0.14, 0],
            color=GRID,
            stroke_width=1.5,
        )
        head = VGroup(h, rule)
        self.items.append(head)
        self.content.add(head)
        self.scene.add(self.top_mask, self.chrome)
        self.scene.play(FadeIn(self.chrome, shift=DOWN * 0.15), FadeIn(head, shift=UP * 0.1), run_time=run_time)
        return head

    def _next_y(self, buff: float = 0.24) -> float:
        if not self.items:
            return CONTENT_TOP
        return self.items[-1].get_bottom()[1] - buff * self.cur_scale

    def _x_align_left(self) -> float:
        return self.cur_left

    def _shift_all(self, dy: float, run_time: float = 0.5, extra_anims: list = ()):
        anims = list(extra_anims)
        if len(self.content):
            anims.append(self.content.animate.shift(UP * dy))
        if len(self.overlays):
            anims.append(self.overlays.animate.shift(UP * dy))
        if anims:
            self.scene.play(*anims, run_time=run_time)
            self._prune_above_chrome()

    def add_heading(self, text: str, run_time: float = 0.45) -> Mobject:
        h = txt(text, size=26, color=ACT, weight=SEMIBOLD)
        if self.is_split:
            h.scale(self.cur_scale)
        y = self._next_y(buff=0.34)
        h.move_to([self._x_align_left() + 1.40 * self.cur_scale, y, 0], aligned_edge=UL)
        if h.get_bottom()[1] < CONTENT_BOTTOM + 1.1:
            dy = (CONTENT_BOTTOM + 1.65) - h.get_bottom()[1]
            self._shift_all(dy, run_time=0.5)
            h.shift(UP * dy)
        self.items.append(h)
        self.content.add(h)
        self.scene.play(FadeIn(h, shift=RIGHT * 0.1), run_time=run_time)
        return h

    def add_cell(
        self,
        code: str,
        exec_num: int,
        output: str = "",
        *,
        paste: bool = False,
        run_time: float = 0.45,
        dim_previous: bool = False,
    ) -> NotebookCell:
        cell = NotebookCell(code, exec_num, output=output, paste=paste)
        if self.is_split:
            cell.scale(self.cur_scale)
        y = self._next_y(buff=0.22)
        cell.move_to([self._x_align_left(), y, 0], aligned_edge=UL)

        # De-emphasise previous active cell's accent bar
        anims = []
        for prev in self.items:
            if isinstance(prev, NotebookCell):
                anims.append(prev.accent.animate.set_opacity(0.0))
                if dim_previous and prev.get_bottom()[1] <= CHROME_Y - 0.15:
                    anims.append(prev.animate.set_opacity(0.36))
            elif dim_previous and prev.get_bottom()[1] <= CHROME_Y - 0.15:
                anims.append(prev.animate.set_opacity(0.36))

        # Scroll existing content UP if new cell (including its output) would drop below bottom
        need_bottom = cell.get_bottom()[1]
        if need_bottom < CONTENT_BOTTOM:
            dy = (CONTENT_BOTTOM + 0.35) - need_bottom
            self._shift_all(dy, run_time=0.55, extra_anims=anims)
            cell.shift(UP * dy)
        elif anims:
            self.scene.play(*anims, run_time=0.35)

        self.items.append(cell)
        self.content.add(cell)
        if paste:
            self.scene.play(FadeIn(cell.box, cell.accent, cell.gutter, cell.code_lines, shift=UP * 0.08),
                            run_time=run_time)
        else:
            self.scene.play(FadeIn(cell.box, cell.accent, cell.gutter, shift=UP * 0.06), run_time=run_time)
            # Register code_lines on scene (still invisible per-char) so typing animates in-place cleanly
            self.scene.add(cell.code_lines)
        return cell

    def _prune_above_chrome(self):
        for m in list(self.content):
            if m.get_bottom()[1] > CHROME_Y - 0.15:
                m.set_opacity(0)
        for o in list(self.overlays):
            if o.get_bottom()[1] > CHROME_Y - 0.15:
                o.set_opacity(0)

    def dim_all_previous(self, run_time: float = 0.5):
        anims = []
        for m in self.items:
            if m.get_bottom()[1] <= CHROME_Y - 0.15:
                anims.append(m.animate.set_opacity(0.35))
        if anims:
            self.scene.play(*anims, run_time=run_time)

    def type_line(self, cell: NotebookCell, line_idx: int, run_time: float = 0.85):
        ln = cell.code_lines[line_idx]
        ln.set_z_index(4)
        chars = list(ln)
        if not chars:
            return
        self.scene.play(
            LaggedStart(*[ch.animate.set_opacity(1) for ch in chars], lag_ratio=0.06),
            run_time=max(0.25, run_time),
        )

    def run_cell(self, cell: NotebookCell, reveal_time: float = 0.4):
        """Animate `In [ ]` -> `In [*]` -> `In [N]` and reveal output if any."""
        star = mono("In [*]:", size=18 * self.cur_scale, color=ACT).move_to(cell.gutter).set_z_index(2)
        done = mono(f"In [{cell.exec_num}]:", size=18 * self.cur_scale, color=DIM).move_to(cell.gutter).set_z_index(2)
        self.scene.play(Transform(cell.gutter, star), run_time=0.14)
        anims = [Transform(cell.gutter, done)]
        if cell.output_group is not None:
            cell.output_group.set_opacity(1)
            anims.append(FadeIn(cell.output_group, shift=DOWN * 0.06))
        self.scene.play(*anims, run_time=reveal_time)

    def add_overlay(self, mob: Mobject, run_time: float = 0.3) -> Mobject:
        mob.set_z_index(5)
        self.overlays.add(mob)
        self.scene.play(FadeIn(mob), run_time=run_time)
        return mob

    def clear_overlays(self, run_time: float = 0.3):
        if len(self.overlays):
            self.scene.play(FadeOut(self.overlays), run_time=run_time)
            self.overlays.remove(*list(self.overlays))

    def to_split(self, run_time: float = 0.7):
        """Slide and scale the notebook cleanly to the left ~62% of the frame."""
        if self.is_split:
            return
        self.is_split = True
        self.cur_scale = SPLIT_SCALE
        target_left = -6.65
        self.cur_left = target_left
        pivot = np.array([FULL_LEFT, CHROME_Y, 0.0])
        dx = target_left - FULL_LEFT

        anims = [
            self.content.animate.scale(SPLIT_SCALE, about_point=pivot).shift(RIGHT * dx),
            self.chrome.animate.scale(SPLIT_SCALE, about_point=pivot).shift(RIGHT * dx),
        ]
        if len(self.overlays):
            anims.append(self.overlays.animate.scale(SPLIT_SCALE, about_point=pivot).shift(RIGHT * dx))
        self.scene.play(*anims, run_time=run_time)

    def to_full(self, run_time: float = 0.7):
        """Expand the notebook cleanly back to full width."""
        if not self.is_split:
            return
        inv = 1.0 / SPLIT_SCALE
        dx = FULL_LEFT - self.cur_left
        pivot = np.array([FULL_LEFT, CHROME_Y, 0.0])
        self.is_split = False
        self.cur_scale = 1.0
        self.cur_left = FULL_LEFT

        anims = [
            self.content.animate.shift(RIGHT * dx).scale(inv, about_point=pivot),
            self.chrome.animate.shift(RIGHT * dx).scale(inv, about_point=pivot),
        ]
        if len(self.overlays):
            anims.append(self.overlays.animate.shift(RIGHT * dx).scale(inv, about_point=pivot))
        self.scene.play(*anims, run_time=run_time)

        if self.items and self.items[-1].get_bottom()[1] < CONTENT_BOTTOM:
            dy = (CONTENT_BOTTOM + 0.45) - self.items[-1].get_bottom()[1]
            self._shift_all(dy, run_time=0.45)
