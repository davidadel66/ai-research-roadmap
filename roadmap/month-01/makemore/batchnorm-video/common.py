"""common.py - shared Manim toolkit for the BatchNorm explainer video.

One visual vocabulary for every chapter, matching script/storyboard.json "style":
palette roles (INK, MUTED, ACT, XHAT, GRAD, STAT, RUN, GAMMA, BETA, DANGER, WEIGHT),
LaTeX-free math (matplotlib mathtext -> SVG glyph paths), a narration-synced base
scene, and the recurring motifs as data-driven components:
  network_strip -> NetworkStrip      tanh_rail   -> TanhPlot (+ Histogram in/out)
  batch_matrix  -> BatchMatrix       number_line -> DotPlot
  gain_dial     -> GainDial          train_eval_switch -> TrainEvalSwitch
  compute_graph -> ComputeGraph / bn_compute_graph()
plus Histogram, HistogramRow, LiveNumber/Readout, TitleCard/ChapterLabel, code_block.

Never use MathTex / Tex / DecimalNumber / Integer / axis include_numbers /
BraceLabel (they need LaTeX, which is not installed). Use math(), LiveNumber, txt().
Don't `import math` after `from common import *` (it would shadow math(); our math
object already forwards math.sqrt / math.pi / ... to the stdlib).

Usage (VD/chapters/ch05_the_mechanics.py):

    import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from common import *

    class Ch05(NarratedScene):
        chapter = "ch05"
        def construct(self):
            self.title_card()                                   # "05  The mechanics" from storyboard
            data = load_precomputed("layer1_preacts")           # real numbers only
            with self.beat("b01") as b:                         # narration audio starts here
                M = BatchMatrix(data["preacts"], width=11).to_edge(UP, buff=1.0)
                self.play(FadeIn(M), run_time=0.3 * b.dur)
                b.wait_until("stripes")                         # sync to a spoken word
                self.play(M.focus_column(7))
            with self.beat("b02") as b:                         # waits out b01's audio first
                eq = math(BN_XHAT, tex_to_color=BN_COLORS, font_size=SIZE_MATH_BIG)
                self.play(Write(eq), run_time=min(2, b.dur))

Render (from VD):  uv run manim render -qm --media_dir media/ch05 chapters/ch05_the_mechanics.py Ch05

Manim gotchas handled here (keep them in mind in chapter code):
* AnimationGroup/LaggedStart/Succession over *parts* of a component re-parent those
  parts into a new top-level Group (z-order changes; faded helpers can reappear).
  Component methods (pulse, feed, animate_data, normalize_columns, flip, ...) return
  a single ComponentAnimation instead; prefer them.
* Scene.add_sound is dropped after a cached play(); NarratedScene.add_narration fixes it.
"""
from __future__ import annotations

import hashlib
import json
import math as _math
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from manim import *  # noqa: F401,F403  (re-exported for chapter files)
from manim import logger
from manim.animation.transform_matching_parts import TransformMatchingAbstractBase

__all__ = [n for n in dir() if not n.startswith("_")]  # re-export manim names

VD = Path(__file__).resolve().parent
MEDIA_DIR = VD / "media"
MATH_CACHE = MEDIA_DIR / "mathcache"
PRECOMPUTED = VD / "precomputed"
AUDIO_DIR = VD / "audio"
STORYBOARD = VD / "script" / "storyboard.json"

# =============================================================================
# Palette (semantic roles). Matches script/storyboard.json "style.palette_roles".
# Use these names, never raw hex, in chapter code.
# =============================================================================
BG = "#0F141C"        # background: deep ink
INK = "#ECE6DA"       # text, curves, outlines (warm off-white)
MUTED = "#6E7B8B"     # footnotes, dimmed objects
ACT = "#2EC4B6"       # raw activations, pre-activations, distributions (teal)
XHAT = "#9BE7E0"      # normalized activations x-hat (pale teal)
GRAD = "#FF9F1C"      # gradients, backward flow (orange)
STAT = "#FFD166"      # batch statistics mu_B, sigma_B; BN blocks are gold-outlined
RUN = "#4CC9F0"       # running statistics, eval mode (cyan)
GAMMA = "#8AC926"     # gamma, learned scale (green)
BETA = "#B388FF"      # beta, learned shift (violet)
DANGER = "#EF476F"    # saturation, dead neurons, errors (red)
WEIGHT = "#8D99AE"    # Linear layers, weights, biases (slate)

# structural shades (not semantic)
PANEL = "#161D28"     # cards, code background, block fill
PANEL_2 = "#1F2836"   # raised panel / zero-value cell
GRID = "#2A3444"      # grid lines, subtle strokes
AXIS = "#5F6B7C"      # axes, ticks
DIM = "#A3ABB8"       # secondary labels (brighter than MUTED, for tick/axis text)
FAINT = "#3A4556"     # very dim strokes (dashed BN slots, wires)

# aliases (older names; keep code readable)
TEXT = INK
MU = STAT             # mu_B and sigma_B share the STAT gold (storyboard)
SIGMA = STAT
HILITE = INK          # focus boxes / emphasis
GOOD = GAMMA

DATA_NEG = "#3D74C4"  # batch-matrix colormap, ACT family, no red: negative (steel blue)
DATA_POS = ACT        # positive (teal); zero = PANEL_2

PALETTE = dict(BG=BG, INK=INK, MUTED=MUTED, ACT=ACT, XHAT=XHAT, GRAD=GRAD, STAT=STAT, RUN=RUN,
               GAMMA=GAMMA, BETA=BETA, DANGER=DANGER, WEIGHT=WEIGHT, PANEL=PANEL,
               PANEL_2=PANEL_2, GRID=GRID, AXIS=AXIS, DIM=DIM, FAINT=FAINT, DATA_NEG=DATA_NEG)

config.background_color = BG

# =============================================================================
# Typography. Sizes are Manim font_size units (1 em = font_size/72 scene units);
# all are legible at 1080p. Smallest allowed is SIZE_TINY.
# =============================================================================
SIZE_TITLE = 68       # chapter title card
SIZE_H1 = 48          # scene headline
SIZE_H2 = 38          # sub-headline
SIZE_BODY = 32        # body text, key phrases
SIZE_LABEL = 26       # labels on diagrams
SIZE_SMALL = 22       # axis titles, captions
SIZE_TINY = 18        # tick labels (minimum)
SIZE_MATH = 40        # default equation size
SIZE_MATH_BIG = 56    # hero equations
SIZE_CODE = 22


def _pick_font(*candidates: str) -> str:
    try:
        import manimpango

        have = set(manimpango.list_fonts())
        for c in candidates:
            if c in have:
                return c
    except Exception:
        pass
    return candidates[-1]


SANS = _pick_font("Avenir Next", "Helvetica Neue", "Sans")
MONO = _pick_font("Menlo", "Monaco", "Monospace")
MATH_FONTSET = "cm"   # matplotlib mathtext fontset (Computer Modern look)


def txt(s: str, size: float = SIZE_BODY, color=TEXT, weight: str = NORMAL,
        font: str | None = None, **kw) -> Text:
    """Sans text (Avenir Next). weight: NORMAL, MEDIUM, SEMIBOLD, BOLD.
    Straight apostrophes inside words become typographic ones (isn't -> isn’t)."""
    s = re.sub(r"(?<=\w)'(?=\w)", "\u2019", s)
    return Text(s, font=font or SANS, font_size=size, color=color, weight=weight, **kw)


def mono(s: str, size: float = SIZE_CODE, color=TEXT, **kw) -> Text:
    """Monospace inline text (Menlo), e.g. a variable name."""
    return Text(s, font=MONO, font_size=size, color=color, **kw)


def headline(s: str, color=TEXT, size: float = SIZE_H1) -> Text:
    """Scene headline, placed at the top (below the chapter label)."""
    return txt(s, size=size, color=color, weight=SEMIBOLD).to_edge(UP, buff=0.75)


def text_baseline(t: Mobject) -> float:
    """Baseline y of a Text (most glyphs sit on it; descenders and dashes do not).
    For MathSVG / LiveNumber / Readout use their .baseline property."""
    if hasattr(t, "baseline") and not callable(getattr(t, "baseline")):
        return float(t.baseline)
    glyphs = [g for g in t.family_members_with_points()]
    if not glyphs:
        return float(t.get_bottom()[1])
    bs = np.array([g.get_bottom()[1] for g in glyphs])
    em = getattr(t, "font_size", 48) / 72
    tol = 0.03 * em
    counts = np.array([np.sum(np.abs(bs - b) < tol) for b in bs])
    best = bs[counts == counts.max()].min()
    return float(np.median(bs[np.abs(bs - best) < tol]))


def align_baselines(*mobs: Mobject, y: float | None = None):
    """Shift Text / MathSVG / LiveNumber mobjects so their baselines share y
    (default: the first one's baseline). Returns the mobjects as a VGroup."""
    if not mobs:
        return VGroup()
    y = text_baseline(mobs[0]) if y is None else y
    for m in mobs:
        m.shift(UP * (y - text_baseline(m)))
    return VGroup(*mobs)


def bullets(items: Sequence[str], size: float = SIZE_BODY, color=TEXT, dot_color=ACT,
            buff: float = 0.22) -> VGroup:
    """Left-aligned bullet list with even baseline pitch (VGroup of rows [dot, text])."""
    em = size / 72
    pitch = 1.2 * em + buff
    rows = VGroup()
    for k, it in enumerate(items):
        t = txt(it, size=size, color=color)
        t.move_to(ORIGIN, aligned_edge=LEFT)
        align_baselines(t, y=-k * pitch)  # even pitch regardless of ascenders/descenders
        d = Dot(radius=0.09 * em * 1.4, color=dot_color)
        d.move_to([t.get_left()[0] - 0.45 * em, -k * pitch + 0.3 * em, 0])
        rows.add(VGroup(d, t))
    return rows.center()


# =============================================================================
# Math: matplotlib mathtext -> SVG (glyphs as filled paths) -> SVGMobject
# =============================================================================
_MT_EM = 1000.0          # parse at 1000 px/em (sub-pixel rounding < 0.1% em)
_MATH_SCALE = 1.08       # CM x-height is smaller than Avenir's; match visually
_MATH_VERSION = "v3"
_MT_PARSER = None


def _mathtext_parser():
    global _MT_PARSER
    if _MT_PARSER is None:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.mathtext import MathTextParser

        _MT_PARSER = MathTextParser("path")
    return _MT_PARSER


def _path_d(verts: np.ndarray, codes: np.ndarray) -> str:
    out, i, n = [], 0, len(codes)
    f = lambda x, y: f"{x:.5f} {-y:.5f}"  # SVG y points down
    while i < n:
        c = codes[i]
        if c == 1:
            out.append("M " + f(*verts[i])); i += 1
        elif c == 2:
            out.append("L " + f(*verts[i])); i += 1
        elif c == 3:
            out.append("Q " + f(*verts[i]) + " " + f(*verts[i + 1])); i += 2
        elif c == 4:
            out.append("C " + f(*verts[i]) + " " + f(*verts[i + 1]) + " " + f(*verts[i + 2])); i += 3
        elif c == 79:
            out.append("Z"); i += 1
        else:
            i += 1
    return " ".join(out)


def _strip_dollars(expr: str) -> str:
    """Storyboard math strings come as '$...$'; accept both forms."""
    e = expr.strip()
    if len(e) >= 2 and e[0] == "$" and e[-1] == "$" and e.count("$") == 2:
        return e[1:-1]
    return e


def _math_build(expr: str) -> tuple[Path, dict]:
    """Render `expr` (mathtext, without $) to a cached SVG + sidecar JSON.

    Sidecar: items in left-to-right drawing order, each {"key", "src"} where key is
    "<font>:<charcode>" for glyphs or "rect" for rules (fraction bars, sqrt bar)
    and src is the glyph's index in mathtext's parse order (None for rects).
    """
    MATH_CACHE.mkdir(parents=True, exist_ok=True)
    expr = _strip_dollars(expr)
    h = hashlib.sha1(f"{_MATH_VERSION}|{MATH_FONTSET}|{expr}".encode()).hexdigest()[:20]
    svg_path, meta_path = MATH_CACHE / f"m_{h}.svg", MATH_CACHE / f"m_{h}.json"
    if svg_path.exists() and meta_path.exists():
        return svg_path, json.loads(meta_path.read_text())

    from matplotlib.font_manager import FontProperties
    from matplotlib.ft2font import LoadFlags

    prop = FontProperties(size=_MT_EM, math_fontfamily=MATH_FONTSET)
    try:
        parse = _mathtext_parser().parse(f"${expr}$", dpi=72, prop=prop)
    except ValueError as e:
        raise ValueError(f"mathtext cannot parse {expr!r}: {e}") from None
    items = []
    src = 0
    for font, fs, ccode, gidx, ox, oy in parse.glyphs:
        font.set_size(fs, 72)
        font.load_glyph(gidx, flags=LoadFlags.NO_HINTING)
        verts, codes = font.get_path()
        if len(codes) == 0:
            continue
        verts = (np.asarray(verts) + [ox, oy]) / _MT_EM
        items.append({"d": _path_d(verts, np.asarray(codes)), "key": f"{font.postscript_name}:{ccode}",
                      "src": src, "x0": float(verts[:, 0].min()), "x1": float(verts[:, 0].max())})
        src += 1
    for ox, oy, w, hh in parse.rects:
        x0, y0, x1, y1 = ox / _MT_EM, oy / _MT_EM, (ox + w) / _MT_EM, (oy + hh) / _MT_EM
        d = f"M {x0:.5f} {-y0:.5f} L {x1:.5f} {-y0:.5f} L {x1:.5f} {-y1:.5f} L {x0:.5f} {-y1:.5f} Z"
        items.append({"d": d, "key": "rect", "src": None, "x0": x0, "x1": x1})
    items.sort(key=lambda it: (round(it["x0"], 3), it["src"] if it["src"] is not None else 1e9))
    body = "\n".join(f'<path d="{it["d"]}" fill="#FFFFFF"/>' for it in items)
    svg_path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1">\n{body}\n</svg>\n')
    meta = {"expr": expr, "items": [{k: it[k] for k in ("key", "src", "x0", "x1")} for it in items]}
    meta_path.write_text(json.dumps(meta))
    return svg_path, meta


class MathSVG(SVGMobject):
    """An equation as an SVGMobject whose submobjects are glyphs (left to right).

    Attributes: expr, keys (glyph key per submobject). Methods:
      get_part(sub, occurrence=None) -> VGroup of the glyphs that render `sub`
      set_color_by_tex({sub: color}) -> self;  rules() -> fraction/sqrt bars; glyphs()
      baseline -> y of the text baseline;  align_baseline(other_or_y) -> self
    Works with Write, FadeIn, TransformMatchingShapes, ReplacementTransform and
    TransformMatchingGlyphs (keys by glyph identity, robust to size changes).
    """

    def __init__(self, expr: str, color=TEXT, font_size: float = SIZE_MATH, scale: float = 1.0,
                 tex_to_color: dict | None = None, **kwargs):
        expr = _strip_dollars(expr)
        svg_path, meta = _math_build(expr)
        super().__init__(str(svg_path), should_center=False, height=None, width=None,
                         stroke_width=0, **kwargs)
        self.expr = expr
        self._items = meta["items"]
        if len(self.submobjects) != len(self._items):
            logger.warning(f"math({expr!r}): {len(self.submobjects)} paths vs {len(self._items)} items")
        for sm, it in zip(self.submobjects, self._items):
            sm.glyph_key = it["key"]
        self.keys = [it["key"] for it in self._items]
        # SVG baseline is y=0; SVGMobject flips y about the centre, so baseline = 2*cy
        base = 2 * self.get_center()[1]
        self._depth_frac = (base - self.get_bottom()[1]) / max(self.height, 1e-9)
        self.em = font_size / 72 * _MATH_SCALE * scale   # scene units per em
        self.scale(self.em)
        self.center()
        self.set_fill(color, opacity=1).set_stroke(width=0)
        if tex_to_color:
            self.set_color_by_tex(tex_to_color)

    # ---- baseline -----------------------------------------------------------
    @property
    def baseline(self) -> float:
        return self.get_bottom()[1] + self._depth_frac * self.height

    def align_baseline(self, target) -> "MathSVG":
        y = target if isinstance(target, (int, float)) else getattr(target, "baseline")
        return self.shift(UP * (y - self.baseline))

    # ---- sub-expressions ------------------------------------------------------
    def _src_to_idx(self) -> dict:
        return {it["src"]: i for i, it in enumerate(self._items) if it["src"] is not None}

    def part_indices(self, sub: str) -> list[list[int]]:
        """Submobject indices for every occurrence of mathtext `sub` in this equation."""
        _, sub_meta = _math_build(sub)
        sub_glyphs = sorted((it for it in sub_meta["items"] if it["src"] is not None),
                            key=lambda it: it["src"])
        seq = [it["key"] for it in sub_glyphs]
        n_rects = sum(1 for it in sub_meta["items"] if it["src"] is None)
        full = sorted((it for it in self._items if it["src"] is not None), key=lambda it: it["src"])
        full_keys = [it["key"] for it in full]
        s2i = self._src_to_idx()
        hits = []
        if not seq:
            return hits
        for start in range(len(full_keys) - len(seq) + 1):
            if full_keys[start:start + len(seq)] == seq:
                idx = [s2i[full[start + k]["src"]] for k in range(len(seq))]
                if n_rects:
                    x0 = min(self._items[i]["x0"] for i in idx) - 1e-3
                    x1 = max(self._items[i]["x1"] for i in idx) + 1e-3
                    rects = [i for i, it in enumerate(self._items)
                             if it["src"] is None and it["x0"] >= x0 - 0.6 and it["x1"] <= x1 + 0.6]
                    idx += rects[:n_rects]
                hits.append(sorted(idx))
        return hits

    def get_part(self, sub: str, occurrence: int | None = None) -> VGroup:
        """Glyphs rendering `sub` (all occurrences, or the 0-based `occurrence`)."""
        hits = self.part_indices(sub)
        if not hits:
            logger.warning(f"math: {sub!r} not found in {self.expr!r}")
            return VGroup()
        if occurrence is not None:
            hits = [hits[occurrence]]
        return VGroup(*[self.submobjects[i] for h in hits for i in h])

    def rules(self) -> VGroup:
        """Horizontal rules: fraction bars and square-root overbars (left to right)."""
        return VGroup(*[sm for sm, it in zip(self.submobjects, self._items) if it["key"] == "rect"])

    def glyphs(self) -> VGroup:
        """All character glyphs (everything except rules)."""
        return VGroup(*[sm for sm, it in zip(self.submobjects, self._items) if it["key"] != "rect"])

    def set_color_by_tex(self, mapping: dict) -> "MathSVG":
        for sub, color in mapping.items():
            for h in self.part_indices(sub):
                for i in h:
                    self.submobjects[i].set_fill(color, opacity=1)
        return self


class _MathFunction:
    r"""math(expr, color=TEXT, scale=1.0, font_size=SIZE_MATH, tex_to_color=None) -> MathSVG

    LaTeX-free equation from matplotlib mathtext (no $ needed), e.g.
    math(r"\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}", tex_to_color=BN_COLORS)
    Supported (verified): \frac \dfrac (full-size) \sqrt \hat \bar \overline \sum_{}^{}
    _ ^ Greek \cdot \times \leftarrow \to \Rightarrow \approx \neq \leq \propto \infty
    \partial \nabla \mathrm{} \text{} \operatorname{} \mathbf{} \mathcal{} \mathbb{}
    \left( \right) \left[ \right] \{ \} \|x\| \% \tanh \ln \, \quad.
    NOT supported: \color, \begin{...} environments (cases/aligned/matrix), \substack.

    Because `from common import *` shadows the stdlib module name, attribute access
    falls through to stdlib math: math.sqrt(2), math.pi, math.erf(x) still work.
    """

    def __call__(self, expr: str, color=TEXT, scale: float = 1.0, font_size: float = SIZE_MATH,
                 tex_to_color: dict | None = None, **kwargs) -> MathSVG:
        return MathSVG(expr, color=color, font_size=font_size, scale=scale,
                       tex_to_color=tex_to_color, **kwargs)

    def __getattr__(self, name):
        return getattr(_math, name)


math = _MathFunction()


def math_row(*pieces, buff: float | None = None) -> VGroup:
    r"""Arrange MathSVG pieces (or LiveNumber) left to right on a shared baseline.
    Use to build equations whose parts animate separately:
    math_row(math(r"\hat{x}", color=ACT), math("="), math(r"\gamma", color=GAMMA))"""
    if buff is None:  # ~ TeX medium space, scaled to the first piece
        buff = 0.24 * getattr(pieces[0], "em", 0.6)
    g = VGroup(*pieces).arrange(RIGHT, buff=buff)
    align_baselines(*pieces)
    return g


class TransformMatchingGlyphs(TransformMatchingAbstractBase):
    """Like TransformMatchingShapes but matches glyphs by identity (font+char), so
    a glyph that changes size or moves (e.g. x -> x_i in a fraction) still morphs.
    Works on MathSVG or any VGroup of MathSVGs."""

    @staticmethod
    def get_mobject_parts(mobject: Mobject) -> list[Mobject]:
        parts = [m for m in mobject.get_family() if hasattr(m, "glyph_key")]
        return parts or mobject.submobjects

    @staticmethod
    def get_mobject_key(mobject: Mobject):
        k = getattr(mobject, "glyph_key", None)
        if k is not None:
            return k
        m = mobject.copy().center()
        m.set(height=1)
        return hash(np.round(m.points, 3).tobytes())


# Standard BatchNorm notation, written exactly as in script/storyboard.json
# (calligraphic B for the batch), + colour mapping for tex_to_color.
BN_MEAN = r"\mu_{\mathcal{B}} = \dfrac{1}{32}\sum_{i=1}^{32} x_i"
BN_VAR = r"\sigma_{\mathcal{B}}^{2} = \dfrac{1}{32}\sum_{i=1}^{32} \left(x_i - \mu_{\mathcal{B}}\right)^{2}"
BN_XHAT = r"\hat{x}_i = \dfrac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^{2} + \epsilon}}"
BN_Y = r"y_i = \gamma\,\hat{x}_i + \beta"
BN_RUN_MEAN = r"\mu_{\mathrm{run}} \leftarrow (1 - m)\,\mu_{\mathrm{run}} + m\,\mu_{\mathcal{B}}"
BN_RUN_VAR = r"\sigma^{2}_{\mathrm{run}} \leftarrow (1 - m)\,\sigma^{2}_{\mathrm{run}} + m\,\sigma^{2}_{\mathcal{B}}"
BN_COLORS = {
    r"x_i": ACT, r"x": ACT, r"\hat{x}_i": XHAT, r"\hat{x}": XHAT,
    r"\mu": STAT, r"\sigma": STAT, r"\mu_{\mathcal{B}}": STAT, r"\sigma_{\mathcal{B}}^{2}": STAT,
    r"\sigma_{\mathcal{B}}": STAT, r"\sigma^{2}_{\mathcal{B}}": STAT, r"\mu_B": STAT, r"\sigma_B^2": STAT,
    r"\mu_{\mathrm{run}}": RUN, r"\sigma^{2}_{\mathrm{run}}": RUN,
    r"\gamma": GAMMA, r"\beta": BETA, r"\epsilon": MUTED,
}


def bn_equations(font_size: float = SIZE_MATH, buff: float = 0.42) -> VGroup:
    """The four BatchNorm training-mode equations, colour-coded, left aligned on '='.
    Index: [0]=mean, [1]=variance, [2]=normalise, [3]=scale & shift."""
    rows = [math(e, font_size=font_size, tex_to_color=BN_COLORS)
            for e in (BN_MEAN, BN_VAR, BN_XHAT, BN_Y)]
    g = VGroup(*rows).arrange(DOWN, buff=buff)
    eq_x = None
    for r in rows:
        eqs = r.get_part("=")
        if len(eqs):
            if eq_x is None:
                eq_x = eqs[0].get_center()[0]
            r.shift(RIGHT * (eq_x - eqs[0].get_center()[0]))
    return g


# =============================================================================
# Live numbers (LaTeX-free DecimalNumber replacement)
# =============================================================================
_ATLAS: dict = {}
_ATLAS_CHARS = "0123456789.,−+%×=:/"


def _glyph_atlas(font: str) -> dict:
    """{char: (template VMobject at em=1, baseline at y=0, advance)} for `font`."""
    if font in _ATLAS:
        return _ATLAS[font]
    atlas = {}
    if font == "math":
        for ch in _ATLAS_CHARS:
            e = {"−": "-", "%": r"\%", "×": r"\times"}.get(ch, ch)
            m = MathSVG(e, font_size=72 / _MATH_SCALE)  # em = 1 unit
            m.shift(UP * -m.baseline)
            atlas[ch] = m
    else:
        ref = Text(_ATLAS_CHARS, font=font, font_size=72)  # em = 1 unit
        one = ref[1]  # flat-bottomed "1" sits on the baseline
        base = one.get_bottom()[1]
        for ch, g in zip(_ATLAS_CHARS, ref):
            g = g.copy().shift(UP * -base)
            atlas[ch] = g
    def flatten(m):  # one VMobject holding every contour of the glyph
        v = VMobject(stroke_width=0)
        for sm in m.family_members_with_points():
            v.append_points(sm.points)
        return v

    atlas = {ch: flatten(g) for ch, g in atlas.items()}
    digit_w = max(atlas[d].width for d in "0123456789")
    out = {}
    for ch, g in atlas.items():
        x0 = g.get_left()[0]
        g.shift(LEFT * x0)
        adv = digit_w if ch in "0123456789" else g.width
        pad = (adv - g.width) / 2 if ch in "0123456789" else 0.0
        g.shift(RIGHT * pad)
        out[ch] = (g, adv)
    _ATLAS[font] = out
    return out


class LiveNumber(VGroup):
    """A number that can change every frame without LaTeX (tabular digits).

        n = LiveNumber(0.0, fmt="{:.2f}", size=SIZE_LABEL, color=MU)
        n.set_value(1.5)                        # instant
        n.track(lambda: tracker.get_value())    # follow a ValueTracker / callable
        self.play(n.animate_value(3.0))         # count to 3.0
    `font="math"` uses the equation font (default), or pass SANS. `align` keeps the
    left/center/right edge fixed when the width changes. `.baseline` like MathSVG.
    """

    def __init__(self, value: float = 0.0, fmt: str = "{:.2f}", size: float = SIZE_LABEL,
                 color=TEXT, font: str = "math", align: str = "left", tracking: float = 0.04,
                 **kw):
        super().__init__(**kw)
        self.fmt, self.size, self.font, self.align = fmt, size, font, align
        self.tracking = tracking
        self.num_color = color
        self.value = None
        self._s = None
        self._scale = size / 72 * (_MATH_SCALE if font == "math" else 1.0)
        self._canon_h = 0.0      # height of the last build at em = 1
        self._depth_frac = 0.0   # (baseline - bottom) / height
        self._build(value, first=True)

    def _string(self, v: float) -> str:
        s = self.fmt(v) if callable(self.fmt) else self.fmt.format(v)
        if re.fullmatch(r"-0(\.0*)?%?", s):  # no "-0.0"
            s = s[1:]
        return s.replace("-", "−")

    def _build(self, v: float, first: bool = False):
        s = self._string(v)
        if not first and s == self._s:
            self.value = v
            return
        atlas = _glyph_atlas(self.font)
        glyphs, x = [], 0.0
        for ch in s:
            if ch == " ":
                x += 0.3
                continue
            if ch not in atlas:
                continue
            g, adv = atlas[ch]
            glyphs.append(g.copy().shift(RIGHT * x))
            x += adv + self.tracking
        new = VGroup(*glyphs)  # em = 1, baseline at y = 0, starts at x = 0
        if not len(new):
            new = VGroup(VMobject().set_points_as_corners([ORIGIN, ORIGIN + 0.001 * RIGHT]))
        canon_h, canon_bottom = max(new.height, 1e-6), new.get_bottom()[1]
        if not first and self._canon_h > 0 and len(self.submobjects):
            self._scale = self.height / self._canon_h   # respects user .scale()
            base_y = self.baseline
            anchor = {"left": self.get_left, "right": self.get_right, "center": self.get_center}[self.align]()[0]
        else:
            base_y, anchor = None, None
        new.scale(self._scale, about_point=ORIGIN)
        if anchor is not None:
            na = {"left": new.get_left, "right": new.get_right, "center": new.get_center}[self.align]()[0]
            new.shift(RIGHT * (anchor - na) + UP * base_y)
        # Reuse a pool of glyph objects (mutate points in place): replacing
        # submobjects mid-animation would leave stale glyphs in Manim's
        # moving-mobject list and draw old + new digits on top of each other.
        if first or not len(self.submobjects):
            for g in new:
                self.add(VMobject(fill_color=self.num_color, fill_opacity=1, stroke_width=0))
        while len(self.submobjects) < len(new):
            ref = self.submobjects[0]
            self.add(VMobject(fill_color=ref.get_fill_color(), fill_opacity=ref.get_fill_opacity(),
                              stroke_width=0))
        for k, g in enumerate(self.submobjects):
            if k < len(new):
                g.set_points(new[k].points.copy())
            else:
                g.clear_points()
        self._canon_h = canon_h
        self._depth_frac = -canon_bottom / canon_h
        self._s, self.value = s, v

    @property
    def baseline(self) -> float:
        return self.get_bottom()[1] + self._depth_frac * self.height

    def align_baseline(self, target):
        y = target if isinstance(target, (int, float)) else getattr(target, "baseline")
        return self.shift(UP * (y - self.baseline))

    def set_value(self, v: float) -> "LiveNumber":
        self._build(float(v))
        return self

    def get_value(self) -> float:
        return self.value

    def set_color(self, color, family=True):
        self.num_color = color
        return super().set_color(color, family)

    def track(self, getter: Callable[[], float] | ValueTracker) -> "LiveNumber":
        f = getter.get_value if isinstance(getter, ValueTracker) else getter
        self.add_updater(lambda m: m.set_value(f()))
        return self

    def animate_value(self, target: float, **kw) -> Animation:
        start = self.value

        def upd(m, a):
            m.set_value(start + (target - start) * a)

        return UpdateFromAlphaFunc(self, upd, **kw)


class Readout(VGroup):
    r"""Label + live value on one baseline, e.g. Readout(r"\mu", 0.0, color=MU) -> "mu = 0.00".
    `label` is mathtext. `.number` is the LiveNumber; set_value()/track() forward to it."""

    def __init__(self, label: str, value: float = 0.0, fmt: str = "{:.2f}", color=TEXT,
                 size: float = SIZE_LABEL, label_color=None, value_color=None, eq: str = "="):
        super().__init__()
        self.label = math(label + (f" {eq}" if eq else ""), font_size=size,
                          color=label_color or color)
        self.number = LiveNumber(value, fmt=fmt, size=size, color=value_color or color)
        self.number.next_to(self.label, RIGHT, buff=0.14 * size / 26)
        self.number.align_baseline(self.label)
        self.add(self.label, self.number)

    @property
    def baseline(self) -> float:
        return self.label.baseline

    def align_baseline(self, target):
        y = target if isinstance(target, (int, float)) else getattr(target, "baseline")
        return self.shift(UP * (y - self.baseline))

    def set_value(self, v):
        self.number.set_value(v)
        return self

    def track(self, getter):
        self.number.track(getter)
        return self


# =============================================================================
# Narration-synced scene
# =============================================================================
EST_WORDS_PER_SEC = 2.6   # af_heart @ 0.92 reads ~2.65 words/s; used before audio exists
EST_PAD = 0.5             # lead + tail silence added by tts.py


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", w.lower())


def _load_storyboard() -> dict | None:
    try:
        return json.loads(STORYBOARD.read_text())
    except Exception:
        return None


def _sb_chapter(sb: dict | None, chapter: str) -> dict | None:
    if not sb:
        return None
    chs = sb.get("chapters", sb) if isinstance(sb, dict) else sb
    if isinstance(chs, dict):
        chs = [dict(v, id=v.get("id", k)) for k, v in chs.items()]
    for ch in chs:
        cid = ch.get("id") or ch.get("chapter")
        if isinstance(cid, int):
            cid = f"ch{cid:02d}"
        if cid == chapter:
            return ch
    return None


def _beat_text(b: dict) -> str:
    for k in ("narration", "text", "vo", "voiceover", "script"):
        if b.get(k):
            return b[k]
    return ""


class Beat:
    """Handle for one narration beat (see NarratedScene.beat).

    dur        audio length in seconds (estimate if no audio yet)
    elapsed    seconds since the beat started;  remaining = dur - elapsed
    at(word)   seconds from beat start when `word` (or phrase) is spoken
    wait_until(word_or_seconds)   wait until that moment (no-op if already past)
    """

    def __init__(self, scene: "NarratedScene", beat_id: str, info: dict):
        self.scene, self.id = scene, beat_id
        self.dur: float = float(info["seconds"])
        self.text: str = info.get("text", "")
        self.words: list[dict] = info.get("words") or []
        self.has_audio: bool = bool(info.get("file"))
        self.start: float = scene.time

    @property
    def elapsed(self) -> float:
        return self.scene.time - self.start

    @property
    def remaining(self) -> float:
        return max(0.0, self.dur - self.elapsed)

    def at(self, phrase: str, nth: int = 1, end: bool = False) -> float:
        """Time (s, from beat start) of the nth occurrence of `phrase` (start, or end)."""
        target = [_norm_word(w) for w in phrase.split() if _norm_word(w)]
        alts = [target]
        try:  # the respelled form, e.g. "tanh" -> "tanch"
            import tts as _tts

            sp = [_norm_word(w) for w in _tts.apply_lexicon(phrase, engine="plain").split()]
            alts.append([w for w in sp if w])
        except Exception:
            pass
        if self.words:
            seq = [_norm_word(w["w"]) for w in self.words]
            count = 0
            for i in range(len(seq)):
                for alt in alts:
                    if alt and seq[i:i + len(alt)] == alt:
                        count += 1
                        if count == nth:
                            w = self.words[i + len(alt) - 1] if end else self.words[i]
                            return float(w["t1"] if end else w["t0"])
                        break
        else:  # estimate from word position in the storyboard text
            seq = [_norm_word(w) for w in self.text.split()]
            count = 0
            for i in range(len(seq)):
                if target and seq[i:i + len(target)] == target:
                    count += 1
                    if count == nth:
                        j = i + (len(target) if end else 0)
                        return min(self.dur, 0.1 + j / EST_WORDS_PER_SEC)
        logger.warning(f"beat {self.id}: phrase {phrase!r} not found; using beat end")
        return self.dur

    def wait_until(self, when: float | str, nth: int = 1) -> None:
        t = self.at(when, nth) if isinstance(when, str) else float(when)
        dt = t - self.elapsed
        if dt > 1e-3:
            self.scene.wait(dt)

    def __repr__(self):
        return f"Beat({self.id}, dur={self.dur:.2f}, audio={self.has_audio})"


class NarratedScene(Scene):
    """Scene whose timeline is driven by narration beats.

        class Ch03(NarratedScene):
            chapter = "ch03"
            def construct(self):
                with self.beat("b01") as b:
                    self.play(Create(x), run_time=0.3 * b.dur)

    Entering a beat adds audio/<chapter>/<beat>.wav at the current time; leaving it
    waits out the rest of the audio. Missing audio -> duration estimated from the
    storyboard word count (so scenes can be drafted first). Env var BEATS=b03,b04
    renders only those beats (others are skipped instantly, state still built).
    """

    chapter: str = ""
    beat_gap: float = 0.0   # extra silence after every beat (seconds)

    def setup(self):
        super().setup()
        self._manifest = {}
        man = AUDIO_DIR / self.chapter / "manifest.json"
        if self.chapter and man.exists():
            data = json.loads(man.read_text())
            entries = data.get("beats", data) if isinstance(data, dict) else data
            for e in entries:
                f = Path(e["file"])
                if not f.is_absolute():
                    f = man.parent / f
                self._manifest[e["beat"]] = dict(e, file=str(f))
        self._sb = _load_storyboard()
        self._sb_ch = _sb_chapter(self._sb, self.chapter)
        only = os.environ.get("BEATS", "").strip()
        self._only = {b.strip() for b in only.split(",") if b.strip()} or None
        self.chapter_label = None

    # ---- beat lookup --------------------------------------------------------
    def beat_info(self, beat_id: str) -> dict:
        if beat_id in self._manifest and Path(self._manifest[beat_id]["file"]).exists():
            return self._manifest[beat_id]
        text = ""
        if self._sb_ch:
            for i, b in enumerate(self._sb_ch.get("beats", []), 1):
                if (b.get("id") or b.get("beat") or f"b{i:02d}") == beat_id:
                    text = _beat_text(b)
        n = len(text.split())
        secs = n / EST_WORDS_PER_SEC + EST_PAD if n else 3.0
        if not text:
            logger.warning(f"{self.chapter}/{beat_id}: no audio and no storyboard text; using 3 s")
        return {"beat": beat_id, "file": None, "seconds": secs, "text": text, "words": []}

    @contextmanager
    def beat(self, beat_id: str, min_dur: float | None = None, gap: float | None = None):
        info = self.beat_info(beat_id)
        skip = self._only is not None and beat_id not in self._only
        self.next_section(f"{self.chapter}_{beat_id}", skip_animations=skip)
        b = Beat(self, beat_id, info)
        if min_dur:
            b.dur = max(b.dur, min_dur)
        if info.get("file") and not skip:
            self.add_narration(info["file"])
        yield b
        extra = self.beat_gap if gap is None else gap
        rest = b.dur + extra - b.elapsed
        if rest > 1 / 120:
            self.wait(rest)
        elif rest < -0.25:
            logger.warning(f"{self.chapter}/{beat_id}: visuals overran narration by {-rest:.2f}s")
        if skip:
            # skipped sections write no frames; rewind the clock so later audio lines up
            self.renderer.time = b.start

    def add_narration(self, wav: str, time_offset: float = 0.0) -> None:
        """add_sound that survives Manim's cache. Scene.add_sound is silently dropped
        when the previous play() was served from the partial-movie cache (the
        renderer is left in skip mode), so re-renders lost narration. Here we only
        skip for real reasons: skipped section, still image, or -n before range."""
        r = self.renderer
        try:
            fw = r.file_writer
            skip = (r._original_skipping_status or fw.sections[-1].skip_animations
                    or fw.output_spec.is_still
                    or (config.from_animation_number > 0 and r.num_plays < config.from_animation_number))
            if not skip:
                fw.add_sound(wav, self.time + time_offset, None)
        except AttributeError:  # different Manim internals: fall back
            self.add_sound(wav, time_offset)

    # ---- chapter furniture ----------------------------------------------------
    def chapter_meta(self) -> tuple[str, str, str]:
        ch = self._sb_ch or {}
        num = str(ch.get("number") or re.sub(r"\D", "", self.chapter) or "").lstrip("0") or "0"
        return num, ch.get("title", self.chapter), ch.get("subtitle", "")

    def title_card(self, number=None, title=None, subtitle=None, hold: float = 1.6,
                   label: bool = True):
        """Play the chapter title card, then shrink it into the corner chapter label."""
        n, t, s = self.chapter_meta()
        card = TitleCard(number or n, title or t, subtitle if subtitle is not None else s)
        self.play(card.intro(), run_time=1.6)
        self.wait(hold)
        if label:
            lab = ChapterLabel(number or n, title or t)
            self.play(card.outro(), FadeIn(lab, shift=0.1 * RIGHT), run_time=0.9)
            self.chapter_label = lab
        else:
            self.play(card.outro(), run_time=0.8)

    def set_chapter_label(self, number=None, title=None, animate: bool = True):
        n, t, _ = self.chapter_meta()
        lab = ChapterLabel(number or n, title or t)
        if animate:
            self.play(FadeIn(lab), run_time=0.5)
        else:
            self.add(lab)
        self.chapter_label = lab
        return lab

    def fade_all(self, run_time: float = 0.6, keep: Iterable[Mobject] = ()):
        """Fade out everything except the chapter label (and `keep`)."""
        keep = set(keep) | ({self.chapter_label} if self.chapter_label else set())
        mobs = [m for m in self.mobjects if m not in keep]
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=run_time)


# =============================================================================
# Component animation (mutates one component in place; no re-parenting)
# =============================================================================


class ComponentAnimation(Animation):
    """Animation that drives `owner` through update(owner, alpha).

    Temporary helpers (`temps`, e.g. a travelling dot) are attached to owner while
    the animation runs and removed afterwards. Unlike AnimationGroup/LaggedStart of
    sub-part animations, this never re-parents the component's parts into a new
    top-level Group (which changes z-order and can leave faded helpers behind).
    """

    def __init__(self, owner: Mobject, update: Callable, temps: Sequence[Mobject] = (),
                 on_finish: Callable | None = None, **kw):
        self._update, self._temps, self._on_finish = update, list(temps), on_finish
        for t in self._temps:
            owner.add(t)
        kw.setdefault("rate_func", linear)
        super().__init__(owner, **kw)

    def create_starting_mobject(self) -> Mobject:
        return Mobject()

    def interpolate_mobject(self, alpha: float) -> None:
        self._update(self.mobject, self.rate_func(alpha))

    def clean_up_from_scene(self, scene) -> None:
        super().clean_up_from_scene(scene)
        for t in self._temps:
            self.mobject.remove(t)
        if self._on_finish:
            self._on_finish(self.mobject)


# =============================================================================
# Small layout helpers
# =============================================================================


def panel(mob: Mobject, buff: float = 0.3, color=PANEL, stroke=GRID, radius: float = 0.18,
          opacity: float = 1.0) -> RoundedRectangle:
    """Rounded card behind `mob` (returned separately; add it before mob)."""
    r = RoundedRectangle(width=mob.width + 2 * buff, height=mob.height + 2 * buff,
                         corner_radius=radius, fill_color=color, fill_opacity=opacity,
                         stroke_color=stroke, stroke_width=1.5)
    return r.move_to(mob)


def pill(label: str, color=ACT, size: float = SIZE_SMALL, filled: bool = False) -> VGroup:
    """Small rounded tag: tinted fill + coloured outline + text."""
    t = txt(label, size=size, color=BG if filled else color, weight=SEMIBOLD)
    r = RoundedRectangle(width=t.width + 0.36 * size / 22, height=t.height + 0.24 * size / 22,
                         corner_radius=0.5 * (t.height + 0.24 * size / 22),
                         fill_color=color, fill_opacity=1 if filled else 0.14,
                         stroke_color=color, stroke_width=1.5)
    return VGroup(r.move_to(t), t)


def focus_box(mob: Mobject, color=HILITE, buff: float = 0.12, width: float = 3,
              radius: float = 0.1) -> SurroundingRectangle:
    return SurroundingRectangle(mob, color=color, buff=buff, stroke_width=width,
                                corner_radius=radius)


def underline(mob: Mobject, color=HILITE, buff: float = 0.08, width: float = 3) -> Line:
    return Line(mob.get_corner(DL), mob.get_corner(DR), color=color,
                stroke_width=width).shift(DOWN * buff)


def arrow(start, end, color=DIM, buff: float = 0.08, width: float = 3,
          tip: float = 0.16) -> Arrow:
    s = start.get_center() if isinstance(start, Mobject) else np.array(start)
    e = end.get_center() if isinstance(end, Mobject) else np.array(end)
    a = Arrow(s, e, buff=buff, color=color, stroke_width=width,
              max_tip_length_to_length_ratio=0.5, tip_length=tip)
    return a


def callout(text: str, target: Mobject, direction=UP, color=HILITE, size: float = SIZE_SMALL,
            buff: float = 0.35) -> VGroup:
    """Text label with a short pointer line to `target`."""
    t = txt(text, size=size, color=color)
    t.next_to(target, direction, buff=buff)
    a = Line(t.get_edge_center(-direction), target.get_edge_center(direction), color=color,
             stroke_width=2, buff=0.06)
    return VGroup(t, a)


def dim(*mobs: Mobject, opacity: float = 0.25) -> AnimationGroup:
    """Animation that fades the given mobjects to `opacity` (focus on others)."""
    return AnimationGroup(*[m.animate.set_opacity(opacity) for m in mobs])


def value_color(v: float, vmax: float = 2.5):
    """Diverging colour for a value: DATA_NEG <- PANEL_2 (0) -> DATA_POS."""
    t = float(np.clip(v / vmax, -1, 1))
    c = DATA_POS if t >= 0 else DATA_NEG
    return interpolate_color(ManimColor(PANEL_2), ManimColor(c), abs(t) ** 0.75)


def gaussian_pdf(x, mu: float = 0.0, sigma: float = 1.0):
    return np.exp(-0.5 * ((np.asarray(x) - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


TANH_SAT = 0.97                           # |tanh| above this counts as saturated
TANH_SAT_X = float(np.arctanh(TANH_SAT))  # = 2.092: |x| beyond this saturates


def gauss_fraction_within(a: float, sigma: float) -> float:
    """P(|X| < a) for X ~ N(0, sigma^2)."""
    return _math.erf(a / (sigma * _math.sqrt(2)))


def load_precomputed(name: str):
    """Load VD/precomputed/<name>.json (real numbers from David's model)."""
    p = PRECOMPUTED / (name if name.endswith(".json") else f"{name}.json")
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; available: {sorted(x.name for x in PRECOMPUTED.glob('*.json'))}")
    return json.loads(p.read_text())


# =============================================================================
# Axes without LaTeX
# =============================================================================


def _fmt_tick(v: float) -> str:
    s = f"{v:g}"
    return s.replace("-", "−")


def make_axes(x_range=(-4, 4, 1), y_range=(-1, 1, 0.5), width: float = 6, height: float = 3,
              x_labels: Sequence[float] | None = None, y_labels: Sequence[float] | None = None,
              x_title: str | None = None, y_title: str | None = None, color=AXIS,
              label_size: float = SIZE_TINY, grid: bool = False) -> Axes:
    """Axes with Text tick labels (ax.tick_labels) and optional titles (ax.titles).
    Use ax.c2p(x, y) / ax.plot(f, color=...) as usual."""
    ax = Axes(x_range=list(x_range), y_range=list(y_range), x_length=width, y_length=height,
              tips=False, axis_config={"color": color, "stroke_width": 2, "include_ticks": True,
                                       "tick_size": 0.05, "include_numbers": False})
    labels = VGroup()
    for v in x_labels or []:
        labels.add(txt(_fmt_tick(v), size=label_size, color=DIM).next_to(ax.c2p(v, y_range[0]) if y_range[0] > 0 else ax.x_axis.n2p(v), DOWN, buff=0.14))
    for v in y_labels or []:
        labels.add(txt(_fmt_tick(v), size=label_size, color=DIM).next_to(ax.y_axis.n2p(v), LEFT, buff=0.14))
    ax.tick_labels = labels
    ax.add(labels)
    titles = VGroup()
    if x_title:
        titles.add(txt(x_title, size=SIZE_SMALL, color=DIM).next_to(ax.x_axis, DOWN, buff=0.5))
    if y_title:
        titles.add(txt(y_title, size=SIZE_SMALL, color=DIM).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=0.55))
    ax.titles = titles
    ax.add(titles)
    if grid:
        g = VGroup()
        for v in np.arange(y_range[0], y_range[1] + 1e-9, y_range[2]):
            g.add(Line(ax.c2p(x_range[0], v), ax.c2p(x_range[1], v), color=GRID, stroke_width=1))
        ax.add_to_back(g)
    return ax


# =============================================================================
# tanh_rail: tanh plot with saturation bands, input + output distributions
# =============================================================================


class TanhPlot(VGroup):
    """The tanh_rail motif (storyboard): INK tanh on x in [-x_max, x_max], y in [-1, 1],
    DANGER bands |x| > 2.09 (|tanh| > 0.97) at 25%, an input distribution under the
    plot and a vertical output histogram on the right.

        rail = TanhPlot(inputs=np.random.randn(5000))           # std-1 Gaussian in
        self.play(FadeIn(rail))
        self.play(rail.feed(xs[:60]), run_time=4)                # dots rise, hit tanh, slide right
        self.play(rail.animate_inputs(xs * 3), run_time=2)       # morph in + out together

    Parts: ax, curve, zones, zone_label, thresh_lines, guides, grad_curve (if show_grad),
    curve_label, in_hist (Histogram, if inputs given), out_hist (vertical Histogram of
    tanh(inputs), if outputs), title. Methods: c2p, point_on_curve, sample_dots,
    project, feed, set_inputs, animate_inputs.
    """

    def __init__(self, x_max: float = 6.0, width: float = 7.0, height: float = 3.0,
                 show_zones: bool = True, zone_label: bool = True, show_grad: bool = False,
                 inputs=None, outputs: bool = True, in_bins: int = 60, out_bins: int = 30,
                 in_color=ACT, out_color=ACT, curve_color=INK, thresh_x: float = TANH_SAT_X,
                 title: str | None = None, in_height: float = 0.8, out_width: float = 1.3,
                 in_y_max: float | None = None, out_y_max: float | None = None):
        super().__init__()
        self.thresh_x, self.x_max = thresh_x, x_max
        ticks = [v for v in range(-int(x_max), int(x_max) + 1, 2) if v != 0]
        self.ax = make_axes((-x_max, x_max, 1), (-1.15, 1.15, 0.5), width, height, x_labels=ticks)
        ax = self.ax
        ylab = VGroup(*[txt(_fmt_tick(v), size=SIZE_TINY, color=DIM).next_to(ax.c2p(-x_max, v), LEFT, buff=0.15)
                        for v in (-1, 1)])
        ax.tick_labels.add(*ylab)
        ax.add(ylab)
        self.guides = VGroup(*[DashedLine(ax.c2p(-x_max, y), ax.c2p(x_max, y), color=GRID,
                                          stroke_width=1.5, dash_length=0.08) for y in (-1, 1)])
        self.zones, self.thresh_lines = VGroup(), VGroup()
        self.zone_label = VGroup()
        if show_zones:
            for sgn in (-1, 1):
                x0, x1 = sorted([sgn * thresh_x, sgn * x_max])
                self.zones.add(Polygon(ax.c2p(x0, -1.15), ax.c2p(x1, -1.15), ax.c2p(x1, 1.15), ax.c2p(x0, 1.15),
                                       stroke_width=0, fill_color=DANGER, fill_opacity=0.25))
                self.thresh_lines.add(DashedLine(ax.c2p(sgn * thresh_x, -1.15), ax.c2p(sgn * thresh_x, 1.15),
                                                 color=DANGER, stroke_width=1.5, stroke_opacity=0.8,
                                                 dash_length=0.07))
            if zone_label:
                self.zone_label = txt("saturated: |tanh| > 0.97", size=SIZE_TINY, color=DANGER)
                self.zone_label.next_to(ax.c2p(x_max, 1.15), UP, buff=0.12).align_to(self.zones[1], RIGHT)
        self.curve = ax.plot(np.tanh, x_range=[-x_max, x_max, 0.02], color=curve_color, stroke_width=4.5)
        self.grad_curve = VGroup()
        if show_grad:
            g = ax.plot(lambda x: 1 - np.tanh(x) ** 2, x_range=[-x_max, x_max, 0.02], color=GRAD, stroke_width=3.5)
            self.grad_label = math(r"1-\mathrm{tanh}^2(x)", font_size=SIZE_SMALL, color=GRAD)
            self.grad_label.next_to(ax.c2p(-0.75, 0.62), LEFT, buff=0.12)
            self.grad_curve = VGroup(g, self.grad_label)
        self.curve_label = math(r"\tanh(x)", font_size=SIZE_SMALL, color=curve_color)
        # empty lower-right quadrant, clear of the curve, the bands and the gradient bump
        self.curve_label.move_to(ax.c2p(min(1.25, 0.55 * thresh_x), -0.55))
        self.title = txt(title, size=SIZE_SMALL, color=DIM).next_to(ax, UP, buff=0.45) if title else VGroup()
        self.add(self.zones, self.thresh_lines, self.guides, ax, self.curve, self.grad_curve,
                 self.curve_label, self.zone_label, self.title)
        # distributions
        self.in_hist = VGroup()
        self.out_hist = VGroup()
        if inputs is not None:
            vals = np.asarray(inputs, float)
            self.in_hist = Histogram(vals, x_range=(-x_max, x_max), bins=in_bins, width=width, height=in_height,
                                     color=in_color, sat_x=thresh_x, x_ticks=[], y_max=in_y_max, bar_gap=0.12)
            self.in_hist.move_to(ax.c2p(0, -1.15), aligned_edge=UP).shift(DOWN * 0.55)
            self.in_hist.shift(RIGHT * (ax.c2p(-x_max, 0)[0] - self.in_hist.axis_line.get_start()[0]))
            self.add(self.in_hist)
            if outputs:
                self.out_hist = Histogram(np.tanh(vals), x_range=(-1, 1), bins=out_bins, width=ax.c2p(0, 1)[1] - ax.c2p(0, -1)[1],
                                          height=out_width, color=out_color, sat_x=TANH_SAT, x_ticks=[],
                                          y_max=out_y_max, vertical=True, bar_gap=0.12)
                a = self.out_hist.axis_line.get_start()
                self.out_hist.shift(ax.c2p(x_max, -1) + RIGHT * 0.45 - a)
                self.add(self.out_hist)

    def c2p(self, x, y):
        return self.ax.c2p(x, y)

    def point_on_curve(self, x: float):
        return self.ax.c2p(float(np.clip(x, -self.x_max, self.x_max)), float(np.tanh(x)))

    def sample_dots(self, xs: Sequence[float], on: str = "axis", radius: float = 0.05,
                    opacity: float = 0.9) -> VGroup:
        """Dots for samples xs: on='axis' (y=0), 'curve', or 'input' (top of in_hist)."""
        dots = VGroup()
        for x in xs:
            xc = float(np.clip(x, -self.x_max, self.x_max))
            sat = abs(x) > self.thresh_x
            if on == "curve":
                p = self.point_on_curve(xc)
            elif on == "input" and len(self.in_hist):
                p = self.in_hist.x_to_point(xc) + UP * 0.08
            else:
                p = self.ax.c2p(xc, 0)
            dots.add(Dot(p, radius=radius, color=DANGER if sat else ACT, fill_opacity=opacity))
        return dots

    def project(self, dots: VGroup, xs: Sequence[float], lag_ratio: float = 0.02, **kw) -> Animation:
        return LaggedStart(*[d.animate.move_to(self.point_on_curve(x)) for d, x in zip(dots, xs)],
                           lag_ratio=lag_ratio, **kw)

    def feed(self, xs: Sequence[float], radius: float = 0.05, grow_output: bool = True, **kw) -> Animation:
        """Sampled dots rise from the input distribution to the curve, then slide right
        onto the output histogram (which grows from empty to its full shape as they land).
        Plays as one animation on the rail (kw -> run_time, rate_func)."""
        xs = [float(x) for x in xs]
        n = len(xs)
        dots = [Dot(radius=radius, fill_opacity=0) for _ in xs]
        starts = [(self.in_hist.x_to_point(float(np.clip(x, -self.x_max, self.x_max))) + UP * 0.06)
                  if len(self.in_hist) else self.ax.c2p(float(np.clip(x, -self.x_max, self.x_max)), -1.15)
                  for x in xs]
        mids = [self.point_on_curve(x) for x in xs]
        has_out = len(self.out_hist) > 0
        ends = [(self.out_hist.x_to_point(float(np.tanh(x))) + RIGHT * 0.05) if has_out else m + RIGHT * 1.0
                for x, m in zip(xs, mids)]
        cols = [DANGER if abs(x) > self.thresh_x else ACT for x in xs]
        life = 0.45
        out_h1 = self.out_hist.heights.copy() if has_out else None

        def update(m, a):
            landed = 0
            for k, (d, p0, p1, p2, c) in enumerate(zip(dots, starts, mids, ends, cols)):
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
                d.move_to(pos).set_fill(c, opacity=min(1.0, t / 0.08, (1 - t) / 0.06))
            if has_out and grow_output:
                f = landed / max(n, 1)
                self.out_hist._apply(out_h1 * f, *self._out_stats())

        def finish(m):
            if has_out:
                self.out_hist._apply(out_h1, *self._out_stats())

        return ComponentAnimation(self, update, temps=dots, on_finish=finish, **kw)

    def _out_stats(self):
        h = self.out_hist
        return h.mu, h.sigma, h.sat

    def set_inputs(self, values) -> "TanhPlot":
        if len(self.in_hist):
            self.in_hist.set_data(values)
        if len(self.out_hist):
            self.out_hist.set_data(np.tanh(np.asarray(values, float)))
        return self

    def animate_inputs(self, values, **kw) -> Animation:
        """Morph the input distribution and the output tanh(values) together."""
        anims = []
        if len(self.in_hist):
            anims.append(self.in_hist.animate_data(values))
        if len(self.out_hist):
            anims.append(self.out_hist.animate_data(np.tanh(np.asarray(values, float))))
        return AnimationGroup(*anims, **kw)


# =============================================================================
# Data-driven histogram
# =============================================================================


class Histogram(VGroup):
    """Histogram whose bars morph between distributions (real data or counts).

        h = Histogram(np.random.randn(5000) * 3, x_range=(-6, 6), bins=48,
                      gaussian=True, stats=True, sat_x=TANH_SAT_X)
        self.play(h.animate_data(new_values), run_time=2)
        self.play(h.sweep([d0, d1, d2, d3]), run_time=6)   # through a sequence

    Bars beyond +-sat_x are coloured DANGER (sat_x=None disables). Values outside
    x_range are clipped into the edge bins (clip=True). y is density; y_max is fixed
    at construction (from the first data x 1.15 unless given) so morphs compare.
    Parts: bars, axis_line, tick_marks, tick_labels, gauss (overlay), mean_line,
    stats (mu/sigma Readouts: mu_readout, sd_readout), sat_readout, label.
    Safe to move/scale the whole group; geometry follows axis_line.
    """

    def __init__(self, data=None, x_range=(-4, 4), bins: int = 48, width: float = 5.0,
                 height: float = 2.4, color=ACT, y_max: float | None = None, clip: bool = True,
                 gaussian: bool = False, mean_line: bool = False, stats: bool = False,
                 sat_x: float | None = None, sat_readout: bool = False, x_ticks=None,
                 label: str | None = None, bar_gap: float = 0.14, fill_opacity: float = 0.9,
                 counts=None, stat_size: float = SIZE_SMALL, tick_size: float = SIZE_TINY,
                 gauss_color=INK, vertical: bool = False):
        super().__init__()
        self.vertical = vertical
        self.x0, self.x1 = map(float, x_range)
        self.nb, self.w, self.h = bins, float(width), float(height)
        self.edges = np.linspace(self.x0, self.x1, bins + 1)
        self.centers = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.clip, self.color, self.sat_x = clip, color, sat_x
        self.bar_gap, self.fill_opacity = bar_gap, fill_opacity
        self.mu, self.sigma, self.sat = 0.0, 1.0, 0.0
        # a bar is "saturated" (DANGER) if >= 40% of its bin lies beyond +-sat_x
        e0, e1 = self.edges[:-1], self.edges[1:]
        if sat_x:
            ov = np.clip(e1 - np.maximum(e0, sat_x), 0, None) + np.clip(np.minimum(e1, -sat_x) - e0, 0, None)
            self.sat_mask = ov / (e1 - e0) >= 0.4
        else:
            self.sat_mask = np.zeros(bins, bool)
        has = data is not None or counts is not None
        hts = self._heights(data, counts) if has else np.zeros(bins)
        self.y_max = float(y_max or (hts.max() * 1.15 if hts.max() > 0 else 1.0))
        self.heights = hts
        # data axis along u, bars grow along n (horizontal: u=RIGHT, n=UP; vertical: u=UP, n=RIGHT)
        u, n = (UP, RIGHT) if vertical else (RIGHT, UP)
        o = -u * width / 2 - n * height / 2
        P = lambda x, y=0.0: o + u * (x - self.x0) / (self.x1 - self.x0) * width + n * y
        out = LEFT if vertical else DOWN  # tick side
        self.axis_line = Line(P(self.x0), P(self.x1), color=AXIS, stroke_width=2)
        self.bars = VGroup(*[Rectangle(width=0.1, height=0.1, stroke_width=0) for _ in range(bins)])
        ticks = x_ticks if x_ticks is not None else self._auto_ticks()
        self.tick_marks = VGroup(*[Line(P(t), P(t) + out * 0.06, color=AXIS, stroke_width=2) for t in ticks])
        self.tick_labels = VGroup(*[txt(_fmt_tick(t), size=tick_size, color=DIM).next_to(P(t), out, buff=0.12)
                                    for t in ticks])
        self.add(self.bars, self.axis_line, self.tick_marks, self.tick_labels)
        self.gauss = None
        if gaussian:
            self.gauss = VMobject(stroke_color=gauss_color, stroke_width=3, stroke_opacity=0.9)
            self.add(self.gauss)
        self.mean_line = None
        if mean_line:
            self.mean_line = DashedLine(P(0), P(0, height), color=MU, stroke_width=2.5, dash_length=0.08)
            self.add(self.mean_line)
        top = P(self.x1, height)
        self.stats = VGroup()
        if stats:
            self.mu_readout = Readout(r"\mu", 0.0, fmt="{:.2f}", color=MU, size=stat_size)
            self.sd_readout = Readout(r"\sigma", 1.0, fmt="{:.2f}", color=SIGMA, size=stat_size)
            self.stats = VGroup(self.mu_readout, self.sd_readout).arrange(RIGHT, buff=0.45)
            self.sd_readout.align_baseline(self.mu_readout.label)
            self.stats.move_to(top, aligned_edge=DR).shift(UP * 0.12)
            self.add(self.stats)
        self.sat_readout = VGroup()
        if sat_readout:
            lab = txt("saturated", size=stat_size, color=DANGER)
            num = LiveNumber(0.0, fmt="{:.1f}%", size=stat_size, color=DANGER, font=SANS)
            num.next_to(lab, RIGHT, buff=0.12).align_to(lab, DOWN)
            self.sat_number = num
            self.sat_readout = VGroup(lab, num).move_to(P(self.x0, height), aligned_edge=DL).shift(UP * 0.12)
            self.add(self.sat_readout)
        self.label = VGroup()
        if label:
            self.label = txt(label, size=SIZE_SMALL, color=DIM).next_to(self.tick_labels, DOWN, buff=0.2)
            self.add(self.label)
        self._stats_from(data, counts)
        self._apply(self.heights, self.mu, self.sigma, self.sat)

    # ---- geometry (always derived from the current axis_line) -----------------
    def _frame(self):
        """(origin, unit data direction u, unit bar direction n, scale k) from axis_line."""
        a, b = self.axis_line.get_start(), self.axis_line.get_end()
        L = float(np.linalg.norm(b - a))
        u = (b - a) / max(L, 1e-9)
        n = np.array([-u[1], u[0], 0.0]) * (-1 if self.vertical else 1)
        return a, u, n, L / self.w

    def x_to_point(self, x: float, y: float = 0.0):
        """Scene point for data x (and density y); works after moves/scales."""
        a, u, n, k = self._frame()
        return (a + u * (x - self.x0) / (self.x1 - self.x0) * self.w * k
                + n * min(y / self.y_max, 1.06) * self.h * k)

    def _auto_ticks(self):
        span = self.x1 - self.x0
        step = 1 if span <= 6 else 2 if span <= 12 else 5
        return [float(t) for t in np.arange(np.ceil(self.x0 / step) * step, self.x1 + 1e-9, step)]

    def _heights(self, data=None, counts=None) -> np.ndarray:
        if counts is not None:
            c = np.asarray(counts, dtype=float)
            if len(c) != self.nb:
                raise ValueError(f"counts has {len(c)} bins, histogram has {self.nb}")
            tot = c.sum()
        else:
            d = np.asarray(data, dtype=float).ravel()
            if self.clip:
                d = np.clip(d, self.edges[0] + 1e-9, self.edges[-1] - 1e-9)
            c, _ = np.histogram(d, bins=self.edges)
            tot = len(d)
        bw = self.edges[1] - self.edges[0]
        return c / max(tot, 1) / bw  # density

    def _stats_of(self, data=None, counts=None, mean=None, std=None, sat=None):
        if data is not None:
            d = np.asarray(data, dtype=float).ravel()
            mu, sd = float(d.mean()), float(d.std())
            st = float((np.abs(d) > self.sat_x).mean() * 100) if self.sat_x else 0.0
        elif counts is not None:
            c = np.asarray(counts, float)
            p = c / max(c.sum(), 1)
            mu = float((p * self.centers).sum())
            sd = float(np.sqrt((p * (self.centers - mu) ** 2).sum()))
            st = float(p[np.abs(self.centers) > self.sat_x].sum() * 100) if self.sat_x else 0.0
        else:
            mu, sd, st = self.mu, self.sigma, self.sat
        return (mean if mean is not None else mu, std if std is not None else sd,
                sat if sat is not None else st)

    def _stats_from(self, data=None, counts=None, mean=None, std=None, sat=None):
        self.mu, self.sigma, self.sat = self._stats_of(data, counts, mean, std, sat)

    def _apply(self, hts, mu, sigma, sat):
        a, u, n, k = self._frame()
        bw = self.w * k / self.nb
        for i, (bar, hv) in enumerate(zip(self.bars, hts)):
            p0 = a + u * (i * bw + bw * self.bar_gap / 2)
            p1 = a + u * ((i + 1) * bw - bw * self.bar_gap / 2)
            hh = n * max(min(hv / self.y_max, 1.06) * self.h * k, 0.004)
            bar.set_points_as_corners([p0, p1, p1 + hh, p0 + hh, p0])
            c = DANGER if self.sat_mask[i] else self.color
            bar.set_fill(c, opacity=self.fill_opacity).set_stroke(width=0)
        if self.gauss is not None:
            xs = np.linspace(self.x0, self.x1, 160)
            ys = gaussian_pdf(xs, mu, max(sigma, 1e-3))
            self.gauss.set_points_smoothly([self.x_to_point(x, y) for x, y in zip(xs, ys)])
        if self.mean_line is not None:
            p0 = self.x_to_point(float(np.clip(mu, self.x0, self.x1)))
            self.mean_line.put_start_and_end_on(p0, p0 + n * self.h * k * 1.02)
        if len(self.stats):
            self.mu_readout.set_value(mu)
            self.sd_readout.set_value(sigma)
        if len(self.sat_readout):
            self.sat_number.set_value(sat)
        self.heights = np.asarray(hts, float)
        self.mu, self.sigma, self.sat = mu, sigma, sat

    # ---- public API -------------------------------------------------------------
    def set_data(self, data=None, counts=None, mean=None, std=None, sat=None) -> "Histogram":
        """Jump to new data instantly (raw values, or `counts` per bin)."""
        hts = self._heights(data, counts)
        self._apply(hts, *self._stats_of(data, counts, mean, std, sat))
        return self

    def morph_fn(self, data=None, counts=None, mean=None, std=None, sat=None) -> Callable[[float], None]:
        """f(alpha) that morphs from the current state to the new data (for composing
        several histograms into one ComponentAnimation)."""
        h0, s0 = self.heights.copy(), (self.mu, self.sigma, self.sat)
        h1 = self._heights(data, counts)
        s1 = self._stats_of(data, counts, mean, std, sat)

        def f(a):
            self._apply(h0 + (h1 - h0) * a, *[x0 + (x1 - x0) * a for x0, x1 in zip(s0, s1)])

        return f

    def animate_data(self, data=None, counts=None, mean=None, std=None, sat=None, **kw) -> Animation:
        """Morph bars, overlay and readouts to new data. kw -> run_time, rate_func.
        mean/std/sat override the readouts (e.g. exact values from precomputed JSON)."""
        f = self.morph_fn(data, counts, mean, std, sat)
        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, lambda m, a: f(a), **kw)

    def sweep(self, datasets: Sequence, counts: bool = False, **kw) -> Animation:
        """Morph through a sequence of datasets (or count arrays if counts=True),
        e.g. activations at successive training steps; equal time per step."""
        H, S = [self.heights.copy()], [(self.mu, self.sigma, self.sat)]
        for d in datasets:
            H.append(self._heights(None, d) if counts else self._heights(d))
            S.append(self._stats_of(None, d) if counts else self._stats_of(d))
        n = len(H) - 1

        def upd(m, a):
            k = min(int(a * n), n - 1)
            f = a * n - k
            st = [x0 + (x1 - x0) * f for x0, x1 in zip(S[k], S[k + 1])]
            m._apply(H[k] + (H[k + 1] - H[k]) * f, *st)

        return UpdateFromAlphaFunc(self, upd, **kw)


# =============================================================================
# Per-layer histogram row
# =============================================================================


class HistogramRow(VGroup):
    """A row of small histograms, one per layer, with labels and live readouts.

        row = HistogramRow(list_of_arrays, x_range=(-1, 1), sat_x=TANH_SAT)
        self.play(row.animate_data(new_list), run_time=2)
    Parts: hists[i] (Histogram), labels, readouts. readout = "sat" (% beyond
    +-sat_x, red when > 5%) | "std" | None. Shared y scale across layers.
    """

    def __init__(self, datasets: Sequence, x_range=(-1, 1), bins: int = 30, width: float = 1.5,
                 height: float = 1.1, buff: float = 0.3, sat_x: float | None = TANH_SAT,
                 labels: str | Sequence[str] | None = "layer {}", readout: str | None = "sat",
                 color=ACT, y_max: float | None = None, x_ticks=None):
        super().__init__()
        x_ticks = x_ticks if x_ticks is not None else [x_range[0], 0, x_range[1]]
        self.hists = VGroup()
        for d in datasets:
            self.hists.add(Histogram(d, x_range=x_range, bins=bins, width=width, height=height,
                                     color=color, sat_x=sat_x, y_max=y_max, x_ticks=x_ticks,
                                     bar_gap=0.18, tick_size=SIZE_TINY))
        if y_max is None:  # shared y scale so layers are comparable
            ym = max(h.heights.max() for h in self.hists) * 1.12
            for h in self.hists:
                h.y_max = ym
                h._apply(h.heights, h.mu, h.sigma, h.sat)
        self.hists.arrange(RIGHT, buff=buff, aligned_edge=DOWN)
        self.labels = VGroup()
        if labels:
            names = ([labels.format(i + 1) for i in range(len(datasets))] if isinstance(labels, str)
                     else list(labels))
            base_y = min(h.tick_labels.get_bottom()[1] for h in self.hists) - 0.16 - SIZE_SMALL / 72 * 0.72
            for h, n in zip(self.hists, names):
                lab = txt(n, size=SIZE_SMALL, color=DIM).set_x(h.axis_line.get_center()[0])
                self.labels.add(align_baselines(lab, y=base_y)[0])
        self.readout_kind = readout
        self.readouts = VGroup()
        self._readout_fns = []
        if readout:
            for h in self.hists:
                if readout == "sat":
                    n = LiveNumber(h.sat, fmt="{:.0f}%", size=SIZE_SMALL, font=SANS, align="center",
                                   color=DANGER if h.sat > 5 else DIM)
                elif readout == "both":  # "std 0.65  3%"
                    n = LiveNumber(0, fmt=lambda v, h=h: f"{h.sigma:.2f}  {h.sat:.0f}%", size=SIZE_TINY,
                                   font=SANS, align="center", color=DANGER if h.sat > 5 else DIM)
                else:
                    n = LiveNumber(h.sigma, fmt="{:.2f}", size=SIZE_SMALL, align="center", color=DIM)
                top = h.x_to_point(0.5 * (h.x0 + h.x1), h.y_max)
                n.move_to(top + UP * 0.22)
                self.readouts.add(n)
            self._readout_fns = [self._readout_updater(h) for h in self.hists]
        self.add(self.hists, self.labels, self.readouts)

    def _readout_updater(self, h):
        def upd(n):
            if self.readout_kind in ("sat", "both"):
                n.set_value(h.sat if self.readout_kind == "sat" else h.sigma + h.sat * 1e-6)
                n.set_color(DANGER if h.sat > 5 else DIM)
            else:
                n.set_value(h.sigma)
        return upd

    def animate_data(self, datasets: Sequence, **kw) -> Animation:
        """Morph every layer's histogram (and readouts) at once."""
        fs = [h.morph_fn(d) for h, d in zip(self.hists, datasets)]

        def update(m, a):
            for f in fs:
                f(a)
            for n, upd in zip(self.readouts, self._readout_fns):
                upd(n)

        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, update, **kw)

    def set_data(self, datasets: Sequence) -> "HistogramRow":
        for h, d in zip(self.hists, datasets):
            h.set_data(d)
        for n, upd in zip(self.readouts, self._readout_fns):
            upd(n)
        return self

    def align_under(self, stack, buff: float = 0.6) -> "HistogramRow":
        """Centre histogram i under tanh glyph i of a NetworkStrip (or group i)."""
        self.next_to(stack, DOWN, buff=buff)
        xs = stack.anchor_xs() if hasattr(stack, "anchor_xs") else [g.get_center()[0] for g in stack.groups]
        for i, x in enumerate(xs[: len(self.hists)]):
            dx = x - self.hists[i].axis_line.get_center()[0]
            parts = [self.hists[i]]
            if len(self.labels):
                parts.append(self.labels[i])
            if len(self.readouts):
                parts.append(self.readouts[i])
            for p in parts:
                p.shift(RIGHT * dx)
        return self


# =============================================================================
# batch_matrix (B examples x N neurons)
# =============================================================================


def value_colors(v, vmax: float = 2.5) -> np.ndarray:
    """Vectorised value_color: array of values -> (..., 3) uint8 RGB (ACT family, no red)."""
    t = np.clip(np.asarray(v, float) / vmax, -1, 1)
    w = np.abs(t)[..., None] ** 0.75
    z = np.array(ManimColor(PANEL_2).to_rgb()) * 255
    pos = np.array(ManimColor(DATA_POS).to_rgb()) * 255
    neg = np.array(ManimColor(DATA_NEG).to_rgb()) * 255
    tgt = np.where((t >= 0)[..., None], pos, neg)
    return (z + (tgt - z) * w).astype(np.uint8)


class BatchMatrix(Group):
    """The batch_matrix motif: rows = examples in the batch, columns = neurons, cells
    coloured by value (ACT family, diverging around 0, no red).

        M = BatchMatrix(preacts)                     # (32, 100) real layer-1 pre-activations
        self.play(FadeIn(M))
        self.play(M.focus_column(7))                 # STAT outline, other columns dim to 30%
        anim, xhat = M.normalize_columns()           # wave re-centres + rescales each column
        self.play(anim, run_time=2)

    Small matrices (B*N <= 400) are drawn as vector cells; big ones (e.g. 32x100) as one
    crisp pixel image (fast to recolour every frame). It is a Group (not VGroup) because
    it may hold an ImageMobject: combine it with others via Group(M, ...). Both modes
    share the API:
    cell(i, j) / row(i) / column(j) return geometry you can highlight or copy;
    highlight_column/row -> outline; recolor(values); normalize_columns(); focus_column();
    add_stat_rows() -> mean ticks + std bars under the columns (follow normalize_columns);
    column_stats() -> LiveNumbers (small N); mark(mask) -> outlines.
    """

    def __init__(self, values, width: float | None = None, cell: float | None = None, gap: float | None = None,
                 vmax: float | None = None, row_label: str | None = "auto", col_label: str | None = "auto",
                 show_values: bool = False, value_fmt: str = "{:.1f}", radius: float = 0.04,
                 mode: str = "auto"):
        super().__init__()
        v = np.asarray(values, dtype=float)
        self.values = v.copy()
        self.B, self.N = v.shape
        self.vmax = float(vmax or max(np.percentile(np.abs(v), 98), 1e-6))
        self.mode = mode if mode != "auto" else ("vector" if self.B * self.N <= 400 else "image")
        if cell is None:
            cell = (width / self.N) * 0.86 if width else (0.3 if self.mode == "vector" else 0.1)
        if gap is None:
            gap = cell * 0.16
        self.cell_size, self.gap = cell, gap
        self.pitch = cell + gap
        self._alpha = np.ones((self.B, self.N))
        W, H = self.N * self.pitch - gap, self.B * self.pitch - gap
        # frame rectangle defines the geometry (invisible); cells are laid inside it
        self.frame = Rectangle(width=W, height=H, stroke_width=0, fill_opacity=0)
        self.add(self.frame)
        if self.mode == "vector":
            self.cells = VGroup()
            for i in range(self.B):
                row = VGroup()
                for j in range(self.N):
                    sq = RoundedRectangle(width=cell, height=cell, corner_radius=radius) if radius else Square(cell)
                    sq.set_stroke(width=0).set_fill(value_color(v[i, j], self.vmax), 1)
                    sq.move_to(self.cell_center(i, j))
                    row.add(sq)
                self.cells.add(row)
            self.add(self.cells)
            self.image = None
        else:
            self.ppc = 10  # pixels per cell pitch in the texture
            self._gap_px = max(1, int(round(self.ppc * gap / self.pitch)))
            self.image = ImageMobject(self._texture(v))
            self.image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            self.image.stretch_to_fit_width(self.N * self.pitch).stretch_to_fit_height(self.B * self.pitch)
            self.image.move_to(self.frame.get_center() + (RIGHT + DOWN) * 0.5 * gap)
            self.cells = None
            self.add(self.image)
        self.value_texts = VGroup()
        if show_values and self.mode == "vector":
            fs = max(SIZE_TINY, cell * 40)
            for i in range(self.B):
                for j in range(self.N):
                    t = txt(value_fmt.format(v[i, j]).replace("-", "−"), size=fs, color=INK)
                    t.scale_to_fit_width(min(t.width, cell * 0.85)).move_to(self.cells[i][j])
                    self.value_texts.add(t)
            self.add(self.value_texts)
        rl = f"batch: {self.B} examples" if row_label == "auto" else row_label
        cl = f"features: {self.N} neurons" if col_label == "auto" else col_label
        self.row_label = txt(rl, size=SIZE_SMALL, color=DIM).rotate(PI / 2).next_to(self.frame, LEFT, buff=0.25) if rl else VGroup()
        self.col_label = txt(cl, size=SIZE_SMALL, color=DIM).next_to(self.frame, UP, buff=0.22) if cl else VGroup()
        self.add(self.row_label, self.col_label)
        self.mean_ticks = None
        self.std_bars = None
        self.center()

    # ---- geometry -----------------------------------------------------------------
    def _k(self):
        """Current scale factor (after user .scale())."""
        return self.frame.width / (self.N * self.pitch - self.gap)

    def cell_center(self, i: int, j: int):
        k = self._k()
        tl = self.frame.get_corner(UL)
        return tl + k * np.array([j * self.pitch + self.cell_size / 2, -(i * self.pitch + self.cell_size / 2), 0])

    def cell(self, i: int, j: int) -> Mobject:
        """The cell mobject (vector mode) or a matching rectangle (image mode)."""
        if self.mode == "vector":
            return self.cells[i][j]
        k = self._k()
        r = Square(self.cell_size * k, stroke_width=0, fill_color=value_color(self.values[i, j], self.vmax),
                   fill_opacity=1)
        return r.move_to(self.cell_center(i, j))

    def row(self, i: int) -> Mobject:
        if self.mode == "vector":
            return self.cells[i]
        k = self._k()
        r = Rectangle(width=(self.N * self.pitch - self.gap) * k, height=self.cell_size * k, stroke_width=0, fill_opacity=0)
        return r.move_to([self.frame.get_center()[0], self.cell_center(i, 0)[1], 0])

    def column(self, j: int) -> Mobject:
        if self.mode == "vector":
            return VGroup(*[self.cells[i][j] for i in range(self.B)])
        k = self._k()
        r = Rectangle(width=self.cell_size * k, height=(self.B * self.pitch - self.gap) * k, stroke_width=0, fill_opacity=0)
        return r.move_to([self.cell_center(0, j)[0], self.frame.get_center()[1], 0])

    def highlight_column(self, j: int, color=STAT, buff: float = 0.05) -> SurroundingRectangle:
        return SurroundingRectangle(self.column(j), color=color, buff=buff, stroke_width=3, corner_radius=0.05)

    def highlight_row(self, i: int, color=STAT, buff: float = 0.05) -> SurroundingRectangle:
        return SurroundingRectangle(self.row(i), color=color, buff=buff, stroke_width=3, corner_radius=0.05)

    # ---- painting -------------------------------------------------------------------
    def _texture(self, v) -> np.ndarray:
        ppc, g = self.ppc, self._gap_px
        rgb = value_colors(v, self.vmax)                                   # (B, N, 3)
        a = (self._alpha * 255).astype(np.uint8)[..., None]
        cellpx = np.concatenate([rgb, a], axis=-1)                          # (B, N, 4)
        tex = np.repeat(np.repeat(cellpx, ppc, axis=0), ppc, axis=1)
        mask = np.ones((ppc, ppc), bool)
        mask[ppc - g:, :] = False
        mask[:, ppc - g:] = False
        tile = np.tile(mask, (self.B, self.N))
        tex[~tile] = 0
        return tex

    def _paint(self, v) -> None:
        if self.mode == "vector":
            for i in range(self.B):
                for j in range(self.N):
                    self.cells[i][j].set_fill(value_color(v[i, j], self.vmax), opacity=self._alpha[i, j])
        else:
            self.image.pixel_array[:] = self._texture(v)

    def set_values(self, values) -> "BatchMatrix":
        self.values = np.asarray(values, float).copy()
        self._paint(self.values)
        self._update_stat_rows(self.values)
        return self

    def recolor(self, values, **kw) -> Animation:
        """Animate every cell to the colours of `values` (same shape)."""
        v0, v1 = self.values.copy(), np.asarray(values, float)
        self.values = v1.copy()

        def update(m, a):
            v = v0 + (v1 - v0) * a
            self._paint(v)
            self._update_stat_rows(v)

        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, update, **kw)

    def normalized(self, eps: float = 1e-5) -> np.ndarray:
        v = self.values
        return (v - v.mean(0, keepdims=True)) / np.sqrt(v.var(0, keepdims=True) + eps)

    def normalize_columns(self, eps: float = 1e-5, lag_ratio: float | None = None, flash: bool = True,
                          target=None, **kw):
        """(animation, new values): a left-to-right wave re-centres and rescales each
        column to (x - mu)/sqrt(var + eps) (biased variance, like PyTorch training mode).
        `target` overrides the end values (e.g. real x-hat from precomputed data)."""
        v0 = self.values.copy()
        v1 = self.normalized(eps) if target is None else np.asarray(target, float)
        N = self.N
        L = lag_ratio if lag_ratio is not None else (0.35 if N <= 12 else 0.04)
        d = 1.0 / (1 + (N - 1) * L)
        temps = []
        box = None
        if flash and N <= 40:
            box = self.highlight_column(0, color=STAT).set_stroke(opacity=0)
            temps = [box]
        xs = [self.cell_center(0, j)[0] for j in range(N)]
        js = np.arange(N)

        def update(m, a):
            aj = np.clip((a - js * L * d) / d, 0, 1)
            aj = aj * aj * (3 - 2 * aj)  # smoothstep per column
            v = v0 + (v1 - v0) * aj[None, :]
            self._paint(v)
            self._update_stat_rows(v)
            if box is not None:
                c = float(np.clip((a - 0.5 * d) / (L * d), 0, N - 1)) if N > 1 else 0.0
                k = min(int(c), N - 2) if N > 1 else 0
                box.set_x(xs[k] + (xs[min(k + 1, N - 1)] - xs[k]) * (c - k))
                box.set_stroke(opacity=min(1.0, a / 0.04, (1 - a) / 0.08) if 0 < a < 1 else 0.0)

        self.values = v1.copy()
        return ComponentAnimation(self, update, temps=temps, **kw), v1

    def focus_column(self, j: int, others: float = 0.3, color=STAT, **kw) -> Animation:
        """Outline column j (kept as self.focus_box) and dim every other column."""
        box = self.highlight_column(j, color=color)
        box.set_stroke(opacity=0)
        self.focus_box = box
        target = np.full((self.B, self.N), others)
        target[:, j] = 1.0
        a0 = self._alpha.copy()

        def update(m, a):
            self._alpha = a0 + (target - a0) * a
            self._paint(self.values)
            box.set_stroke(opacity=a)

        self.add(box)
        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, update, **kw)

    def unfocus(self, **kw) -> Animation:
        a0 = self._alpha.copy()
        box = getattr(self, "focus_box", None)

        def update(m, a):
            self._alpha = a0 + (1 - a0) * a
            self._paint(self.values)
            if box is not None:
                box.set_stroke(opacity=1 - a)

        def done(m):
            if box is not None:
                self.remove(box)

        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, update, on_finish=done, **kw)

    # ---- statistics under the columns -------------------------------------------------
    def add_stat_rows(self, mean_scale: float | None = None, std_scale: float | None = None,
                      buff: float = 0.25) -> VGroup:
        """Under the matrix: a zero line with one STAT tick per column at its mean, and one
        STAT bar per column with height = std (a dashed line marks std = 1). Both follow
        recolor()/normalize_columns(). Returns VGroup(mean_row, std_row) (also added)."""
        k = self._k()
        m = self.values.mean(0)
        sd = self.values.std(0)
        self._ms = mean_scale or 0.35 / max(np.abs(m).max(), 1e-6)
        self._ss = std_scale or 0.6 / max(sd.max(), 1.0)
        y0 = self.frame.get_bottom()[1] - buff - 0.4
        x_left, x_right = self.frame.get_left()[0], self.frame.get_right()[0]
        self._mean_y0 = y0
        zero = Line([x_left, y0, 0], [x_right, y0, 0], color=FAINT, stroke_width=1.5)
        self.mean_ticks = VGroup(*[Line(ORIGIN, RIGHT * self.cell_size * k, color=STAT, stroke_width=3)
                                   for _ in range(self.N)])
        y1 = y0 - 0.45 - 0.6
        self._std_y0 = y1
        base = Line([x_left, y1, 0], [x_right, y1, 0], color=FAINT, stroke_width=1.5)
        one = DashedLine([x_left, y1 + self._ss, 0], [x_right, y1 + self._ss, 0], color=MUTED, stroke_width=1.2,
                         dash_length=0.06)
        self.std_bars = VGroup(*[Rectangle(width=self.cell_size * k, height=0.01, stroke_width=0, fill_color=STAT,
                                           fill_opacity=0.9) for _ in range(self.N)])
        lab_m = math(r"\mu", font_size=SIZE_SMALL, color=STAT).next_to(zero, LEFT, buff=0.2)
        lab_s = math(r"\sigma", font_size=SIZE_SMALL, color=STAT).next_to(base, LEFT, buff=0.2).shift(UP * 0.15)
        self.stat_rows = VGroup(VGroup(zero, self.mean_ticks, lab_m), VGroup(base, one, self.std_bars, lab_s))
        self.add(self.stat_rows)
        self._update_stat_rows(self.values)
        return self.stat_rows

    def _update_stat_rows(self, v) -> None:
        if self.mean_ticks is None:
            return
        m, sd = v.mean(0), v.std(0)
        for j in range(self.N):
            x = self.cell_center(0, j)[0]
            self.mean_ticks[j].move_to([x, self._mean_y0 + m[j] * self._ms, 0])
            bar = self.std_bars[j]
            hgt = max(sd[j] * self._ss, 0.005)
            w = self.cell_size * self._k()
            bar.set_points_as_corners([[x - w / 2, self._std_y0, 0], [x + w / 2, self._std_y0, 0],
                                       [x + w / 2, self._std_y0 + hgt, 0], [x - w / 2, self._std_y0 + hgt, 0],
                                       [x - w / 2, self._std_y0, 0]])

    def column_stats(self, kind: str = "mean", values=None, fmt: str = "{:.1f}",
                     size: float = SIZE_TINY) -> VGroup:
        """LiveNumbers under each column (small matrices only): kind='mean' or 'std'."""
        v = self.values if values is None else np.asarray(values)
        s = v.mean(0) if kind == "mean" else v.std(0)
        g = VGroup()
        for j in range(self.N):
            n = LiveNumber(float(s[j]), fmt=fmt, size=size, color=STAT, align="center", font=SANS)
            n.move_to(self.cell_center(self.B - 1, j)).shift(DOWN * (self.cell_size * self._k() / 2 + 0.25))
            g.add(n)
        if max(n.width for n in g) > self.pitch * self._k() * 0.95:
            logger.warning("BatchMatrix.column_stats: numbers wider than a column; use a bigger cell or shorter fmt")
        return g

    def mark(self, mask, color=DANGER, width: float = 2.5) -> VGroup:
        """Outline the cells where mask (B, N) is True."""
        mask = np.asarray(mask, bool)
        k = self._k()
        return VGroup(*[Square(self.cell_size * k, color=color, stroke_width=width).move_to(self.cell_center(i, j))
                        for i in range(self.B) for j in range(self.N) if mask[i, j]])


# =============================================================================
# network_strip: David's makemore MLP, left to right
# =============================================================================


def fade_to(target: Mobject, ref: Mobject, e: float) -> Mobject:
    """Make `target` look like `ref` with every fill/stroke opacity multiplied by e."""
    target.become(ref)
    for t, r in zip(target.family_members_with_points(), ref.family_members_with_points()):
        t.set_fill(opacity=r.get_fill_opacity() * e)
        t.set_stroke(opacity=r.get_stroke_opacity() * e)
    return target


def tanh_glyph(size: float = 0.42, color=INK, stroke: float = 3.5) -> VMobject:
    """Small S-curve glyph standing for a tanh layer."""
    return FunctionGraph(lambda x: 0.3 * size * np.tanh(7.0 * x / size), x_range=[-0.5 * size, 0.5 * size],
                         color=color, stroke_width=stroke)


def bn_block(width: float = 0.44, height: float = 1.0, label: bool = True) -> VGroup:
    """Gold-outlined BatchNorm block (STAT stroke, faint gold fill, 'BN' label)."""
    box = RoundedRectangle(width=width, height=height, corner_radius=min(0.1, width / 3), stroke_color=STAT,
                           stroke_width=3, fill_color=STAT, fill_opacity=0.12)
    g = VGroup(box)
    if label:
        t = txt("BN", size=SIZE_TINY, color=STAT, weight=BOLD)
        if t.width > width * 0.9:
            t.rotate(PI / 2)
        g.add(t.move_to(box))
    g.kind = "bn"
    return g


class NetworkStrip(VGroup):
    """The network_strip motif: emb(30) -> [Linear -> (BN slot) -> tanh] x5 -> Linear -> (BN slot) -> 27 logits.

        net = NetworkStrip()                       # ch1: dashed empty BN slots
        self.play(FadeIn(net, lag_ratio=0.03))
        self.play(net.pulse())                     # ACT dot flows through (backward=True: GRAD)
        self.play(net.fill_bn())                   # ch10: gold BN blocks snap into the slots
        brackets = net.brackets()                  # [Linear -> BN -> tanh] x5 + [Linear -> BN]
        net2 = NetworkStrip(bn=True)               # already filled

    Parts: emb (30 ACT cells), linears[0..5] (WEIGHT columns), dim_labels ("30→100"),
    slots[0..5] (dashed), bns[0..5] (gold BN blocks; in the strip only when filled),
    tanhs[0..4] (INK glyphs), logits (27 ACT bars), wires. groups[k] = hidden layer k.
    anchor_xs() -> x of each tanh glyph (for HistogramRow.align_under).
    blocks / blocks_of(kind) / block(layer, kind) as flow-order access; kinds:
    'emb', 'linear', 'slot', 'bn', 'tanh', 'logits'.
    """

    DIMS = (30, 100, 100, 100, 100, 100, 27)

    def __init__(self, bn: bool = False, col_h: float = 1.9, col_w: float = 0.3, slot_w: float = 0.44,
                 glyph_w: float = 0.46, gap: float = 0.27, labels: bool = True, logits=None,
                 max_width: float = 13.4):
        super().__init__()
        self.col_h = col_h
        rng = np.random.default_rng(3)
        # input: 30-cell ACT column
        n_in = 30
        ch = col_h / n_in
        self.emb = VGroup(*[Rectangle(width=0.22, height=ch * 0.8, stroke_width=0, fill_color=ACT,
                                      fill_opacity=float(0.35 + 0.6 * rng.random())).shift(DOWN * k * ch)
                            for k in range(n_in)]).move_to(ORIGIN)
        self.emb.kind = "emb"
        self.linears, self.slots, self.bns, self.tanhs = VGroup(), VGroup(), VGroup(), VGroup()
        seq = [self.emb]
        for k in range(6):
            lin = RoundedRectangle(width=col_w, height=col_h, corner_radius=0.1, stroke_color=WEIGHT, stroke_width=2.5,
                                   fill_color=WEIGHT, fill_opacity=0.14)
            lin = VGroup(lin)
            lin.kind = "linear"
            slot = DashedVMobject(RoundedRectangle(width=slot_w, height=col_h * 0.55, corner_radius=0.08,
                                                   stroke_color=FAINT, stroke_width=2), num_dashes=22)
            slot = VGroup(slot)
            slot.kind = "slot"
            b = bn_block(slot_w, col_h * 0.55)
            self.linears.add(lin)
            self.slots.add(slot)
            self.bns.add(b)
            seq += [lin, slot]
            if k < 5:
                tg = VGroup(tanh_glyph(glyph_w))
                tg.kind = "tanh"
                self.tanhs.add(tg)
                seq.append(tg)
        # output: 27 logit bars (horizontal, stacked)
        lv = np.asarray(logits, float) if logits is not None else np.abs(rng.normal(0, 1, 27))
        self.logits = VGroup()
        bh = col_h / 27
        for k in range(27):
            w = 0.08 + 0.55 * float(lv[k] / max(lv.max(), 1e-6))
            self.logits.add(Rectangle(width=w, height=bh * 0.7, stroke_width=0, fill_color=ACT, fill_opacity=0.85)
                            .shift(DOWN * k * bh + RIGHT * w / 2))
        self.logits.move_to(ORIGIN)
        self.logits.kind = "logits"
        seq.append(self.logits)
        row = VGroup(*seq).arrange(RIGHT, buff=gap)
        for b, s_ in zip(self.bns, self.slots):
            b.move_to(s_)
        self.sequence = seq
        # wires between consecutive elements (through the slot when empty)
        self.wires = VGroup()
        for a, b in zip(seq[:-1], seq[1:]):
            st, en = a.get_right(), b.get_left()
            if en[0] - st[0] > 0.04:
                self.wires.add(Line(st, en, color=FAINT, stroke_width=2))
        self.dim_labels = VGroup()
        if labels:
            for k, lin in enumerate(self.linears):
                t = txt(f"{self.DIMS[k]}→{self.DIMS[k + 1]}", size=SIZE_TINY, color=DIM)
                self.dim_labels.add(t.next_to(lin, UP, buff=0.16))
            align_baselines(*self.dim_labels)
        self.groups = VGroup(*[VGroup(self.linears[k], self.slots[k], self.tanhs[k]) for k in range(5)])
        self.add(self.wires, row, self.dim_labels)
        self.has_bn = False
        if bn:
            self._place_bns()
        if self.width > max_width:
            self.scale_to_fit_width(max_width)
        self.center()

    def _place_bns(self):
        for b, s_ in zip(self.bns, self.slots):
            b.move_to(s_)
            s_.set_stroke(opacity=0)
        self.add(self.bns)
        self.has_bn = True

    # ---- access ---------------------------------------------------------------------
    @property
    def blocks(self) -> VGroup:
        out = [self.emb]
        for k in range(6):
            out.append(self.linears[k])
            out.append(self.bns[k] if self.has_bn else self.slots[k])
            if k < 5:
                out.append(self.tanhs[k])
        out.append(self.logits)
        return VGroup(*out)

    def blocks_of(self, kind: str) -> VGroup:
        return VGroup(*{"linear": self.linears, "slot": self.slots, "bn": self.bns, "tanh": self.tanhs,
                        "emb": [self.emb], "logits": [self.logits]}[kind])

    def block(self, layer: int, kind: str) -> VGroup:
        """Block of hidden layer `layer` (1-based; layer 6 = output Linear/BN)."""
        return {"linear": self.linears, "slot": self.slots, "bn": self.bns, "tanh": self.tanhs}[kind][layer - 1]

    def anchor_xs(self) -> list[float]:
        return [t.get_center()[0] for t in self.tanhs]

    def flow_points(self) -> list:
        return [b.get_center() for b in self.blocks]

    # ---- animations -----------------------------------------------------------------
    def fill_bn(self, lag_ratio: float = 0.12, **kw) -> Animation:
        """Gold BN blocks snap into the dashed slots with a pulse (one animation)."""
        if self.has_bn:
            return Wait(0.01)
        for b, s_ in zip(self.bns, self.slots):
            b.move_to(s_)
        n = len(self.bns)
        L = lag_ratio
        d = 1.0 / (1 + (n - 1) * L)
        saved = [b.copy() for b in self.bns]
        rings = [s_.copy() for s_ in self.slots]
        for r in rings:
            r.set_stroke(STAT, width=3, opacity=0)

        def update(m, a):
            for k, (b, b0, s_, r) in enumerate(zip(self.bns, saved, self.slots, rings)):
                t = float(np.clip((a - k * L * d) / d, 0, 1))
                e = smooth(min(1.0, t / 0.6))
                fade_to(b, b0.copy().scale(1.35 - 0.35 * e), e)
                s_.set_stroke(opacity=1 - e)
                pulse = max(0.0, 1 - abs(t - 0.7) / 0.3) if t > 0.4 else 0.0
                r.become(s_.copy().scale(1 + 0.45 * max(0, t - 0.4)).set_stroke(STAT, width=3, opacity=pulse))

        def done(m):
            for b, b0 in zip(self.bns, saved):
                b.become(b0)
            for s_ in self.slots:
                s_.set_stroke(opacity=0)
            self.has_bn = True

        self.add(self.bns)
        for b, b0 in zip(self.bns, saved):
            fade_to(b, b0, 0.0)
        return ComponentAnimation(self, update, temps=rings, on_finish=done, **kw)

    def brackets(self, color=MUTED, buff: float = 0.18) -> VGroup:
        """Thin brackets under [Linear -> BN -> tanh] x5 and [Linear -> BN] (not added)."""
        out = VGroup()
        y = min(l.get_bottom()[1] for l in self.linears) - buff
        for k in range(6):
            parts = [self.linears[k], self.slots[k]] + ([self.tanhs[k]] if k < 5 else [])
            x0 = parts[0].get_left()[0]
            x1 = parts[-1].get_right()[0]
            out.add(VMobject(stroke_color=color, stroke_width=2).set_points_as_corners(
                [[x0, y + 0.1, 0], [x0, y, 0], [x1, y, 0], [x1, y + 0.1, 0]]))
        return out

    def pulse(self, backward: bool = False, color=None, run_time: float = 2.5, radius: float = 0.09,
              flash_blocks: bool = True, rate_func=linear) -> Animation:
        """A glowing dot travelling through every block (ACT forward, GRAD backward)."""
        color = color or (GRAD if backward else ACT)
        blocks = list(self.blocks)[::-1] if backward else list(self.blocks)
        pts = [b.get_center() for b in blocks]
        path = VMobject().set_points_as_corners(pts)
        dot = Dot(pts[0], radius=radius, color=color, fill_opacity=0)
        glow = Dot(pts[0], radius=radius * 2.6, color=color, fill_opacity=0)
        n = len(blocks)
        hl = ManimColor(color)
        outl = [b[0] if isinstance(b[0], VMobject) and b.kind in ("linear", "bn", "slot") else None for b in blocks]
        orig = [(o.get_stroke_color(), o.get_stroke_width()) if o is not None else None for o in outl]

        def update(m, a):
            p = path.point_from_proportion(min(max(a, 0), 1))
            fade = min(1.0, a / 0.05, (1 - a) / 0.06) if 0 < a < 1 else 0.0
            dot.move_to(p).set_fill(opacity=fade)
            glow.move_to(p).set_fill(opacity=0.28 * fade)
            if flash_blocks:
                pos = a * (n - 1)
                for k, (o, og) in enumerate(zip(outl, orig)):
                    if o is None:
                        continue
                    t = max(0.0, 1 - abs(pos - k) / 1.1) * (1 if 0 < a < 1 else 0)
                    o.set_stroke(interpolate_color(ManimColor(og[0]), hl, t), width=og[1] + 2.5 * t)

        def restore(m):
            for o, og in zip(outl, orig):
                if o is not None:
                    o.set_stroke(og[0], width=og[1])

        return ComponentAnimation(self, update, temps=[glow, dot], on_finish=restore,
                                  run_time=run_time, rate_func=rate_func)


LayerStack = NetworkStrip  # old name


# =============================================================================
# Chapter card + persistent chapter label
# =============================================================================


class TitleCard(VGroup):
    """Chapter card, lower-left (storyboard): small gold chapter number, then the title
    in INK on the same baseline, a short gold rule, optional MUTED subtitle.
    intro() / outro() return animations; NarratedScene.title_card() plays both."""

    def __init__(self, number, title: str, subtitle: str = ""):
        super().__init__()
        num = f"{int(number):02d}" if str(number).isdigit() else str(number)
        self.number = txt(num, size=SIZE_H2, color=STAT, weight=SEMIBOLD)
        self.title = txt(title, size=SIZE_TITLE, color=INK, weight=BOLD)
        if self.title.width > 10.5:
            self.title.scale_to_fit_width(10.5)
        self.title.next_to(self.number, RIGHT, buff=0.35)
        align_baselines(self.number, self.title, y=text_baseline(self.title))
        self.rule = Line(LEFT, RIGHT, color=STAT, stroke_width=3).set_width(1.2)
        self.rule.next_to(self.title, DOWN, buff=0.28).align_to(self.title, LEFT)
        self.subtitle = VGroup()
        if subtitle:
            self.subtitle = txt(subtitle, size=SIZE_BODY, color=DIM).next_to(self.rule, DOWN, buff=0.28)
            self.subtitle.align_to(self.title, LEFT)
        self.add(self.number, self.title, self.rule, self.subtitle)
        self.to_corner(DL, buff=0.9)

    def intro(self) -> Animation:
        return AnimationGroup(
            FadeIn(self.number, shift=0.15 * UP),
            Succession(Wait(0.15), Write(self.title, run_time=1.1)),
            Succession(Wait(0.6), Create(self.rule, run_time=0.5)),
            Succession(Wait(0.8), FadeIn(self.subtitle, shift=0.1 * UP)) if len(self.subtitle) else Wait(0),
        )

    def outro(self) -> Animation:
        return FadeOut(VGroup(self.number, self.title, self.rule, self.subtitle), shift=0.25 * DOWN)


class ChapterLabel(VGroup):
    """Persistent small label in the top-left corner: gold '05' + MUTED title."""

    def __init__(self, number, title: str):
        super().__init__()
        num = f"{int(number):02d}" if str(number).isdigit() else str(number)
        n = txt(num, size=SIZE_SMALL, color=STAT, weight=SEMIBOLD)
        bar = Line(UP * 0.12, DOWN * 0.12, color=FAINT, stroke_width=2)
        t = txt(title, size=SIZE_SMALL, color=DIM)
        row = VGroup(n, bar, t).arrange(RIGHT, buff=0.16)
        align_baselines(n, t)
        self.add(row)
        self.to_corner(UL, buff=0.35)


def schematic_tag(mob: Mobject, text: str = "schematic", corner=DR, buff: float = 0.1) -> Text:
    """Small MUTED 'schematic' / 'illustration' label at a corner of `mob` (storyboard
    rule: any visual not driven by VD/precomputed data carries one)."""
    t = txt(text, size=SIZE_TINY, color=MUTED)
    vert = DOWN if corner[1] < 0 else UP
    horiz = RIGHT if corner[0] > 0 else LEFT
    return t.next_to(mob, vert, buff=buff).align_to(mob, horiz)


# =============================================================================
# Motifs: number_line (DotPlot), gain_dial, train_eval_switch, compute_graph
# =============================================================================


class DotPlot(VGroup):
    """The number_line motif: a stacked dot plot of one column (or row) of values with a
    STAT mean marker (triangle + vertical line) and a +-sigma bracket. Carries the
    shift-and-squeeze choreography.

        nl = DotPlot(col, x_range=(-6, 6), width=9)        # 32 values of one neuron
        self.play(FadeIn(nl))
        self.play(nl.shift_to_zero(), run_time=1.5)        # x - mu   (cloud + marker slide)
        self.play(nl.squeeze(), run_time=1.5)              # / sigma  (bracket -> +-1)
        self.play(nl.animate_values(new_vals), run_time=1) # any new values
        nl.highlight(0)                                    # 'emm->a': INK dot, ACT ring, others MUTED

    Parts: line, tick_marks, tick_labels, dots[i] (index = value index), mean_marker,
    sigma_bracket, mu_label, sigma_label. values: current values (np.ndarray).
    """

    def __init__(self, values, x_range=(-4, 4), width: float = 8.0, dot_r: float = 0.07, color=ACT,
                 ticks=None, show_mean: bool = True, show_sigma: bool = True, labels: bool = True):
        super().__init__()
        self.values = np.asarray(values, float).copy()
        self.x0, self.x1 = map(float, x_range)
        self.w, self.r = width, dot_r
        self.line = Line(LEFT * width / 2, RIGHT * width / 2, color=AXIS, stroke_width=2)
        ticks = ticks if ticks is not None else [t for t in range(int(np.ceil(self.x0)), int(self.x1) + 1)
                                                 if (self.x1 - self.x0 <= 8 or t % 2 == 0)]
        self.tick_marks = VGroup(*[Line(UP * 0.06, DOWN * 0.06, color=AXIS, stroke_width=2).move_to(self._x(t))
                                   for t in ticks])
        self.tick_labels = VGroup(*[txt(_fmt_tick(t), size=SIZE_TINY, color=DIM).next_to(self._x(t), DOWN, buff=0.16)
                                    for t in ticks])
        self.dots = VGroup(*[Dot(radius=dot_r, color=color) for _ in self.values])
        self.add(self.line, self.tick_marks, self.tick_labels, self.dots)
        self.mean_marker = VGroup()
        self.sigma_bracket = VGroup()
        if show_mean:
            tri = Triangle(color=STAT, fill_color=STAT, fill_opacity=1, stroke_width=0).scale(0.09)
            vl = Line(UP * 0.0, UP * 1.0, color=STAT, stroke_width=2.5)
            self.mu_label = math(r"\mu", font_size=SIZE_SMALL, color=STAT) if labels else VGroup()
            self.mean_marker = VGroup(tri, vl, self.mu_label)
            self.add(self.mean_marker)
        if show_sigma:
            br = VMobject(stroke_color=STAT, stroke_width=2.5)
            self.sigma_label = math(r"\pm\sigma", font_size=SIZE_SMALL, color=STAT) if labels else VGroup()
            self.sigma_bracket = VGroup(br, self.sigma_label)
            self.add(self.sigma_bracket)
        self._layout(self.values)

    def _k(self):
        return self.line.get_length() / self.w

    def _x(self, v: float):
        """Point on the line for value v (current position/scale)."""
        if not hasattr(self, "line"):
            return ORIGIN
        a, b = self.line.get_start(), self.line.get_end()
        return a + (b - a) * (float(v) - self.x0) / (self.x1 - self.x0)

    def positions(self, values) -> np.ndarray:
        """Stacked dot-plot positions (N, 3) for `values` (clipped to the range)."""
        k = self._k()
        pitch = 2.1 * self.r * k
        vals = np.clip(np.asarray(values, float), self.x0, self.x1)
        a = self.line.get_start()
        L = self.line.get_length()
        xs = a[0] + (vals - self.x0) / (self.x1 - self.x0) * L
        bins = np.round((xs - a[0]) / pitch).astype(int)
        heights = {}
        out = np.zeros((len(vals), 3))
        for i in np.argsort(np.arange(len(vals))):
            h = heights.get(bins[i], 0)
            heights[bins[i]] = h + 1
            out[i] = [a[0] + bins[i] * pitch, a[1] + (self.r * k * 1.6) + h * pitch, 0]
        return out

    def _decorate(self, vals, pos):
        if len(vals) == 0:
            return
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        k = self._k()
        top = pos[:, 1].max() if len(pos) else self.line.get_center()[1]
        base_y = self.line.get_center()[1]
        if len(self.mean_marker):
            tri, vl, lab = self.mean_marker
            p = self._x(np.clip(mu, self.x0, self.x1))
            tri.move_to(p + DOWN * 0.42 * k)
            vl.put_start_and_end_on(p + DOWN * 0.3 * k, [p[0], top + 0.35 * k, 0])
            if len(lab):
                lab.next_to(tri, DOWN, buff=0.08 * k)
        if len(self.sigma_bracket):
            br, lab = self.sigma_bracket
            pa, pb = self._x(np.clip(mu - sd, self.x0, self.x1)), self._x(np.clip(mu + sd, self.x0, self.x1))
            y = top + 0.5 * k
            br.set_points_as_corners([[pa[0], y - 0.1 * k, 0], [pa[0], y, 0], [pb[0], y, 0], [pb[0], y - 0.1 * k, 0]])
            if len(lab):
                lab.next_to([0.5 * (pa[0] + pb[0]), y, 0], UP, buff=0.08 * k)

    def _layout(self, vals):
        pos = self.positions(vals)
        for d, p in zip(self.dots, pos):
            d.move_to(p)
        self._decorate(vals, pos)

    def animate_values(self, new_values, **kw) -> Animation:
        """Dots slide from their stacks to the stacks of `new_values`; the mean marker
        and sigma bracket follow the interpolated values."""
        v0, v1 = self.values.copy(), np.asarray(new_values, float).copy()
        p0, p1 = self.positions(v0), self.positions(v1)
        self.values = v1

        def update(m, a):
            pos = p0 + (p1 - p0) * a
            for d, p in zip(self.dots, pos):
                d.move_to(p)
            self._decorate(v0 + (v1 - v0) * a, pos)

        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, update, **kw)

    def shift_to_zero(self, **kw) -> Animation:
        return self.animate_values(self.values - self.values.mean(), **kw)

    def squeeze(self, eps: float = 1e-5, **kw) -> Animation:
        """Divide by the std (about zero, i.e. after shift_to_zero)."""
        return self.animate_values(self.values / np.sqrt(self.values.var() + eps), **kw)

    def highlight(self, i: int, color=INK, ring=ACT, others=MUTED) -> "DotPlot":
        """Value i becomes a bright INK dot with an ACT ring; the rest turn MUTED."""
        for k, d in enumerate(self.dots):
            d.set_fill(others if k != i else color, opacity=1)
        d = self.dots[i]
        d.set_stroke(ring, width=3, opacity=1)
        return self

    def ghost(self, opacity: float = 0.25) -> VGroup:
        """A faded copy of the current dots (add it to keep a trace of the old cloud)."""
        return self.dots.copy().set_opacity(opacity)


class GainDial(VGroup):
    """The gain_dial motif: round knob, gold pointer, value written in INK.

        dial = GainDial(5 / 3).to_corner(UR)
        self.play(dial.animate_to(0.5), run_time=2)     # value text counts along
    """

    def __init__(self, value: float = 5 / 3, vmin: float = 0.0, vmax: float = 3.0, radius: float = 0.55,
                 label: str | None = "gain", fmt=None):
        super().__init__()
        self.vmin, self.vmax, self.radius = vmin, vmax, radius
        self.a0, self.a1 = 225 * DEGREES, -45 * DEGREES
        self.face = Circle(radius=radius, stroke_color=MUTED, stroke_width=2.5, fill_color=PANEL, fill_opacity=1)
        self.ticks = VGroup()
        for t in np.arange(vmin, vmax + 1e-9, 0.5):
            ang = self._angle(t)
            major = abs(t - round(t)) < 1e-6
            d = np.array([np.cos(ang), np.sin(ang), 0])
            self.ticks.add(Line(d * radius * (0.78 if major else 0.85), d * radius * 0.93,
                                color=DIM if major else FAINT, stroke_width=2))
        self.pointer = Line(ORIGIN, RIGHT * radius * 0.72, color=STAT, stroke_width=5)
        self.hub = Dot(radius=0.06 * radius / 0.55, color=STAT)
        self.fmt = fmt or (lambda v: "5/3" if abs(v - 5 / 3) < 5e-3 else f"{v:.2f}")
        self.value_text = LiveNumber(value, fmt=self.fmt, size=SIZE_LABEL, color=INK, font=SANS, align="center")
        self.label = txt(label, size=SIZE_TINY, color=MUTED) if label else VGroup()
        self.add(self.face, self.ticks, self.pointer, self.hub)
        self.value_text.next_to(self.face, DOWN, buff=0.15)
        if label:
            self.label.next_to(self.face, UP, buff=0.12)
        self.add(self.value_text, self.label)
        self.value = None
        self.set_value(value)

    def _angle(self, v: float) -> float:
        f = (np.clip(v, self.vmin, self.vmax) - self.vmin) / (self.vmax - self.vmin)
        return self.a0 + (self.a1 - self.a0) * f

    def set_value(self, v: float) -> "GainDial":
        c = self.face.get_center()
        ang = self._angle(v)
        r = self.face.width / 2
        self.pointer.put_start_and_end_on(c, c + r * 0.72 * np.array([np.cos(ang), np.sin(ang), 0]))
        self.value_text.set_value(v)
        self.value = float(v)
        return self

    def animate_to(self, v: float, **kw) -> Animation:
        v0 = self.value
        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, lambda m, a: m.set_value(v0 + (v - v0) * a), **kw)


class TrainEvalSwitch(VGroup):
    """The train_eval_switch motif: a two-position switch wired into a gold BN block.
    train: wire from the live STAT batch statistics; eval: from stored RUN running stats.

        sw = TrainEvalSwitch()            # starts in "train"
        self.play(FadeIn(sw)); self.play(sw.flip(), run_time=1)   # -> eval
    Parts: src_train, src_eval, bn, lever, pivot, contacts, wires (train, eval, out), labels.
    """

    def __init__(self, mode: str = "train"):
        super().__init__()
        lt = math(r"\mu_B,\ \sigma_B", font_size=SIZE_LABEL, color=STAT)
        le = mono("running_mean, running_var", size=SIZE_TINY, color=RUN)
        bw = max(2.6, lt.width + 0.5, le.width + 0.5)
        self.src_train = VGroup(
            RoundedRectangle(width=bw, height=0.8, corner_radius=0.14, stroke_color=STAT, stroke_width=2.5,
                             fill_color=STAT, fill_opacity=0.1), lt)
        self.src_train[1].move_to(self.src_train[0])
        self.src_train.add(txt("batch statistics", size=SIZE_TINY, color=DIM).next_to(self.src_train[0], UP, buff=0.1))
        self.src_eval = VGroup(
            RoundedRectangle(width=bw, height=0.8, corner_radius=0.14, stroke_color=RUN, stroke_width=2.5,
                             fill_color=RUN, fill_opacity=0.1), le)
        self.src_eval[1].move_to(self.src_eval[0])
        self.src_eval.add(txt("running statistics", size=SIZE_TINY, color=DIM).next_to(self.src_eval[0], DOWN, buff=0.1))
        self.src_train.move_to(UP * 0.9 + LEFT * (1.6 + bw / 2))
        self.src_eval.move_to(DOWN * 0.9 + LEFT * (1.6 + bw / 2))
        self.c_train = Dot(LEFT * 0.6 + UP * 0.35, radius=0.07, color=STAT)
        self.c_eval = Dot(LEFT * 0.6 + DOWN * 0.35, radius=0.07, color=RUN)
        self.pivot = Dot(RIGHT * 0.4, radius=0.09, color=INK)
        self.bn = bn_block(1.0, 1.3).move_to(RIGHT * 2.2)
        self.w_train = VMobject(stroke_width=3).set_points_as_corners(
            [self.src_train[0].get_right(), [-1.0, self.src_train[0].get_right()[1], 0], [-1.0, 0.35, 0],
             self.c_train.get_center()])
        self.w_eval = VMobject(stroke_width=3).set_points_as_corners(
            [self.src_eval[0].get_right(), [-1.0, self.src_eval[0].get_right()[1], 0], [-1.0, -0.35, 0],
             self.c_eval.get_center()])
        self.w_out = Line(self.pivot.get_center(), self.bn.get_left(), color=INK, stroke_width=3)
        self.lever = Line(self.pivot.get_center(), self.c_train.get_center(), color=INK, stroke_width=5)
        self.l_train = txt("train", size=SIZE_TINY, color=STAT).next_to(self.c_train, UP, buff=0.14).shift(RIGHT * 0.12)
        self.l_eval = txt("eval", size=SIZE_TINY, color=RUN).next_to(self.c_eval, DOWN, buff=0.14).shift(RIGHT * 0.12)
        self.add(self.w_train, self.w_eval, self.w_out, self.src_train, self.src_eval, self.c_train, self.c_eval,
                 self.lever, self.pivot, self.bn, self.l_train, self.l_eval)
        self.mode = "train"
        self._style(1.0 if mode == "train" else 0.0)
        if mode == "eval":
            self._lever(0.0)
            self.mode = "eval"
        self.center()

    def _lever(self, t: float):
        """t=1 -> train contact, t=0 -> eval contact."""
        p = self.pivot.get_center()
        a_tr = np.arctan2(*(self.c_train.get_center() - p)[[1, 0]])
        a_ev = np.arctan2(*(self.c_eval.get_center() - p)[[1, 0]])
        ang = a_ev + (a_tr - a_ev) * t
        L = np.linalg.norm(self.c_train.get_center() - p)
        self.lever.put_start_and_end_on(p, p + L * np.array([np.cos(ang), np.sin(ang), 0]))

    def _style(self, t: float):
        self.w_train.set_stroke(interpolate_color(ManimColor(FAINT), ManimColor(STAT), t), width=2 + 1.5 * t)
        self.w_eval.set_stroke(interpolate_color(ManimColor(FAINT), ManimColor(RUN), 1 - t), width=2 + 1.5 * (1 - t))
        self.w_out.set_stroke(interpolate_color(ManimColor(RUN), ManimColor(STAT), t))
        self.l_train.set_opacity(0.4 + 0.6 * t)
        self.l_eval.set_opacity(0.4 + 0.6 * (1 - t))

    def flip(self, to: str | None = None, **kw) -> Animation:
        """Animate the lever to 'train' or 'eval' (default: the other position)."""
        to = to or ("eval" if self.mode == "train" else "train")
        t0, t1 = (1.0, 0.0) if to == "eval" else (0.0, 1.0)
        self.mode = to

        def update(m, a):
            t = t0 + (t1 - t0) * a
            self._lever(t)
            self._style(t)

        kw.setdefault("rate_func", smooth)
        return ComponentAnimation(self, update, **kw)


class ComputeGraph(VGroup):
    """The compute_graph motif: micrograd-style rounded nodes joined by arrows, with
    GRAD pulses flowing backward. Never shows gradient formulas.

        g = bn_compute_graph()                  # x -> mean -> minus -> square -> mean -> +eps -> sqrt -> divide -> x_hat
        self.play(FadeIn(g))
        self.play(g.pulse(backward=True), run_time=3)        # waves from x_hat back to x
        self.play(g.pulse(["xhat", "divide", "sqrt"]))       # along one path
    nodes: {name: dict(label=str (mathtext) | Mobject, pos=(x, y), color=INK, tag=None)}
    edges: [(src, dst), ...]. Parts: node(name), edge(src, dst), arrows, tags.
    """

    def __init__(self, nodes: dict, edges: Sequence[tuple], node_w: float = 0.95, node_h: float = 0.62):
        super().__init__()
        self.node_map, self.edge_map = {}, {}
        self.edges_list = list(edges)
        self.node_group, self.arrows, self.tags = VGroup(), VGroup(), VGroup()
        for name, spec in nodes.items():
            color = spec.get("color", INK)
            lab = spec.get("label", name)
            lab_m = lab if isinstance(lab, Mobject) else math(lab, font_size=SIZE_LABEL, color=color)
            w = max(node_w, lab_m.width + 0.35)
            box = RoundedRectangle(width=w, height=node_h, corner_radius=node_h / 2 * 0.6, stroke_color=color,
                                   stroke_width=2.5, fill_color=PANEL, fill_opacity=1)
            box.move_to([spec["pos"][0], spec["pos"][1], 0])
            lab_m.move_to(box)
            g = VGroup(box, lab_m)
            if spec.get("tag"):
                tag = math(spec["tag"], font_size=SIZE_SMALL, color=spec.get("tag_color", color))
                tag.next_to(box, UP, buff=0.1)
                g.add(tag)
                self.tags.add(tag)
            self.node_map[name] = g
            self.node_group.add(g)
        for a, b in self.edges_list:
            na, nb = self.node_map[a][0], self.node_map[b][0]
            arr = Arrow(na.get_center(), nb.get_center(), buff=0, stroke_width=2.5, color=MUTED,
                        max_tip_length_to_length_ratio=0.12, tip_length=0.14)
            # trim to the node outlines
            start = _box_exit(na, nb.get_center())
            end = _box_exit(nb, na.get_center())
            arr.put_start_and_end_on(start, end)
            self.edge_map[(a, b)] = arr
            self.arrows.add(arr)
        self.add(self.arrows, self.node_group)
        self.center()

    def node(self, name: str) -> VGroup:
        return self.node_map[name]

    def edge(self, a: str, b: str) -> Arrow:
        return self.edge_map[(a, b)]

    def _depths(self, backward: bool) -> dict:
        """Longest-path depth of every node from the sources (or sinks if backward)."""
        succ = {}
        for a, b in self.edges_list:
            (succ.setdefault(b, []).append(a)) if backward else succ.setdefault(a, []).append(b)
        indeg = {}
        for a, b in self.edges_list:
            s, t = (b, a) if backward else (a, b)
            indeg[t] = indeg.get(t, 0) + 1
            indeg.setdefault(s, 0)
        depth = {n: 0 for n, d in indeg.items() if d == 0}
        order = list(depth)
        while order:
            n = order.pop(0)
            for m in succ.get(n, []):
                depth[m] = max(depth.get(m, 0), depth[n] + 1)
                indeg[m] -= 1
                if indeg[m] == 0:
                    order.append(m)
        return depth

    def pulse(self, path: Sequence[str] | None = None, backward: bool = True, color=GRAD, radius: float = 0.08,
              glow_nodes: bool = True, **kw) -> Animation:
        """Dots travel along edges (GRAD, backward by default). path=None: every edge,
        in waves ordered by graph depth; path=[n0, n1, ...]: along that chain."""
        if path is not None:
            segs = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            sched = [(i, 1) for i in range(len(segs))]
            total = len(segs)
        else:
            dep = self._depths(backward)
            segs, sched = [], []
            for a, b in self.edges_list:
                s, t = (b, a) if backward else (a, b)
                segs.append((s, t))
                sched.append((dep.get(s, 0), 1))
            total = max(d for d, _ in sched) + 1 if sched else 1
        pts = []
        for s, t in segs:
            ns, nt = self.node_map[s][0], self.node_map[t][0]
            pts.append((_box_exit(ns, nt.get_center()), _box_exit(nt, ns.get_center())))
        dots = [Dot(radius=radius, color=color, fill_opacity=0) for _ in segs]
        boxes = {n: g[0] for n, g in self.node_map.items()}
        orig = {n: (b.get_stroke_color(), b.get_stroke_width()) for n, b in boxes.items()}
        hl = ManimColor(color)

        def update(m, a):
            T = a * total
            lit = {}
            for d, (p0, p1), (st, du), (s, t) in zip(dots, pts, sched, segs):
                f = (T - st) / du
                if 0 < f < 1:
                    d.move_to(p0 + (p1 - p0) * smooth(f)).set_fill(opacity=1)
                else:
                    d.set_fill(opacity=0)
                if glow_nodes:
                    for n, ff in ((s, 1 - abs(f) * 2), (t, 1 - abs(f - 1) * 2)):
                        lit[n] = max(lit.get(n, 0.0), float(np.clip(ff, 0, 1)))
            if glow_nodes:
                for n, b in boxes.items():
                    c0, w0 = orig[n]
                    t_ = lit.get(n, 0.0) if 0 < a < 1 else 0.0
                    b.set_stroke(interpolate_color(ManimColor(c0), hl, t_), width=w0 + 2 * t_)

        def restore(m):
            for n, b in boxes.items():
                b.set_stroke(orig[n][0], width=orig[n][1])

        kw.setdefault("run_time", 0.8 * total)
        return ComponentAnimation(self, update, temps=dots, on_finish=restore, **kw)


def _box_exit(box: Mobject, toward) -> np.ndarray:
    """Point where the ray from box centre toward `toward` leaves the box's bounding rect."""
    c = box.get_center()
    d = np.asarray(toward) - c
    hw, hh = box.width / 2, box.height / 2
    if abs(d[0]) < 1e-9 and abs(d[1]) < 1e-9:
        return c
    s = min(hw / abs(d[0]) if abs(d[0]) > 1e-9 else np.inf, hh / abs(d[1]) if abs(d[1]) > 1e-9 else np.inf)
    return c + d * s


def bn_compute_graph(scale: float = 1.0) -> ComputeGraph:
    """BatchNorm forward pass as a compute graph (storyboard ch4/ch8/ch14):
    x -> mean -> minus -> square -> mean -> + eps -> sqrt -> divide -> x_hat,
    plus the direct x -> minus and minus -> divide edges. mean nodes carry STAT
    tags mu_B and sigma_B^2; sqrt carries sigma_B."""
    nodes = {
        "x": dict(label="x", pos=(-6.0, 0.0), color=ACT),
        "mean": dict(label=r"\mathrm{mean}", pos=(-4.3, 1.3), color=STAT, tag=r"\mu_B"),
        "minus": dict(label="-", pos=(-2.6, 0.0)),
        "square": dict(label=r"(\cdot)^2", pos=(-1.0, 1.3)),
        "var": dict(label=r"\mathrm{mean}", pos=(0.6, 1.3), color=STAT, tag=r"\sigma_B^2"),
        "eps": dict(label=r"+\epsilon", pos=(2.1, 1.3)),
        "sqrt": dict(label=r"\sqrt{\cdot}", pos=(3.5, 1.3), color=STAT, tag=r"\sigma_B"),
        "divide": dict(label=r"\div", pos=(4.6, 0.0)),
        "xhat": dict(label=r"\hat{x}", pos=(6.1, 0.0), color=XHAT),
    }
    edges = [("x", "mean"), ("x", "minus"), ("mean", "minus"), ("minus", "square"), ("square", "var"),
             ("var", "eps"), ("eps", "sqrt"), ("sqrt", "divide"), ("minus", "divide"), ("divide", "xhat")]
    g = ComputeGraph(nodes, edges)
    if scale != 1.0:
        g.scale(scale)
    return g


# =============================================================================
# Code blocks (Pygments, no LaTeX)
# =============================================================================
try:
    from pygments.style import Style as _PygStyle
    from pygments.token import (Comment, Keyword, Name, Number, Operator, Punctuation, String, Text as _PT)

    class BNCodeStyle(_PygStyle):
        """Muted syntax colours so semantic highlights (ACT, GAMMA...) still pop."""
        background_color = PANEL
        line_number_color = "#5A6273"
        styles = {
            _PT: "#D7DCE6", Comment: "italic #6B7489", Keyword: "#B9A7F0", Keyword.Constant: "#E7C98A",
            Name: "#D7DCE6", Name.Builtin: "#8FC7D9", Name.Function: "#8FC7D9", Name.Class: "#8FC7D9",
            Name.Decorator: "#B9A7F0", Number: "#E7C98A", String: "#9CCFA0", Operator: "#A0A8B8",
            Punctuation: "#A0A8B8",
        }
except Exception:  # pragma: no cover
    BNCodeStyle = "monokai"


def code_block(code: str, language: str = "python", size: float = SIZE_CODE, line_numbers: bool = False,
               background: bool = True, max_width: float = 13.0) -> Code:
    """Syntax-highlighted code (Menlo, BNCodeStyle). Lines: c.code_lines[i] (0-based).
    Leading/trailing blank lines are stripped; use textwrap.dedent for indented snippets."""
    c = Code(code_string=code.strip("\n"), language=language, formatter_style=BNCodeStyle,
             add_line_numbers=line_numbers, background="rectangle",
             background_config={"fill_color": PANEL, "stroke_color": GRID, "stroke_width": 1.5,
                                "corner_radius": 0.16, "buff": 0.3},
             paragraph_config={"font": MONO, "font_size": size, "line_spacing": 0.6})
    if not background:
        c.background.set_opacity(0)
    if c.width > max_width:
        logger.warning(f"code_block: {c.width:.1f} wide, scaling to {max_width}; use a smaller size")
        c.scale_to_fit_width(max_width)
    return c


def code_highlight(code: Code, lines: Sequence[int], color=HILITE, opacity: float = 0.1) -> VGroup:
    """Translucent bars behind the given 0-based line indices (add before/behind code)."""
    g = VGroup()
    left = code.code_lines.get_left()[0] - 0.12
    right = code.background.get_right()[0] - 0.12 if hasattr(code, "background") else code.get_right()[0]
    for i in lines:
        ln = code.code_lines[i]
        r = Rectangle(width=right - left, height=ln.height + 0.14, stroke_width=0, fill_color=color,
                      fill_opacity=opacity)
        r.move_to([0.5 * (left + right), ln.get_center()[1], 0])
        bar = Rectangle(width=0.05, height=ln.height + 0.14, stroke_width=0, fill_color=color, fill_opacity=0.9)
        bar.next_to(r, LEFT, buff=0)
        g.add(VGroup(r, bar))
    return g


__all__ = [n for n in dir() if not n.startswith("_")]
