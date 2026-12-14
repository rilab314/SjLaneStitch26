"""Figure 2 — overall workflow diagram of LaneStitch (static, no data).

Six stage boxes in two rows, joined by arrows labeled with the data that passes between stages.
Two dashed loops mark the residual pass of vectorization and the repeated merging pass.
The output is written as PNG (manuscript draft), SVG, and EMF (Word), the EMF via Inkscape.

Coordinates are in a 2000 x 1228 canvas with y pointing down, so the layout reads like the page.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import config as cfg

WIDTH, HEIGHT = 2000, 1228
DPI = 300
FIG_INCHES = (3200 / DPI, 1964 / DPI)
FONT = "Liberation Serif"   # metric-compatible with Times New Roman
INK = "#333333"
LOOP_INK = "#5a5a5a"
STAGE_FILL = "#f2f2f2"
END_FILL = "#d9d9d9"
LINE_W = 2.6
BOX_FONT = 26
LABEL_FONT = 23
PRINT_WIDTH_MM = 88.0     # one IEEE column, the size of the earlier EMF
HEAD_LEN = 40            # length of a loop arrowhead in canvas units

# name: (x0, y0, x1, y1, text, rounded)
BOXES = {
    "tile": (20, 32, 636, 166, "Satellite tile", False),
    "seg": (50, 295, 608, 490, "Semantic\nSegmentation", True),
    "vec": (720, 295, 1278, 490, "Vectorization", True),
    "ref": (1390, 295, 1948, 490, "Refinement", True),
    "out": (50, 805, 608, 1000, "Vector lane objects", False),
    "smooth": (720, 808, 1278, 1000, "Smoothing", True),
    "merge": (1390, 808, 1948, 1000, "Merging", True),
}

# (start, end, label, label position, horizontal alignment)
ARROWS = [
    ((330, 166), (330, 295), None, None, "center"),
    ((608, 392), (720, 392), "class label map", (664, 215), "center"),
    ((1278, 392), (1390, 392), "ordered linestrings", (1334, 215), "center"),
    ((1670, 490), (1670, 808), "trimmed\nlinestrings", (1645, 618), "right"),
    ((1390, 905), (1278, 905), "merged lanes", (1334, 733), "center"),
    ((720, 905), (608, 905), "smoothed lanes", (664, 733), "center"),
]

# dashed loops: polyline points (the last segment carries the arrowhead), label, label position
LOOPS = [
    ([(1198, 490), (1198, 648), (800, 648), (800, 490)], "residual pass", (1000, 552)),
    ([(1470, 1000), (1470, 1160), (1868, 1160), (1868, 1000)], "repeat ×N", (1670, 1065)),
]


class WorkflowFigure:
    """Draws the static workflow diagram and writes it in PNG, SVG, and EMF."""

    def __init__(self, out_dir: str):
        self._out_dir = out_dir
        plt.rcParams["font.family"] = FONT
        plt.rcParams["svg.fonttype"] = "none"
        self._fig = plt.figure(figsize=FIG_INCHES, dpi=DPI)
        self._ax = self._fig.add_axes([0, 0, 1, 1])
        self._ax.set_xlim(0, WIDTH)
        self._ax.set_ylim(HEIGHT, 0)
        self._ax.axis("off")

    def run(self):
        for name in BOXES:
            self._draw_box(*BOXES[name])
        for start, end, label, pos, align in ARROWS:
            self._draw_arrow(start, end, INK, "-")
            if label:
                self._draw_label(label, pos, align)
        for points, label, pos in LOOPS:
            self._draw_loop(points)
            self._draw_label(label, pos, "center")
        return self._save()

    def _draw_box(self, x0, y0, x1, y1, text, rounded):
        style = "round,pad=0,rounding_size=28" if rounded else "square,pad=0"
        fill = STAGE_FILL if rounded else END_FILL
        self._ax.add_patch(FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0, boxstyle=style,
            facecolor=fill, edgecolor=INK, linewidth=LINE_W * 1.3))
        self._ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
                      fontsize=BOX_FONT, fontweight="bold", color=INK, linespacing=1.15)

    def _draw_arrow(self, start, end, color, linestyle):
        self._ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>,head_length=0.9,head_width=0.45",
            mutation_scale=22, color=color, linewidth=LINE_W, linestyle=linestyle,
            shrinkA=0, shrinkB=0))

    def _draw_loop(self, points):
        """Dashed path with a solid head: the head alone is drawn as a short solid arrow."""
        head = HEAD_LEN if points[-1][1] < points[-2][1] else -HEAD_LEN
        tail = (points[-1][0], points[-1][1] + head)
        xs, ys = zip(*(points[:-1] + [tail]))
        self._ax.plot(xs, ys, color=LOOP_INK, linewidth=LINE_W * 0.9, linestyle=(0, (4, 2.5)),
                      solid_capstyle="butt")
        self._draw_arrow(tail, points[-1], LOOP_INK, "-")

    def _draw_label(self, text, pos, align):
        self._ax.text(pos[0], pos[1], text, ha=align, va="center", fontsize=LABEL_FONT,
                      style="italic", color=INK, linespacing=1.3)

    def _save(self):
        os.makedirs(self._out_dir, exist_ok=True)
        png = os.path.join(self._out_dir, "figure2.png")
        svg = os.path.join(self._out_dir, "figure2.svg")
        self._fig.savefig(png, dpi=DPI, facecolor="white")
        self._fig.savefig(svg, facecolor="white")
        plt.close(self._fig)
        set_print_width(svg, PRINT_WIDTH_MM)
        convert_to_emf(svg, os.path.join(self._out_dir, "figure2.emf"))
        return png


def set_print_width(svg_path: str, width_mm: float):
    """Rescales the SVG page to the printed column width, so the EMF lands in Word at that size."""
    with open(svg_path, encoding="utf-8") as f:
        text = f.read()
    height_mm = width_mm * FIG_INCHES[1] / FIG_INCHES[0]
    text = re.sub(r'<svg([^>]*?) width="[^"]+" height="[^"]+"',
                  rf'<svg\1 width="{width_mm:.2f}mm" height="{height_mm:.2f}mm"', text, count=1)
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(text)


def convert_to_emf(svg_path: str, emf_path: str):
    """Converts the SVG to EMF with Inkscape (`$INKSCAPE` or `inkscape` on PATH).

    LibreOffice is not used: it places the drawing on an A4 page and crops what falls outside."""
    inkscape = os.environ.get("INKSCAPE") or shutil.which("inkscape")
    if inkscape is None:
        print("[figure_2] inkscape not found, EMF skipped")
        return
    subprocess.run([inkscape, svg_path, "--export-type=emf", f"--export-filename={emf_path}"],
                   check=True, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=os.path.join(cfg.RESULT_PATH, "Figure", "Figure_2"))
    args = parser.parse_args()
    print(f"[figure_2] -> {WorkflowFigure(args.out_dir).run()}")


if __name__ == "__main__":
    main()
