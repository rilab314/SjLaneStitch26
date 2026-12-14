"""Figure 5 — vectorization: curvature-aware tracing + residual re-extraction (1x2 horizontal collage).

Demo class = center_line (single color). Panels:
(a) original image + segmentation blobs | (b) residual re-extraction result (first pass = gray,
recovered = orange), with endpoint dots. The traced sample points are the gray line of (b), so a
separate sample-point panel is not drawn (author decision 2026-09-12).

The body text (Sec. III-B) makes a specific claim: the first trace skips a branch at a fork, and
residual re-extraction recovers that one branch whole. A frame only qualifies when it has a single
residual strand long enough to be that branch, and that strand starts near a first-pass strand's
points (so it reads as a fork, not an unrelated leftover) (plan §9.3 Fig. 5).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path

import config as cfg
import figure_render as fr
import figure_metrics as fm
from figure_base import FigureGenerator


class VectorizationFigure(FigureGenerator):
    """Shows center_line's blob -> traced lines + residual recovery as a 1x2 collage."""

    name = "Figure_5"
    cls = fm.CENTER_LINE_ID
    render = cfg.RENDER_ID2BGR.get(fm.CENTER_LINE_ID, (255, 77, 77))
    gray = (170, 170, 170)
    orange = (0, 140, 255)
    min_branch_len = 30.0   # the recovered branch itself must be long, not a handful of stray pixels
    fork_radius = 15.0      # px: how close a residual strand's endpoint must be to a first-pass strand

    def build_figure(self, image_id, path):
        pred_img = self.read_prediction(image_id)
        if not fm.has_color(pred_img, cfg.ID2BGR.get(self.cls)):
            return None
        stage = self._detector.stage_linestrings(path, do_merge=False)
        residual = self._center_lines(stage["res"])
        first = self._center_lines(stage["first"])
        if not residual or not first:
            return None
        branch = self._longest_fork_branch(residual, first)
        if branch is None:
            return None
        return self.compose(stage["image"], pred_img, first, residual), f"_{round(branch)}", branch

    def _center_lines(self, strands):
        return [s for s in strands if s.class_id == self.cls]

    def _longest_fork_branch(self, residual, first):
        """Length of the longest residual strand that starts near a first-pass strand, or None."""
        lengths = [fm.arc_length(s.points) for s in residual if self._near_first_pass(s, first)]
        candidates = [length for length in lengths if length >= self.min_branch_len]
        return max(candidates) if candidates else None

    def _near_first_pass(self, strand, first):
        """Whether either endpoint of `strand` lies within fork_radius of some first-pass strand."""
        if strand.points is None or len(strand.points) == 0:
            return False
        endpoints = np.asarray([strand.points[0], strand.points[-1]], dtype=np.float64)
        for other in first:
            if other.points is None or len(other.points) == 0:
                continue
            dists = np.linalg.norm(
                endpoints[:, None, :] - np.asarray(other.points, dtype=np.float64)[None, :, :], axis=-1)
            if dists.min() <= self.fork_radius:
                return True
        return False

    def compose(self, image, pred_img, first, residual):
        """Combines the two panels horizontally with a gap between them."""
        height, width = self._detector._img_shape
        panels = [
            self.blob_panel(image, pred_img, height, width),
            self.residual_panel(first, residual, height, width),
        ]
        return fr.concat_horizontal(panels)

    def blob_panel(self, image, pred_img, height, width):
        """(a) Paints the segmentation blobs in render color on the original image."""
        canvas = image.copy()
        canvas[np.all(pred_img == cfg.ID2BGR.get(self.cls), axis=-1)] = self.render
        return canvas

    def residual_panel(self, first, residual, height, width):
        """(b) Overlays the residual-recovered lines (orange) on the first-pass lines (gray), with endpoint dots."""
        canvas = fr.make_white_canvas(height, width)
        for strand in first:
            fr.draw_strand(canvas, strand.points, self.gray, thickness=3, draw_dots=True)
        for strand in residual:
            fr.draw_strand(canvas, strand.points, self.orange, thickness=3, draw_dots=True)
        return canvas


if __name__ == "__main__":
    VectorizationFigure().run()
