"""Figure 1 — final lane extraction result (prediction) showcase.

Overlays the final linestrings (extracted and merged with the best parameters) on the
original satellite image using class colors + endpoint dots.

The figure previews the method before it is explained (Section I), so a frame only qualifies
when it also shows several classes recovered together, not just one clean class in isolation
(plan §9.3 Fig. 1). Candidates are ranked by frame F1 and only the top `cap` are written.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path

import config as cfg
import figure_render as fr
import figure_metrics as fm
from figure_base import FigureGenerator


class ResultShowcaseFigure(FigureGenerator):
    """Selects clean, multi-class results and ranks them by frame F1 for the Section I preview."""

    name = "Figure_1"
    f1_min = 0.60          # a showcase frame must be clean, not merely passable
    min_classes = 3        # several classes recovered together, not one class in isolation
    gt_min, gt_max = 6, 20  # enough lanes to be impressive, few enough to stay readable

    def build_figure(self, image_id, path):
        stage = self._detector.stage_linestrings(
            path, do_merge=True, merge_iters=self._detector.num_merges)
        final = self.final_merge(stage)
        f1 = self.frame_f1(image_id, final)
        if f1 is None or f1 < self.f1_min:
            return None
        if len({strand.class_id for strand in final}) < self.min_classes:
            return None
        n_gt = len([a for a in self.gt_annotations(image_id)
                    if a.get("category_id") not in cfg.EXCLUDE_IDS])
        if not (self.gt_min <= n_gt <= self.gt_max):
            return None
        canvas = stage["image"].copy()
        fr.draw_strands(canvas, final, dots=True)
        return canvas, f"_{round(f1 * 1000)}", f1

    def frame_f1(self, image_id, final):
        """Converts the final linestrings to RLE predictions and computes the frame F1@0.5."""
        pred_anns = self._detector.convert_to_json(final, image_id)
        return fm.measure_frame_f1(self.gt_annotations(image_id), pred_anns)


if __name__ == "__main__":
    ResultShowcaseFigure().run()
