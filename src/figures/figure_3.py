"""Figure 3 — pipeline overview (1x4 horizontal collage).

Panels: (a) segmentation (eval classes) over the original image | (b) initial linestrings (before
refinement) | (c) after refinement | (d) final merge.

The figure has to carry the two-problem narrative the body text tells around it (fragmentation in
(b), a doubled center line trimmed in (c), fragments chained in (d)), so a frame only qualifies
when both a strong trim (the double line was really there) and real chaining (fragments really
became one lane) happen together, on a scene whose final result is clean (plan §9.3 Fig. 3).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path

import config as cfg
import figure_render as fr
import figure_metrics as fm
from figure_base import FigureGenerator


class PipelineFigure(FigureGenerator):
    """Shows the flow of a scene through the segmentation -> vectorization -> refinement -> merge stages as a 1x4 collage."""

    name = "Figure_3"
    min_trim_drop = 50.0   # a double center line was really there and refinement removed it
    min_joined = 3         # fragments were really chained into one lane during merging
    f1_min = 0.45          # the final result must be clean, not merely a busy scene
    join_weight = 20.0     # px-equivalent weight of one joined fragment, for the sort score

    def build_figure(self, image_id, path):
        pred_img = self.read_prediction(image_id)
        if not fm.has_color(pred_img, cfg.ID2BGR.get(fm.CENTER_LINE_ID)):
            return None
        stage = self._detector.stage_linestrings(
            path, do_merge=True, merge_iters=self._detector.num_merges)
        trim = fm.measure_trim(stage)
        if trim["len_drop"] < self.min_trim_drop:
            return None
        merge = fm.measure_merge(stage)
        if merge["joined"] < self.min_joined:
            return None
        if not self.is_good_frame(stage, image_id):
            return None
        score = trim["len_drop"] + merge["joined"] * self.join_weight
        suffix = f"_{round(trim['len_drop'])}_{merge['joined']}"
        return self.compose(stage), suffix, score

    def is_good_frame(self, stage, image_id):
        """Decides whether this is a clean example whose frame F1@0.5 is above the threshold."""
        pred_anns = self._detector.convert_to_json(self.final_merge(stage), image_id)
        f1 = fm.measure_frame_f1(self.gt_annotations(image_id), pred_anns)
        return f1 is not None and f1 > self.f1_min

    def compose(self, stage):
        """Combines the four panels horizontally with white gaps."""
        height, width = stage["img_shape"]
        panels = [
            fr.overlay_segmentation(stage["image"], stage["pred_img"], cfg.EXCLUDE_IDS, alpha=1.0),
            fr.draw_strands(fr.make_white_canvas(height, width), stage["combined"]),
            fr.draw_strands(fr.make_white_canvas(height, width), stage["refined"]),
            fr.draw_strands(fr.make_white_canvas(height, width), self.final_merge(stage)),
        ]
        return fr.concat_horizontal(panels)


if __name__ == "__main__":
    PipelineFigure().run()
