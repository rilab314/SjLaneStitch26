"""Figure 9 — the same tile vectorized by the baseline and by LaneStitch (2x2 collage).

Reviewers 2 and 3 both asked for a comparison against other raster-to-vector post-processing, not
only against the segmentation itself (R2-2a / R3-2a). Table II gives the numbers; this figure shows
what the numbers mean on one tile:

    (a) original                                  | (b) + segmentation output
    (c) Baseline (skeleton + Douglas-Peucker)     | (d) LaneStitch

The 2x2 layout fits a single column of the IEEE two-column page, which a 1x4 strip does not.

Panel (b) is the class mask the two methods start from, drawn opaque in class colours, so the
reader can see which gaps the segmentation itself closed and which it left open.

Both prediction panels use one rendering rule — class-coloured polylines with a dot at each
endpoint — so any difference the reader sees comes from the algorithm and not from the drawing.
The dots are the point of the figure: a lane left in four pieces carries eight of them.

Frames are chosen from the stored per-image scores, never by re-running anything (plan §9.2): the
gap over the baseline must be at least MIN_GAIN, our own result must be clean enough to be
worth showing (MIN_F1), the baseline must actually be fragmenting on this tile (MIN_B2_FRAG), and the tile
must hold between MIN_GT and MAX_GT lanes so the panel is neither empty nor unreadable. Candidates
are ordered by the gap and the first CAP written as {rank}_{image_id}_{gap in per mille}.png.

Usage (from src/):
    python figures/figure_9.py
    python figures/figure_9.py --split test --cap 10
"""
import os
import sys
import argparse

import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import figure_render as fr
import figure_frames as ff

NAME = "Figure_9"
OURS = "lanestitch"
BASELINES = ["b2_skeldp"]
PANEL_ORDER = ["b2_skeldp", OURS]
MIN_GAIN = 0.20       # F1 lead over the baseline; below this the panels look alike
MIN_F1 = 0.50         # only tiles where our own result is clean
MIN_B2_FRAG = 1.5     # the baseline must be splitting lanes here, or the comparison shows nothing
MIN_GT, MAX_GT = 8, 25
CAP = 40


class BaselineComparison:
    """Pick the tiles where LaneStitch visibly beats the baseline and render the four panels."""

    def __init__(self, split: str, cap: int = CAP):
        self._split = split
        self._cap = cap
        self._detector = ff.build_detector(split)
        self._conditions = {method: ff.ConditionFrames("methods", method, split)
                            for method in PANEL_ORDER}
        self._segmentation_dir = ff.segmentation_dir(split)
        self._out_dir = os.path.join(cfg.RESULT_PATH, "Figure", NAME)

    def run(self):
        selected = self._select()
        if selected is None or selected.empty:
            print(f"[{NAME}] nothing selected -> no figure written")
            return
        painters = {method: ff.PredictionPainter(self._detector, condition.predictions())
                    for method, condition in self._conditions.items()}
        os.makedirs(self._out_dir, exist_ok=True)
        written = 0
        for rank, (image_id, row) in enumerate(tqdm(list(selected.iterrows()), desc=NAME), 1):
            written += int(self._write(rank, image_id, row, painters))
        print(f"[{NAME}] {written} frames -> {self._out_dir}")

    def _select(self):
        """Candidate frames ordered by how far LaneStitch is ahead of the baseline."""
        scores = {method: condition.scores() for method, condition in self._conditions.items()}
        if any(frame is None for frame in scores.values()):
            return None
        ours = scores[OURS]
        best_baseline = scores[BASELINES[0]]["f1"]
        for method in BASELINES[1:]:
            best_baseline = best_baseline.combine(scores[method]["f1"], max)
        table = ours.assign(gain=ours["f1"] - best_baseline,
                            b2_frag=scores["b2_skeldp"]["fragmentation"])
        keep = table[(table["gain"] >= MIN_GAIN) & (table["f1"] >= MIN_F1)
                     & (table["b2_frag"] >= MIN_B2_FRAG)
                     & table["n_gt"].between(MIN_GT, MAX_GT)]
        print(f"[{NAME}] {len(keep)} candidate tiles of {len(table)}")
        return keep.sort_values("gain", ascending=False).head(self._cap)

    def _write(self, rank: int, image_id: str, row, painters: dict) -> bool:
        image = ff.read_image(self._split, image_id)
        if image is None:
            print(f"[{NAME}] image missing for {image_id} -> skipped")
            return False
        segmentation = cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))
        if segmentation is None:
            print(f"[{NAME}] segmentation missing for {image_id} -> skipped")
            return False
        panels = [image.copy(),
                  fr.overlay_segmentation(image, segmentation, cfg.EXCLUDE_IDS, alpha=1.0)]
        panels += [painters[method].panel(image, image_id) for method in PANEL_ORDER]
        name = f"{rank:03d}_{image_id}_{round(row['gain'] * 1000)}.png"
        cv2.imwrite(os.path.join(self._out_dir, name), fr.concat_grid(panels, columns=2))
        return True


def main():
    parser = argparse.ArgumentParser(description="Figure 9 — baseline qualitative comparison")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--cap", type=int, default=CAP)
    args = parser.parse_args()
    BaselineComparison(args.split, args.cap).run()


if __name__ == "__main__":
    main()
