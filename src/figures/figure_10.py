"""Figure 10 — the headline qualitative result, four regimes of agreement (1x5 collage).

Panels: (a) original | (b) + GT | (c) + segmentation (opaque) | (d) + final vector result
      | (e) TP green / FP red / FN blue.

The figure exists to show where the object metric and the pixel metric disagree, so frames are
split into four groups by the (frame F1@0.5, frame mIoU) pair, matched in the order listed:

    HF1_HIoU  both high            — the method working
    HF1_LIoU  objects right, pixels poor — thin lanes found but drawn a pixel off
    LF1_HIoU  pixels right, objects poor — the mask is there, the instances are wrong
    LF1_LIoU  both low             — the honest failures

Selection reads the per-image counts of the collected condition, so nothing is re-run to decide
what to draw, and the matching that produces panel (e) requires the class to agree as well as the
mask (R3-3c) — figure_match matches within a class, never across.

Each group is ordered by the property that defines it (agreement groups by score, disagreement
groups by how far the two metrics are apart) and capped at CAP frames, written as
{rank}_{image_id}_{F1 per mille}_{mIoU per mille}.png.

Usage (from src/):
    python figures/figure_10.py
    python figures/figure_10.py --split test --cap 5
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
import figure_match as fmatch
from util import load_json, group_annotations_by_image

NAME = "Figure_10"
METHOD = "lanestitch"
CAP = 100  # per group; an allowed ceiling, not a target (plan §9.1)

# (group, membership test on percentages, sort key, descending) — matched in this order.
GROUPS = [
    ("HF1_HIoU", lambda f1, miou: f1 > 60 and miou > 50, lambda row: row["f1"], True),
    ("HF1_LIoU", lambda f1, miou: f1 > miou + 20, lambda row: abs(row["f1"] - row["miou"]), True),
    ("LF1_HIoU", lambda f1, miou: f1 < miou - 10, lambda row: abs(row["f1"] - row["miou"]), True),
    ("LF1_LIoU", lambda f1, miou: f1 < 25 and miou < 30, lambda row: row["f1"], False),
]


class QualitativeGroups:
    """Split the frames of a condition into the four agreement regimes and render each group."""

    def __init__(self, split: str, cap: int = CAP):
        self._split = split
        self._cap = cap
        self._detector = ff.build_detector(split)
        self._segmentation_dir = ff.segmentation_dir(split)
        self._condition = ff.ConditionFrames("methods", METHOD, split)
        self._out_dir = os.path.join(cfg.RESULT_PATH, "Figure", NAME)

    def run(self):
        scores = self._condition.scores()
        if scores is None:
            print(f"[{NAME}] methods/{METHOD}/{self._split} not collected -> nothing to draw")
            return
        painter = ff.PredictionPainter(self._detector, self._condition.predictions())
        gt = self._gt_annotations()
        written = 0
        for group, selected in self._grouped(scores).items():
            written += self._render_group(group, selected, painter, gt)
        print(f"[{NAME}] {written} frames -> {self._out_dir}")

    def _grouped(self, scores) -> dict:
        """{group: frames}, each ordered by its own rule and capped."""
        table = scores.dropna(subset=["f1", "miou"])
        assigned = table.assign(group=[assign_group(row["f1"] * 100, row["miou"] * 100)
                                       for _, row in table.iterrows()])
        selected = {}
        for group, _, key, descending in GROUPS:
            members = assigned[assigned["group"] == group]
            ordered = members.assign(sort_key=[key(row) for _, row in members.iterrows()])
            ordered = ordered.sort_values("sort_key", ascending=not descending)
            print(f"[{NAME}] {group}: {len(members)} frames -> {min(len(members), self._cap)} written")
            selected[group] = ordered.head(self._cap)
        return selected

    def _render_group(self, group: str, selected, painter, gt: dict) -> int:
        out_dir = os.path.join(self._out_dir, group)
        os.makedirs(out_dir, exist_ok=True)
        written = 0
        for rank, (image_id, row) in enumerate(tqdm(list(selected.iterrows()),
                                                    desc=f"{NAME}/{group}"), 1):
            image = ff.read_image(self._split, image_id)
            if image is None:
                continue
            name = (f"{rank:03d}_{image_id}_{round(row['f1'] * 1000)}"
                    f"_{round(row['miou'] * 1000)}.png")
            cv2.imwrite(os.path.join(out_dir, name),
                        self._compose(image, image_id, painter, gt.get(image_id, [])))
            written += 1
        return written

    def _compose(self, image, image_id: str, painter, gt_anns: list):
        strands = painter.strands(image_id, image.shape[:2])
        panels = [image.copy(),
                  ff.gt_panel(image, gt_anns, self._detector),
                  fr.overlay_segmentation(image, self._segmentation(image_id),
                                          cfg.EXCLUDE_IDS, alpha=1.0),
                  fr.draw_strands(image.copy(), strands),
                  fmatch.tpfpfn_panel(self._detector, image, strands, gt_anns)]
        return fr.concat_horizontal(panels)

    def _segmentation(self, image_id: str):
        return cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))

    def _gt_annotations(self) -> dict:
        data = load_json(cfg.coco_anno_path(self._split))
        if not data:
            return {}
        return group_annotations_by_image(
            [a for a in data["annotations"] if a.get("category_id") not in cfg.EXCLUDE_IDS])


def assign_group(f1: float, miou: float):
    """First matching group of the four regimes (None when the frame is in none of them)."""
    for group, test, _, _ in GROUPS:
        if test(f1, miou):
            return group
    return None


def main():
    parser = argparse.ArgumentParser(description="Figure 10 — headline qualitative result")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--cap", type=int, default=CAP)
    args = parser.parse_args()
    QualitativeGroups(args.split, args.cap).run()


if __name__ == "__main__":
    main()
