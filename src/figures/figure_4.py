"""Figure 4 — GT vs segmentation comparison for the two excluded classes (guiding_line, safety_zone).

Section III-A makes two separate claims, one per class, and this figure has to prove each on its
own evidence rather than just show "enough instances exist":

    guiding_line -- the crossing strokes form a grid that segmentation returns as disorganized
                     fragments, not individual lines.
    safety_zone  -- it is an area feature, and its mask is poorly segmented.

So the two classes are ranked independently on different metrics (plan §9.3 Fig. 4):
    guiding_line: predicted-mask connected components / GT instance count -- a grid broken into
                  visibly more pieces than the real objects reads as "disorganized fragments".
    safety_zone:  predicted/GT pixel recall -- a low recall reads as "poorly segmented".

Each class writes its own ranked folder (Figure_4/guiding_line, Figure_4/safety_zone); the paper
uses one pair from each, stacked by hand into the final two-row figure.

Usage (from src/):
    python figures/figure_4.py
    python figures/figure_4.py --split test --cap 10
"""
import os
import sys
import argparse

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import figure_render as fr
import figure_frames as ff
from evaluator import ann_to_mask
from util import load_json, group_annotations_by_image

NAME = "Figure_4"
GUIDING_LINE_ID = 8
SAFETY_ZONE_ID = 10
MIN_GUIDING_INSTANCES = 4      # several crossing strokes must be present for a "grid" to read
MIN_COMPONENT_RATIO = 1.5      # predicted components per GT instance, for "disorganized fragments"
MIN_SAFETY_INSTANCES = 3       # the area must be substantial enough to judge
MAX_SAFETY_RECALL = 0.5        # predicted/GT pixel recall, for "poorly segmented"
CAP = 100


class ExcludedClassScan:
    """Rank one excluded class's frames by the metric that supports its own claim."""

    class_id = None
    min_instances = 0

    def __init__(self, split: str):
        self._split = split
        self._segmentation_dir = ff.segmentation_dir(split)
        self._gt = self._load_gt()

    def _load_gt(self) -> dict:
        data = load_json(cfg.coco_anno_path(self._split))
        if not data:
            return {}
        anns = [a for a in data["annotations"] if a.get("category_id") == self.class_id]
        return group_annotations_by_image(anns)

    def run(self, cap: int) -> list:
        candidates = []
        for image_id, anns in tqdm(self._gt.items(), desc=f"{NAME} scan {cfg.ID2NAME[self.class_id]}"):
            if len(anns) < self.min_instances:
                continue
            entry = self.measure(image_id, anns)
            if entry is not None:
                candidates.append(entry)
        candidates.sort(key=lambda entry: entry["score"], reverse=True)
        print(f"[{NAME}] {cfg.ID2NAME[self.class_id]}: {len(candidates)} candidates "
              f"of {len(self._gt)} frames with the class")
        return candidates[:cap]

    def measure(self, image_id: str, anns: list):
        raise NotImplementedError

    def segmentation(self, image_id: str):
        return cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))

    def class_mask(self, seg) -> np.ndarray:
        return np.all(seg == cfg.ID2BGR[self.class_id], axis=-1).astype(np.uint8)


class GuidingLineScan(ExcludedClassScan):
    """Score by how many disconnected pieces the predicted grid breaks into."""

    class_id = GUIDING_LINE_ID
    min_instances = MIN_GUIDING_INSTANCES

    def measure(self, image_id: str, anns: list):
        seg = self.segmentation(image_id)
        if seg is None:
            return None
        n_components = max(cv2.connectedComponents(self.class_mask(seg))[0] - 1, 0)
        ratio = n_components / len(anns)
        if ratio < MIN_COMPONENT_RATIO:
            return None
        return {"image_id": image_id, "anns": anns, "score": ratio, "metric": f"{ratio:.2f}"}


class SafetyZoneScan(ExcludedClassScan):
    """Score by how little of the GT area the segmentation recovers."""

    class_id = SAFETY_ZONE_ID
    min_instances = MIN_SAFETY_INSTANCES

    def measure(self, image_id: str, anns: list):
        seg = self.segmentation(image_id)
        if seg is None:
            return None
        height, width = seg.shape[:2]
        gt_mask = np.zeros((height, width), dtype=np.uint8)
        for ann in anns:
            gt_mask |= ann_to_mask(ann, height, width)
        gt_area = int(gt_mask.sum())
        if gt_area == 0:
            return None
        recall = float((gt_mask & self.class_mask(seg)).sum()) / gt_area
        if recall >= MAX_SAFETY_RECALL:
            return None
        return {"image_id": image_id, "anns": anns, "score": -recall, "metric": f"{recall:.2f}"}


class ExcludedClassFigure:
    """Renders each excluded class's top candidates into its own ranked folder."""

    SCANS = {"guiding_line": GuidingLineScan, "safety_zone": SafetyZoneScan}

    def __init__(self, split: str, cap: int = CAP):
        self._split = split
        self._cap = cap
        self._segmentation_dir = ff.segmentation_dir(split)
        self._out_dir = os.path.join(cfg.RESULT_PATH, "Figure", NAME)

    def run(self):
        written = 0
        for class_name, scan_cls in self.SCANS.items():
            selected = scan_cls(self._split).run(self._cap)
            written += self._render(class_name, scan_cls.class_id, selected)
        print(f"[{NAME}] {written} frames -> {self._out_dir}")

    def _render(self, class_name: str, class_id: int, selected: list) -> int:
        if not selected:
            return 0
        out_dir = os.path.join(self._out_dir, class_name)
        os.makedirs(out_dir, exist_ok=True)
        written = 0
        for rank, entry in enumerate(tqdm(selected, desc=f"{NAME}/{class_name}"), 1):
            image = ff.read_image(self._split, entry["image_id"])
            if image is None:
                continue
            collage = fr.concat_horizontal([
                fr.draw_annotations_on_image(image.copy(), entry["anns"], []),
                self._pred_panel(image, entry["image_id"], class_id),
            ])
            name = f"{rank:03d}_{entry['image_id']}_{entry['metric']}.png"
            cv2.imwrite(os.path.join(out_dir, name), collage)
            written += 1
        return written

    def _pred_panel(self, image: np.ndarray, image_id: str, class_id: int) -> np.ndarray:
        """Overlays the segmentation prediction's pixels for the class on the original in render color."""
        seg = cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))
        out = image.copy()
        color = cfg.ID2BGR.get(class_id)
        if seg is None or color is None:
            return out
        render = cfg.RENDER_ID2BGR.get(class_id, color)
        out[np.all(seg == color, axis=-1)] = render
        return out


def main():
    parser = argparse.ArgumentParser(description="Figure 4 — excluded classes, GT vs segmentation")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--cap", type=int, default=CAP)
    args = parser.parse_args()
    ExcludedClassFigure(args.split, args.cap).run()


if __name__ == "__main__":
    main()
