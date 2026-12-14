"""
Pictures of the cases stage_errors.py counted, so a count can be checked by eye (stage_error_examples)

One collage per case, four panels on the same crop of the tile:

    (a) image + GT of the class, the two lanes of the case drawn thick (A red, B blue)
    (b) the segmentation mask of the class
    (c) the "before" condition of the stage, the lines of the case drawn thick
    (d) the "after" condition, the line of the case drawn thick in magenta

Which conditions are before/after follows the stage the kind belongs to (see stage_errors.py).
Cases are read from stats/stage_errors_<split>.csv and written to stats/stage_errors_examples/<kind>/.

Usage (from src/):
    python experiment/stage_error_examples.py --kind mrg_serial --cap 30
    python experiment/stage_error_examples.py --kind vec_split --cap 20
"""
import os
import sys
import argparse

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import evaluator
import figure_render as fr
import figure_frames as ff
from figure_match import mask_strands
from util import load_json
from evaluator import ann_to_mask

STAGE_CONDITIONS = {"vec": ("res", "res"), "ref": ("res", "res_ref"), "mrg": ("res_ref", "full"),
                    "gt_dup_vec": ("res", "res"), "gt_dup_mrg": ("res_ref", "full"),
                    "gt_rail": ("res", "res_ref"), "pre_joined": ("res_ref", "full")}
RED, BLUE, MAGENTA = (0, 0, 255), (255, 80, 0), (255, 0, 255)   # BGR
MARGIN = 60
MIN_CROP = 256
PANEL_HEIGHT = 512


class ExampleRenderer:
    """Draws the top cases of one kind from the stored predictions and GT."""

    def __init__(self, split: str, kind: str):
        self._split = split
        self._kind = kind
        before, after = STAGE_CONDITIONS.get(kind) or STAGE_CONDITIONS[kind.split("_")[0]]
        self._before, self._after = before, after
        self._detector = ff.build_detector(split)
        self._gt = self._grouped(cfg.coco_anno_path(split))
        self._preds = {name: self._grouped(os.path.join(cfg.result_dir("ablation", name, split),
                                                         "coco_pred.json"))
                       for name in {before, after}}
        self._segmentation_dir = ff.segmentation_dir(split)
        self._out_dir = os.path.join(cfg.RESULT_PATH, "stats", "stage_errors_examples", kind)

    @staticmethod
    def _grouped(path: str) -> dict:
        data = load_json(path)
        annotations = data["annotations"] if isinstance(data, dict) else data
        return evaluator.group_anns_by_image_class(annotations)

    def run(self, cases: pd.DataFrame):
        os.makedirs(self._out_dir, exist_ok=True)
        for rank, row in enumerate(cases.itertuples(index=False), 1):
            collage = self._render(row)
            if collage is None:
                continue
            name = f"{rank:03d}_{row.image_id}_{row.class_name}_gap{row.gap_px}.png"
            cv2.imwrite(os.path.join(self._out_dir, name), collage)
        print(f"[examples] {len(cases)} cases -> {self._out_dir}")

    def _render(self, row):
        image = ff.read_image(self._split, row.image_id)
        if image is None:
            return None
        class_id = {name: cid for cid, name in cfg.ID2NAME.items()}[row.class_name]
        gts = self._gt.get(row.image_id, {}).get(class_id, [])
        self._detector._img_shape = image.shape[:2]
        gt_ids = [int(v) for v in (row.gt_a, row.gt_b) if not pd.isna(v)]
        pred_ids = [int(v) for v in (row.pred_id, row.pred_b) if not pd.isna(v)]
        panels = [self._lanes_panel(image, gts, gt_ids, (RED, BLUE)),
                  self._segmentation_panel(image, row.image_id, class_id),
                  self._lanes_panel(image, self._lines(row.image_id, class_id, self._before),
                                    pred_ids if self._before == self._after
                                    or self._kind.startswith(("ref", "gt_rail")) else [],
                                    (RED, BLUE)),
                  self._lanes_panel(image, self._lines(row.image_id, class_id, self._after),
                                    pred_ids if self._before != self._after else [], (MAGENTA,))]
        box = self._crop_box([gts[i] for i in gt_ids], image.shape[:2])
        return fr.concat_horizontal([self._crop(p, box) for p in panels])

    def _lines(self, image_id, class_id, condition):
        return self._preds[condition].get(image_id, {}).get(class_id, [])

    def _lanes_panel(self, image, anns, highlight, colors):
        canvas = image.copy()
        height, width = image.shape[:2]
        for index, ann in enumerate(anns):
            mask = ann_to_mask(ann, height, width)
            if not mask.any():
                continue
            strands = mask_strands(self._detector, mask, int(ann["category_id"]))
            if index in highlight:
                color = colors[min(highlight.index(index), len(colors) - 1)]
                for strand in strands:
                    fr.draw_strand(canvas, strand.points, color, thickness=5)
            else:
                fr.draw_strands(canvas, strands)
        return canvas

    def _segmentation_panel(self, image, image_id, class_id):
        seg = cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))
        canvas = image.copy()
        if seg is not None:
            canvas[np.all(seg == np.array(cfg.ID2BGR[class_id]), axis=-1)] = \
                cfg.RENDER_ID2BGR.get(class_id, cfg.ID2BGR[class_id])
        return canvas

    @staticmethod
    def _crop_box(anns, shape):
        height, width = shape
        masks = [ann_to_mask(a, height, width) for a in anns]
        rows, cols = np.nonzero(np.any(masks, axis=0)) if masks else (np.array([0]), np.array([0]))
        top, bottom = max(rows.min() - MARGIN, 0), min(rows.max() + MARGIN, height)
        left, right = max(cols.min() - MARGIN, 0), min(cols.max() + MARGIN, width)
        if bottom - top < MIN_CROP:
            centre = (top + bottom) // 2
            top, bottom = max(centre - MIN_CROP // 2, 0), min(centre + MIN_CROP // 2, height)
        if right - left < MIN_CROP:
            centre = (left + right) // 2
            left, right = max(centre - MIN_CROP // 2, 0), min(centre + MIN_CROP // 2, width)
        return top, bottom, left, right

    @staticmethod
    def _crop(panel, box):
        top, bottom, left, right = box
        crop = panel[top:bottom, left:right]
        scale = PANEL_HEIGHT / max(crop.shape[0], 1)
        return cv2.resize(crop, (int(crop.shape[1] * scale), PANEL_HEIGHT),
                          interpolation=cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description="Pictures of the stage-error cases")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--kind", default="mrg_serial")
    parser.add_argument("--cap", type=int, default=30)
    parser.add_argument("--sort", default="gap_px", help="column to sort by, descending")
    parser.add_argument("--ascending", action="store_true")
    args = parser.parse_args()
    path = os.path.join(cfg.RESULT_PATH, "stats", f"stage_errors_{args.split}.csv")
    cases = pd.read_csv(path)
    cases = cases[cases["kind"] == args.kind].rename(columns={"class": "class_name"})
    if cases["pred_id"].notna().all():   # fused kinds list one row per lane pair of a line
        cases = cases.drop_duplicates(subset=["image_id", "class_name", "pred_id"])
    if args.sort in cases.columns:
        cases = cases.sort_values(args.sort, ascending=args.ascending)
    ExampleRenderer(args.split, args.kind).run(cases.head(args.cap))


if __name__ == "__main__":
    main()
