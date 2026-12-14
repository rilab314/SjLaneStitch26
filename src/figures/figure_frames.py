"""Per-frame scores and prediction rendering for the result figures (figure_frames).

The result figures of the revision — the baseline comparison (Fig. 9), the headline qualitative
panel (Fig. 11) and the failure cases (Fig. 12) — all need the same two things: *which frames to
draw*, and *how to draw a stored prediction*.

Both come from files that already exist, so no figure re-runs the pipeline to choose its frames:

    results/<RUN_ID>/<kind>/<key>/<split>/per_image_counts.csv   tp/fp/fn and pixel counts
    results/<RUN_ID>/<kind>/<key>/<split>/per_image_geom.csv     Chamfer and fragmentation
    results/<RUN_ID>/<kind>/<key>/<split>/coco_pred.json         the instances themselves

Frame F1 is the macro average over the classes the frame actually contains, the same rule the
split-level tables use, only restricted to one image. Frame mIoU is the macro average over the
classes with a non-empty union. Neither is averaged from stored ratios — the counts are summed
first, so a frame score and the table it belongs to are computed the same way (plan §11.5 rule 1).

Drawing goes through the stored predictions rather than a live LaneStitcher, so a figure shows the
prediction that was actually scored. Each instance mask is thinned back to a polyline in order to
place the endpoint dots, which is what makes fragmentation visible: a lane broken into four pieces
carries eight dots.
"""
import os

import cv2
import numpy as np
import pandas as pd

import config as cfg
import figure_render as fr
import table_common as tc
from util import load_json, group_annotations_by_image
from evaluator import ann_to_mask
from lane_stitcher import LaneStitcher
from stitch_config import load_stitch_config
from figure_match import mask_strands

FRAME_FIELDS = ("f1", "miou", "n_gt", "n_pred", "fragmentation")


class ConditionFrames:
    """Per-frame scores of one collected condition, keyed by image_id."""

    def __init__(self, kind: str, key: str, split: str):
        self._kind = kind
        self._key = key
        self._split = split
        self._label = f"{kind}/{key}/{split}"

    def scores(self):
        """DataFrame indexed by image_id with the columns of FRAME_FIELDS (None when absent)."""
        counts = tc.condition_counts(self._kind, self._key, self._split)
        if counts is None:
            return None
        frame = counts.groupby("image_id").apply(frame_scores, include_groups=False)
        frame = pd.DataFrame(list(frame), index=frame.index)
        return frame.assign(fragmentation=self._fragmentation())

    def _fragmentation(self):
        """Predictions per covered GT lane, per frame — 1.0 when every lane is one instance."""
        geometry = tc.condition_geometry(self._kind, self._key, self._split)
        if geometry is None:
            return np.nan
        summed = geometry.groupby("image_id")[["frag_sum", "frag_den"]].sum()
        return summed["frag_sum"].div(summed["frag_den"].where(summed["frag_den"] > 0))

    def predictions(self):
        """The condition's instances grouped by image_id (empty dict when not collected)."""
        path = os.path.join(cfg.result_dir(self._kind, self._key, self._split), "coco_pred.json")
        data = load_json(path)
        if not data:
            print(f"[frames] {self._label}: no prediction json at {path}")
            return {}
        annotations = data["annotations"] if isinstance(data, dict) else data
        return group_annotations_by_image(
            [a for a in annotations if a.get("category_id") not in cfg.EXCLUDE_IDS])


def frame_scores(rows) -> dict:
    """F1 and mIoU of one frame, macro-averaged over the classes the frame contains."""
    present = rows[(rows["n_gt"] > 0) | (rows["n_pred"] > 0)]
    unioned = rows[rows["union_px"] > 0]
    return {"f1": float(np.mean([class_f1(r) for _, r in present.iterrows()])) if len(present) else np.nan,
            "miou": float((unioned["inter_px"] / unioned["union_px"]).mean()) if len(unioned) else np.nan,
            "n_gt": int(rows["n_gt"].sum()), "n_pred": int(rows["n_pred"].sum())}


def class_f1(row) -> float:
    precision = row["tp"] / row["n_pred"] if row["n_pred"] else 0.0
    recall = row["tp"] / row["n_gt"] if row["n_gt"] else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


class PredictionPainter:
    """Draw stored COCO instances as class-coloured polylines with endpoint dots."""

    def __init__(self, detector, annotations: dict):
        self._detector = detector
        self._annotations = annotations

    def panel(self, image: np.ndarray, image_id: str) -> np.ndarray:
        canvas = image.copy()
        return fr.draw_strands(canvas, self.strands(image_id, image.shape[:2]))

    def strands(self, image_id: str, shape) -> list:
        """Thin every instance mask of the frame back into a polyline."""
        height, width = shape
        self._detector._img_shape = (height, width)
        strands = []
        for ann in self._annotations.get(image_id, []):
            mask = ann_to_mask(ann, height, width)
            if not mask.any():
                continue
            strands.extend(mask_strands(self._detector, mask, int(ann["category_id"])))
        return strands


def gt_panel(image: np.ndarray, annotations: list, detector) -> np.ndarray:
    """The GT instances of a frame, drawn with the same rule as a prediction panel."""
    height, width = image.shape[:2]
    detector._img_shape = (height, width)
    canvas = image.copy()
    for ann in annotations:
        mask = ann_to_mask(ann, height, width)
        if mask.any():
            fr.draw_strands(canvas, mask_strands(detector, mask, int(ann["category_id"])))
    return canvas


def build_detector(split: str) -> LaneStitcher:
    """A LaneStitcher used only for thinning stored masks back into polylines."""
    conf = load_stitch_config()
    detector = LaneStitcher(cfg.DATASET_PATH, conf.model_path, cfg.RESULT_PATH,
                            **conf.stitcher_kwargs(), visualize=False, split=split)
    detector.turn_penalty = conf.turn_penalty
    return detector


def segmentation_dir(split: str) -> str:
    """Folder holding the segmentation masks the reported pipeline consumed."""
    return cfg.pred_path(load_stitch_config().model_path, split)


def read_image(split: str, image_id: str):
    return cv2.imread(os.path.join(cfg.image_dir(split), f"{image_id}.png"))
