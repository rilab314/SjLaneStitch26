"""Figure 8 — the annotation before and after lane consolidation (1x2 horizontal collage).

Reviewer 3 asked what the consolidation of the SEED annotation actually did, and whether the
reported gain is an artefact of it (R3-1b). Table VIII answers the second half with numbers; this
figure answers the first half by showing one tile twice:

    (a) original satellite image + the raw SEED annotation (v1.0), one lane split into pieces
    (b) the same tile + the consolidated annotation (v1.2), one polyline per lane

Both panels are drawn in the style of the other figures: every lane as a thin polyline in its
class colour, with a dot at each endpoint. The dots are what count the objects — a lane the raw
release split into five pieces carries five pairs of dots — and the class colour says which class
the splitting happened in, which per-instance colours would hide.

Selection needs no pipeline run: both annotations are already COCO instance GT, so the frames are
ranked on the GT alone (plan §9.2). A frame is a candidate when the consolidation removed at least
MIN_DELTA instances, at least one lane was assembled from MIN_CHAIN pieces, and the consolidated
tile still holds few enough instances to be readable. Candidates are ordered by how much the count
dropped and the first CAP are written as {rank}_{image_id}_{delta}.png.

"How many pieces became this lane" is measured by containment on the RLE masks — a v1.0 piece
belongs to the v1.2 instance of the same class that covers most of it — computed with pycocotools
so no mask is ever decoded during the scan. The scan therefore reads the COCO GT, while the panels
are drawn from the SEED label json of the same two revisions, which is where the polylines live.

Usage (from src/):
    python figures/figure_8.py
    python figures/figure_8.py --split validation --cap 10
"""
import os
import sys
import argparse

import cv2
import numpy as np
from tqdm import tqdm
from pycocotools import mask as maskUtils

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _SRC)
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
sys.path.insert(0, os.path.join(_SRC, "dataprep"))  # seed_label is not on the bootstrap path
import config as cfg
import figure_render as fr
import seed_label
from util import load_json, group_annotations_by_image

NAME = "Figure_8"
MIN_DELTA = 10        # instances the consolidation has to remove for the effect to be visible
MIN_CHAIN = 4         # at least one lane must have been assembled from this many pieces
MAX_AFTER = 30        # a denser tile is unreadable at print size
CAP = 30              # frames written, the strongest first
CONTAINMENT = 0.5     # a piece belongs to the lane covering this much of it


class ConsolidationScan:
    """Rank the tiles of a split by how much the consolidation changed their annotation."""

    def __init__(self, split: str):
        self._split = split
        self._before = self._load(cfg.coco_original_anno_path(split), "original (v1.0)")
        self._after = self._load(cfg.coco_anno_path(split), "consolidated (v1.2)")

    def run(self) -> list:
        if not self._before or not self._after:
            return []
        candidates = []
        for image_id in tqdm(sorted(self._after), desc=f"{NAME} scan"):
            entry = self._measure(image_id)
            if entry:
                candidates.append(entry)
        candidates.sort(key=lambda item: item["delta"], reverse=True)
        print(f"[{NAME}] {len(candidates)} candidate tiles of {len(self._after)}")
        return candidates[:CAP]

    def _load(self, path: str, label: str) -> dict:
        data = load_json(path)
        if not data:
            print(f"[{NAME}] {label} GT missing: {path}")
            return {}
        return group_annotations_by_image(
            [a for a in data["annotations"] if a.get("category_id") not in cfg.EXCLUDE_IDS])

    def _measure(self, image_id: str):
        """(delta, chain) of one tile, or None when it fails the selection rules."""
        before = self._before.get(image_id, [])
        after = self._after.get(image_id, [])
        delta = len(before) - len(after)
        if delta < MIN_DELTA or not after or len(after) > MAX_AFTER:
            return None
        chain = max_chain(before, after)
        if chain < MIN_CHAIN:
            return None
        return {"image_id": image_id, "delta": delta, "chain": chain,
                "n_before": len(before), "n_after": len(after)}


def max_chain(before: list, after: list) -> int:
    """Largest number of v1.0 pieces that a single v1.2 lane absorbed, over all classes."""
    largest = 0
    for class_id in {a.get("category_id") for a in after}:
        pieces = [a for a in before if a.get("category_id") == class_id]
        lanes = [a for a in after if a.get("category_id") == class_id]
        if not pieces or not lanes:
            continue
        owners = assign_pieces(pieces, lanes)
        largest = max(largest, int(np.max(np.bincount(owners))) if owners.size else 0)
    return largest


def assign_pieces(pieces: list, lanes: list) -> np.ndarray:
    """Index of the lane covering each piece, keeping only pieces covered by CONTAINMENT."""
    piece_rles = [encoded_rle(a) for a in pieces]
    lane_rles = [encoded_rle(a) for a in lanes]
    iou = np.asarray(maskUtils.iou(piece_rles, lane_rles, [0] * len(lane_rles)), dtype=np.float64)
    if iou.size == 0:
        return np.empty(0, dtype=np.int64)
    iou = iou.reshape(len(pieces), len(lanes))
    piece_area = np.asarray(maskUtils.area(piece_rles), dtype=np.float64)[:, None]
    lane_area = np.asarray(maskUtils.area(lane_rles), dtype=np.float64)[None, :]
    # intersection recovered from IoU without decoding: I = IoU * (A + B) / (1 + IoU)
    intersection = iou * (piece_area + lane_area) / (1.0 + iou)
    containment = np.divide(intersection, np.maximum(piece_area, 1.0))
    best = containment.argmax(axis=1)
    return best[containment.max(axis=1) >= CONTAINMENT]


def encoded_rle(annotation: dict) -> dict:
    """COCO RLE with byte counts, which is what the pycocotools C routines expect."""
    rle = dict(annotation["segmentation"])
    if isinstance(rle.get("counts"), str):
        rle["counts"] = rle["counts"].encode("utf-8")
    return rle


class ConsolidationFigure:
    """Render the selected tiles as the before/after pair."""

    def __init__(self, split: str, cap: int = CAP):
        self._split = split
        self._cap = cap
        self._scan = ConsolidationScan(split)
        self._label_dirs = (os.path.join(cfg.RAW_SEED_PATH, "label"),
                            os.path.join(cfg.SEED_SOURCE_PATH, "label"))
        self._out_dir = os.path.join(cfg.RESULT_PATH, "Figure", NAME)

    def run(self):
        selected = self._scan.run()[:self._cap]
        if not selected:
            print(f"[{NAME}] nothing selected -> no figure written")
            return
        os.makedirs(self._out_dir, exist_ok=True)
        written = sum(int(self._write(rank, entry)) for rank, entry in enumerate(selected, 1))
        print(f"[{NAME}] {written} frames -> {self._out_dir}")

    def _write(self, rank: int, entry: dict) -> bool:
        image = cv2.imread(os.path.join(cfg.image_dir(self._split), f"{entry['image_id']}.png"))
        if image is None:
            print(f"[{NAME}] image missing for {entry['image_id']} -> skipped")
            return False
        collage = fr.concat_horizontal(
            [paint_lanes(image, load_seed_lanes(label_dir, entry["image_id"]))
             for label_dir in self._label_dirs])
        name = f"{rank:03d}_{entry['image_id']}_{entry['delta']}.png"
        cv2.imwrite(os.path.join(self._out_dir, name), collage)
        return True


def load_seed_lanes(label_dir: str, image_id: str) -> list:
    """Lane polylines of one tile from one SEED revision, or [] when the tile is not in it."""
    path = os.path.join(label_dir, f"{image_id}.json")
    return seed_label.load_lane_objects(path) if os.path.exists(path) else []


def paint_lanes(image: np.ndarray, lanes: list) -> np.ndarray:
    """Overlay every lane in its class colour with endpoint dots, as the other figures draw them."""
    canvas = image.copy()
    for lane in lanes:
        if lane.category_id in cfg.EXCLUDE_IDS:
            continue
        color = cfg.RENDER_ID2BGR.get(lane.category_id, cfg.ID2BGR.get(lane.category_id))
        fr.draw_strand(canvas, lane.points, color)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Figure 8 — annotation before/after consolidation")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--cap", type=int, default=CAP)
    args = parser.parse_args()
    ConsolidationFigure(args.split, args.cap).run()


if __name__ == "__main__":
    main()
