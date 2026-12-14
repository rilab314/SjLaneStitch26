"""Class review sheets — every test tile as four panels, for reading the per-class table against real scenes.

    (a) original | (b) GT on the image, class colours | (c) LaneStitch on the image, class colours
    | (d) diagnosis: TP green, FP red, FN blue, all classes together

Every panel is also saved on its own, so a single panel can be dropped into a figure later.
`class_counts.csv` lists, per tile, the GT and predicted instances of every class, which is how the
tiles for each class are picked for review. Nothing is recomputed: predictions come from the collected
condition (results/<RUN_ID>/methods/lanestitch/<split>/).

Usage (from src/):
    python figures/class_review.py                 # test split, 5 workers
    python figures/class_review.py --jobs 5 --limit 20
"""
import os
import sys
import argparse
from multiprocessing import Pool

import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401
import config as cfg
import table_common as tc
import figure_render as fr
import figure_frames as ff
import figure_match as fmatch
from util import load_json, group_annotations_by_image

NAME = "ClassReview"
OURS = "lanestitch"
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 90]
_worker = {}


def _init(split):
    cv2.setNumThreads(1)
    _worker["split"] = split
    _worker["detector"] = ff.build_detector(split)
    _worker["painter"] = ff.PredictionPainter(_worker["detector"],
                                              ff.ConditionFrames("methods", OURS, split).predictions())
    data = load_json(cfg.coco_anno_path(split))
    _worker["gt"] = group_annotations_by_image(
        [a for a in data["annotations"] if a.get("category_id") not in cfg.EXCLUDE_IDS])


def _render(args):
    image_id, panel_dir, collage_dir = args
    image = ff.read_image(_worker["split"], image_id)
    if image is None:
        return False
    detector, painter, gt = _worker["detector"], _worker["painter"], _worker["gt"].get(image_id, [])
    strands = painter.strands(image_id, image.shape[:2])
    panels = [image, ff.gt_panel(image, gt, detector), fr.draw_strands(image.copy(), strands),
              fmatch.tpfpfn_panel(detector, image, strands, gt)]
    for tag, panel in zip("abcd", panels):
        cv2.imwrite(os.path.join(panel_dir, f"{image_id}_{tag}.jpg"), panel, JPEG)
    cv2.imwrite(os.path.join(collage_dir, f"{image_id}.jpg"), fr.concat_horizontal(panels), JPEG)
    return True


class ClassReview:
    def __init__(self, split, jobs, limit):
        self._split, self._jobs, self._limit = split, jobs, limit
        self._out = os.path.join(cfg.RESULT_PATH, "Figure", NAME)
        self._panel_dir = os.path.join(self._out, "panels")
        self._collage_dir = os.path.join(self._out, "collage")

    def run(self):
        counts = tc.condition_counts("methods", OURS, self._split)
        if counts is None:
            print(f"[{NAME}] no collected condition -> nothing written")
            return
        self._write_counts(counts)
        image_ids = sorted(counts["image_id"].unique())[: self._limit]
        os.makedirs(self._panel_dir, exist_ok=True)
        os.makedirs(self._collage_dir, exist_ok=True)
        jobs = [(image_id, self._panel_dir, self._collage_dir) for image_id in image_ids]
        with Pool(self._jobs, initializer=_init, initargs=(self._split,)) as pool:
            written = sum(tqdm(pool.imap_unordered(_render, jobs, chunksize=4), total=len(jobs), desc=NAME))
        print(f"[{NAME}] {written} tiles -> {self._out}")

    def _write_counts(self, counts):
        """One row per tile: gt_<class> and pred_<class> for every evaluated class."""
        wide = counts.pivot_table(index="image_id", columns="class_id", values=["n_gt", "n_pred"],
                                  aggfunc="sum", fill_value=0)
        table = pd.DataFrame(index=wide.index)
        for cid in cfg.EVAL_CLASS_IDS:
            table[f"gt_{cfg.ID2NAME[cid]}"] = wide[("n_gt", cid)] if ("n_gt", cid) in wide else 0
            table[f"pred_{cfg.ID2NAME[cid]}"] = wide[("n_pred", cid)] if ("n_pred", cid) in wide else 0
        os.makedirs(self._out, exist_ok=True)
        table.to_csv(os.path.join(self._out, "class_counts.csv"))


def main():
    parser = argparse.ArgumentParser(description="Class review sheets (4 panels per test tile)")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    ClassReview(args.split, args.jobs, args.limit).run()


if __name__ == "__main__":
    main()
