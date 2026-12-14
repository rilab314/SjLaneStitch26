"""Common skeleton for figure generation (FigureGenerator base class).

Configures LaneStitcher with the best combination (stitch_config), scans validation frames for
the ones that meet a figure's conditions, ranks them by strength, and renders only the top `cap`.
Subclasses define `name` and `build_figure`.
"""
import os
import sys
import glob

import cv2
from tqdm import tqdm

import config as cfg
from lane_stitcher import LaneStitcher
from util import load_json, group_annotations_by_image
from stitch_config import load_stitch_config


class FigureGenerator:
    """Base that scans validation frames, ranks the ones meeting the conditions, and writes the top `cap`.

    build_figure returns (image, filename suffix, sort score) or None (condition not met). The
    scan pass never writes a file directly -- it encodes the composed image once and holds the
    bytes in memory, then only the top `cap` candidates by score are written to disk, named
    `{rank:03d}_{image_id}{suffix}.png` (plan §9.1: every figure sorts, caps, and puts its ranking
    number in the filename).
    """

    name = "Figure"
    gap = 20
    cap = 100

    def __init__(self):
        self._config = load_stitch_config()
        self._detector = self.build_detector()
        self._out_dir = os.path.join(cfg.RESULT_PATH, "Figure", self.name)
        os.makedirs(self._out_dir, exist_ok=True)
        self._val_files = sorted(glob.glob(
            os.path.join(cfg.image_dir("validation"), "*.png")))
        self._gt_map = None

    def build_detector(self):
        """Configures a LaneStitcher instance with the best parameters."""
        conf = self._config
        detector = LaneStitcher(cfg.DATASET_PATH, conf.model_path, cfg.RESULT_PATH,
                                **conf.stitcher_kwargs(), visualize=False)
        detector.turn_penalty = conf.turn_penalty
        return detector

    def run(self):
        """Scans every frame, ranks the candidates by score, and writes the top `cap` of them."""
        candidates = []
        for path in tqdm(self.select_files(), desc=f"{self.name} scan"):
            entry = self.measure(path)
            if entry is not None:
                candidates.append(entry)
        candidates.sort(key=lambda entry: entry[0], reverse=True)
        kept = self.write(candidates[:self.cap])
        self.report(kept, len(candidates))

    def select_files(self):
        """If the FIG_LIMIT environment variable is set, use only the first N (for smoke tests)."""
        cap = os.environ.get("FIG_LIMIT")
        return self._val_files[:int(cap)] if cap else self._val_files

    def measure(self, path):
        """Runs build_figure and, on a match, encodes the image so nothing is composed twice.

        Returns (score, image_id, suffix, encoded_png_bytes) or None."""
        image_id = os.path.basename(path)[:-4]
        result = self.build_figure(image_id, path)
        if result is None:
            return None
        image, suffix, score = result
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            return None
        return score, image_id, suffix, buf

    def write(self, ranked):
        """Writes the pre-encoded top candidates, ranked first in the filename."""
        for rank, (_, image_id, suffix, buf) in enumerate(ranked, 1):
            name = f"{rank:03d}_{image_id}{suffix}.png"
            with open(os.path.join(self._out_dir, name), "wb") as f:
                f.write(buf.tobytes())
        return len(ranked)

    def build_figure(self, image_id, path):
        """Returns (image, filename suffix, sort score) or None. Implemented by subclasses."""
        raise NotImplementedError

    def read_prediction(self, image_id):
        """Reads the model's segmentation prediction PNG (None if absent)."""
        return cv2.imread(os.path.join(self._config.pred_dir, f"{image_id}.png"))

    def gt_annotations(self, image_id):
        """List of GT annotations for the given image_id (loaded once on first call)."""
        if self._gt_map is None:
            data = load_json(cfg.COCO_ANNO_PATH)
            self._gt_map = group_annotations_by_image(data["annotations"]) if data else {}
        return self._gt_map.get(image_id, [])

    def final_merge(self, stage):
        """Linestrings at the best merge_count merge stage. Applies short-line removal (_filter_short) -> consistent with evaluation output.

        Unlike detect_lines output, stage_linestrings' merges do not have the short-line filter applied,
        so fragments shorter than min_lane_len (dropped in evaluation) remain in the figure. We filter them the same way here."""
        merges = stage["merges"]
        if not merges:
            return stage["refined"]
        idx = min(self._config.merge_count, len(merges)) - 1
        return self._detector._filter_short(merges[idx])

    def report(self, kept, n_candidates):
        """Prints a summary of the scan and save results."""
        print(f"[{self.name}] {n_candidates} candidates of {len(self._val_files)} frames, "
              f"{kept} written -> {self._out_dir}")
