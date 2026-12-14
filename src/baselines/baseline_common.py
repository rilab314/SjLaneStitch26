"""
Shared driver for the competing raster-to-vector baseline (baseline_common)

The baseline consumes exactly the same segmentation masks as LaneStitch and is evaluated by exactly the
same code, so the comparison isolates the post-processing and no reviewer can attribute the gap
to a friendlier segmentation (plan §6.1, principle 4). Everything the two methods must share
lives here:

  - the input:      <model>/pred_{val,test}/<tile>.png, the class-colour masks of Mask2Former
  - the classes:    config.EVAL_CLASS_IDS, processed one at a time
  - the geometry:   sampling stride 5 px, minimum instance length 10 px
  - the output:     the same COCO instance json LaneStitcher writes (3 px band, RLE, score 1.0)

A baseline therefore only has to provide a vectorizer: a callable that turns one class's binary
mask into ordered point arrays. Everything else is identical by construction.
"""

import os
import sys
import json

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
from util import polyline_rle, thin_mask, find_model_path
from lane_stitcher import resample_polyline, arc_length


class BaselineRunner:
    """Run one vectorizer over a split and write the COCO prediction json of that baseline."""

    sample_stride = 5     # sigma, shared with LaneStitch
    mask_thickness = 3    # evaluation rasterization width, shared with the GT
    min_lane_len = 10     # shortest instance kept (px), LaneStitch's min_lane_len

    def __init__(self, vectorizer, method: str, model_path: str, split: str, out_dir: str = None):
        self._vectorizer = vectorizer
        self._method = method
        self._model_path = model_path
        self._split = split
        self._out_dir = out_dir or cfg.result_dir('methods', method, split)

    def run(self) -> str:
        os.makedirs(self._out_dir, exist_ok=True)
        instances = []
        for image_id in tqdm(split_basenames(self._split), desc=f'{self._method}[{self._split}]'):
            pred = cv2.imread(os.path.join(cfg.pred_path(self._model_path, self._split),
                                           image_id + '.png'))
            if pred is None:
                continue
            instances += self._instances_of(pred, image_id)
        out_path = os.path.join(self._out_dir, 'coco_pred.json')
        with open(out_path, 'w') as f:
            json.dump(instances, f)
        print(f'[{self._method}] split={self._split}: {len(instances)} instances -> {out_path}')
        return out_path

    def _instances_of(self, pred: np.ndarray, image_id: str):
        shape = pred.shape[:2]
        instances = []
        for class_id in cfg.EVAL_CLASS_IDS:
            mask = class_mask(pred, class_id)
            if not mask.any():
                continue
            for points in self._vectorizer(mask):
                instance = self._instance(points, class_id, image_id, shape)
                if instance is not None:
                    instances.append(instance)
        return instances

    def _instance(self, points: np.ndarray, class_id: int, image_id: str, shape):
        """One COCO instance from a traced path, or None when it is too short to keep."""
        if len(points) < 2 or arc_length(points) < self.min_lane_len:
            return None
        sampled = resample_polyline(points, self.sample_stride)
        if len(sampled) < 2:
            return None
        rle = polyline_rle(sampled, shape, self.mask_thickness)
        if rle is None:
            return None
        return {'image_id': image_id, 'category_id': int(class_id),
                'segmentation': rle, 'score': 1.0}


def class_mask(pred: np.ndarray, class_id: int) -> np.ndarray:
    """Binary mask of one class in a colour-coded prediction (the same test LaneStitcher uses)."""
    color = np.array(cfg.ID2BGR[class_id], dtype=np.uint8)
    return np.all(pred == color, axis=-1).astype(np.uint8)


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning, the same operator LaneStitch uses (cv2.ximgproc), border-padded.

    See util.thin_mask for why the padding matters."""
    return thin_mask(mask)


def split_basenames(split: str):
    """Tiles of the split, so every method processes exactly the same images."""
    with open(cfg.DATASET_SPLIT_JSON, 'r') as f:
        return sorted(json.load(f)[split])


def add_common_arguments(parser):
    """CLI options every baseline shares."""
    parser.add_argument('--split', nargs='+', default=list(cfg.EVAL_SPLITS), choices=cfg.ALL_SPLITS,
                        help='splits to vectorize (default: validation test)')
    parser.add_argument('--model', default=cfg.BEST_MODEL,
                        help=f'segmentation model providing the masks (default: {cfg.BEST_MODEL})')
    parser.add_argument('--out-dir', help='output folder (default: results/<RUN_ID>/methods/<method>/<split>)')
    return parser


def run_splits(vectorizer, method: str, args):
    """Run one baseline over every requested split, resolving the model directory once."""
    model_path = find_model_path(args.model)
    for split in args.split:
        out_dir = os.path.join(args.out_dir, split) if args.out_dir else None
        BaselineRunner(vectorizer, method, model_path, split, out_dir).run()
