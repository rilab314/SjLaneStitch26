"""
Geometric quality of the vectorization, beyond object F1 (geometry_metrics)

F1 at IoU 0.5 answers "was the instance found", and for a 3 px wide band hundreds of pixels long
it answers it harshly: a lateral error of one or two pixels can push a near-perfect polyline below
the threshold. The revision therefore reports three quantities that describe *how* wrong a result
is, which is what Reviewer 3 asked for (R3-2b):

  Chamfer distance   mean symmetric point-to-curve distance of the matched (prediction, GT) pairs.
                     Small values with a failing IoU mean "the geometry is right, the metric is
                     strict"; large values mean the geometry itself is wrong.
  Fragmentation      how many predictions cover one GT lane. 1.0 is perfect; a method that leaves
                     each dash of a dashed lane as its own instance scores high.
  Topology           break  = GT lanes covered by two or more predictions (over-segmentation),
                     f-merge = predictions covering two or more GT lanes (under-segmentation).

"Covers" is one rule shared by fragmentation and topology: at least `coverage_ratio` of a
prediction's own centerline lies within `coverage_dist` px of the GT centerline.

Every distance here is **centerline to centerline**, measured with exact Euclidean distance
transforms on the bounding box of the pair. Measuring to the 3 px band instead would hide errors
smaller than the band: a one-pixel lateral shift still falls inside the band and would read as
almost zero, which is exactly the error size this metric exists to expose. The point sets are the
full thinned centerlines rather than a sigma = 5 subsample — the same curve sampled more densely,
which removes the dependence on where the subsampling starts.

Sums and denominators are stored separately, never ratios, so a bootstrap resample can re-derive
the split-level value (plan §11.5 rule 2):

    image_id,class_id,chamfer_sum_px,n_pair,near_chamfer_sum_px,n_near_pair,
    frag_sum,frag_den,break_cnt,fmerge_cnt

`near_chamfer_*` covers the GT instances that were touched but never matched (0 < best IoU < 0.5).
Their geometry is the evidence for why a near miss happened: if those pairs sit a pixel or two
apart, IoU 0.5 is what rejected them, not the vectorization.

Usage (from src/):
    python core/geometry_metrics.py --pred <coco_pred.json> --split test
"""

import os
import sys
import csv
import json
import argparse

import cv2
import numpy as np
from tqdm import tqdm
from pycocotools import mask as maskUtils

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import evaluator
from util import thin_mask

FIELDS = ('image_id', 'class_id', 'chamfer_sum_px', 'n_pair',
          'near_chamfer_sum_px', 'n_near_pair',
          'frag_sum', 'frag_den', 'break_cnt', 'fmerge_cnt')


class GeometryMetrics:
    """Chamfer distance, fragmentation and topology counts of one prediction json."""

    coverage_dist = 3.0    # a centerline point counts as covered within this many px of the GT band
    coverage_ratio = 0.5   # fraction of a prediction's own length that must be covered
    match_iou = 0.5        # matching threshold, identical to the object F1

    def __init__(self, gt_json: str, pred_json: str, image_ids=None):
        self._gt_json = gt_json
        self._pred_json = pred_json
        self._image_ids = image_ids

    def run(self):
        gt_index = evaluator.group_anns_by_image_class(
            evaluator.load_json(evaluator.selected_annotation_path(self._gt_json))['annotations'])
        pred_index = evaluator.group_anns_by_image_class(load_annotations(self._pred_json))
        image_ids = self._image_ids or sorted(set(gt_index) | set(pred_index))
        rows = []
        for image_id in tqdm(image_ids, desc='geometry metrics'):
            for class_id in cfg.EVAL_CLASS_IDS:
                rows.append(self._row(image_id, class_id,
                                      gt_index.get(image_id, {}).get(class_id, []),
                                      pred_index.get(image_id, {}).get(class_id, [])))
        return rows

    def _row(self, image_id: str, class_id: int, gts, preds) -> dict:
        row = {'image_id': image_id, 'class_id': class_id, 'chamfer_sum_px': '', 'n_pair': 0,
               'near_chamfer_sum_px': '', 'n_near_pair': 0,
               'frag_sum': 0, 'frag_den': 0, 'break_cnt': 0, 'fmerge_cnt': 0}
        if not gts or not preds:
            return row
        gt_shapes = [InstanceShape(ann) for ann in gts]
        pred_shapes = [InstanceShape(ann) for ann in preds]
        row.update(self._chamfer(gt_shapes, pred_shapes, gts, preds))
        row.update(self._coverage(gt_shapes, pred_shapes))
        return row

    def _chamfer(self, gt_shapes, pred_shapes, gts, preds) -> dict:
        """Chamfer distance of the matched pairs, and of the near misses that just failed IoU."""
        iou = evaluator.iou_matrix(preds, gts)
        matched = evaluator.greedy_match_pairs(iou, self.match_iou)
        row = summed_chamfer([chamfer_distance(pred_shapes[i], gt_shapes[j])
                              for _, i, j in matched], 'chamfer_sum_px', 'n_pair')
        row.update(summed_chamfer([chamfer_distance(pred_shapes[i], gt_shapes[j])
                                   for i, j in self._near_misses(iou, matched)],
                                  'near_chamfer_sum_px', 'n_near_pair'))
        return row

    def _near_misses(self, iou: np.ndarray, matched):
        """(prediction, GT) index pairs of GT instances touched but left unmatched."""
        if iou.size == 0:
            return []
        taken = {j for _, _, j in matched}
        best = iou.max(axis=0)
        return [(int(iou[:, j].argmax()), j) for j in range(iou.shape[1])
                if j not in taken and 0.0 < best[j] < self.match_iou]

    def _coverage(self, gt_shapes, pred_shapes) -> dict:
        """Fragmentation and topology counts from the prediction-covers-GT matrix."""
        covers = np.array([[self._covers(pred, gt) for gt in gt_shapes] for pred in pred_shapes])
        per_gt = covers.sum(axis=0)
        per_pred = covers.sum(axis=1)
        return {'frag_sum': int(per_gt[per_gt > 0].sum()), 'frag_den': int((per_gt > 0).sum()),
                'break_cnt': int((per_gt >= 2).sum()), 'fmerge_cnt': int((per_pred >= 2).sum())}

    def _covers(self, pred, gt) -> bool:
        return covers(pred, gt, self.coverage_dist, self.coverage_ratio)


def covers(pred: 'InstanceShape', gt: 'InstanceShape',
           coverage_dist: float = 3.0, coverage_ratio: float = 0.5) -> bool:
    """True when most of the prediction's centerline runs along the GT band.

    The one definition of "this prediction belongs to that lane", shared by the fragmentation and
    topology counts here and by the failure attribution of Fig. 12 — the figure must not invent a
    second rule for the same relation."""
    if pred.n_points == 0 or not boxes_near(pred.box, gt.box, coverage_dist):
        return False
    box = pad_box(gt.box, int(np.ceil(coverage_dist)) + 1, gt.mask.shape)
    distances = sample_field(centerline_field(gt, box), pred.points, box)
    return float(np.mean(distances <= coverage_dist)) >= coverage_ratio


class InstanceShape:
    """One COCO instance as its band mask, its thinned centerline points and its bounding box."""

    def __init__(self, ann: dict):
        self.mask = decode_mask(ann['segmentation'])
        self.box = tight_box(self.mask)
        self.points = centerline_points(self.mask, self.box)
        self.n_points = len(self.points)


def chamfer_distance(pred: InstanceShape, gt: InstanceShape):
    """Mean symmetric centerline distance in px (None when either centerline is empty).

    Both distance fields are evaluated on the union of the two bounding boxes, so every point of
    either curve lies inside the field and no distance has to be discarded."""
    if pred.n_points == 0 or gt.n_points == 0:
        return None
    box = pad_box(union_box(pred.box, gt.box), 2, pred.mask.shape)
    forward = sample_field(centerline_field(gt, box), pred.points, box)
    backward = sample_field(centerline_field(pred, box), gt.points, box)
    return 0.5 * (float(forward.mean()) + float(backward.mean()))


def summed_chamfer(distances, sum_field: str, count_field: str) -> dict:
    """Sum and count of the finite Chamfer distances, stored so they can be re-aggregated."""
    values = [d for d in distances if d is not None]
    if not values:
        return {sum_field: '', count_field: 0}
    return {sum_field: round(float(np.sum(values)), 4), count_field: len(values)}


def centerline_field(shape: 'InstanceShape', box) -> np.ndarray:
    """Exact Euclidean distance to the instance's centerline, over the given box."""
    top, left, bottom, right = box
    crop = np.zeros((bottom - top + 1, right - left + 1), dtype=np.uint8)
    local = shape.points - np.array([top, left])
    inside = ((local[:, 0] >= 0) & (local[:, 0] < crop.shape[0])
              & (local[:, 1] >= 0) & (local[:, 1] < crop.shape[1]))
    crop[local[inside, 0], local[inside, 1]] = 1
    return cv2.distanceTransform((crop == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def sample_field(field: np.ndarray, points: np.ndarray, box) -> np.ndarray:
    """Field values at the given image points (inf for points outside the box)."""
    local = points - np.array([box[0], box[1]])
    inside = ((local[:, 0] >= 0) & (local[:, 0] < field.shape[0])
              & (local[:, 1] >= 0) & (local[:, 1] < field.shape[1]))
    out = np.full(len(points), np.inf)
    out[inside] = field[local[inside, 0], local[inside, 1]]
    return out


def union_box(one, other):
    return (min(one[0], other[0]), min(one[1], other[1]),
            max(one[2], other[2]), max(one[3], other[3]))


def pad_box(box, pad: int, shape):
    """Box grown by `pad` px and clipped to the image."""
    height, width = shape
    return (max(0, box[0] - pad), max(0, box[1] - pad),
            min(height - 1, box[2] + pad), min(width - 1, box[3] + pad))


def boxes_near(one, other, margin: float) -> bool:
    """Cheap rejection: do the two boxes come within `margin` px of each other?"""
    return not (one[2] + margin < other[0] or other[2] + margin < one[0]
                or one[3] + margin < other[1] or other[3] + margin < one[1])


def decode_mask(segmentation) -> np.ndarray:
    """Binary mask of a COCO segmentation (RLE)."""
    mask = maskUtils.decode(segmentation)
    return (mask[..., 0] if mask.ndim == 3 else mask).astype(np.uint8)


def tight_box(mask: np.ndarray):
    """(top, left, bottom, right) of the mask's non-zero pixels."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return 0, 0, 0, 0
    return int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())


def centerline_points(mask: np.ndarray, box) -> np.ndarray:
    """(N, 2) row/col points of the thinned band, obtained on its bounding box only."""
    top, left, bottom, right = box
    crop = mask[top:bottom + 1, left:right + 1]
    if crop.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    points = np.argwhere(thin_mask(crop) > 0)
    return points + np.array([top, left]) if len(points) else np.empty((0, 2), dtype=np.int64)


def load_annotations(pred_json: str):
    """Annotation list of a prediction json (dict with 'annotations' or a bare list)."""
    data = evaluator.load_json(pred_json)
    return data['annotations'] if isinstance(data, dict) else data


def write_rows(out_path: str, rows):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[geometry] {len(rows)} rows -> {out_path}')
    report(rows)


def report(rows):
    """Print the split-level values, recomputed from the stored sums and denominators."""
    chamfer = sum(float(r['chamfer_sum_px']) for r in rows if r['chamfer_sum_px'] != '')
    pairs = sum(r['n_pair'] for r in rows)
    frag_sum = sum(r['frag_sum'] for r in rows)
    frag_den = sum(r['frag_den'] for r in rows)
    if not pairs or not frag_den:
        print('[geometry] nothing matched')
        return
    mean_chamfer = chamfer / pairs
    near = sum(float(r['near_chamfer_sum_px']) for r in rows if r['near_chamfer_sum_px'] != '')
    near_pairs = sum(r['n_near_pair'] for r in rows)
    print(f'[geometry] chamfer={mean_chamfer:.3f} px ({cfg.px_to_m(mean_chamfer):.3f} m) '
          f'over {pairs} matched pairs; fragmentation={frag_sum / frag_den:.3f}; '
          f"break={sum(r['break_cnt'] for r in rows)}, "
          f"fmerge={sum(r['fmerge_cnt'] for r in rows)}")
    if near_pairs:
        print(f'[geometry] near misses: chamfer={near / near_pairs:.3f} px '
              f'({cfg.px_to_m(near / near_pairs):.3f} m) over {near_pairs} pairs')


def split_image_ids(split: str):
    """The split's basenames, so every method dumps exactly the same rows."""
    with open(cfg.DATASET_SPLIT_JSON, 'r') as f:
        return sorted(json.load(f)[split])


def main():
    parser = argparse.ArgumentParser(description='Dump per-image geometric quality metrics')
    parser.add_argument('--pred', required=True, help='prediction COCO json')
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--gt', help='GT COCO json (default: the split GT)')
    parser.add_argument('--out', help='output CSV (default: beside the prediction json)')
    args = parser.parse_args()

    out_path = args.out or os.path.join(os.path.dirname(args.pred), 'per_image_geom.csv')
    rows = GeometryMetrics(gt_json=args.gt or cfg.coco_anno_path(args.split),
                           pred_json=args.pred,
                           image_ids=split_image_ids(args.split)).run()
    write_rows(out_path, rows)


if __name__ == '__main__':
    main()
