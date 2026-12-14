"""
Per-image, per-class metric dump for the revision experiments (per_image_metrics)

`evaluator` aggregates over a whole split, which is everything the first submission needed.
The revision needs the same quantities **per image**, for three reasons:

  - the paired bootstrap (S3) resamples images, so it has to re-aggregate counts image by image;
  - the region breakdown (S2) re-aggregates the same counts by city;
  - a split-level F1 is not the mean of per-image F1 values, so only the *counts* may be stored
    and every aggregate has to be recomputed from them (§11.5 rule 1).

    image_id,class_id,tp,fp,fn,n_gt,n_pred,inter_px,union_px,iou_sum,near_miss,overlap_sum

tp/fp/fn are the greedy IoU@0.5 object matches of `evaluator`, and inter_px/union_px are the
pixel intersection and union behind mIoU. The last three columns are the diagnostic sums the
per-class table needs, kept here so that table and the bootstrap read the same file:

    iou_sum      summed IoU of the matched pairs   -> mean IoU of the true positives
    near_miss    GT instances whose best IoU is above 0 but below the threshold
    overlap_sum  (prediction, GT) pairs with any overlap -> mean GT count per prediction

One row per (image, evaluated class) — the full cross product, so every method and condition
yields byte-comparable row counts. Only sums and counts are stored, never ratios (§11.5 rule 1).

Usage (from src/):
    python core/per_image_metrics.py --pred <coco_pred.json> --split test
    python core/per_image_metrics.py --pred <coco_pred.json> --split test --out <csv path>
"""

import os
import sys
import csv
import json
import argparse

import cv2
import numpy as np
from tqdm import tqdm

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import evaluator

FIELDS = ('image_id', 'class_id', 'tp', 'fp', 'fn', 'n_gt', 'n_pred', 'inter_px', 'union_px',
          'iou_sum', 'near_miss', 'overlap_sum')


class PerImageMetrics:
    """Object counts and pixel counts of one prediction json, image by image and class by class."""

    def __init__(self, gt_json: str, pred_json: str, label_dir: str, image_ids=None):
        self._gt_json = gt_json
        self._pred_json = pred_json
        self._label_dir = label_dir
        self._image_ids = image_ids
        self._iou = min(cfg.F1_IOUS)

    def run(self):
        gt_index = evaluator.group_anns_by_image_class(
            evaluator.load_json(evaluator.selected_annotation_path(self._gt_json))['annotations'])
        pred_index = evaluator.group_anns_by_image_class(load_annotations(self._pred_json))
        image_ids = self._image_ids or sorted(set(gt_index) | set(pred_index))
        rows = []
        for image_id in tqdm(image_ids, desc='per-image metrics'):
            rows += self._rows_of(image_id, gt_index.get(image_id, {}), pred_index.get(image_id, {}))
        return rows

    def _rows_of(self, image_id: str, gt_of_class: dict, pred_of_class: dict):
        inter, union = self._pixel_counts(image_id, pred_of_class)
        return [self._row(image_id, cid, gt_of_class.get(cid, []), pred_of_class.get(cid, []),
                          inter[cid], union[cid]) for cid in cfg.EVAL_CLASS_IDS]

    def _row(self, image_id: str, class_id: int, gts, preds, inter_px, union_px) -> dict:
        iou = evaluator.iou_matrix(preds, gts)
        matched = evaluator.greedy_match_pairs(iou, self._iou)
        tp = len(matched)
        return {'image_id': image_id, 'class_id': class_id, 'tp': tp,
                'fp': len(preds) - tp, 'fn': len(gts) - tp,
                'n_gt': len(gts), 'n_pred': len(preds),
                'inter_px': int(inter_px), 'union_px': int(union_px),
                'iou_sum': round(float(sum(value for value, _, _ in matched)), 4),
                'near_miss': near_miss_count(iou, self._iou),
                'overlap_sum': int((iou > 0).sum())}

    def _pixel_counts(self, image_id: str, pred_of_class: dict):
        """Per-class pixel intersection/union of the prediction against the index label PNG."""
        label = evaluator.to_label_index_image(
            cv2.imread(os.path.join(self._label_dir, image_id + '.png'), cv2.IMREAD_UNCHANGED), True)
        if label is None:
            return {cid: 0 for cid in cfg.EVAL_CLASS_IDS}, {cid: 0 for cid in cfg.EVAL_CLASS_IDS}
        predicted = rasterize_annotations(pred_of_class, label.shape)
        inter = {cid: int(np.sum((label == cid) & (predicted == cid))) for cid in cfg.EVAL_CLASS_IDS}
        union = {cid: int(np.sum((label == cid) | (predicted == cid))) for cid in cfg.EVAL_CLASS_IDS}
        return inter, union


def near_miss_count(iou: np.ndarray, threshold: float) -> int:
    """GT instances that were touched by some prediction but never well enough to match."""
    if iou.size == 0:
        return 0
    best = iou.max(axis=0)
    return int(((best > 0) & (best < threshold)).sum())


def load_annotations(pred_json: str):
    """Annotation list of a prediction json (dict with 'annotations' or a bare list)."""
    data = evaluator.load_json(pred_json)
    return data['annotations'] if isinstance(data, dict) else data


def rasterize_annotations(pred_of_class: dict, shape) -> np.ndarray:
    """Class-index image of one tile's predictions, drawn class by class."""
    height, width = shape
    label = np.zeros((height, width), dtype=np.int32)
    for class_id, anns in pred_of_class.items():
        for ann in anns:
            label[evaluator.ann_to_mask(ann, height, width) > 0] = int(class_id)
    return label


def write_rows(out_path: str, rows):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[per-image] {len(rows)} rows -> {out_path}')


def summarize(rows) -> dict:
    """Split-level aggregate recomputed from the rows — the numbers the paper tables quote.

    F1 is computed from summed counts, never averaged over images, and mIoU from summed pixels,
    so this matches what `evaluator` reports for the same prediction."""
    per_class = {}
    for class_id in cfg.EVAL_CLASS_IDS:
        of_class = [r for r in rows if r['class_id'] == class_id]
        per_class[str(class_id)] = class_summary(of_class)
    macro = {key: float(np.mean([c[key] for c in per_class.values()]))
             for key in ('precision', 'recall', 'f1', 'iou', 'matched_iou',
                         'near_miss_gt', 'merge_ratio')}
    return {'n_images': len({r['image_id'] for r in rows}), 'n_rows': len(rows),
            'macro': macro, 'per_class': per_class,
            'totals': {key: int(sum(r[key] for r in rows))
                       for key in ('tp', 'fp', 'fn', 'n_gt', 'n_pred')}}


def class_summary(rows) -> dict:
    """Precision, recall, F1@0.5, pixel IoU and the diagnostics of one class over a whole split."""
    total = {key: sum(r[key] for r in rows) for key in
             ('tp', 'fp', 'fn', 'n_gt', 'n_pred', 'inter_px', 'union_px',
              'iou_sum', 'near_miss', 'overlap_sum')}
    tp, n_gt, n_pred = total['tp'], total['n_gt'], total['n_pred']
    precision = tp / (tp + total['fp']) if tp + total['fp'] else 0.0
    recall = tp / (tp + total['fn']) if tp + total['fn'] else 0.0
    return {'n_gt': n_gt, 'n_pred': n_pred, 'tp': tp, 'fp': total['fp'], 'fn': total['fn'],
            'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'iou': total['inter_px'] / total['union_px'] if total['union_px'] else 0.0,
            'matched_iou': total['iou_sum'] / tp if tp else 0.0,
            'near_miss_gt': total['near_miss'] / n_gt if n_gt else 0.0,
            'merge_ratio': total['overlap_sum'] / n_pred if n_pred else 0.0}


def write_summary(out_path: str, summary: dict):
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    macro = summary['macro']
    print(f"[per-image] images={summary['n_images']} macro-F1={macro['f1']:.4f} "
          f"mIoU={macro['iou']:.4f} -> {out_path}")


def split_image_ids(split: str):
    """The split's basenames, so every method dumps exactly the same rows (§11.5 rule 5)."""
    with open(cfg.DATASET_SPLIT_JSON, 'r') as f:
        return sorted(json.load(f)[split])


def main():
    parser = argparse.ArgumentParser(description='Dump per-image, per-class metric counts')
    parser.add_argument('--pred', required=True, help='prediction COCO json')
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--gt', help='GT COCO json (default: the split GT)')
    parser.add_argument('--out', help='output CSV (default: beside the prediction json)')
    args = parser.parse_args()

    out_path = args.out or os.path.join(os.path.dirname(args.pred), 'per_image_counts.csv')
    metrics = PerImageMetrics(gt_json=args.gt or cfg.coco_anno_path(args.split),
                              pred_json=args.pred, label_dir=cfg.label_dir(args.split),
                              image_ids=split_image_ids(args.split))
    rows = metrics.run()
    write_rows(out_path, rows)
    write_summary(os.path.join(os.path.dirname(out_path), 'summary.json'), summarize(rows))


if __name__ == '__main__':
    main()
