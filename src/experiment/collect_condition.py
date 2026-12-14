"""
Write the four per-condition files of one method or condition (collect_condition)

The revision produces a lot of comparable conditions — three methods, six component combinations,
four resolutions, two GT versions — and every one of them has to end up as the same four files in
the same place, or the statistics and table scripts need a special case each (plan §11.5):

    results/<RUN_ID>/<kind>/<key>/<split>/
        coco_pred.json        the instance predictions of this condition
        per_image_counts.csv  tp/fp/fn and pixel counts per image and class
        per_image_geom.csv    Chamfer, fragmentation and topology counts per image and class
        summary.json          the split-level aggregate, recomputed from the counts

This script is the only writer of that folder. Point it at a prediction json, or at the sweep
result (`--from-sweep`) to collect the best LaneStitch combination of a split without having to
look up which parameter folder won.

Usage (from src/):
    python experiment/collect_condition.py --from-sweep --split test
    python experiment/collect_condition.py --pred <json> --kind ablation --key base --split test
    python experiment/collect_condition.py --from-sweep --split test --skip-geometry
"""

import os
import sys
import json
import shutil
import argparse

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import per_image_metrics
import geometry_metrics
from stitch_config import param_dir_name, select_best_row

REPORTED_MERGES = 1   # operating point of the reported method: one merge pass


class ConditionCollector:
    """Turn one prediction json into the four files that describe a condition."""

    def __init__(self, pred_json: str, kind: str, key: str, split: str,
                 gt_json: str = None, with_geometry: bool = True):
        self._pred_json = pred_json
        self._out_dir = cfg.result_dir(kind, key, split)
        self._split = split
        self._gt_json = gt_json or cfg.coco_anno_path(split)
        self._with_geometry = with_geometry
        self._label = f'{kind}/{key}/{split}'

    def run(self) -> str:
        os.makedirs(self._out_dir, exist_ok=True)
        pred_path = self._place_prediction()
        image_ids = per_image_metrics.split_image_ids(self._split)
        print(f'[collect] {self._label}: {len(image_ids)} images from {os.path.basename(pred_path)}')
        self._write_counts(pred_path, image_ids)
        if self._with_geometry:
            self._write_geometry(pred_path, image_ids)
        return self._out_dir

    def _place_prediction(self) -> str:
        """Copy the prediction into the condition folder as coco_pred.json (skipped if it is it)."""
        target = os.path.join(self._out_dir, 'coco_pred.json')
        if os.path.abspath(self._pred_json) != os.path.abspath(target):
            shutil.copyfile(self._pred_json, target)
        return target

    def _write_counts(self, pred_path: str, image_ids):
        rows = per_image_metrics.PerImageMetrics(
            gt_json=self._gt_json, pred_json=pred_path,
            label_dir=cfg.label_dir(self._split), image_ids=image_ids).run()
        per_image_metrics.write_rows(os.path.join(self._out_dir, 'per_image_counts.csv'), rows)
        per_image_metrics.write_summary(os.path.join(self._out_dir, 'summary.json'),
                                        per_image_metrics.summarize(rows))

    def _write_geometry(self, pred_path: str, image_ids):
        rows = geometry_metrics.GeometryMetrics(
            gt_json=self._gt_json, pred_json=pred_path, image_ids=image_ids).run()
        geometry_metrics.write_rows(os.path.join(self._out_dir, 'per_image_geom.csv'), rows)


def sweep_prediction(split: str, merge_count: int = REPORTED_MERGES) -> str:
    """Prediction json of the winning sweep combination, at the reported merge stage.

    The *parameters* are the ones with the highest F1 on validation; the *operating point* is a
    separate choice and stays at one merge pass, as the manuscript reports it. Picking the merge
    stage by validation F1 as well would swap in merge x2 for a 0.0007 gain and buy an extra
    paragraph explaining why two passes — Table VI shows the stages side by side instead.

    val and test predictions of one combination live in the same parameter folder, named by
    split, so the combination chosen on validation is the one applied to test."""
    csv_path = os.path.join(cfg.RESULT_PATH, 'total_performance.csv')
    frame = pd.read_csv(csv_path)
    metric = cfg.primary_metric_col(frame.columns)
    best = select_best_row(frame, metric)
    stage = 'origin' if merge_count == 0 else f'merge{merge_count}'
    cext = best.get('class_extends', '')
    param_dir = param_dir_name(int(best['thicknesses']), int(best['sample_strides']),
                               int(best['extend_lens']), int(best['turn_penalties']),
                               '' if cext != cext else str(cext))
    path = os.path.join(cfg.RESULT_PATH, cfg.MODEL_PREFIX + str(best['model_name']), param_dir,
                        f'coco_pred_{cfg.split_label(split)}_{stage}.json')
    print(f"[collect] sweep winner: {best['model_name']} {param_dir} at {stage} "
          f"(selected on {metric}={float(best[metric]):.4f})")
    return path


def write_selection(kind: str, key: str, split: str, pred_json: str):
    """Record which prediction a condition folder was built from, for provenance."""
    path = os.path.join(cfg.result_dir(kind, key, split), 'source.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'kind': kind, 'key': key, 'split': split,
                   'prediction': os.path.relpath(pred_json, cfg.DATA_ROOT)}, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Write the four per-condition files')
    parser.add_argument('--pred', help='prediction COCO json (omit with --from-sweep)')
    parser.add_argument('--from-sweep', action='store_true',
                        help='use the best combination of total_performance.csv as the prediction')
    parser.add_argument('--merge-count', type=int, default=REPORTED_MERGES,
                        help=f'merge stage to report with --from-sweep (default: {REPORTED_MERGES})')
    parser.add_argument('--kind', default='methods', help='methods | ablation | gsd | gt')
    parser.add_argument('--key', default='lanestitch', help='condition name inside the kind')
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--gt', help='GT COCO json (default: the split GT)')
    parser.add_argument('--skip-geometry', action='store_true',
                        help='write counts only (Chamfer/fragmentation are the slow part)')
    args = parser.parse_args()

    pred_json = sweep_prediction(args.split, args.merge_count) if args.from_sweep else args.pred
    if not pred_json or not os.path.exists(pred_json):
        parser.error(f'prediction json not found: {pred_json}')
    ConditionCollector(pred_json, args.kind, args.key, args.split, args.gt,
                       with_geometry=not args.skip_geometry).run()
    write_selection(args.kind, args.key, args.split, pred_json)


if __name__ == '__main__':
    main()
