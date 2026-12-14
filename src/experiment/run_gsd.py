"""
Score the pipeline on the reduced-resolution tiles (run_gsd)

Reviewer 2 asks what the coarsest ground resolution is that the method still works at (R2-5).
experiment/make_gsd_inputs.py produced the downsample-and-restore tiles, inference produced their
segmentation masks, and this script runs the unchanged post-processing over them and collects each
resolution as an ordinary condition:

    DATA_ROOT/gsd_preds/x<factor>/pred_test/*.png   segmentation of the reduced tiles
        -> results/<RUN_ID>/gsd/x<factor>/test/     the same four files as any other condition

Nothing in the pipeline is re-tuned per resolution: the point is how the method degrades, not how
well it could be made to cope.

Usage (from src/):
    python experiment/run_gsd.py --factor 2 3 4
    python experiment/run_gsd.py --factor 2 --skip-geometry
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
from lane_stitcher import LaneStitcher
from stitch_config import load_stitch_config
from collect_condition import ConditionCollector, REPORTED_MERGES


class ResolutionRunner:
    """Post-process and score one reduced-resolution condition."""

    def __init__(self, factor: int, split: str, with_geometry: bool = True):
        self._factor = factor
        self._split = split
        self._with_geometry = with_geometry
        self._config = load_stitch_config()

    def run(self) -> str:
        pred_root = os.path.join(cfg.DATA_ROOT, 'gsd_preds', f'x{self._factor}')
        masks = cfg.pred_path(pred_root, self._split)
        if not os.path.isdir(masks):
            print(f'[gsd] {masks} not found -> run inference for x{self._factor} first')
            return ''
        out_dir = os.path.join(cfg.RESULT_PATH, '_gsd_raw', f'x{self._factor}', self._split)
        os.makedirs(out_dir, exist_ok=True)
        print(f'\n{"=" * 80}\ngsd x{self._factor}  {cfg.GSD_M_PER_PIXEL * self._factor:.4f} m/px  '
              f'split={self._split}\n{"=" * 80}')
        self._detect(pred_root, out_dir)
        stage = 'origin' if REPORTED_MERGES == 0 else f'merge{REPORTED_MERGES}'
        pred_json = os.path.join(out_dir, f'coco_pred_{cfg.split_label(self._split)}_{stage}.json')
        ConditionCollector(pred_json, 'gsd', f'x{self._factor}', self._split,
                           with_geometry=self._with_geometry).run()
        return pred_json

    def _detect(self, pred_root: str, out_dir: str):
        conf = self._config
        detector = LaneStitcher(
            data_path=cfg.DATASET_PATH, pred_path=pred_root, result_path=out_dir,
            **conf.stitcher_kwargs(), visualize=False, split=self._split)
        detector.turn_penalty = conf.turn_penalty
        detector.detect_lines(desc=f'gsd x{self._factor}')


def main():
    parser = argparse.ArgumentParser(description='Score the reduced-resolution conditions')
    parser.add_argument('--factor', nargs='+', type=int, default=[2, 3, 4])
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--skip-geometry', action='store_true')
    args = parser.parse_args()
    for factor in args.factor:
        ResolutionRunner(factor, args.split, with_geometry=not args.skip_geometry).run()


if __name__ == '__main__':
    main()
