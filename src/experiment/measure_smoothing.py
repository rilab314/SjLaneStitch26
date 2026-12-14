"""
How far does the final smoothing move the polyline points? (measure_smoothing)

Reviewer 3 read Sec. III-D as claiming that the merged strands are *averaged*, and asked what that
does to the geometry (R3-3a). The answer is that the last step is a five-point moving average with
the endpoints pinned, so it removes the zigzag left by thinning without moving the curve — but
"without moving the curve" is a claim, and this script measures it instead of asserting it.

The pipeline is re-run with the smoothing step instrumented, and every point is compared with what
the smoothing puts in its place. The comparison is made on two bases, because the pipeline writes
integer pixel coordinates:

    smoothed   the moving average alone, before the coordinates are rounded. This is what the
               smoothing operator does to the geometry, and it is the number Sec. III-D quotes
    rounded    the same shift after rounding, which is what the rasterized output carries. More
               than half of the points land back on their own pixel, so its median is 0

Displacements are collected for all three reported stages,

    origin   the vectorization before any merge
    merge1   the operating point reported in the paper
    merge2   a second merge pass

and written per class and basis as percentiles and as a share of each grid step:

    smoothing/displacement.csv   split,stage,basis,class_id,class_name,n_points,
                                 mean_px,median_px,p95_px,max_px,mean_m,median_m,p95_m,max_m,
                                 share_still,share_1px,share_diag,share_over

The four shares are the fraction of points that stay on their own pixel, move to a side neighbour
(1 px), move to a corner neighbour (sqrt(2) px), and move further than that. They are what Sec. III-D
quotes, and they only carry that meaning on the `rounded` basis, where a displacement can land on
nothing but a grid distance. On the `smoothed` basis the same columns are still computed, but only
`share_still` means anything there.

Usage (from src/):
    python experiment/measure_smoothing.py --split test
    python experiment/measure_smoothing.py --split validation --limit 50
"""

import os
import sys
import csv
import argparse
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import per_image_metrics
from lane_stitcher import LaneStitcher, smooth_polyline
from stitch_config import load_stitch_config

FIELDS = ('split', 'stage', 'basis', 'class_id', 'class_name', 'n_points',
          'mean_px', 'median_px', 'p95_px', 'max_px', 'mean_m', 'median_m', 'p95_m', 'max_m',
          'share_still', 'share_1px', 'share_diag', 'share_over')

DIAGONAL = float(np.sqrt(2))   # corner neighbour of a pixel, the second-shortest grid distance

ALL_CLASSES = 'all'   # class_id of the row that pools every class
SMOOTHED, ROUNDED = 'smoothed', 'rounded'   # before and after the coordinates are rounded


class SmoothingProbe(LaneStitcher):
    """LaneStitcher that also records how far the smoothing step moves each point.

    `_smoothed_copies` is called once per stage and per image, in the order origin, merge1,
    merge2, so the call index within an image names the stage without any other bookkeeping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # (stage, basis) -> class_id -> arrays
        self.displacements = defaultdict(lambda: defaultdict(list))
        self._stage_index = 0

    def _read_image(self, img_file: str):
        self._stage_index = 0
        return super()._read_image(img_file)

    def _smoothed_copies(self, lines):
        smoothed = super()._smoothed_copies(lines)
        stage = self.stage_name(self._stage_index)
        self._stage_index += 1
        for before, after in zip(lines, smoothed):
            self._record(stage, before, after)
        return smoothed

    def _record(self, stage: str, before, after):
        if before.points is None or after.points is None or len(before.points) != len(after.points):
            return
        source = np.asarray(before.points, dtype=np.float64)
        # the moving average on its own, before LaneStitcher rounds it to the pixel grid
        exact = smooth_polyline(source, self.smooth_window, self.smooth_iters)
        for basis, moved in ((SMOOTHED, exact), (ROUNDED, np.asarray(after.points, dtype=np.float64))):
            shift = np.asarray(moved, dtype=np.float64) - source
            self.displacements[(stage, basis)][before.class_id].append(
                np.linalg.norm(shift, axis=1))

    @staticmethod
    def stage_name(index: int) -> str:
        return 'origin' if index == 0 else f'merge{index}'


class SmoothingReport:
    """Run the probe over one split and write the displacement percentiles."""

    def __init__(self, split: str, out_path: str, limit: int = 0):
        self._split = split
        self._out_path = out_path
        self._limit = limit
        self._config = load_stitch_config()

    def run(self):
        probe = self._build_probe()
        probe.detect_lines(image_ids=self._image_ids(), desc=f'smoothing[{self._split}]')
        rows = [row for stage_basis, per_class in sorted(probe.displacements.items())
                for row in self._stage_rows(stage_basis, per_class)]
        write_rows(self._out_path, rows)
        return rows

    def _build_probe(self) -> SmoothingProbe:
        conf = self._config
        probe = SmoothingProbe(
            data_path=cfg.DATASET_PATH, pred_path=conf.model_path, result_path=self._raw_dir(),
            **conf.stitcher_kwargs(), visualize=False, split=self._split)
        probe.turn_penalty = conf.turn_penalty
        return probe

    def _raw_dir(self) -> str:
        """The probe still writes its prediction jsons; keep them out of the condition folders."""
        path = os.path.join(cfg.RESULT_PATH, 'smoothing', '_raw', self._split)
        os.makedirs(path, exist_ok=True)
        return path

    def _image_ids(self):
        ids = per_image_metrics.split_image_ids(self._split)
        return ids[:self._limit] if self._limit else ids

    def _stage_rows(self, stage_basis, per_class: dict):
        rows = [self._row(stage_basis, class_id, np.concatenate(arrays))
                for class_id, arrays in sorted(per_class.items()) if arrays]
        pooled = [a for arrays in per_class.values() for a in arrays]
        if pooled:
            rows.append(self._row(stage_basis, ALL_CLASSES, np.concatenate(pooled)))
        return rows

    def _row(self, stage_basis, class_id, shifts: np.ndarray) -> dict:
        stage, basis = stage_basis
        stats = {'mean': float(np.mean(shifts)), 'median': float(np.median(shifts)),
                 'p95': float(np.percentile(shifts, 95)), 'max': float(np.max(shifts))}
        row = {'split': self._split, 'stage': stage, 'basis': basis, 'class_id': class_id,
               'class_name': cfg.ID2NAME.get(class_id, ALL_CLASSES), 'n_points': int(shifts.size)}
        row.update({f'{key}_px': round(value, 4) for key, value in stats.items()})
        row.update({f'{key}_m': round(cfg.px_to_m(value), 4) for key, value in stats.items()})
        row.update(grid_shares(shifts))
        return row


def grid_shares(shifts: np.ndarray) -> dict:
    """Share of points on each grid distance, in percent. Meaningful on the rounded basis."""
    still = np.isclose(shifts, 0.0)
    side = np.isclose(shifts, 1.0)
    diagonal = np.isclose(shifts, DIAGONAL)
    return {'share_still': percent(still), 'share_1px': percent(side),
            'share_diag': percent(diagonal),
            'share_over': percent(~(still | side | diagonal))}


def percent(mask: np.ndarray) -> float:
    return round(float(np.mean(mask)) * 100, 2)


def write_rows(out_path: str, rows):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[smoothing] {len(rows)} rows -> {out_path}')
    for row in rows:
        if row['class_id'] == ALL_CLASSES:
            print(f"  {row['stage']:8}{row['basis']:10}{row['n_points']:>10} points   "
                  f"mean {row['mean_px']:.3f} px   p95 {row['p95_px']:.3f} px   "
                  f"still {row['share_still']:.2f}%   1px {row['share_1px']:.2f}%   "
                  f"diag {row['share_diag']:.2f}%   over {row['share_over']:.2f}%")


def main():
    parser = argparse.ArgumentParser(description='Measure the displacement caused by smoothing')
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--limit', type=int, default=0, help='use only the first N images')
    parser.add_argument('--out', default=os.path.join(cfg.RESULT_PATH, 'smoothing',
                                                      'displacement.csv'))
    args = parser.parse_args()
    SmoothingReport(args.split, args.out, args.limit).run()


if __name__ == '__main__':
    main()
