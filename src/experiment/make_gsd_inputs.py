"""
Build the reduced-resolution inputs of the GSD sensitivity study (make_gsd_inputs)

Reviewer 2 asks what the minimum GSD of the method is (R2-5). Retraining per resolution is out of
scope, so each tile is downsampled and restored to its original 768 px canvas: the pixel grid stays
the same and only the information content drops, which is what the segmentation model and the
post-processing then have to cope with.

    x1  768 px  0.255 m/px   the tiles as released (no resampling at all)
    x2  384 px  0.510 m/px
    x3  256 px  0.765 m/px
    x4  192 px  1.020 m/px

**Downsampling uses INTER_AREA and restoring uses INTER_LINEAR** (author's decision, plan F-4).
Area averaging is what a coarser sensor actually does; INTER_NEAREST would alias thin lane
markings into dashes and measure the wrong thing. The manuscript states this pair in one sentence,
without which the answer to R2-5 is not reproducible.

    DATA_ROOT/gsd_inputs/x<factor>/<split>/*.png

The output is only the input to inference: segmentation runs on these tiles with the existing
weights, and the post-processing and evaluation are the unchanged pipeline.

Usage (from src/):
    python experiment/make_gsd_inputs.py                       # test split, x2 x3 x4, 5 workers
    python experiment/make_gsd_inputs.py --factor 2 --jobs 5
    python experiment/make_gsd_inputs.py --split validation test
"""

import os
import sys
import json
import argparse
import multiprocessing as mp

import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg

DEFAULT_JOBS = 5        # the server is shared: never take more than five cores
DEFAULT_FACTORS = (2, 3, 4)
SHRINK = cv2.INTER_AREA       # what a coarser sensor does: average over the larger footprint
RESTORE = cv2.INTER_LINEAR    # put the canvas back without inventing detail
_JOB = {}               # per-worker (src_dir, dst_dir, factor)


class ResolutionInputBuilder:
    """Write the downsample-and-restore copies of one split at one reduction factor."""

    def __init__(self, split: str, factor: int, jobs: int = DEFAULT_JOBS):
        self._split = split
        self._factor = factor
        self._jobs = max(1, jobs)
        self._src_dir = cfg.image_dir(split)
        self._dst_dir = os.path.join(cfg.DATA_ROOT, 'gsd_inputs', f'x{factor}', split)

    def run(self):
        os.makedirs(self._dst_dir, exist_ok=True)
        bases = split_basenames(self._split)
        args = (self._src_dir, self._dst_dir, self._factor)
        desc = f'gsd x{self._factor}[{self._split}]'
        if self._jobs == 1:
            _init_worker(*args)
            written = [_resample_one(base) for base in tqdm(bases, desc=desc)]
        else:
            with mp.Pool(self._jobs, initializer=_init_worker, initargs=args) as pool:
                written = list(tqdm(pool.imap(_resample_one, bases, chunksize=16),
                                    total=len(bases), desc=desc))
        gsd = cfg.GSD_M_PER_PIXEL * self._factor
        print(f'[gsd] x{self._factor} {self._split}: {sum(written)}/{len(bases)} tiles at '
              f'{gsd:.4f} m/px -> {self._dst_dir}')
        return self._dst_dir


def split_basenames(split: str):
    """Tiles of the split, so the resolution study covers exactly the evaluated images."""
    with open(cfg.DATASET_SPLIT_JSON, 'r') as f:
        return sorted(json.load(f)[split])


def _init_worker(src_dir: str, dst_dir: str, factor: int):
    cv2.setNumThreads(1)
    _JOB.update(src_dir=src_dir, dst_dir=dst_dir, factor=factor)


def _resample_one(base: str) -> int:
    src = os.path.join(_JOB['src_dir'], base + '.png')
    dst = os.path.join(_JOB['dst_dir'], base + '.png')
    image = cv2.imread(src)
    if image is None:
        return 0
    cv2.imwrite(dst, resample(image, _JOB['factor']))
    return 1


def resample(image, factor: int):
    """Downsample by `factor` with area averaging, then restore the original canvas bilinearly."""
    height, width = image.shape[:2]
    small = cv2.resize(image, (max(1, width // factor), max(1, height // factor)),
                       interpolation=SHRINK)
    return cv2.resize(small, (width, height), interpolation=RESTORE)


def main():
    parser = argparse.ArgumentParser(description='Build the reduced-resolution inputs for S5')
    parser.add_argument('--split', nargs='+', default=['test'], choices=cfg.ALL_SPLITS)
    parser.add_argument('--factor', nargs='+', type=int, default=list(DEFAULT_FACTORS),
                        help=f'downsample factors (default: {" ".join(map(str, DEFAULT_FACTORS))})')
    parser.add_argument('--jobs', type=int, default=DEFAULT_JOBS)
    args = parser.parse_args()

    for split in args.split:
        for factor in args.factor:
            ResolutionInputBuilder(split, factor, args.jobs).run()


if __name__ == '__main__':
    main()
