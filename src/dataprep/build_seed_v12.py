"""
Build the revision SEED source: SEED_MAP_v1.1 -> SEED_MAP_v1.2 (build_seed_v12)

WHAT THIS SCRIPT IS FOR
-----------------------
The revision experiments need a SEED source that is clean in two respects the released revision
is not. Both repairs happen once, at the source, so every downstream build stays a pure format
conversion:

1. **No cross-split tile leakage.** SEED tiles are 196 m squares placed on a ~80-100 m grid, so
   neighbouring tiles overlap by more than half. Along the split boundaries this leaks pixels
   between splits. Validation tiles that overlap any training tile are dropped, then test tiles
   that overlap any *surviving* validation tile are dropped. Training tiles are never dropped —
   the segmentation models were trained on them and are reused as-is.
2. **No annotations outside the tile.** A few polylines lie completely off the canvas; they
   render to an empty mask and were being discarded silently in the COCO conversion instead
   (46,814 -> 46,632 on validation). Dropping them here makes the two datasets agree with the
   source on a single instance count.

    SEED_MAP_v1.1/{label,image,dataset.json}
            |  this script  (tile overlap filter -> unrenderable-lane filter)
    SEED_MAP_v1.2/{label,image,dataset.json} + manifests of everything removed

Tile footprints come from each label's own MetaData object (`image_x1y1x2y2`, EPSG:4326), not
from the file name, so the overlap test uses the annotated geometry rather than an assumed
tile size. Everything that is not an evaluated lane polyline (MetaData, POLYGON markings,
categories outside METAINFO) is copied over verbatim.

Manifests written next to dataset.json:
    tile_bounds.csv    image_id,split,lon_min,lat_min,lon_max,lat_max,region
    removed_tiles.csv  image_id,split,reason,n_overlap
    removed_lanes.csv  image_id,category,n_points,x_min,x_max,y_min,y_max

Usage (from src/):
    python dataprep/build_seed_v12.py                      # full build, 5 workers
    python dataprep/build_seed_v12.py --jobs 5 --skip-images
    python dataprep/build_seed_v12.py --dry-run            # report the split filter only
"""

import os
import sys
import csv
import json
import shutil
import struct
import argparse
import multiprocessing as mp

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import seed_label
from seed_to_coco import CocoInstanceBuilder
from util import render_polyline

DEFAULT_JOBS = 5        # the server is shared: never take more than five cores
BOUND_FIELDS = ('image_id', 'split', 'lon_min', 'lat_min', 'lon_max', 'lat_max', 'region')
TILE_FIELDS = ('image_id', 'split', 'reason', 'n_overlap')
LANE_FIELDS = ('image_id', 'category', 'n_points', 'x_min', 'x_max', 'y_min', 'y_max')
_CLEANER = {}           # per-worker LabelCleaner (multiprocessing initializer)


class SeedRevisionBuilder:
    """Write the SEED_MAP_v1.2 revision and the manifests of everything it drops."""

    def __init__(self, src_path: str, dst_path: str, jobs: int = DEFAULT_JOBS,
                 copy_images: bool = True, margin_m: float = 0.0):
        self._src_path = src_path
        self._dst_path = dst_path
        self._jobs = max(1, jobs)
        self._copy_images = copy_images
        self._margin_m = margin_m

    def run(self):
        dataset = load_dataset(self._src_path)
        bounds = TileFootprintReader(self._src_path, dataset, self._jobs).run()
        kept, removed_tiles = SplitOverlapFilter(dataset, bounds, self._margin_m).run()
        os.makedirs(os.path.join(self._dst_path, 'label'), exist_ok=True)
        write_csv(os.path.join(self._dst_path, 'tile_bounds.csv'), BOUND_FIELDS,
                  bound_rows(kept, bounds))
        write_csv(os.path.join(self._dst_path, 'removed_tiles.csv'), TILE_FIELDS, removed_tiles)
        self._write_dataset_json(kept)
        removed_lanes = self._clean_labels(kept)
        write_csv(os.path.join(self._dst_path, 'removed_lanes.csv'), LANE_FIELDS, removed_lanes)
        if self._copy_images:
            self._copy_tile_images(kept)

    def _write_dataset_json(self, kept: dict):
        path = os.path.join(self._dst_path, 'dataset.json')
        with open(path, 'w') as f:
            json.dump({split: sorted(bases) for split, bases in kept.items()}, f)
        print(f'[split] dataset.json -> {path}')

    def _clean_labels(self, kept: dict):
        """Rewrite every kept label json without its unrenderable lanes; return the drop records."""
        bases = sorted(base for bases in kept.values() for base in bases)
        args = (os.path.join(self._src_path, 'label'), os.path.join(self._dst_path, 'label'),
                os.path.join(self._src_path, 'image'))
        if self._jobs == 1:
            _init_worker(*args)
            records = [_clean_one(base) for base in tqdm(bases, desc='clean labels')]
        else:
            with mp.Pool(self._jobs, initializer=_init_worker, initargs=args) as pool:
                records = list(tqdm(pool.imap(_clean_one, bases, chunksize=16),
                                    total=len(bases), desc='clean labels'))
        removed = [row for rows in records for row in rows]
        print(f'[lanes] {len(bases)} tiles rewritten, {len(removed)} unrenderable lanes dropped')
        return removed

    def _copy_tile_images(self, kept: dict):
        """Copy the satellite image of every kept tile (removed tiles are left behind)."""
        src_dir, dst_dir = os.path.join(self._src_path, 'image'), os.path.join(self._dst_path, 'image')
        os.makedirs(dst_dir, exist_ok=True)
        copied = skipped = 0
        for base in tqdm(sorted(b for bases in kept.values() for b in bases), desc='copy images'):
            src, dst = os.path.join(src_dir, base + '.png'), os.path.join(dst_dir, base + '.png')
            if os.path.exists(dst) or not os.path.exists(src):
                skipped += 1
                continue
            shutil.copyfile(src, dst)
            copied += 1
        print(f'[images] copied {copied}, skipped {skipped} -> {dst_dir}')


def load_dataset(src_path: str) -> dict:
    """{split: [basename, ...]} of the SEED source."""
    with open(os.path.join(src_path, 'dataset.json'), 'r') as f:
        return json.load(f)


class TileFootprintReader:
    """Read the lon/lat footprint of every tile from its label MetaData object."""

    def __init__(self, src_path: str, dataset: dict, jobs: int = DEFAULT_JOBS):
        self._label_dir = os.path.join(src_path, 'label')
        self._dataset = dataset
        self._jobs = max(1, jobs)

    def run(self) -> dict:
        bases = sorted(base for bases in self._dataset.values() for base in bases)
        paths = [os.path.join(self._label_dir, base + '.json') for base in bases]
        if self._jobs == 1:
            found = [read_tile_footprint(p) for p in tqdm(paths, desc='tile bounds')]
        else:
            with mp.Pool(self._jobs) as pool:
                found = list(tqdm(pool.imap(read_tile_footprint, paths, chunksize=16),
                                  total=len(paths), desc='tile bounds'))
        bounds = {base: value for base, value in zip(bases, found) if value is not None}
        report_footprints(bounds, len(bases))
        return bounds


def read_tile_footprint(json_file: str):
    """(lon_min, lat_min, lon_max, lat_max, region) of one tile, or None without MetaData."""
    if not os.path.exists(json_file):
        return None
    for obj in seed_label.load_objects(json_file):
        box = obj.get('image_x1y1x2y2')
        if obj.get('class') == 'MetaData' and box and len(box) == 4:
            return (float(box[0]), float(box[1]), float(box[2]), float(box[3]),
                    str(obj.get('region', '')))
    return None


def report_footprints(bounds: dict, n_tiles: int):
    """Print the tile size the footprints imply, the basis of every pixel->metre conversion."""
    box = np.array([value[:4] for value in bounds.values()], dtype=np.float64)
    width_m = np.mean(box[:, 2] - box[:, 0]) * cfg.METERS_PER_DEG_LON
    height_m = np.mean(box[:, 3] - box[:, 1]) * cfg.METERS_PER_DEG_LAT
    print(f'[bounds] {len(bounds)}/{n_tiles} tiles carry MetaData bounds; '
          f'tile {width_m:.2f} x {height_m:.2f} m '
          f'-> GSD {width_m / cfg.TILE_SIZE_PX:.4f} x {height_m / cfg.TILE_SIZE_PX:.4f} m/px')


class SplitOverlapFilter:
    """Drop the tiles that make two splits share ground.

    Validation is cleaned against training first, then test against what validation has left,
    which is the order the leakage matters in: training defines the model, validation the
    hyper-parameters, and test carries every reported number.

    margin_m widens each reference footprint before the test, so a positive value demands a
    buffer between the splits instead of mere non-overlap (0 = drop overlapping tiles only)."""

    RULES = (('validation', 'train'), ('test', 'validation'))

    def __init__(self, dataset: dict, bounds: dict, margin_m: float = 0.0):
        self._dataset = dataset
        self._bounds = bounds
        self._margin = (margin_m / cfg.METERS_PER_DEG_LON, margin_m / cfg.METERS_PER_DEG_LAT)

    def run(self):
        kept = {split: sorted(set(bases) & set(self._bounds)) for split, bases in self._dataset.items()}
        removed = []
        for split, reference in self.RULES:
            counts = self._overlap_counts(kept[split], kept[reference])
            removed += [{'image_id': base, 'split': split, 'reason': f'overlap_{reference}',
                         'n_overlap': int(n)}
                        for base, n in zip(kept[split], counts) if n]
            kept[split] = [base for base, n in zip(kept[split], counts) if not n]
            print(f'[overlap] {split}: dropped {int((counts > 0).sum())} tiles overlapping '
                  f'{reference} -> {len(kept[split])} kept')
        return kept, removed

    def _overlap_counts(self, bases, reference_bases) -> np.ndarray:
        """How many reference tiles each tile of `bases` shares ground with (margin included)."""
        box = self._boxes(bases)
        ref = self._boxes(reference_bases) + np.array([-1, -1, 1, 1]) * np.tile(self._margin, 2)
        counts = np.zeros(len(box), dtype=np.int64)
        for start in range(0, len(box), 256):
            chunk = box[start:start + 256, None, :]
            hit = ((chunk[..., 0] < ref[None, :, 2]) & (chunk[..., 2] > ref[None, :, 0]) &
                   (chunk[..., 1] < ref[None, :, 3]) & (chunk[..., 3] > ref[None, :, 1]))
            counts[start:start + 256] = hit.sum(axis=1)
        return counts

    def _boxes(self, bases) -> np.ndarray:
        return np.array([self._bounds[base][:4] for base in bases], dtype=np.float64)


def _init_worker(src_label_dir: str, dst_label_dir: str, image_dir: str):
    """Give each worker its own cleaner and keep OpenCV single-threaded."""
    cv2.setNumThreads(1)
    _CLEANER['cleaner'] = LabelCleaner(src_label_dir, dst_label_dir, image_dir)


def _clean_one(base: str):
    return _CLEANER['cleaner'].clean(base)


class LabelCleaner:
    """Rewrite one SEED label json without the lane polylines that render to an empty mask."""

    def __init__(self, src_label_dir: str, dst_label_dir: str, image_dir: str):
        self._src_label_dir = src_label_dir
        self._dst_label_dir = dst_label_dir
        self._image_dir = image_dir
        self._thickness = CocoInstanceBuilder.mask_thickness

    def clean(self, base: str):
        src_file = os.path.join(self._src_label_dir, base + '.json')
        if not os.path.exists(src_file):
            return []
        shape = read_png_shape(os.path.join(self._image_dir, base + '.png'))
        objects = seed_label.load_objects(src_file)
        kept, removed = self._partition(objects, base, shape)
        with open(os.path.join(self._dst_label_dir, base + '.json'), 'w') as f:
            json.dump(kept, f)
        return removed

    def _partition(self, objects, base: str, shape):
        """Split the objects into the ones to keep and the drop records of the rest."""
        kept, removed = [], []
        for obj in objects:
            if not seed_label.is_lane_object(obj):
                kept.append(obj)
                continue
            points = np.asarray(obj['image_points'], dtype=np.float64)
            if render_polyline(points, shape, self._thickness).any():
                kept.append(obj)
            else:
                removed.append(lane_record(base, obj, points))
        return kept, removed


def read_png_shape(path: str, default=(CocoInstanceBuilder.default_shape)):
    """(height, width) of a PNG read from its IHDR header, without decoding the pixels."""
    if not os.path.exists(path):
        return default
    with open(path, 'rb') as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b'\x89PNG\r\n\x1a\n':
        return default
    width, height = struct.unpack('>II', header[16:24])
    return int(height), int(width)


def lane_record(base: str, obj: dict, points: np.ndarray) -> dict:
    """Manifest row explaining why one lane polyline was dropped (its extent is the evidence)."""
    return {'image_id': base, 'category': obj.get('category', ''), 'n_points': len(points),
            'x_min': round(float(points[:, 0].min()), 2), 'x_max': round(float(points[:, 0].max()), 2),
            'y_min': round(float(points[:, 1].min()), 2), 'y_max': round(float(points[:, 1].max()), 2)}


def bound_rows(kept: dict, bounds: dict):
    """tile_bounds.csv rows — the footprints of the tiles the revision keeps."""
    split_of = {base: split for split, bases in kept.items() for base in bases}
    return [{'image_id': base, 'split': split_of[base], 'lon_min': value[0], 'lat_min': value[1],
             'lon_max': value[2], 'lat_max': value[3], 'region': value[4]}
            for base, value in sorted(bounds.items()) if base in split_of]


def write_csv(path: str, fields, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[csv] {os.path.basename(path)}: {len(rows)} rows -> {path}')


def main():
    parser = argparse.ArgumentParser(description='Build the SEED_MAP_v1.2 revision source')
    parser.add_argument('--src', default=cfg.MERGED_SEED_PATH,
                        help=f'SEED revision to read (default: {cfg.MERGED_SEED_PATH})')
    parser.add_argument('--dst', default=cfg.SEED_SOURCE_PATH,
                        help=f'SEED revision to write (default: {cfg.SEED_SOURCE_PATH})')
    parser.add_argument('--jobs', type=int, default=DEFAULT_JOBS,
                        help=f'worker processes (default: {DEFAULT_JOBS})')
    parser.add_argument('--margin-m', type=float, default=0.0,
                        help='ground buffer demanded between the splits in metres '
                             '(0 = drop overlapping tiles only; 196 = one full tile apart)')
    parser.add_argument('--skip-images', action='store_true',
                        help='write labels and manifests only, do not copy the satellite images')
    parser.add_argument('--dry-run', action='store_true',
                        help='report the split overlap filter without writing the revision')
    args = parser.parse_args()

    if args.dry_run:
        dataset = load_dataset(args.src)
        bounds = TileFootprintReader(args.src, dataset, args.jobs).run()
        SplitOverlapFilter(dataset, bounds, args.margin_m).run()
        return
    SeedRevisionBuilder(src_path=args.src, dst_path=args.dst, jobs=args.jobs,
                        copy_images=not args.skip_images, margin_m=args.margin_m).run()


if __name__ == '__main__':
    main()
