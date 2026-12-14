"""
Per-image metadata table for the revision experiments (make_image_meta)

Writes DATA_ROOT/meta/image_meta.csv, the join table every per-image analysis of the revision
depends on. It lives beside the datasets rather than inside a run folder because it depends only
on the dataset, so every RUN_ID shares one copy:

    image_id,split,lon,lat,city,n_gt_inst

  image_id   basename without extension -- the SEED tile name is the "<lon>,<lat>" string itself,
             and it is the join key of every other per-image CSV (per_image_counts, per_image_geom).
  lon,lat    parsed straight out of that basename (EPSG:4326).
  city       Seoul / Incheon, split at CITY_BOUNDARY_LON.
  n_gt_inst  lane instances of the tile in the COCO instance GT, counted over EVAL_CLASS_IDS only,
             so it matches what the object-F1 evaluation actually sees.

The city label answers R2-4 (does the geographical distribution affect performance) by
*re-aggregating* the existing test predictions -- no inference is re-run.

Usage (from src/):
    python dataprep/make_image_meta.py                     # all splits
    python dataprep/make_image_meta.py --split test        # one split
"""

import os
import sys
import csv
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg

CITY_BOUNDARY_LON = cfg.CITY_BOUNDARY_LON   # the 1.85 km hole in the tile grid (see config.py)
CITY_WEST = cfg.CITY_WEST
CITY_EAST = cfg.CITY_EAST

FIELDS = ('image_id', 'split', 'lon', 'lat', 'city', 'n_gt_inst')


class ImageMetaBuilder:
    """Collect the per-image metadata rows of the requested splits into one CSV."""

    def __init__(self, splits, out_path: str):
        self._splits = splits
        self._out_path = out_path

    def run(self):
        rows = []
        for split in self._splits:
            rows += self._rows_of(split)
        write_rows(self._out_path, rows)
        report(rows)

    def _rows_of(self, split: str):
        bases = sorted(load_split_bases(split))
        counts = count_gt_instances(split)
        rows = [self._row(base, split, counts.get(base, 0)) for base in bases]
        print(f'[meta] split={split}: {len(rows)} images, '
              f'{sum(r["n_gt_inst"] for r in rows)} GT instances')
        return rows

    def _row(self, base: str, split: str, n_gt_inst: int) -> dict:
        lon, lat = parse_lonlat(base)
        return {'image_id': base, 'split': split, 'lon': lon, 'lat': lat,
                'city': city_of(lon), 'n_gt_inst': n_gt_inst}


def load_split_bases(split: str):
    """Basenames of one split, read from the SEED source dataset.json (the split's definition)."""
    with open(cfg.DATASET_SPLIT_JSON, 'r') as f:
        return json.load(f)[split]


def parse_lonlat(base: str):
    """SEED tile basename '<lon>,<lat>' -> (lon, lat) floats."""
    lon, lat = base.split(',')
    return float(lon), float(lat)


def city_of(lon: float) -> str:
    """City label of a tile, from its longitude."""
    return CITY_EAST if lon >= CITY_BOUNDARY_LON else CITY_WEST


def count_gt_instances(split: str) -> dict:
    """{image_id: number of evaluated lane instances} from the COCO instance GT of the split."""
    path = cfg.coco_anno_path(split)
    if not os.path.exists(path):
        print(f'[meta] {path} not found -> n_gt_inst = 0 for split={split}')
        return {}
    with open(path, 'r') as f:
        annotations = json.load(f)['annotations']
    counts = {}
    for ann in annotations:
        if int(ann.get('category_id', 0)) in cfg.EXCLUDE_IDS:
            continue
        image_id = str(ann.get('image_id'))
        counts[image_id] = counts.get(image_id, 0) + 1
    return counts


def write_rows(out_path: str, rows):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[meta] image_meta.csv saved: {out_path} ({len(rows)} rows)')


def report(rows):
    """Print the split x city breakdown, the table S2 re-aggregates the test split by."""
    splits = sorted({r['split'] for r in rows})
    print(f"\n{'split':12}{CITY_WEST:>10}{CITY_EAST:>10}{'total':>10}")
    for split in splits:
        of_split = [r for r in rows if r['split'] == split]
        west = sum(1 for r in of_split if r['city'] == CITY_WEST)
        print(f'{split:12}{west:>10}{len(of_split) - west:>10}{len(of_split):>10}')


def main():
    parser = argparse.ArgumentParser(description='Build the per-image metadata CSV')
    parser.add_argument('--split', nargs='+', default=list(cfg.ALL_SPLITS), choices=cfg.ALL_SPLITS,
                        help='splits to include (default: all -> train validation test)')
    parser.add_argument('--out', default=os.path.join(cfg.META_PATH, 'image_meta.csv'),
                        help='output CSV path (default: DATA_ROOT/meta/image_meta.csv)')
    args = parser.parse_args()
    ImageMetaBuilder(splits=args.split, out_path=args.out).run()


if __name__ == '__main__':
    main()
