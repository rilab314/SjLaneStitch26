"""
Measure the geographical separation of the dataset splits (split_geometry)

Reviewer 3 asks the paper to state that training, validation and test share no ground
(R3-2c). This script produces the numbers that sentence has to be built on, straight from the
tile footprints the SEED labels carry (SEED_MAP_v1.2/tile_bounds.csv, written by build_seed_v12):

  per split   tile count, longitude/latitude extent, Incheon/Seoul counts
  per pair    overlapping tile pairs and the smallest gap between two footprints, in metres

A pair row with 0 overlapping tiles and a positive gap is the claim "the splits are disjoint,
separated by at least X m"; a pair row with overlapping tiles says the opposite, loudly.

The city label follows the longitude rule of make_image_meta (the one 1.85 km hole in the
otherwise dense tile grid). The MetaData 'region' string of every tile is used to check that
rule rather than to define it, and disagreements are reported.

Usage (from src/):
    python dataprep/split_geometry.py
    python dataprep/split_geometry.py --bounds <tile_bounds.csv> --out <split_geometry.csv>
"""

import os
import sys
import csv
import argparse
import itertools

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
from make_image_meta import city_of, CITY_WEST, CITY_EAST

FIELDS = ('kind', 'name', 'n_tiles', 'lon_min', 'lon_max', 'lat_min', 'lat_max',
          CITY_WEST.lower(), CITY_EAST.lower(), 'n_overlap_pairs', 'min_gap_m')
CHUNK = 256   # tiles compared per broadcast block, to bound the pairwise memory


class SplitGeometryReport:
    """Turn the tile footprint table into the split separation numbers the paper quotes."""

    def __init__(self, bounds_csv: str, out_path: str):
        self._bounds_csv = bounds_csv
        self._out_path = out_path

    def run(self):
        tiles = read_bounds(self._bounds_csv)
        rows = [self._split_row(split, boxes) for split, boxes in tiles.items()]
        rows += [self._pair_row(a, b, tiles) for a, b in itertools.combinations(tiles, 2)]
        write_csv(self._out_path, rows)
        report(rows)

    def _split_row(self, split: str, boxes: np.ndarray) -> dict:
        cities = [city_of(lon) for lon in (boxes[:, 0] + boxes[:, 2]) / 2]
        return {'kind': 'split', 'name': split, 'n_tiles': len(boxes),
                'lon_min': round(float(boxes[:, 0].min()), 6),
                'lon_max': round(float(boxes[:, 2].max()), 6),
                'lat_min': round(float(boxes[:, 1].min()), 6),
                'lat_max': round(float(boxes[:, 3].max()), 6),
                CITY_WEST.lower(): cities.count(CITY_WEST),
                CITY_EAST.lower(): cities.count(CITY_EAST),
                'n_overlap_pairs': '', 'min_gap_m': ''}

    def _pair_row(self, split_a: str, split_b: str, tiles: dict) -> dict:
        overlaps, gap = pair_separation(tiles[split_a], tiles[split_b])
        return {'kind': 'pair', 'name': f'{split_a}|{split_b}', 'n_tiles': '',
                'lon_min': '', 'lon_max': '', 'lat_min': '', 'lat_max': '',
                CITY_WEST.lower(): '', CITY_EAST.lower(): '',
                'n_overlap_pairs': overlaps, 'min_gap_m': round(gap, 1)}


def read_bounds(bounds_csv: str) -> dict:
    """{split: (N, 4) array of lon_min, lat_min, lon_max, lat_max}, plus a region cross-check."""
    rows = list(csv.DictReader(open(bounds_csv, newline='', encoding='utf-8')))
    check_city_rule(rows)
    tiles = {}
    for row in rows:
        box = [float(row['lon_min']), float(row['lat_min']),
               float(row['lon_max']), float(row['lat_max'])]
        tiles.setdefault(row['split'], []).append(box)
    return {split: np.array(boxes, dtype=np.float64) for split, boxes in tiles.items()}


def check_city_rule(rows):
    """Compare the longitude city rule against the region string SEED stores in every tile."""
    disagree = [row['image_id'] for row in rows
                if row.get('region') and not row['region'].startswith(city_of(
                    (float(row['lon_min']) + float(row['lon_max'])) / 2))]
    verdict = 'agrees with' if not disagree else f'disagrees on {len(disagree)} tiles'
    print(f"[city] longitude rule (>= {cfg.CITY_BOUNDARY_LON}) {verdict} the SEED region field")
    if disagree:
        print(f"[city] first disagreements: {disagree[:5]}")


def pair_separation(box_a: np.ndarray, box_b: np.ndarray):
    """(overlapping tile pairs, smallest gap in metres) between two sets of footprints."""
    overlaps, gap = 0, np.inf
    for start in range(0, len(box_a), CHUNK):
        chunk = box_a[start:start + CHUNK, None, :]
        dx = np.maximum(chunk[..., 0] - box_b[None, :, 2], box_b[None, :, 0] - chunk[..., 2])
        dy = np.maximum(chunk[..., 1] - box_b[None, :, 3], box_b[None, :, 1] - chunk[..., 3])
        overlaps += int(((dx < 0) & (dy < 0)).sum())
        separation = np.hypot(np.maximum(dx, 0) * cfg.METERS_PER_DEG_LON,
                              np.maximum(dy, 0) * cfg.METERS_PER_DEG_LAT)
        gap = min(gap, float(separation.min()))
    return overlaps, gap


def write_csv(path: str, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[csv] split_geometry.csv: {len(rows)} rows -> {path}')


def report(rows):
    print(f"\n{'split':12}{'tiles':>8}{'lon range':>26}{CITY_WEST:>10}{CITY_EAST:>10}")
    for row in [r for r in rows if r['kind'] == 'split']:
        span = f"{row['lon_min']} - {row['lon_max']}"
        print(f"{row['name']:12}{row['n_tiles']:>8}{span:>26}"
              f"{row[CITY_WEST.lower()]:>10}{row[CITY_EAST.lower()]:>10}")
    print(f"\n{'pair':28}{'overlapping tiles':>20}{'min gap (m)':>14}")
    for row in [r for r in rows if r['kind'] == 'pair']:
        print(f"{row['name']:28}{row['n_overlap_pairs']:>20}{row['min_gap_m']:>14}")


def main():
    parser = argparse.ArgumentParser(description='Measure the split separation of the SEED tiles')
    parser.add_argument('--bounds', default=os.path.join(cfg.SEED_SOURCE_PATH, 'tile_bounds.csv'),
                        help='tile footprint CSV written by dataprep/build_seed_v12.py')
    parser.add_argument('--out', default=os.path.join(cfg.META_PATH, 'split_geometry.csv'),
                        help='output CSV (default: DATA_ROOT/meta/split_geometry.csv)')
    args = parser.parse_args()
    SplitGeometryReport(bounds_csv=args.bounds, out_path=args.out).run()


if __name__ == '__main__':
    main()
