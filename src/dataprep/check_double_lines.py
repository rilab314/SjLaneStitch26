"""
Does the consolidated GT still hold double center lines as two instances? (check_double_lines)

This is the §7.10 pre-flight check of the revision, and it decides how R3-1c is answered.

The submitted manuscript says in Sec. IV-A that

    "we keep the two rails of a double center line as two separate instances rather than
     fusing them into one"

and Sec. IV-C blames the 42.93% near-miss rate of center_line on exactly that mismatch. If the
consolidation actually fuses the two rails, both sentences are wrong and reviewer 3 wrote R3-1c
because of them. One of the two readings is false, so we measure instead of arguing.

Definition (operationalised from §7.10) -- a *parallel pair* is two lanes of the same class in the
same tile such that

  longitudinal overlap  the fraction of one polyline whose nearest foot on the other lands in that
                        other polyline's interior (not on an endpoint) exceeds OVERLAP_RATIO;
                        the pair qualifies when either direction does
  lateral distance      the median of those nearest distances is below LATERAL_PX

Both polylines are resampled at SAMPLE_STRIDE px first so the ratio does not depend on how densely
the annotator clicked.

    near 0 parallel pairs -> the rails are fused, the definitions already agree, and Sec. IV-A
                             must be corrected (the near-miss needs another explanation)
    many parallel pairs   -> the consolidation keeps both rails and the merge rule needs the
                             double-line exception removed

Usage (from src/):
    python dataprep/check_double_lines.py                          # test split, consolidated GT
    python dataprep/check_double_lines.py --split validation test
    python dataprep/check_double_lines.py --src <SEED revision>    # e.g. the raw v1.0 release
"""

import os
import sys
import csv
import json
import argparse

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import seed_label

SAMPLE_STRIDE = 5.0        # polyline resampling step (px), the sigma the pipeline samples at
OVERLAP_RATIO = 0.5        # longitudinal overlap above which two lanes are "side by side"
DOUBLE_LINE_CLASS = 1      # center_line -- the class the manuscript describes as double

# Lateral distance below which two overlapping lanes are the two rails of ONE marking.
# §7.10 proposed 30 px, but at this GSD that is 3.83 m -- a whole lane width, so it also captures
# neighbouring lane dividers, which are legitimately separate objects. The rails of a double
# centre line sit ~0.1-0.3 m apart, i.e. 1-3 px, and the GT is rendered as a 3 px band, so
# anything within ~5 px (0.64 m) is one marking. Run with --report-distances before trusting a
# single threshold: the distribution is the actual evidence.
LATERAL_PX = 5.0

# Histogram edges (px) used by --report-distances.
DISTANCE_BINS = (0, 2, 5, 10, 20, 30, 50, 100, float('inf'))

FIELDS = ('gt_version', 'split', 'class_id', 'class_name', 'n_inst',
          'mean_len_px', 'mean_len_m', 'mean_pieces', 'median_pieces',
          'n_parallel_pair', 'n_images_with_pair')

HISTOGRAM_FIELDS = ('gt_version', 'split', 'class_id', 'class_name',
                    'bin_lo_px', 'bin_hi_px', 'bin_lo_m', 'bin_hi_m', 'n_pair', 'share')


def resample(points: np.ndarray, stride: float = SAMPLE_STRIDE) -> np.ndarray:
    """Resample a polyline at a constant arc-length step, so point density is comparable."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    if arc[-1] < stride:
        return points[[0, -1]] if len(points) > 1 else points
    wanted = np.arange(0.0, arc[-1] + 1e-9, stride)
    return np.stack([np.interp(wanted, arc, points[:, axis]) for axis in (0, 1)], axis=1)


def nearest_on_polyline(probes: np.ndarray, line: np.ndarray):
    """Nearest distance from each probe point to a polyline, and whether the foot is interior.

    Returns (distances, interior) where interior is False when the closest point of the polyline
    is its first or last vertex -- those probes lie beyond the line's extent, so they are
    longitudinal *non*-overlap rather than a lateral offset."""
    starts, ends = line[:-1], line[1:]
    spans = ends - starts
    length2 = np.einsum('ij,ij->i', spans, spans)
    length2 = np.where(length2 < 1e-12, 1e-12, length2)
    offset = probes[:, None, :] - starts[None, :, :]
    t = np.clip(np.einsum('nij,ij->ni', offset, spans) / length2[None, :], 0.0, 1.0)
    feet = starts[None, :, :] + t[:, :, None] * spans[None, :, :]
    distances = np.linalg.norm(probes[:, None, :] - feet, axis=2)
    closest = np.argmin(distances, axis=1)
    rows = np.arange(len(probes))
    at_head = (closest == 0) & (t[rows, closest] <= 0.0)
    at_tail = (closest == len(spans) - 1) & (t[rows, closest] >= 1.0)
    return distances[rows, closest], ~(at_head | at_tail)


def pair_distance(first: np.ndarray, second: np.ndarray):
    """Lateral distance of two longitudinally overlapping lanes; None when they do not overlap.

    Measured both ways -- a short line beside a long one overlaps in only one direction -- and the
    smaller median wins, so the value is the closest side-by-side reading of the pair."""
    readings = [d for d in (_lateral_median(first, second), _lateral_median(second, first))
                if d is not None]
    return min(readings) if readings else None


def _lateral_median(probe_line: np.ndarray, other: np.ndarray):
    """Median nearest distance over the overlapping part; None when the overlap is too short."""
    if len(probe_line) < 2 or len(other) < 2:
        return None
    distances, interior = nearest_on_polyline(probe_line, other)
    if interior.mean() <= OVERLAP_RATIO:
        return None
    return float(np.median(distances[interior]))


def is_parallel_pair(first: np.ndarray, second: np.ndarray,
                     lateral_px: float = LATERAL_PX) -> bool:
    """True when the two polylines run side by side closely enough to be one double marking."""
    distance = pair_distance(first, second)
    return distance is not None and distance < lateral_px


class DoubleLineCounter:
    """Count parallel same-class pairs and basic length statistics over one split."""

    def __init__(self, label_dir: str, split: str, gt_version: str,
                 lateral_px: float = LATERAL_PX):
        self._label_dir = label_dir
        self._split = split
        self._gt_version = gt_version
        self._lateral_px = lateral_px
        self._lengths = {}
        self._pairs = {}
        self._images = {}
        self._distances = {}

    @property
    def distances(self):
        """{class_id: [lateral distance of every longitudinally overlapping pair]} (px)."""
        return self._distances

    def run(self, bases, pieces=None):
        for base in tqdm(bases, desc=f'double[{self._split}]'):
            path = os.path.join(self._label_dir, base + '.json')
            if os.path.exists(path):
                self._count_image(seed_label.load_lane_objects(path))
        return self._rows(pieces)

    def _count_image(self, lanes):
        by_class = {}
        for lane in lanes:
            if lane.category_id in cfg.EXCLUDE_IDS:
                continue
            self._lengths.setdefault(lane.category_id, []).append(polyline_length(lane.points))
            by_class.setdefault(lane.category_id, []).append(resample(lane.points))
        for class_id, lines in by_class.items():
            found = self._measure(class_id, lines)
            self._pairs[class_id] = self._pairs.get(class_id, 0) + found
            self._images[class_id] = self._images.get(class_id, 0) + int(found > 0)

    def _measure(self, class_id: int, lines) -> int:
        """Record every overlapping pair's lateral distance; return how many are close enough."""
        close = 0
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                distance = pair_distance(lines[i], lines[j])
                if distance is None:
                    continue
                self._distances.setdefault(class_id, []).append(distance)
                close += int(distance < self._lateral_px)
        return close

    def _rows(self, pieces=None):
        pieces = pieces or {}
        rows = []
        for class_id in sorted(self._lengths):
            lengths = np.asarray(self._lengths[class_id])
            counts = np.asarray(pieces.get(class_id, []), dtype=float)
            rows.append({
                'gt_version': self._gt_version, 'split': self._split, 'class_id': class_id,
                'class_name': cfg.ID2NAME[class_id], 'n_inst': len(lengths),
                'mean_len_px': round(float(lengths.mean()), 2),
                'mean_len_m': round(float(lengths.mean()) * cfg.GSD_M_PER_PIXEL, 2),
                'mean_pieces': round(float(counts.mean()), 3) if len(counts) else '',
                'median_pieces': round(float(np.median(counts)), 2) if len(counts) else '',
                'n_parallel_pair': self._pairs.get(class_id, 0),
                'n_images_with_pair': self._images.get(class_id, 0)})
        return rows


class PieceCounter:
    """How many polylines of a reference revision make up one lane of the inspected revision.

    This is the "median pieces per lane" column of Table VIII: it is what consolidation actually
    did. A reference polyline counts as a piece of a lane when at least `piece_ratio` of its own
    resampled length lies within `piece_dist` px of that lane, and each piece is credited to the
    lane it fits best, so a piece is never counted twice."""

    piece_dist = 3.0
    piece_ratio = 0.5

    def __init__(self, label_dir: str, reference_dir: str, split: str):
        self._label_dir = label_dir
        self._reference_dir = reference_dir
        self._split = split

    def run(self, bases) -> dict:
        """{class_id: [pieces of every lane]} over the split."""
        pieces = {}
        for base in tqdm(bases, desc=f'pieces[{self._split}]'):
            current = self._load(self._label_dir, base)
            reference = self._load(self._reference_dir, base)
            for class_id, lanes in current.items():
                counts = self._count_class(lanes, reference.get(class_id, []))
                pieces.setdefault(class_id, []).extend(counts)
        return pieces

    def _load(self, label_dir: str, base: str) -> dict:
        path = os.path.join(label_dir, base + '.json')
        if not os.path.exists(path):
            return {}
        by_class = {}
        for lane in seed_label.load_lane_objects(path):
            if lane.category_id not in cfg.EXCLUDE_IDS:
                by_class.setdefault(lane.category_id, []).append(resample(lane.points))
        return by_class

    def _count_class(self, lanes, references):
        """Pieces per lane: assign every reference polyline to the lane it best lies on."""
        counts = [0] * len(lanes)
        for piece in references:
            best, best_share = None, self.piece_ratio
            for index, lane in enumerate(lanes):
                share = self._covered_share(piece, lane)
                if share > best_share:
                    best, best_share = index, share
            if best is not None:
                counts[best] += 1
        return counts

    def _covered_share(self, piece: np.ndarray, lane: np.ndarray) -> float:
        """Fraction of the reference polyline that runs along the lane."""
        if len(piece) < 2 or len(lane) < 2 or not _boxes_touch(piece, lane, self.piece_dist):
            return 0.0
        distances, _ = nearest_on_polyline(piece, lane)
        return float(np.mean(distances <= self.piece_dist))


def _boxes_touch(first: np.ndarray, second: np.ndarray, margin: float) -> bool:
    """Cheap rejection before the point-to-polyline distances are computed."""
    low_a, high_a = first.min(axis=0) - margin, first.max(axis=0) + margin
    low_b, high_b = second.min(axis=0), second.max(axis=0)
    return bool(np.all(low_a <= high_b) and np.all(low_b <= high_a))


def report_distances(distances, class_id: int):
    """Histogram of every overlapping pair's lateral distance -- the real evidence for R3-1c.

    A class whose rails are stored separately shows a spike in the first bins (the two rails of
    one marking sit ~0.1-0.3 m apart). An empty first bin means the rails are already fused and
    whatever the wider bins hold is a different object (a neighbouring lane divider, say)."""
    values = np.asarray(distances.get(class_id, []))
    print(f"\n[double] {cfg.ID2NAME[class_id]}: lateral distance of "
          f"{len(values)} longitudinally overlapping pairs")
    if not len(values):
        return
    for low, high in zip(DISTANCE_BINS[:-1], DISTANCE_BINS[1:]):
        count = int(((values >= low) & (values < high)).sum())
        label = f'{low:5.0f}-{high:5.0f}' if high != float('inf') else f'{low:5.0f}-  inf'
        metres = f'{low * cfg.GSD_M_PER_PIXEL:5.2f}-{high * cfg.GSD_M_PER_PIXEL:5.2f} m' \
            if high != float('inf') else '            '
        print(f'   {label} px ({metres}): {count:6d}  {count / len(values) * 100:5.1f}%')


def histogram_rows(distances, gt_version: str, split: str):
    """The lateral-distance histogram of every class, as rows rather than console output.

    R3-1c has to be answered with the distribution, not with one threshold, so the distribution
    belongs in a file the response letter can cite -- not in a log line that has to be rerun."""
    rows = []
    for class_id in sorted(distances):
        values = np.asarray(distances[class_id])
        for low, high in zip(DISTANCE_BINS[:-1], DISTANCE_BINS[1:]):
            count = int(((values >= low) & (values < high)).sum())
            rows.append({
                'gt_version': gt_version, 'split': split, 'class_id': class_id,
                'class_name': cfg.ID2NAME[class_id],
                'bin_lo_px': low, 'bin_hi_px': '' if high == float('inf') else high,
                'bin_lo_m': round(cfg.px_to_m(low), 3),
                'bin_hi_m': '' if high == float('inf') else round(cfg.px_to_m(high), 3),
                'n_pair': count,
                'share': round(count / len(values), 4) if len(values) else 0.0})
    return rows


def write_histogram(out_path: str, rows):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(HISTOGRAM_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[double] lateral_distance_histogram.csv saved: {out_path}')


def polyline_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def write_rows(out_path: str, rows):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\n[double] consolidation_stats.csv saved: {out_path}')


def report(rows, split: str):
    """Print the table and state the verdict for the class the manuscript calls double."""
    print(f"\n{'class':32}{'n_inst':>9}{'mean_px':>10}{'pairs':>8}{'imgs':>7}")
    for row in rows:
        print(f"{row['class_name']:32}{row['n_inst']:>9}{row['mean_len_px']:>10.1f}"
              f"{row['n_parallel_pair']:>8}{row['n_images_with_pair']:>7}")
    center = next((r for r in rows if r['class_id'] == DOUBLE_LINE_CLASS), None)
    if center is None:
        return
    rate = center['n_parallel_pair'] / center['n_inst'] if center['n_inst'] else 0.0
    print(f"\n[double] {split}: center_line parallel pairs = {center['n_parallel_pair']} "
          f"({rate:.2%} of {center['n_inst']} instances), "
          f"in {center['n_images_with_pair']} images")
    print('[double] -> rails appear FUSED; Sec. IV-A must be corrected' if rate < 0.02 else
          '[double] -> rails appear KEPT SEPARATE; the merge rule needs review')
    print('[double]    (check --report-distances before trusting this line: a threshold wider '
          'than ~5 px also catches neighbouring markings)')


def main():
    parser = argparse.ArgumentParser(description='Count parallel same-class lane pairs in a SEED GT')
    parser.add_argument('--src', default=cfg.SEED_SOURCE_PATH,
                        help=f'SEED revision to inspect (default: {cfg.SEED_SOURCE_PATH})')
    parser.add_argument('--split', nargs='+', default=['test'], choices=cfg.ALL_SPLITS)
    parser.add_argument('--tile-list', default=None,
                        help='SEED revision whose dataset.json fixes which tiles are read '
                             '(default: --src). Inspecting an older revision needs this, or the '
                             'row would cover tiles the evaluation dropped')
    parser.add_argument('--gt-version', default='v1_2_consolidated',
                        help='label written into the gt_version column and the output path')
    parser.add_argument('--lateral-px', type=float, default=LATERAL_PX,
                        help=f'lateral distance counted as one marking (default: {LATERAL_PX})')
    parser.add_argument('--report-distances', action='store_true',
                        help='also print the lateral-distance histogram of the double-line class')
    parser.add_argument('--reference-src', default=cfg.RAW_SEED_PATH,
                        help='revision whose polylines are counted as the pieces of each lane '
                             f'(default: {cfg.RAW_SEED_PATH}); pass "" to skip')
    args = parser.parse_args()

    # The tile list and the labels come from different revisions when an older GT is inspected:
    # Table VIII compares annotations over one fixed set of images, so the list must not follow
    # whichever revision is being read.
    with open(os.path.join(args.tile_list or args.src, 'dataset.json'), 'r') as f:
        dataset = json.load(f)
    for split in args.split:
        bases = sorted(dataset[split])
        pieces = None
        if args.reference_src and os.path.isdir(os.path.join(args.reference_src, 'label')):
            pieces = PieceCounter(os.path.join(args.src, 'label'),
                                  os.path.join(args.reference_src, 'label'), split).run(bases)
        counter = DoubleLineCounter(os.path.join(args.src, 'label'), split, args.gt_version,
                                    lateral_px=args.lateral_px)
        rows = counter.run(bases, pieces)
        out_dir = os.path.join(cfg.RESULT_PATH, 'gt', args.gt_version, split)
        write_rows(os.path.join(out_dir, 'consolidation_stats.csv'), rows)
        write_histogram(os.path.join(out_dir, 'lateral_distance_histogram.csv'),
                        histogram_rows(counter.distances, args.gt_version, split))
        report(rows, split)
        if args.report_distances:
            report_distances(counter.distances, DOUBLE_LINE_CLASS)


if __name__ == '__main__':
    main()
