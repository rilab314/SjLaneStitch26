"""
Paired bootstrap over the test images: is LaneStitch's margin explainable by chance? (bootstrap_compare)

Reviewer 2's only conditional verdict is about statistical completeness, and this is the answer.
The proposition tested is deliberately narrow:

    LaneStitch scoring higher than the baseline is not explained by which images happened to
    land in the test split.

Repetition counts (n runs, standard deviations) are meaningless here — the post-processing is
deterministic, so re-running it gives the identical polylines and a standard deviation of exactly
zero. What is genuinely uncertain is the *sample of tiles*, so that is what gets resampled.

Procedure (plan §12 S3): resample the image indices with replacement, apply the **same** indices
to every method (that is the "paired" part), re-sum tp/fp/fn per class, recompute macro F1, and
take the difference. 2,000 rounds give a 95% percentile interval and a two-sided bootstrap
p-value. With a single comparison, alpha stays at 0.05 (no Bonferroni correction needed).

F1 is always recomputed from summed counts — an average of per-image F1 values would not equal
the split-level number the tables report, which is exactly why per_image_counts.csv stores counts
and not metrics.

The same question is asked of the region gap of Table VII with `--regions`: is one city scoring
above the other explained by which tiles landed in each city's share of the split? The two cities
hold different images, so nothing pairs there. Each city's images are resampled on their own and
the difference of the two macro scores is taken, which is the unpaired form of the test above.

Output: RESULT_PATH/stats/bootstrap_<split>.csv (regions: bootstrap_region_<split>.csv)
    comparison,metric,value_a,value_b,delta,ci_lo,ci_hi,p_boot,n_images,n_boot

Usage (from src/):
    python experiment/bootstrap_compare.py --split test
    python experiment/bootstrap_compare.py --split test --reference lanestitch \\
           --against b2_skeldp --n-boot 2000
    python experiment/bootstrap_compare.py --split test --regions
"""

import os
import sys
import csv
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc

FIELDS = ('comparison', 'metric', 'value_a', 'value_b', 'delta', 'ci_lo', 'ci_hi',
          'p_boot', 'n_images', 'n_boot')
COUNT_COLUMNS = ('tp', 'fp', 'fn', 'inter_px', 'union_px')


class MethodCounts:
    """The per-image count matrices of one method, aligned on a shared image order."""

    def __init__(self, name: str, counts_csv: str, image_order=None):
        self.name = name
        frame = pd.read_csv(counts_csv)
        self.images = image_order if image_order is not None else sorted(frame['image_id'].unique())
        self.classes = sorted(frame['class_id'].unique())
        self._matrices = {column: self._matrix(frame, column) for column in COUNT_COLUMNS}

    def _matrix(self, frame: pd.DataFrame, column: str) -> np.ndarray:
        """(n_images, n_classes) matrix of one count column, in the shared image order."""
        table = frame.pivot_table(index='image_id', columns='class_id', values=column,
                                  aggfunc='sum', fill_value=0)
        return table.reindex(index=self.images, columns=self.classes, fill_value=0).to_numpy(float)

    def metrics(self, weights: np.ndarray) -> dict:
        """Macro F1 and mIoU of a weighted image sample (weights = how often each image is drawn)."""
        summed = {column: weights @ matrix for column, matrix in self._matrices.items()}
        return {'F1@0.5': macro_f1(summed['tp'], summed['fp'], summed['fn']),
                'mIoU': macro_iou(summed['inter_px'], summed['union_px'])}


def macro_f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    """Mean over classes of F1 = 2TP / (2TP + FP + FN), computed from summed counts."""
    denominator = 2 * tp + fp + fn
    per_class = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return float(per_class.mean())


def macro_iou(inter: np.ndarray, union: np.ndarray) -> float:
    """Mean over classes of pixel IoU, computed from summed pixel counts."""
    per_class = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return float(per_class[union > 0].mean()) if np.any(union > 0) else 0.0


class PairedBootstrap:
    """Resample the images once per round and score every method on the same sample."""

    def __init__(self, methods, n_boot: int = 2000, seed: int = 0):
        self._methods = methods
        self._n_boot = n_boot
        self._rng = np.random.default_rng(seed)

    def run(self, reference: str, against):
        point = {name: counts.metrics(np.ones(len(counts.images)))
                 for name, counts in self._methods.items()}
        draws = self._draw()
        rows = []
        for other in against:
            for metric in ('F1@0.5', 'mIoU'):
                deltas = np.array([draws[reference][i][metric] - draws[other][i][metric]
                                   for i in range(self._n_boot)])
                rows.append(self._row(reference, other, metric, point, deltas))
        return rows

    def _draw(self):
        """{method: [metrics of each bootstrap round]} — one shared resample per round."""
        n_images = len(next(iter(self._methods.values())).images)
        weights = [self._rng.multinomial(n_images, np.full(n_images, 1 / n_images)).astype(float)
                   for _ in range(self._n_boot)]
        return {name: [counts.metrics(w) for w in weights]
                for name, counts in self._methods.items()}

    def _row(self, reference: str, other: str, metric: str, point, deltas: np.ndarray) -> dict:
        below = float(np.mean(deltas <= 0))
        above = float(np.mean(deltas >= 0))
        return {'comparison': f'{reference}-{other}', 'metric': metric,
                'value_a': round(point[reference][metric], 6),
                'value_b': round(point[other][metric], 6),
                'delta': round(point[reference][metric] - point[other][metric], 6),
                'ci_lo': round(float(np.percentile(deltas, 2.5)), 6),
                'ci_hi': round(float(np.percentile(deltas, 97.5)), 6),
                'p_boot': round(2 * min(below, above), 6),
                'n_images': len(self._methods[reference].images), 'n_boot': self._n_boot}


class RegionBootstrap:
    """Resample the two cities independently and take the difference of their macro scores.

    Region membership comes from the shared image metadata, the same join Table VII uses, so the
    interval belongs to the gap that table reports and not to a second definition of a city."""

    def __init__(self, method: str, split: str, n_boot: int = 2000, seed: int = 0):
        self._method = method
        self._n_boot = n_boot
        self._rng = np.random.default_rng(seed)
        path = os.path.join(condition_dir(method, split), 'per_image_counts.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f'per_image_counts.csv missing: {path}')
        cities = tc.load_cities(split)
        self._cities = {city: MethodCounts(city, path, image_order=image_ids(cities, city))
                        for city in (cfg.CITY_EAST, cfg.CITY_WEST)}
        for city, counts in self._cities.items():
            print(f'[bootstrap] {city}: {len(counts.images)} images')

    def run(self):
        a, b = self._cities[cfg.CITY_EAST], self._cities[cfg.CITY_WEST]
        point = {name: counts.metrics(np.ones(len(counts.images)))
                 for name, counts in self._cities.items()}
        draws = [(a.metrics(self._weights(a)), b.metrics(self._weights(b)))
                 for _ in range(self._n_boot)]
        rows = []
        for metric in ('F1@0.5', 'mIoU'):
            deltas = np.array([round_a[metric] - round_b[metric] for round_a, round_b in draws])
            rows.append(self._row(metric, point, deltas, len(a.images) + len(b.images)))
        return rows

    def _weights(self, counts) -> np.ndarray:
        n = len(counts.images)
        return self._rng.multinomial(n, np.full(n, 1 / n)).astype(float)

    def _row(self, metric: str, point, deltas: np.ndarray, n_images: int) -> dict:
        below = float(np.mean(deltas <= 0))
        above = float(np.mean(deltas >= 0))
        return {'comparison': f'{self._method}:{cfg.CITY_EAST}-{cfg.CITY_WEST}', 'metric': metric,
                'value_a': round(point[cfg.CITY_EAST][metric], 6),
                'value_b': round(point[cfg.CITY_WEST][metric], 6),
                'delta': round(point[cfg.CITY_EAST][metric] - point[cfg.CITY_WEST][metric], 6),
                'ci_lo': round(float(np.percentile(deltas, 2.5)), 6),
                'ci_hi': round(float(np.percentile(deltas, 97.5)), 6),
                'p_boot': round(2 * min(below, above), 6),
                'n_images': n_images, 'n_boot': self._n_boot}


def image_ids(cities: dict, city: str) -> list:
    """Image ids of one city, in the order MethodCounts expects."""
    return sorted(image_id for image_id, name in cities.items() if name == city)


def condition_dir(name: str, split: str) -> str:
    """Result folder of one condition, addressed as 'key' or 'kind/key'.

    A bare name is a member of methods/ (b2_skeldp, lanestitch). A slashed name reaches the other
    condition families, so an ablation or GSD condition can be tested without copying its counts
    into methods/ first."""
    kind, _, key = name.rpartition('/')
    return cfg.result_dir(kind or 'methods', key, split)


def load_methods(names, split: str):
    """{name: MethodCounts} for every method, all aligned on the reference method's image order."""
    paths = {name: os.path.join(condition_dir(name, split), 'per_image_counts.csv')
             for name in names}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError('per_image_counts.csv missing: ' + ', '.join(missing))
    first = MethodCounts(names[0], paths[names[0]])
    methods = {names[0]: first}
    for name in names[1:]:
        methods[name] = MethodCounts(name, paths[name], image_order=first.images)
    check_alignment(methods)
    return methods


def check_alignment(methods: dict):
    """Every method must cover the same images and classes, or the pairing is broken."""
    reference = next(iter(methods.values()))
    for name, counts in methods.items():
        if counts.images != reference.images or counts.classes != reference.classes:
            raise ValueError(f'{name} does not cover the same images/classes as {reference.name}')
    print(f'[bootstrap] {len(methods)} methods aligned on {len(reference.images)} images '
          f'x {len(reference.classes)} classes')


def write_rows(out_path: str, rows, alpha: float):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[bootstrap] {len(rows)} rows -> {out_path}')
    for row in rows:
        verdict = 'significant' if row['p_boot'] < alpha and row['ci_lo'] > 0 else 'not significant'
        print(f"  {row['comparison']:28} {row['metric']:7} "
              f"delta={row['delta']:+.4f} CI[{row['ci_lo']:+.4f},{row['ci_hi']:+.4f}] "
              f"p={row['p_boot']:.4f}  {verdict}")


def main():
    parser = argparse.ArgumentParser(description='Paired bootstrap comparison of the methods')
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--reference', default='lanestitch', help='method the others are compared to')
    parser.add_argument('--against', nargs='+', default=['b2_skeldp'],
                        help="conditions to compare against; 'kind/key' reaches outside methods/")
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--regions', action='store_true',
                        help='compare the two cities of the split instead of two methods')
    parser.add_argument('--out', help='output CSV (default: RESULT_PATH/stats/bootstrap_<split>.csv)')
    args = parser.parse_args()

    if args.regions:
        rows = RegionBootstrap(args.reference, args.split, args.n_boot, args.seed).run()
        default = os.path.join(cfg.RESULT_PATH, 'stats', f'bootstrap_region_{args.split}.csv')
        write_rows(args.out or default, rows, alpha=0.05)
        return

    methods = load_methods([args.reference] + list(args.against), args.split)
    rows = PairedBootstrap(methods, args.n_boot, args.seed).run(args.reference, args.against)
    out_path = args.out or os.path.join(cfg.RESULT_PATH, 'stats', f'bootstrap_{args.split}.csv')
    write_rows(out_path, rows, alpha=0.05 / max(1, len(args.against)))


if __name__ == '__main__':
    main()
