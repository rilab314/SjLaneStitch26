"""
Dump every post-processing parameter as the Table I of the manuscript (dump_params)

Reviewer 3 asked for the algorithm and its parameters to be specified (R3-3b), and Reviewer 2 for
the GSD to be stated (R2-3). Table I answers both, and it is generated here rather than typed: the
values are read out of `LaneStitcher` and the selected `StitchConfig`, so the table cannot drift
from the code that produced the results.

    meta/params_dump.csv    parameter,symbol,ref,value,unit,source

`tables/table_1.py` turns this dump into Table I of the manuscript.

Values are given in pixels. The ground sampling distance is the first row, so a reader can convert
any of them to metres. `ref` points at the equation or the section where the parameter is used.

Usage (from src/):
    python experiment/dump_params.py
    python experiment/dump_params.py --out <csv path>
"""

import os
import sys
import csv
import math
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
from lane_stitcher import LaneStitcher
from stitch_config import load_stitch_config

FIELDS = ('parameter', 'symbol', 'ref', 'value', 'unit', 'source')

DASH = '—'
PX, POINTS, RATIO = 'px', 'points', DASH

# (parameter, symbol, ref, attribute, unit) in the reading order of Section III. The attribute is
# looked up on the selected StitchConfig first and on LaneStitcher second, so tuned values win over
# class defaults.
SPEC = [
    ('sampling stride',                  r'$\sigma$',               '(2)',            'sample_stride',         PX),
    ('search radius',                    r'$r_{\max}$',             '(2)',            'search_radius',         PX),
    ('turn penalty',                     r'$\lambda$',              '(3)',            'turn_penalty',          RATIO),
    ('heading look-back span',           DASH,                      'Section III-B',  'dir_lookback_px',       PX),
    ('minimum traced length',            DASH,                      'Section III-B',  'min_trace_len',         PX),
    ('endpoint extension length',        r'$M\sigma$',              '(4)',            'extend_len',            PX),
    ('residual erase width',             r'$w_{\text{res}}$',       'Section III-B',  'residual_remove_width', PX),
    ('trim resampling step',             DASH,                      'Section III-C',  'trim_step',             PX),
    ('divergence threshold, high',       r'$\tau_{\text{hi}}$',     '(6)',            'overlap_dist',          PX),
    ('divergence threshold, low',        r'$\tau_{\text{lo}}$',     '(6)',            'overlap_low',           PX),
    ('minimum sustained divergence',     r'$\ell_{\text{div}}$',    'Section III-C',  'min_diverge_len',       PX),
    ('gap bridging length',              r'$g_{b}$',                'Section III-C',  'bridge_gap',            PX),
    ('minimum free segment kept',        DASH,                      'Section III-C',  'min_free_len',          PX),
    ('endpoint overlap for a candidate', DASH,                      'Section III-D',  'overlap_thresh',        PX),
    ('parallel longitudinal overlap',    r'$o_{\parallel}$',        '(7)',            'parallel_overlap',      RATIO),
    ('minimum lane length kept',         r'$\ell_{\min}$',          'Section III-D',  'min_lane_len',          PX),
    ('merging passes computed',          r'$N_{\text{merge}}$',     'Section III-D',  'num_merges',            RATIO),
    ('smoothing window',                 r'$2\omega + 1$',          '(8)',            'smooth_window',         POINTS),
    ('smoothing passes',                 DASH,                      'Section III-D',  'smooth_iters',          RATIO),
    ('rasterization stroke width',       r'$t$',                    'Section IV-C',   'thickness',             PX),
]


class ParameterDump:
    """Read the parameters actually in force and write them as the manuscript table."""

    def __init__(self, out_path: str):
        self._out_path = out_path
        self._config = load_stitch_config()

    def run(self):
        rows = [self._gsd_row()]
        for item in SPEC:
            row = self._row(*item)
            if row is None:
                continue
            rows.append(row)
            if item[0] == 'endpoint extension length':
                rows.append(self._extension_points_row())  # M is derived, so it has no attribute
                rows.extend(self._class_extension_rows())  # per-class overrides, if any
        write_rows(self._out_path, rows)
        return rows

    def _row(self, parameter, symbol, ref, attribute, unit):
        value, source = self._lookup(attribute)
        if value is None:
            print(f'[params] {attribute} not found on StitchConfig or LaneStitcher -> skipped')
            return None
        return {'parameter': parameter, 'symbol': symbol, 'ref': ref,
                'value': format_value(value), 'unit': unit, 'source': source}

    def _lookup(self, attribute):
        """(value, where it came from) — the tuned config wins over the class default."""
        if hasattr(self._config, attribute):
            return getattr(self._config, attribute), 'StitchConfig'
        if hasattr(LaneStitcher, attribute):
            return getattr(LaneStitcher, attribute), 'LaneStitcher'
        return None, ''

    def _gsd_row(self) -> dict:
        """The one row that is not a pixel value. It is what converts all the others to metres."""
        return {'parameter': 'ground sampling distance', 'symbol': DASH, 'ref': 'Section IV-A',
                'value': f'{cfg.GSD_M_PER_PIXEL:.4f}', 'unit': 'm/px', 'source': 'config'}

    def _extension_points_row(self) -> dict:
        """M, the number of extrapolated points, is the extension length over the stride, rounded up."""
        count = int(math.ceil(self._config.extend_len / self._config.sample_stride))
        return {'parameter': 'extrapolated points per endpoint', 'symbol': r'$M$', 'ref': '(4)',
                'value': str(count), 'unit': RATIO, 'source': 'ceil(extend_len / sample_stride)'}

    def _class_extension_rows(self) -> list:
        """One row per class whose extension length differs from the shared one."""
        rows = []
        for class_id, length in sorted(self._config.class_extend_lens.items()):
            name = cfg.ID2NAME[class_id]
            rows.append({'parameter': f'endpoint extension length, *{name}*', 'symbol': DASH,
                         'ref': '(4)', 'value': format_value(length), 'unit': PX,
                         'source': f'StitchConfig.class_extend_lens[{class_id}]'})
        return rows


def format_value(value) -> str:
    """Integral values print without a decimal point, fractional ones keep their digits."""
    number = float(value)
    return str(int(number)) if number == int(number) else f'{number:g}'


def write_rows(out_path: str, rows):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[params] {len(rows)} parameters -> {out_path}')
    for row in rows:
        print(f"  {row['parameter']:36}{row['value']:>10} {row['unit']}")


def main():
    parser = argparse.ArgumentParser(description='Dump the post-processing parameters (Table I)')
    parser.add_argument('--out', default=os.path.join(cfg.RESULT_PATH, 'meta', 'params_dump.csv'))
    args = parser.parse_args()
    ParameterDump(args.out).run()


if __name__ == '__main__':
    main()
