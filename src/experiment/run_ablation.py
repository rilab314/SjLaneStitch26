"""
Component ablation: what does each stage of LaneStitch add to the one before it? (run_ablation)

LaneStitch has three post-processing stages after the initial vectorization, and each can be
switched off:

    residual   stage 2, a second extraction from the segmentation left over after the first pass
    refine     stage 3, clean_lines — trimming parallel overlaps of a doubled centre line
    merge      stage 4, chaining end-to-end overlapping strands

The paper reports the **cumulative** chain, because a stage is designed against the output of the
stage before it and cannot be read on its own: refine cleans the first pass and the residual pass
together, and merge tells a broken lane from two side-by-side markings only because refine has
already removed the stretches where one line repeats another. Switching a single stage on over
plain vectorization therefore measures that stage with its own clean-up disabled, not its
contribution. The reported chain (Table VI) runs with the final smoothing switched off until its
last row, so that smoothing is one more stage of the chain (author decision 2026-09-21):

    base_nosmooth      no residual, no refine, no merge, no smoothing   the plain vectorization
    res_nosmooth       + residual                                       cumulative step 1
    res_ref_nosmooth   + residual + refine                              cumulative step 2
    full_nosmooth      + merging (one pass)                             cumulative step 3
    full               + smoothing                                      step 4, the reported method

The same chain with smoothing on at every step is kept (base, res, res_ref, full, full_m2); it was
the reported chain before 2026-09-21 and full_m2 is the second merging pass of Table II.

    ref       refine only      single-stage conditions, kept for the response letter, where the
    mrg       merge only       gap against the chain is the evidence that the stages are coupled

--jobs N runs a combo as N subprocesses over disjoint shards of the split (each writes to
_ablation_raw/<combo>/<split>/shard<i>/), and the parent concatenates the shard jsons. The json
carries no annotation ids (they are assigned at load time), so concatenation is exact.

Every condition is written by experiment/collect_condition.py, so its output is the same four
files as any other condition (results/<RUN_ID>/ablation/<combo>/<split>/).

Usage (from src/):
    python experiment/run_ablation.py --split test
    python experiment/run_ablation.py --split test --combo base full
    python experiment/run_ablation.py --split test --skip-geometry
"""

import os
import sys
import json
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
from lane_stitcher import LaneStitcher
from stitch_config import load_stitch_config
from collect_condition import ConditionCollector, sweep_prediction
from per_image_metrics import split_image_ids

# combo -> (residual_pass, do_clean, merge_count)
COMBOS = {
    'base':    (False, False, 0),
    'res':     (True, False, 0),
    'res_ref': (True, True, 0),
    'ref':     (False, True, 0),
    'mrg':     (False, False, 1),
    'full':    (True, True, 1),
    'full_m2': (True, True, 2),
    'full_nosmooth': (True, True, 1),
    'base_nosmooth': (False, False, 0),
    'res_nosmooth': (True, False, 0),
    'res_ref_nosmooth': (True, True, 0),
}
# combos run with the final moving-average smoothing switched off
NO_SMOOTH = {c for c in COMBOS if c.endswith('_nosmooth')}
# the chain reported in the paper (Table VI): smoothing is its last stage
CUMULATIVE = ('base_nosmooth', 'res_nosmooth', 'res_ref_nosmooth', 'full_nosmooth', 'full')


class AblationRunner:
    """Run LaneStitch once per component combination and collect each as a condition."""

    def __init__(self, split: str, combos, with_geometry: bool = True, jobs: int = 1):
        self._split = split
        self._combos = combos
        self._with_geometry = with_geometry
        self._jobs = jobs
        self._config = load_stitch_config()

    def run(self):
        summaries = {}
        for combo in self._combos:
            pred_json = self._detect(combo)
            ConditionCollector(pred_json, 'ablation', combo, self._split,
                               with_geometry=self._with_geometry).run()
            summaries[combo] = read_macro_f1(cfg.result_dir('ablation', combo, self._split))
        report_chain(summaries)
        return summaries

    def _detect(self, combo: str) -> str:
        """Prediction json of one combination, run only when the sweep has not produced it."""
        residual, refine, merges = COMBOS[combo]
        reused = None if combo in NO_SMOOTH else self._from_sweep(combo, residual, refine, merges)
        if reused:
            print(f'[ablation] {combo}: reusing the sweep prediction {os.path.basename(reused)}')
            return reused
        out_dir = os.path.join(cfg.RESULT_PATH, '_ablation_raw', combo, self._split)
        os.makedirs(out_dir, exist_ok=True)
        print(f'\n{"=" * 80}\nablation[{combo}] split={self._split}  '
              f'residual={residual} refine={refine} merges={merges}  jobs={self._jobs}\n{"=" * 80}')
        stage = 'origin' if merges == 0 else f'merge{merges}'
        name = f'coco_pred_{cfg.split_label(self._split)}_{stage}.json'
        if self._jobs > 1:
            self._detect_sharded(combo, out_dir, name)
        else:
            detector = self._build_detector(out_dir, residual, refine, smooth=combo not in NO_SMOOTH)
            detector.detect_lines(desc=f'ablation[{combo}]')
        return os.path.join(out_dir, name)

    def _detect_sharded(self, combo: str, out_dir: str, name: str):
        """Run this combo as `jobs` subprocesses over disjoint shards, then concatenate the jsons."""
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        procs = []
        for i in range(self._jobs):
            cmd = [sys.executable, os.path.abspath(__file__), '--split', self._split,
                   '--combo', combo, '--shard', f'{i}/{self._jobs}']
            log = open(os.path.join(out_dir, f'shard{i}.log'), 'w')
            procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        failed = [i for i, p in enumerate(procs) if p.wait() != 0]
        if failed:
            raise RuntimeError(f'ablation[{combo}] shards failed: {failed} (see shard<i>.log)')
        merged = []
        for i in range(self._jobs):
            with open(os.path.join(out_dir, f'shard{i}', name), encoding='utf-8') as f:
                merged.extend(json.load(f))
        with open(os.path.join(out_dir, name), 'w') as f:
            json.dump(merged, f)
        print(f'[ablation] {combo}: {len(merged)} instances from {self._jobs} shards')

    def run_shard(self, combo: str, index: int, count: int):
        """Worker of _detect_sharded: images index::count of the split, into shard<index>/."""
        residual, refine, merges = COMBOS[combo]
        out_dir = os.path.join(cfg.RESULT_PATH, '_ablation_raw', combo, self._split, f'shard{index}')
        os.makedirs(out_dir, exist_ok=True)
        image_ids = split_image_ids(self._split)[index::count]
        detector = self._build_detector(out_dir, residual, refine, smooth=combo not in NO_SMOOTH)
        detector.detect_lines(image_ids=image_ids, desc=f'ablation[{combo}] shard {index}/{count}')

    def _from_sweep(self, combo: str, residual: bool, refine: bool, merges: int):
        """The sweep already ran the full pipeline at the winning parameters.

        `full` and `full_m2` are that run at one and two merges, so re-running them would spend
        two hours reproducing a file that already exists — and any difference between the two
        would be a bug, not a result."""
        if not (residual and refine and merges >= 1):
            return None
        path = sweep_prediction(self._split, merges)
        return path if os.path.exists(path) else None

    def _build_detector(self, out_dir: str, residual: bool, refine: bool,
                        smooth: bool = True) -> LaneStitcher:
        conf = self._config
        detector = LaneStitcher(
            data_path=cfg.DATASET_PATH, pred_path=conf.model_path, result_path=out_dir,
            **conf.stitcher_kwargs(), visualize=False, do_clean=refine,
            residual_pass=residual, split=self._split)
        detector.turn_penalty = conf.turn_penalty
        if not smooth:
            detector.smooth_window = 1   # smooth_polyline leaves the points unchanged below a window of 3
        return detector


def read_macro_f1(condition_dir: str) -> float:
    """Macro F1@0.5 of a collected condition, read back from its summary.json."""
    with open(os.path.join(condition_dir, 'summary.json'), encoding='utf-8') as f:
        return float(json.load(f)['macro']['f1'])


def report_chain(summaries: dict):
    """Print every condition, then the step-by-step gain along the cumulative chain."""
    if not summaries:
        return
    base = summaries.get('base')
    print(f'\n{"ablation summary":=^80}')
    for combo, value in summaries.items():
        vs_base = '' if base is None or combo == 'base' else f'   ({value - base:+.4f} vs base)'
        print(f'  {combo:9} macro-F1 {value:.4f}{vs_base}')
    chain = [c for c in CUMULATIVE if c in summaries]
    if len(chain) < 2:
        return
    print('  cumulative chain:')
    for prev, cur in zip(chain, chain[1:]):
        print(f'    {prev:9} -> {cur:9} {summaries[cur] - summaries[prev]:+.4f}')


def main():
    parser = argparse.ArgumentParser(description='Run the component ablation of LaneStitch')
    parser.add_argument('--split', default='test', choices=list(cfg.ALL_SPLITS))
    parser.add_argument('--combo', nargs='+', default=list(COMBOS), choices=list(COMBOS),
                        help='combinations to run (default: all six)')
    parser.add_argument('--skip-geometry', action='store_true',
                        help='write counts only (Chamfer/fragmentation are the slow part)')
    parser.add_argument('--jobs', type=int, default=1,
                        help='shard each combo over N subprocesses (never more than 5 on the shared server)')
    parser.add_argument('--shard', default=None, metavar='I/N',
                        help='(internal) run only shard I of N for one combo, into shard<I>/')
    args = parser.parse_args()
    if args.shard:
        index, count = (int(v) for v in args.shard.split('/'))
        AblationRunner(args.split, args.combo).run_shard(args.combo[0], index, count)
        return
    AblationRunner(args.split, args.combo, with_geometry=not args.skip_geometry,
                   jobs=args.jobs).run()


if __name__ == '__main__':
    main()
