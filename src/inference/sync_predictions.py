"""
Align the segmentation predictions with the current dataset and record where they came from
(sync_predictions)

The revision dataset dropped the tiles that leaked across split boundaries, so a prediction
folder carried over from an earlier build holds masks for tiles that no longer exist. They are
harmless — every consumer looks predictions up by basename — but they make "how many test images
were evaluated" ambiguous, which is exactly the kind of question this revision has to be able to
answer with a file.

This script therefore does two things per model and split:
  - delete the prediction masks whose tile is not in the current dataset.json, and report the
    masks that are missing instead (those would silently shrink the evaluation);
  - append a provenance row to DATA_ROOT/meta/inference_provenance.csv:

        model,split,n_expected,n_present,n_removed,n_missing,source,checkpoint,newest_mask

`source` says whether the masks were produced by re-running inference here or copied from an
earlier run — the honest answer to "are these the predictions of this dataset?".

Usage (from src/):
    python inference/sync_predictions.py                       # prune + record (source=inference)
    python inference/sync_predictions.py --source copied
    python inference/sync_predictions.py --dry-run
"""

import os
import sys
import csv
import json
import time
import glob
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
from util import find_model_paths

FIELDS = ('model', 'split', 'n_expected', 'n_present', 'n_removed', 'n_missing',
          'source', 'checkpoint', 'newest_mask')
# model directory suffix -> tokens that identify the matching checkpoint folder
BACKBONE_TOKENS = {'large': ('_l_', 'swin-l'), 'small': ('_s_', 'swin-s')}


class PredictionSync:
    """Prune stale prediction masks of every model and record what remains."""

    def __init__(self, source: str, dry_run: bool = False, splits=None):
        self._source = source
        self._dry_run = dry_run
        self._splits = splits or list(cfg.EVAL_SPLITS)

    def run(self):
        rows = []
        for model_path in sorted(find_model_paths(cfg.DATA_ROOT)):
            for split in self._splits:
                rows.append(self._sync(model_path, split))
        return rows

    def _sync(self, model_path: str, split: str) -> dict:
        pred_dir = cfg.pred_path(model_path, split)
        expected = set(split_basenames(split))
        present = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(pred_dir, '*.png'))}
        removed = self._remove(pred_dir, present - expected)
        row = {'model': os.path.basename(model_path), 'split': split,
               'n_expected': len(expected), 'n_present': len(present & expected),
               'n_removed': len(removed), 'n_missing': len(expected - present),
               'source': self._source, 'checkpoint': checkpoint_of(model_path),
               'newest_mask': newest_mask_time(pred_dir)}
        print(f"[sync] {row['model']}/{split}: expected {row['n_expected']}, "
              f"present {row['n_present']}, removed {row['n_removed']}, missing {row['n_missing']}")
        return row

    def _remove(self, pred_dir: str, stale):
        for base in sorted(stale):
            if not self._dry_run:
                os.remove(os.path.join(pred_dir, base + '.png'))
        return sorted(stale)


def split_basenames(split: str):
    """Tiles of the split, as the current SEED source defines them."""
    with open(cfg.DATASET_SPLIT_JSON, 'r') as f:
        return sorted(json.load(f)[split])


def checkpoint_of(model_path: str) -> str:
    """Best checkpoint that produced these predictions (empty when none can be matched).

    A family folder holds one checkpoint per backbone size, and the model directory name ends in
    that size, so the size token is what tells the two apart (`..._large` -> `swin-l`/`_l_`)."""
    family = os.path.dirname(model_path)
    name = os.path.basename(model_path)
    tokens = next((t for size, t in BACKBONE_TOKENS.items() if name.endswith(size)), ())
    found = sorted(glob.glob(os.path.join(family, 'checkpoint', '*', 'best_mIoU_*.pth')))
    matched = [p for p in found
               if any(token in os.path.basename(os.path.dirname(p)) for token in tokens)]
    chosen = matched or found
    return os.path.relpath(chosen[0], cfg.DATA_ROOT) if chosen else ''


def newest_mask_time(pred_dir: str) -> str:
    """Modification time of the newest mask, the timestamp that dates the predictions."""
    masks = glob.glob(os.path.join(pred_dir, '*.png'))
    if not masks:
        return ''
    return time.strftime('%Y-%m-%d %H:%M', time.localtime(max(os.path.getmtime(m) for m in masks)))


def append_rows(out_path: str, rows):
    """Append to the provenance CSV, keeping earlier runs on record."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    exists = os.path.exists(out_path)
    with open(out_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDS))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f'[sync] {len(rows)} rows appended -> {out_path}')


def main():
    parser = argparse.ArgumentParser(description='Prune stale prediction masks and record provenance')
    parser.add_argument('--source', default='inference', choices=('inference', 'copied'),
                        help='how the current masks were produced (default: inference)')
    parser.add_argument('--split', nargs='+', default=list(cfg.EVAL_SPLITS), choices=cfg.ALL_SPLITS)
    parser.add_argument('--out', default=os.path.join(cfg.META_PATH, 'inference_provenance.csv'))
    parser.add_argument('--dry-run', action='store_true', help='report without deleting anything')
    args = parser.parse_args()

    rows = PredictionSync(source=args.source, dry_run=args.dry_run, splits=args.split).run()
    if not args.dry_run:
        append_rows(args.out, rows)


if __name__ == '__main__':
    main()
