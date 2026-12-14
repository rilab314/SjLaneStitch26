"""
COCO instance GT built from the *raw* SEED release (build_original_gt)

S6.3 of the revision answers R3-1a/R3-1b -- "is the reported gain an artefact of the annotation
consolidation?" -- by scoring the very same predictions against the *unconsolidated* GT. If the
ranking of the methods survives, the consolidation is not what produces the gain.

That needs a second COCO GT, built from SEED_MAP_v1.0 (fragmented polylines) with exactly the
conversion the consolidated GT uses (dataprep/seed_to_coco.CocoInstanceBuilder, 3 px band, RLE):

    coco/annotations/instances_{split}2017_v1_0.json      raw release      (this script)
    coco/annotations/instances_{split}2017.json           consolidated GT  (build_dataset.py)

Only the GT differs between the two evaluations -- the predictions are reused untouched.

This never writes the consolidated GT's path, so the published numbers cannot be disturbed.

Usage (from src/):
    python dataprep/build_original_gt.py                   # validation + test
    python dataprep/build_original_gt.py --split test
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
from seed_to_coco import CocoInstanceBuilder

def build_split(split: str, overwrite: bool = False):
    """Convert the raw SEED labels of one split into a COCO instance GT."""
    out_path = cfg.coco_original_anno_path(split)
    if os.path.exists(out_path) and not overwrite:
        print(f'[gt] {out_path} exists -> skipping (use --overwrite to rebuild)')
        return
    # The tile list comes from the *current* revision, not the raw release: the two GTs have to
    # cover exactly the same images or the comparison measures the split change as well.
    with open(cfg.DATASET_SPLIT_JSON, 'r') as f:
        bases = sorted(json.load(f)[split])
    CocoInstanceBuilder(
        split=split, image_ids=bases,
        label_dir=os.path.join(cfg.RAW_SEED_PATH, 'label'),
        image_dir=os.path.join(cfg.RAW_SEED_PATH, 'image'),
        coco_path=out_path,
    ).run()


def report(splits):
    """Print raw vs consolidated instance counts -- the consolidation ratio of each split."""
    print(f"\n{'split':12}{'raw(v1.0)':>12}{'merged(v1.2)':>14}{'ratio':>9}")
    for split in splits:
        raw = count_annotations(cfg.coco_original_anno_path(split))
        merged = count_annotations(cfg.coco_anno_path(split))
        ratio = merged / raw if raw else 0.0
        print(f'{split:12}{raw:>12}{merged:>14}{ratio:>8.3f}')


def count_annotations(path: str) -> int:
    """Number of evaluated lane instances in a COCO GT file (0 when it does not exist)."""
    if not os.path.exists(path):
        return 0
    with open(path, 'r') as f:
        annotations = json.load(f)['annotations']
    return sum(1 for a in annotations if int(a.get('category_id', 0)) not in cfg.EXCLUDE_IDS)


def main():
    parser = argparse.ArgumentParser(description='Build the COCO GT of the raw SEED release')
    parser.add_argument('--split', nargs='+', default=list(cfg.EVAL_SPLITS),
                        choices=cfg.ALL_SPLITS,
                        help='splits to build (default: validation test)')
    parser.add_argument('--overwrite', action='store_true',
                        help='rebuild even when the output json already exists')
    args = parser.parse_args()
    for split in args.split:
        build_split(split, args.overwrite)
    report(args.split)


if __name__ == '__main__':
    main()
