"""Allocate the next experiment folder under DATA_ROOT/results (new_run).

Every run keeps its outputs in results/<yyyymmdd-n>: the date the experiment started plus that
day's sequence number. This script reports the next free id for that date and, with --apply,
rewrites the RUN_ID line in src/config.py and creates the folder so the id stays reserved.

RUN_ID must stay a fixed literal in config.py (never computed at import time): run_parallel_sweep
fans the sweep out to subprocesses that all have to resolve to the same result folder.

Usage (from src/):
    python experiment/new_run.py                    # print the next id only
    python experiment/new_run.py --apply            # also patch config.py and create the folder
    python experiment/new_run.py --date 20260812    # allocate for a specific date
"""
import os
import re
import sys
import argparse
import datetime

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path

import config as cfg

CONFIG_PATH = os.path.join(SRC, "config.py")
RUN_ID_PATTERN = re.compile(r'^RUN_ID\s*=\s*["\'][^"\']*["\']', re.MULTILINE)


def main():
    parser = argparse.ArgumentParser(description='Allocate the next results/<yyyymmdd-n> folder')
    parser.add_argument('--date', default=None,
                        help='date part of the run id (yyyymmdd, default: today)')
    parser.add_argument('--apply', action='store_true',
                        help='patch RUN_ID in config.py and create the run folder')
    args = parser.parse_args()

    date = args.date or datetime.date.today().strftime('%Y%m%d')
    run_id = find_next_run_id(date)
    run_path = os.path.join(cfg.RESULT_ROOT_PATH, run_id)
    print(f"next run id: {run_id}\n  -> {run_path}")

    if not args.apply:
        print("(dry run; pass --apply to patch config.py and create the folder)")
        return
    os.makedirs(run_path, exist_ok=True)
    apply_run_id(run_id)
    print(f"config.py RUN_ID updated to '{run_id}' and folder created")


def find_next_run_id(date):
    """Lowest unused <date>-n under the results root, scanning the folders already there."""
    prefix = f"{date}-"
    existing = os.listdir(cfg.RESULT_ROOT_PATH) if os.path.isdir(cfg.RESULT_ROOT_PATH) else []
    used = {int(name[len(prefix):]) for name in existing
            if name.startswith(prefix) and name[len(prefix):].isdigit()}
    seq = 1
    while seq in used:
        seq += 1
    return f"{date}-{seq}"


def apply_run_id(run_id):
    """Rewrite the RUN_ID assignment in config.py, keeping the rest of the file untouched."""
    with open(CONFIG_PATH, encoding='utf-8') as f:
        source = f.read()
    patched, count = RUN_ID_PATTERN.subn(f'RUN_ID = "{run_id}"', source)
    if count != 1:
        raise RuntimeError(f"expected exactly one RUN_ID assignment in {CONFIG_PATH}, found {count}")
    with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
        f.write(patched)


if __name__ == "__main__":
    main()
