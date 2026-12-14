"""Table V — tracing parameter ablation.

Columns: Stride (px) | Extension (px) | Turn penalty | Instances | F1@0.5 | mIoU
Best model, merge×1, thickness=3 fixed. Full 2×2×2 grid of two values per parameter (GRID),
eight rows. The wider sweep (extension 30 px, turn penalty 3) is not reported: extension 30 only
repeats the trend of 20, and penalty 3 ties with 5 (author decision 2026-09-21). Sweep rows that
override the extension of one class (`class_extends`) are left out: the paper uses one extension
length for every class (author decision 2026-09-16).
Source: total_performance.csv.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc

PARAMS = ["sample_strides", "extend_lens", "turn_penalties"]
# Column names as they appear in the manuscript (plain words, not code variable names).
RENAME = {"sample_strides": "Stride (px)", "extend_lens": "Extension (px)",
          "turn_penalties": "Turn penalty", "instances": "Instances"}
OUT_ORDER = ["sample_strides", "extend_lens", "turn_penalties"]
# Values reported per parameter (full grid over these = 8 rows).
GRID = {"sample_strides": (5, 10), "extend_lens": (10, 20), "turn_penalties": (0, 5)}


class Table5Builder:
    """Summarize performance per stride/extend/turn combination for the best model, merge×1."""

    def __init__(self, total_csv_path, save_name):
        self.df = tc.with_val_aliases(pd.read_csv(total_csv_path))
        self.save_name = save_name

    def build(self):
        combo = tc.best_combo(self.df)
        mask = ((self.df["model_name"] == combo["model_name"]) &
                (self.df["merge_count"] == tc.MERGE_COUNT) &
                (self.df["instances"] > 0) &
                (self.df["class_extends"].fillna("") == ""))   # no per-class extension override
        for param, values in GRID.items():
            mask &= self.df[param].isin(values)
        sub = self.df[mask].copy()
        expected = 1
        for values in GRID.values():
            expected *= len(values)
        if len(sub) != expected:
            raise RuntimeError(f"expected {expected} grid rows, found {len(sub)}")
        missing = [p for p in PARAMS if combo[p] not in GRID[p]]
        if missing:
            raise RuntimeError(f"best combo value not in GRID for {missing}")
        sub = sub.sort_values(OUT_ORDER).reset_index(drop=True)
        result = sub[OUT_ORDER + ["instances", cfg.F1_PRIMARY, "mIoU"]].copy()
        result[OUT_ORDER + ["instances"]] = result[OUT_ORDER + ["instances"]].astype(int)
        result[cfg.F1_PRIMARY] = result[cfg.F1_PRIMARY].map(tc.pct)
        result["mIoU"] = result["mIoU"].map(tc.pct)
        result = result.rename(columns=RENAME)
        print(f"fixed: model={combo['model_name']}, merge×{tc.MERGE_COUNT}, thickness=3")
        tc.save_csv(result, self.save_name)


def main():
    Table5Builder(tc.total_csv_path(), "table_5.csv").build()


if __name__ == "__main__":
    main()
