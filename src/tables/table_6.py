"""Table VI — cumulative effect of each post-processing stage (test split).

Every row adds one stage to the row above it, in the order the pipeline runs them. That order is
the only one the stages are defined in: refinement cleans the first pass and the residual pass
together, and merging separates a broken lane from two side-by-side markings only because
refinement has already trimmed the stretches where one line repeats another. A stage switched on
over plain vectorization alone therefore runs without the clean-up it was designed against, so the
chain is what the paper reports. Smoothing is the last row, so every row above it runs with the
final smoothing switched off (the *_nosmooth combos of experiment/run_ablation.py, written into
ablation/<combo>/test/):

    base_nosmooth      plain vectorization, nothing else
    res_nosmooth       + residual re-extraction
    res_ref_nosmooth   + refinement (overlap trimming)
    full_nosmooth      + merging (one pass)
    full               + smoothing   (the reported method)

A second merging pass (full_m2) is not a row of this table: Table II already reports it
(author decision 2026-09-21).

Columns: Stage | Instances | F1@0.5 | dF1 | mIoU, where dF1 is the gain over the row above.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc

# The cumulative chain, in pipeline order. "+" is literal here: each row keeps everything above it.
COMBO_LABEL = [("base_nosmooth", "Vectorization only"), ("res_nosmooth", "+ residual re-extraction"),
               ("res_ref_nosmooth", "+ refinement"), ("full_nosmooth", "+ merging"),
               ("full", "+ smoothing")]


class Table6Builder:
    """One row per cumulative stage, each scored against the row above it."""

    def __init__(self, split, save_name):
        self._split = split
        self._save_name = save_name

    def build(self):
        rows = []
        previous = None
        for combo, label in COMBO_LABEL:
            summary = tc.condition_summary("ablation", combo, self._split)
            if summary is None:
                print(f"[table_6] ablation/{combo}/{self._split} is missing -> row skipped")
                continue
            rows.append(self._row(label, summary, previous))
            previous = summary["macro"]["f1"]
        if not rows:
            print("[table_6] no ablation conditions collected -> nothing to write")
            return
        tc.save_csv(pd.DataFrame(rows), self._save_name)

    def _row(self, label, summary, previous):
        macro = summary["macro"]
        return {"Stage": label,
                "Instances": summary["totals"]["n_pred"],
                cfg.F1_PRIMARY: tc.pct(macro["f1"]),
                "dF1": tc.BLANK if previous is None else tc.pct(macro["f1"] - previous),
                "mIoU": tc.pct(macro["iou"])}


def main():
    Table6Builder("test", "table_6.csv").build()


if __name__ == "__main__":
    main()
