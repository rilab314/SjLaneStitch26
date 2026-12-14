"""Table II — baseline comparison on the test split (the revision's central table).

Rows: the conventional baseline, ours at one merging pass, and ours at two, all from the same
masks. Vectorization alone scores within a point of the baseline and is reported in Table VI.
The last row comes from the ablation family (ablation/full_m2), the first two from methods/.

A third merging pass is not run: one to two passes moves F1 by 0.06, so a third cannot change
what the row says.

Columns: Method | Instances | F1@0.5 | mIoU | Chamfer (px) | Break (%) | F-merge (%)

The confidence interval and p-value of the baseline comparison are not columns here: with one
comparison to report they read better as a sentence in Section V-A than as two columns repeated
down four rows, and the table stays a table of performance numbers. bootstrap_compare.py still
writes them to stats/bootstrap_<split>.csv, which is where that sentence takes them from.

Fragmentation is not reported: the break rate measures the same over-segmentation on the same
coverage rule, so the two columns said one thing twice (Section IV-C reports the topology pair).

Everything on one row: the F1 advantage and the continuity advantage are read together, and the
Chamfer column is given in pixels only; the metre value appears once in Section VI (author decision 2026-09-16).

Sources, all written by earlier steps and never recomputed here:
  results/<RUN_ID>/<kind>/<key>/test/summary.json        F1, mIoU, instance counts
  results/<RUN_ID>/<kind>/<key>/test/per_image_geom.csv  Chamfer and topology counts
  results/<RUN_ID>/stats/bootstrap_test.csv              dF1 confidence interval and p-value
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc

# (kind, key, label) — the ladder the table reads as: the conventional post-processing, ours,
# and ours run twice. Vectorization alone sits in Table 6. The last row comes from the ablation
# family, so it is addressed by kind as well as key.
ROWS = [("methods", "b2_skeldp", "Baseline (skeleton + Douglas-Peucker)"),
        ("methods", "lanestitch", "LaneStitch, one merging pass"),
        ("ablation", "full_m2", "LaneStitch, two merging passes")]


class Table2Builder:
    """Assemble the method comparison from the per-condition files of one split."""

    def __init__(self, split, save_name):
        self._split = split
        self._save_name = save_name

    def build(self):
        rows = [self._row(kind, key, label) for kind, key, label in ROWS]
        rows = [row for row in rows if row is not None]
        if not rows:
            print("[table_2] no collected conditions found -> nothing to write")
            return
        tc.save_csv(pd.DataFrame(rows), self._save_name)

    def _row(self, kind, key, label):
        summary = tc.condition_summary(kind, key, self._split)
        if summary is None:
            return None
        geometry = tc.geometry_aggregate(tc.condition_geometry(kind, key, self._split))
        macro = summary["macro"]
        return {"Method": label,
                "Instances": summary["totals"]["n_pred"],
                cfg.F1_PRIMARY: tc.pct(macro["f1"]),
                "mIoU": tc.pct(macro["iou"]),
                "Chamfer (px)": round(geometry.get("chamfer_px", 0.0), 2),
                "Break (%)": tc.pct(_ratio(geometry.get("break_cnt"), geometry.get("frag_den"))),
                "F-merge (%)": tc.pct(_ratio(geometry.get("fmerge_cnt"),
                                             summary["totals"]["n_pred"]))}


def _ratio(numerator, denominator):
    return float(numerator) / denominator if numerator is not None and denominator else 0.0


def main():
    Table2Builder("test", "table_2.csv").build()


if __name__ == "__main__":
    main()
