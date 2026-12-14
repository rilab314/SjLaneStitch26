"""Table VIII — does the annotation consolidation manufacture the result? (test split)

Rows: the original SEED annotation (v1.0, one lane split across several polylines) and the
consolidated one (v1.2, one polyline per lane).
Columns: GT version | Instances | Mean length (m) | F1@0.5 Baseline | F1@0.5 LaneStitch
(The median number of original polylines per consolidated instance is still computed in
_consolidation_stats for the text, but the column was dropped from the table on 2026-09-11: it is 1
by definition on the original row, so it carried one number.)

The left columns show what consolidation did — fewer, longer instances. The right columns show
that scoring the *same* predictions against the original annotation keeps the ranking and the gap
between the two methods, which is the answer to the circularity objection (R3-1b): the
consolidation changed the reference, not the conclusion.

Absolute values necessarily drop on the original GT because it holds about twice as many
instances, so recall is structurally lower. The caption must say so — otherwise the table reads
as "performance got worse".

Sources: gt/<version>/<method>/<split>/summary.json and
gt/<version>/<split>/consolidation_stats.csv (S6, dataprep/check_double_lines.py).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc

CONSOLIDATED = "v1_2_consolidated"
VERSIONS = [("v1_0_original", "Original annotation (v1.0)"),
            (CONSOLIDATED, "Consolidated annotation (v1.2)")]


class Table8Builder:
    """One row per GT version, with the three methods re-scored against it."""

    def __init__(self, split, save_name):
        self._split = split
        self._save_name = save_name

    def build(self):
        rows = [row for row in (self._row(key, label) for key, label in VERSIONS) if row]
        if not rows:
            print("[table_8] no GT-version conditions collected -> nothing to write")
            return
        tc.save_csv(pd.DataFrame(rows), self._save_name)

    def _row(self, version, label):
        stats = self._consolidation_stats(version)
        row = {"GT version": label,
               "Instances": stats.get("n_inst", tc.BLANK),
               "Mean length (m)": stats.get("mean_len_m", tc.BLANK)}
        found = False
        for method in tc.METHOD_ORDER:
            # The consolidated GT is the one every other table uses, so its scores are the
            # methods/ conditions themselves — re-scoring them against the same GT would be
            # the same computation under a second name.
            summary = (tc.condition_summary("methods", method, self._split)
                       if version == CONSOLIDATED
                       else tc.condition_summary("gt", os.path.join(version, method), self._split))
            column = f"{cfg.F1_PRIMARY} {tc.METHOD_DISPLAY.get(method, method).split(':')[0]}"
            row[column] = tc.pct(summary["macro"]["f1"]) if summary else tc.BLANK
            found = found or summary is not None
        return row if found or stats else None

    def _consolidation_stats(self, version):
        """Aggregate row of gt/<version>/consolidation_stats.csv (empty when absent)."""
        path = os.path.join(cfg.RESULT_PATH, "gt", version, self._split,
                            "consolidation_stats.csv")
        if not os.path.exists(path):
            print(f"[table_8] {path} not found -> left columns stay blank")
            return {}
        frame = pd.read_csv(path)
        instances = int(frame["n_inst"].sum())
        weighted = (frame["mean_len_m"] * frame["n_inst"]).sum() / instances if instances else 0.0
        return {"n_inst": instances, "mean_len_m": round(float(weighted), 2),
                "median_pieces": round(float(frame["median_pieces"].median()), 2)
                if "median_pieces" in frame.columns else tc.BLANK}


def main():
    Table8Builder("test", "table_8.csv").build()


if __name__ == "__main__":
    main()
