"""Table IV — per-class performance and diagnostics of the best model on the test split.

Merges what the first submission split across two tables (per-class performance, per-class
diagnostics): both had the same nine rows and were read together anyway (plan §7.9).

Columns: class_name | gt_count | pred_count | F1@0.5 | mIoU | near_miss_gt | merge_ratio | miou_match

precision/recall are dropped: the body text only ever calls them "balanced" for one class and
otherwise reasons from F1 (their harmonic mean) directly, so the two columns added width without
adding an analysis point.

Classes are ordered by descending F1@0.5 so the diagnostic columns can be read against the score.
The last row is the mean over the nine classes, which is the number the comparison table
and the abstract quote. Its count cells stay blank, because a sum does not belong in a mean row. Without it the reader has to average the column themselves to see where
the headline F1 comes from.

  near_miss_gt  GT instances touched by a prediction but never at IoU >= 0.5 — the share of
                misses that are geometric near-hits rather than absent detections
  merge_ratio   GT instances overlapped per prediction; above 1 means predictions span lanes
  miou_match    mean IoU of the matched pairs, i.e. how good the true positives are

Everything is read from the collected condition (per_image_counts.csv of
results/<RUN_ID>/methods/lanestitch/test/), so this table cannot drift from the F1 the comparison
table reports or from the counts the bootstrap resamples.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import per_image_metrics
import table_common as tc


class Table4Builder:
    """Per-class rows recomputed from the stored per-image counts of one condition."""

    def __init__(self, kind, key, split, save_name):
        self._kind = kind
        self._key = key
        self._split = split
        self._save_name = save_name

    def build(self):
        frame = tc.condition_counts(self._kind, self._key, self._split)
        if frame is None:
            print(f"[table_4] {self._kind}/{self._key}/{self._split} not collected -> nothing to write")
            return
        rows = [self._row(class_id, frame) for class_id in cfg.EVAL_CLASS_IDS]
        rows.sort(key=lambda r: r[cfg.F1_PRIMARY], reverse=True)  # best class first
        rows.append(self._macro_row(frame))
        tc.save_csv(pd.DataFrame(rows), self._save_name)

    def _row(self, class_id, frame):
        of_class = frame[frame["class_id"] == class_id].to_dict("records")
        summary = per_image_metrics.class_summary(of_class)
        return {"class_name": cfg.ID2NAME.get(class_id, str(class_id)),
                "gt_count": summary["n_gt"], "pred_count": summary["n_pred"],
                cfg.F1_PRIMARY: tc.pct(summary["f1"]), "mIoU": tc.pct(summary["iou"]),
                "near_miss_gt": tc.pct(summary["near_miss_gt"]),
                "merge_ratio": round(summary["merge_ratio"], 3),
                "miou_match": tc.pct(summary["matched_iou"])}


    def _macro_row(self, frame):
        """Mean over the evaluated classes — the same aggregate every other table quotes.

        Taken from `summarize`, not re-averaged here, so Table IV's last row and Table II's
        LaneStitch row cannot disagree. The count columns are left blank."""
        summary = per_image_metrics.summarize(frame.to_dict("records"))
        macro = summary["macro"]
        return {"class_name": "mean",
                "gt_count": tc.BLANK, "pred_count": tc.BLANK,
                cfg.F1_PRIMARY: tc.pct(macro["f1"]), "mIoU": tc.pct(macro["iou"]),
                "near_miss_gt": tc.pct(macro["near_miss_gt"]),
                "merge_ratio": round(macro["merge_ratio"], 3),
                "miou_match": tc.pct(macro["matched_iou"])}


def main():
    Table4Builder("methods", "lanestitch", "test", "table_4.csv").build()


if __name__ == "__main__":
    main()
