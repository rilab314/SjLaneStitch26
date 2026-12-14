"""
Per-class diagnosis behind Table VII: why the region gap and the resolution drop happen (table7_causes)

Table VII reports one macro F1 per subset, which says how far a condition falls but not why. This
script re-aggregates the same stored per-image counts one class at a time and separates the two
ways a ground-truth lane can be lost:

    near miss   a prediction overlaps the lane, but their IoU stays under the 0.5 threshold
                -- the marking was found and put in the wrong place or given the wrong shape
    unmatched   no prediction overlaps the lane at all -- the marking was never segmented

`matched_iou` is the third piece: it is the mean IoU of the pairs that did match, so it says
whether the lanes that survive are still traced as accurately as in the reference condition.

Nothing is re-run. The counts come from the same condition folders Table VII reads, so every
number here is consistent with that table by construction.

Output: RESULT_PATH/stats/table7_causes_<split>.csv
    condition,class,n_gt,f1,precision,recall,matched_iou,near_miss,unmatched,chamfer_px

Usage (from src/):
    python experiment/table7_causes.py
    python experiment/table7_causes.py --split test
"""
import os
import sys
import argparse

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import per_image_metrics as pim
import table_common as tc

METHOD = "lanestitch"
SCALES = [("x2", 2), ("x3", 3), ("x4", 4)]


class CauseTable:
    """One row per (condition, class) with the two failure shares and the matched-pair quality."""

    def __init__(self, split: str, method: str = METHOD):
        self._split = split
        self._method = method

    def build(self) -> pd.DataFrame:
        counts = tc.condition_counts("methods", self._method, self._split)
        if counts is None:
            print(f"[table7_causes] methods/{self._method}/{self._split} not collected")
            return pd.DataFrame()
        geometry = tc.condition_geometry("methods", self._method, self._split)
        rows = self._condition_rows(f"{self._split} (all)", counts, geometry)
        rows += self._region_rows(counts, geometry)
        rows += self._resolution_rows()
        return pd.DataFrame(rows)

    def _region_rows(self, counts, geometry) -> list:
        cities = tc.load_cities(self._split)
        if not cities:
            return []
        counts = counts.assign(city=counts["image_id"].map(cities))
        geometry = geometry.assign(city=geometry["image_id"].map(cities))
        return [row for city in (cfg.CITY_EAST, cfg.CITY_WEST)
                for row in self._condition_rows(city, counts[counts["city"] == city],
                                                geometry[geometry["city"] == city])]

    def _resolution_rows(self) -> list:
        rows = []
        for key, factor in SCALES:
            counts = tc.condition_counts("gsd", key, self._split)
            if counts is None:
                continue
            label = f"{round(cfg.GSD_M_PER_PIXEL * factor, 3)} m/px"
            rows += self._condition_rows(label, counts, tc.condition_geometry("gsd", key, self._split))
        return rows

    def _condition_rows(self, label: str, counts, geometry) -> list:
        return [class_row(label, class_id, counts, geometry) for class_id in cfg.EVAL_CLASS_IDS]


def class_row(label: str, class_id: int, counts, geometry) -> dict:
    """Precision/recall/F1 of one class plus the split of its misses into the two causes."""
    summary = pim.class_summary(counts[counts["class_id"] == class_id].to_dict("records"))
    n_gt = summary["n_gt"]
    near = summary["near_miss_gt"]
    return {"condition": label, "class": cfg.ID2NAME[class_id], "n_gt": n_gt,
            "f1": tc.pct(summary["f1"]), "precision": tc.pct(summary["precision"]),
            "recall": tc.pct(summary["recall"]), "matched_iou": tc.pct(summary["matched_iou"]),
            "near_miss": tc.pct(near),
            "unmatched": tc.pct((n_gt - summary["tp"]) / n_gt - near if n_gt else 0.0),
            "chamfer_px": matched_chamfer(geometry, class_id)}


def matched_chamfer(geometry, class_id: int):
    """Mean Chamfer distance of the matched pairs of one class, in pixels."""
    if geometry is None:
        return tc.BLANK
    rows = geometry[geometry["class_id"] == class_id]
    pairs = rows["n_pair"].sum()
    return round(rows["chamfer_sum_px"].sum() / pairs, 3) if pairs else tc.BLANK


def main():
    parser = argparse.ArgumentParser(description="Table VII causes — per-class failure split")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    args = parser.parse_args()
    table = CauseTable(args.split).build()
    if table.empty:
        return
    out_path = os.path.join(cfg.RESULT_PATH, "stats", f"table7_causes_{args.split}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"[table7_causes] {len(table)} rows -> {out_path}")


if __name__ == "__main__":
    main()
