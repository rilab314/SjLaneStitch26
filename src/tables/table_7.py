"""Table VII — robustness across region and resolution (test split).

Upper block answers "does the geographical distribution matter" (R2-4) by re-aggregating the
same test predictions per city — no inference is re-run. Lower block answers "what is the minimum
GSD" (R2-5) from the downsample-restore conditions of S5.

Columns: Factor | Subset | Images | GSD (m/px) | F1@0.5 | mIoU | Chamfer (m)

No relative-F1 column: the body text says in words how much of the reference score survives
(author decision 2026-09-16), and a dedicated decision row would just repeat the Reference row.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import per_image_metrics
import table_common as tc

# gsd condition key -> (downsample factor, label)
SCALES = [("x1", 1), ("x2", 2), ("x3", 3), ("x4", 4)]


class Table7Builder:
    """Region rows by re-aggregation, resolution rows from the collected gsd conditions."""

    def __init__(self, split, save_name, method="lanestitch"):
        self._split = split
        self._save_name = save_name
        self._method = method

    def build(self):
        counts = tc.condition_counts("methods", self._method, self._split)
        if counts is None:
            print(f"[table_7] methods/{self._method}/{self._split} not collected -> nothing to write")
            return
        geometry = tc.condition_geometry("methods", self._method, self._split)
        reference = self._row("Reference", f"{self._split} (all)", counts, cfg.GSD_M_PER_PIXEL,
                              geometry=geometry)
        rows = ([reference] + self._region_rows(counts, geometry, reference)
                + self._resolution_rows(reference))
        tc.save_csv(pd.DataFrame(rows), self._save_name)

    def _region_rows(self, counts, geometry, reference):
        """Both blocks are re-aggregations of the same test run, so the geometry splits the same way.

        The city column is joined onto the per-image geometry as well: without it the region rows
        would carry a blank Chamfer while the resolution rows below carry a value, and a reader
        cannot tell whether the number is missing or the quantity is undefined there."""
        cities = tc.load_cities(self._split)
        if not cities:
            return []
        counts = counts.assign(city=counts["image_id"].map(cities))
        if geometry is not None:
            geometry = geometry.assign(city=geometry["image_id"].map(cities))
        return [self._row("Region", city, counts[counts["city"] == city], cfg.GSD_M_PER_PIXEL,
                          reference=reference,
                          geometry=None if geometry is None else geometry[geometry["city"] == city])
                for city in (cfg.CITY_EAST, cfg.CITY_WEST)]

    def _resolution_rows(self, reference):
        rows = []
        for key, factor in SCALES[1:]:
            counts = tc.condition_counts("gsd", key, self._split)
            if counts is None:
                continue
            rows.append(self._row("Resolution", f"x1/{factor} downsample", counts,
                                  cfg.GSD_M_PER_PIXEL * factor, reference=reference,
                                  geometry=tc.condition_geometry("gsd", key, self._split)))
        return rows

    def _row(self, factor, subset, counts, gsd, reference=None, geometry=None):
        summary = summarize_counts(counts)
        chamfer = tc.geometry_aggregate(geometry).get("chamfer_m") if geometry is not None else None
        return {"Factor": factor, "Subset": subset,
                "Images": int(counts["image_id"].nunique()),
                "GSD (m/px)": round(gsd, 4),
                cfg.F1_PRIMARY: tc.pct(summary["f1"]),
                "mIoU": tc.pct(summary["iou"]),
                "Chamfer (m)": round(chamfer, 3) if chamfer is not None else tc.BLANK}


def summarize_counts(counts):
    """Macro F1 and mIoU over the evaluated classes of a per-image count subset."""
    per_class = [per_image_metrics.class_summary(
        counts[counts["class_id"] == class_id].to_dict("records"))
        for class_id in cfg.EVAL_CLASS_IDS]
    return {"f1": sum(c["f1"] for c in per_class) / len(per_class),
            "iou": sum(c["iou"] for c in per_class) / len(per_class)}


def reference_f1(reference):
    return reference[cfg.F1_PRIMARY] / 100 if reference[cfg.F1_PRIMARY] else 1.0


def main():
    Table7Builder("test", "table_7.csv").build()


if __name__ == "__main__":
    main()
