"""Table III — segmentation model selection (segmentation vs merge×1), val/test side by side.

Columns: Model | Params(M) | Instances | F1@0.5(val) | F1@0.5(test) | mIoU(seg.) | mIoU(val) | mIoU(test)
One row per model. mIoU(seg.) is the segmentation model alone on the validation split; every other
column is the merge×1 result, and Instances is the validation prediction count.
Source: total_performance.csv (best params fixed, val/test columns) + num_params.csv.
If the test columns do not exist yet (i.e. only validation was run), those values are shown as blank.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import table_common as tc


class Table3Builder:
    """Summarize segmentation mIoU and merge×1 performance for the 3 models, val/test side by side."""

    def __init__(self, total_csv_path, num_params_path, save_name):
        self.df = tc.with_val_aliases(pd.read_csv(total_csv_path))
        self.params_map = pd.read_csv(num_params_path).set_index("model")["total_params_M"]
        self.save_name = save_name

    def build(self):
        combo = tc.best_combo(self.df)
        at_best = self._filter_best_params(combo)
        rows = []
        for model in tc.MODEL_ORDER:
            sub = at_best[at_best["model_name"] == model]
            if sub.empty:
                continue
            rows.append(self._model_row(model, sub))
        tc.save_csv(pd.DataFrame(rows), self.save_name)

    def _filter_best_params(self, combo):
        mask = ((self.df["thicknesses"] == combo["thicknesses"]) &
                (self.df["sample_strides"] == combo["sample_strides"]) &
                (self.df["extend_lens"] == combo["extend_lens"]) &
                (self.df["turn_penalties"] == combo["turn_penalties"]) &
                (self.df["class_extends"] == combo["class_extends"]))
        return self.df[mask]

    def _model_row(self, model, sub):
        # segmentation-only mIoU (validation) sits before the merge×1 mIoU columns
        seg = sub[sub["merge_count"].isna()].iloc[0]
        m1 = sub[sub["merge_count"] == tc.MERGE_COUNT].iloc[0]
        row = {"Model": tc.MODEL_DISPLAY.get(model, model),
               "Params(M)": self.params_map.get(model),
               "Instances": _int_or_blank(m1.get(cfg.mcol("instances", "validation")))}
        for sp in cfg.EVAL_SPLITS:
            row[cfg.mcol(cfg.F1_PRIMARY, sp)] = _pct_or_blank(m1.get(cfg.mcol(cfg.F1_PRIMARY, sp)))
        row["mIoU(seg.)"] = _pct_or_blank(seg.get(cfg.mcol("mIoU", "validation")))
        for sp in cfg.EVAL_SPLITS:
            row[cfg.mcol("mIoU", sp)] = _pct_or_blank(m1.get(cfg.mcol("mIoU", sp)))
        return row


def _pct_or_blank(value):
    return tc.BLANK if value is None or pd.isna(value) else tc.pct(value)


def _int_or_blank(value):
    return tc.BLANK if value is None or pd.isna(value) else int(value)


def main():
    Table3Builder(tc.total_csv_path(),
                  os.path.join(cfg.RESULT_PATH, "num_params.csv"),
                  "table_3.csv").build()


if __name__ == "__main__":
    main()
