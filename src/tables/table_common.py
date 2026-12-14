"""Shared helpers for the paper tables: condition folders, best-combo lookup, prediction JSON
paths, model display names, output formatting.

Tables I-VIII of the revision are numbered by first citation in the manuscript, and the script
names follow that numbering (plan §7.9): table_1 parameter spec, table_2 model selection,
table_3 tracing parameters, table_4 baseline comparison, table_5 stage-wise improvement,
table_6 per-class performance and diagnostics, table_7 robustness, table_8 GT versions.

The revision tables read the per-condition files written by experiment/collect_condition.py
(results/<RUN_ID>/<kind>/<key>/<split>/) rather than re-deriving metrics from the prediction
JSONs, so every table, the bootstrap and the figures quote numbers from the same source."""
import os
import json

import pandas as pd

import config as cfg
from stitch_config import param_dir_name as _param_dir_name, parse_class_extends, select_best_row

# Operating point for the main tables: merge×1 (merge×2 is shown separately only in the Table 4 stage-wise table).
MERGE_COUNT = 1

# Internal model name in the CSV -> paper display name.
MODEL_DISPLAY = {
    "mask2former_large": "Mask2Former (Swin-L)",
    "mask2former_small": "Mask2Former (Swin-S)",
    "internimage_large": "InternImage-L",
}
# Row order of models in the table output.
MODEL_ORDER = ["mask2former_large", "mask2former_small", "internimage_large"]

BLANK = "–"  # en dash, blank-cell marker


def total_csv_path():
    return os.path.join(cfg.RESULT_PATH, "total_performance.csv")


def tables_dir():
    return os.path.join(cfg.RESULT_PATH, "Tables")


def with_val_aliases(df):
    """Add suffix-less aliases for the (val) metric columns of total_performance/eval.
    A backward-compatibility shim so existing table scripts can read validation values directly via df['F1@0.5'], etc.
    (Test columns are accessed directly via df['F1@0.5(test)'].)"""
    for m in ("instances", *cfg.F1_METRICS, "mIoU"):
        v = cfg.mcol(m, "validation")
        if v in df.columns and m not in df.columns:
            df[m] = df[v]
    return with_class_extends(df)


def load_total_performance():
    """Read total_performance.csv and return a DataFrame with (val) aliases attached."""
    return with_val_aliases(pd.read_csv(total_csv_path()))


def best_combo(df):
    """Return the model and hyperparameters (dict) of the row with the highest F1(val),
    one extension length for every class (stitch_config.select_best_row)."""
    best = select_best_row(df)
    return {
        "model_name": str(best["model_name"]),
        "thicknesses": int(best["thicknesses"]),
        "sample_strides": int(best["sample_strides"]),
        "extend_lens": int(best["extend_lens"]),
        "turn_penalties": int(best["turn_penalties"]),
        "class_extends": class_extends_of(best),
    }


def class_extends_of(row) -> str:
    """The per-class extension spec of a total_performance row ('' when none or absent)."""
    value = row.get("class_extends", "") if hasattr(row, "get") else ""
    return "" if value is None or value != value else str(value)


def with_class_extends(df):
    """total_performance with the class_extends column present and NaN-free."""
    if "class_extends" not in df.columns:
        df["class_extends"] = ""
    df["class_extends"] = df["class_extends"].fillna("").astype(str)
    return df


def param_dir_name(combo):
    return _param_dir_name(combo['thicknesses'], combo['sample_strides'], combo['extend_lens'],
                           combo['turn_penalties'], combo.get('class_extends', ''))


def pred_json_path(combo, merge_count, split="validation"):
    """Prediction JSON path for the best combo and merge stage (validation by default)."""
    model_dir = cfg.MODEL_PREFIX + combo["model_name"]
    name = "origin" if merge_count == 0 else f"merge{merge_count}"
    return os.path.join(cfg.RESULT_PATH, model_dir, param_dir_name(combo),
                        f"coco_pred_{cfg.split_label(split)}_{name}.json")


def pct(value):
    """Ratio (0-1) -> percentage rounded to two decimal places."""
    return round(float(value) * 100, 2)


def save_csv(df, name):
    out_dir = tables_dir()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"saved: {path}")
    print(df.to_string(index=False))
    return path

# ── revision conditions (methods / ablation / gsd / gt) ────────────────────────────────────── #
METHOD_DISPLAY = {
    "b2_skeldp": "Baseline",
    "lanestitch": "LaneStitch (ours)",
}
METHOD_ORDER = ["b2_skeldp", "lanestitch"]


def condition_summary(kind, key, split):
    """summary.json of one condition folder (None when it has not been collected yet)."""
    path = os.path.join(cfg.result_dir(kind, key, split), "summary.json")
    if not os.path.exists(path):
        print(f"[table] missing {path}")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def condition_counts(kind, key, split):
    """per_image_counts.csv of one condition folder as a DataFrame (None when absent)."""
    return _condition_csv(kind, key, split, "per_image_counts.csv")


def condition_geometry(kind, key, split):
    """per_image_geom.csv of one condition folder as a DataFrame (None when absent)."""
    return _condition_csv(kind, key, split, "per_image_geom.csv")


def _condition_csv(kind, key, split, name):
    path = os.path.join(cfg.result_dir(kind, key, split), name)
    if not os.path.exists(path):
        print(f"[table] missing {path}")
        return None
    return pd.read_csv(path)


def load_cities(split):
    """{image_id: city} of one split, from the shared image metadata table.

    The one place the city label is read, so the per-class table, the robustness table and the
    region bootstrap all split the test images the same way."""
    path = os.path.join(cfg.META_PATH, "image_meta.csv")
    if not os.path.exists(path):
        print(f"[table] {path} not found -> region rows skipped")
        return {}
    frame = pd.read_csv(path)
    frame = frame[frame["split"] == split]
    return dict(zip(frame["image_id"].astype(str), frame["city"]))


def geometry_aggregate(frame):
    """Split-level Chamfer, fragmentation, break and f-merge from the stored sums."""
    if frame is None or frame.empty:
        return {}
    pairs = int(frame["n_pair"].sum())
    frag_den = int(frame["frag_den"].sum())
    chamfer_px = float(frame["chamfer_sum_px"].sum()) / pairs if pairs else 0.0
    near_pairs = int(frame["n_near_pair"].sum()) if "n_near_pair" in frame.columns else 0
    near_px = (float(frame["near_chamfer_sum_px"].sum()) / near_pairs) if near_pairs else 0.0
    return {"chamfer_px": chamfer_px, "chamfer_m": cfg.px_to_m(chamfer_px), "n_pair": pairs,
            "near_chamfer_px": near_px, "near_chamfer_m": cfg.px_to_m(near_px),
            "n_near_pair": near_pairs,
            "fragmentation": float(frame["frag_sum"].sum()) / frag_den if frag_den else 0.0,
            "frag_den": frag_den, "break_cnt": int(frame["break_cnt"].sum()),
            "fmerge_cnt": int(frame["fmerge_cnt"].sum())}
