import os
import sys
import json

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as maskUtils

import config as cfg

def find_best_pred_json_path(csv_path):
    """
    Reads the given csv_path (e.g. total_performance.csv or table_1.csv)
    and returns the model_name, merge_count, and pred_json_path of the row with the highest F1.
    """
    if not os.path.exists(csv_path):
        fallback_path = os.path.join(cfg.RESULT_PATH, 'coco_pred_val_origin.json')
        print(f"Warning: {csv_path} not found. Fallback to {fallback_path}")
        return None, None, fallback_path

    df = pd.read_csv(csv_path)
    # Prefer the split-suffixed F1 column (F1@0.5(val)); legacy suffix-less/AP CSVs still resolve.
    from stitch_config import select_best_row, param_dir_name
    metric = cfg.primary_metric_col(df.columns)
    best_row = select_best_row(df, metric)
    model_name = best_row['model_name']
    merge_count = int(best_row['merge_count'])
    t = int(best_row['thicknesses'])
    s = int(best_row['sample_strides'])
    e = int(best_row['extend_lens'])
    tp = int(best_row['turn_penalties'])
    cext = best_row.get('class_extends', '')
    cext = '' if cext != cext else str(cext)   # NaN -> no per-class override

    print(f"Best target: model={model_name}, merge_count={merge_count}, {metric}={best_row[metric]:.6f}")

    model_dir = cfg.MODEL_PREFIX + model_name
    param_dir = param_dir_name(t, s, e, tp, cext)
    filename = "origin" if merge_count == 0 else f"merge{merge_count}"
    pred_json_path = os.path.join(cfg.RESULT_PATH, model_dir, param_dir, f"coco_pred_val_{filename}.json")

    return model_name, merge_count, pred_json_path


def find_model_path(model_name):
    """Return the model directory path where the segmentation predictions for the given model name are stored."""
    model_dir = cfg.MODEL_PREFIX + model_name
    model_type = "Internimage" if "internimage" in model_name.lower() else "mask2former"
    return os.path.join(cfg.DATA_ROOT, model_type, model_dir)


def find_model_paths(data_root):
    """Collect directories that contain a model prediction folder (pred_val) as model paths."""
    val_pred = cfg.pred_dirname('validation')
    model_paths = [root for root, dirs, _ in os.walk(data_root) if val_pred in dirs]
    print(f"Found {len(model_paths)} models:")
    for m in model_paths:
        print(f" - {os.path.basename(m)}")
    return model_paths


def load_json(path):
    """Load JSON file and return data."""
    if not os.path.exists(path):
        print(f"Warning: File not found - {path}")
        return []
    with open(path, 'r') as f:
        return json.load(f)


def group_annotations_by_image(annotations):
    """Group list of annotations into a dictionary keyed by image_id."""
    mapping = {}
    for ann in annotations:
        img_id = ann['image_id']
        mapping.setdefault(img_id, []).append(ann)
    return mapping


def render_polyline(points: np.ndarray, shape, thickness: int) -> np.ndarray:
    """Rasterize a polyline band on an empty canvas (empty when the geometry misses the tile)."""
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    polyline = np.rint(points).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(mask, [polyline], isClosed=False, color=1, thickness=thickness)
    return mask


def polyline_rle(points: np.ndarray, shape, thickness: int) -> dict:
    """RLE of the polyline band, the instance encoding both the GT and every method use.

    Returns None when nothing is drawn, so callers can drop the instance."""
    mask = render_polyline(points, shape, thickness)
    if mask.sum() == 0:
        return None
    rle = maskUtils.encode(np.asfortranarray(mask))
    if isinstance(rle['counts'], bytes):
        rle['counts'] = rle['counts'].decode('utf-8')
    return rle

def thin_mask(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a binary mask, with a zero border added first.

    cv2.ximgproc.thinning never removes pixels of the outermost row/column, so a mask cropped
    tight to its bounding box comes back **unthinned** — a 5 px wide bar cropped to 5 px stays
    5 px wide. Padding by one pixel gives every foreground pixel a full neighbourhood and makes
    the result independent of where the crop was taken."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    thin = cv2.ximgproc.thinning(padded * 255, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    return (thin[1:-1, 1:-1] > 0).astype(np.uint8)
