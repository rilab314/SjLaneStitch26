import os

DATA_ROOT = "/path/to/2026_LaneStitch_deploy_v2"

# ────────────────────────────────────────────────────────────────────── #
# Datasets (the single authoritative GT for every downstream script).
#   ade20k/ : ADE20K semantic-segmentation format
#       images/{training,validation,test}/*.png            satellite images
#       annotations/{training,validation,test}/*.png       index labels (mIoU GT, pixel = class_id + 1)
#       color_annotations/{training,validation,test}/*.png color visualization labels
#   coco/   : COCO instance-segmentation format
#       annotations/instances_{train,validation,test}2017.json  lane instance GT (object F1)
# ────────────────────────────────────────────────────────────────────── #
DATASET_PATH = DATA_ROOT + "/ade20k"   # ADE20K semantic-seg dataset
COCO_PATH = DATA_ROOT + "/coco"        # COCO instance-seg dataset
META_PATH = DATA_ROOT + "/meta"        # per-image metadata shared by every run (image_meta.csv)

# ────────────────────────────────────────────────────────────────────── #
# Tile geometry. Every pixel->metre statement rests on these numbers. Each SEED label carries its
# own tile footprint (MetaData.image_x1y1x2y2, EPSG:4326); measured over all 12,828 tiles it is
# 195.80 x 195.89 m on a 768 px canvas, i.e. a ground sampling distance of 0.2550 m/px.
# The metres-per-degree values are the WGS84 series evaluated at the dataset's mean latitude.
# ────────────────────────────────────────────────────────────────────── #
TILE_SIZE_PX = 768              # side of a SEED tile in pixels
METERS_PER_DEG_LAT = 110987.0   # metres per degree of latitude at 37.5 N
METERS_PER_DEG_LON = 88425.5    # metres per degree of longitude at 37.5 N
GSD_M_PER_PIXEL = 0.2550        # ground sampling distance (metres per pixel)


def px_to_m(pixels):
    """Pixel distance -> ground distance in metres."""
    return pixels * GSD_M_PER_PIXEL


# Longitude separating the two cities of SEED-MAP, used for the region breakdown of the test split.
CITY_BOUNDARY_LON = 126.815
CITY_WEST = 'Incheon'
CITY_EAST = 'Seoul'

# ────────────────────────────────────────────────────────────────────── #
# Outputs (prediction JSON, CSV, Figure, Table). Every run lives under DATA_ROOT/results/ in a
# folder named after the date the experiment started plus that day's sequence number: yyyymmdd-n.
# Only RUN_ID changes between runs; `python experiment/new_run.py --apply` allocates the next one.
# Keep RUN_ID a fixed literal — run_parallel_sweep.py fans out subprocesses that must all resolve
# to the same folder, so it must never be computed from the clock at import time.
# ────────────────────────────────────────────────────────────────────── #
RESULT_ROOT_DIR = "results"                            # parent folder holding every run
RUN_ID = "20260101-1"                                  # this experiment's folder (yyyymmdd-n)
RESULT_DIR = os.path.join(RESULT_ROOT_DIR, RUN_ID)     # DATA_ROOT-relative output folder
RESULT_ROOT_PATH = os.path.join(DATA_ROOT, RESULT_ROOT_DIR)
RESULT_PATH = os.path.join(DATA_ROOT, RESULT_DIR)

# ────────────────────────────────────────────────────────────────────── #
# SEED vector source. **Only dataprep/build_dataset.py and dataprep/merge_annotation.py read
# this**; no other script touches it.
#   label/        : SEED vector labels {basename}.json across all splits
#   dataset.json  : basename list per split (train/validation/test)
#   image/        : satellite images {basename}.png across all splits, when the release ships
#                   them; otherwise the build falls back to the images in ade20k/images.
#
# The revisions form a chain, each produced from the previous one by one script:
#   SEED_MAP_v1.0  raw release, one lane split across several polylines
#     -> dataprep/merge_annotation.py   one polyline per lane
#   SEED_MAP_v1.1  merged release (the one that ships with the dataset)
#     -> dataprep/build_seed_v12.py     drops cross-split overlapping tiles and off-tile lanes
#   SEED_MAP_v1.2  what build_dataset.py converts, so the build is pure format conversion
# ────────────────────────────────────────────────────────────────────── #
SEED_SOURCE_PATH = os.path.join(DATA_ROOT, "SEED_MAP_v1.2")   # cleaned revision (build input)
MERGED_SEED_PATH = os.path.join(DATA_ROOT, "SEED_MAP_v1.1")   # merged release (build_seed_v12 input)
RAW_SEED_PATH = os.path.join(DATA_ROOT, "SEED_MAP_v1.0")      # raw release (merge_annotation input)

SRC_DATASET_PATH = SEED_SOURCE_PATH
SRC_IMAGE_DIR = os.path.join(SRC_DATASET_PATH, "image")
SRC_LABEL_DIR = os.path.join(SRC_DATASET_PATH, "label")
DATASET_SPLIT_JSON = os.path.join(SRC_DATASET_PATH, "dataset.json")

# All splits the dataset builder produces vs the splits actually evaluated.
ALL_SPLITS = ['train', 'validation', 'test']
EVAL_SPLITS = ['validation', 'test']

# split (dataset.json key) -> folder/file naming in each dataset format.
#   ADE_SPLIT_DIR : ade20k images/annotations/color_annotations subfolder (train -> 'training')
#   COCO_IMG_DIR  : coco image subfolder (COCO 2017 convention)
# The coco annotation file is instances_{split}2017.json (split = dataset.json key).
ADE_SPLIT_DIR = {'train': 'training', 'validation': 'validation', 'test': 'test'}
COCO_IMG_DIR = {'train': 'train2017', 'validation': 'val2017', 'test': 'test2017'}
ORIGINAL_GT_VERSION = 'v1_0'   # suffix of the COCO GT built from the raw SEED release

# Splits to evaluate and the split->model prediction folder name mapping.
# Model inference saves the pure class-color masks to <model>/pred_val, <model>/pred_test
# (the former single 'prediction' folder is split per split).
SPLIT_PRED_DIR = {'validation': 'pred_val', 'test': 'pred_test'}
# Short split label to append to output filenames and CSV columns (coco_pred_val_*, F1@0.5(val), etc.)
SPLIT_LABEL = {'validation': 'val', 'test': 'test'}


def pred_dirname(split):
    """split -> model prediction mask subfolder name (pred_val / pred_test)."""
    return SPLIT_PRED_DIR[split]


def split_label(split):
    """split -> short label used in output filenames/columns (validation->val, test->test)."""
    return SPLIT_LABEL[split]


def mcol(metric, split):
    """Per-split metric column name. e.g. mcol('F1@0.5','test') -> 'F1@0.5(test)'."""
    return f"{metric}({SPLIT_LABEL[split]})"


# ────────────────────────────────────────────────────────────────────── #
# Object metric (F1). The evaluator reports the object-level metric as
# macro-averaged F1 over EVAL_CLASS_IDS, one column per IoU threshold in
# F1_IOUS (replaces the old COCO AP10/AP20/AP50 columns).
# ────────────────────────────────────────────────────────────────────── #
F1_IOUS = [0.50]  # standard COCO-style matching threshold


def f1_metric(iou):
    """F1 column base name for an IoU threshold. e.g. 0.5 -> 'F1@0.5'."""
    return f"F1@{iou:g}"


F1_METRICS = [f1_metric(iou) for iou in F1_IOUS]  # all F1 column base names
F1_PRIMARY = F1_METRICS[0]  # operating point used to rank models/params ('F1@0.5')


def primary_metric_col(columns):
    """Column that ranks models/params: 'F1@0.5(val)', with fallbacks for suffix-less or legacy AP CSVs."""
    for col in (mcol(F1_PRIMARY, 'validation'), F1_PRIMARY, mcol('AP20', 'validation'), 'AP20'):
        if col in columns:
            return col
    raise KeyError(f"no object-metric column found among: {list(columns)}")


def pred_path(model_path, split):
    """Per-split prediction mask folder path under the model directory."""
    return os.path.join(model_path, SPLIT_PRED_DIR[split])


def image_dir(split):
    """Per-split satellite image directory in the built ade20k dataset."""
    return os.path.join(DATASET_PATH, "images", ADE_SPLIT_DIR[split])


def label_dir(split):
    """Per-split ADE20K index label (PNG) directory (mIoU GT). pixel = class_id + 1."""
    return os.path.join(DATASET_PATH, "annotations", ADE_SPLIT_DIR[split])


def color_label_dir(split):
    """Per-split ADE20K color visualization label directory (figures / imshow overlay)."""
    return os.path.join(DATASET_PATH, "color_annotations", ADE_SPLIT_DIR[split])


def coco_anno_path(split):
    """Per-split COCO instance GT (merged lanes) path in the built coco dataset."""
    return os.path.join(COCO_PATH, "annotations", f"instances_{split}2017.json")


def coco_original_anno_path(split):
    """Per-split COCO instance GT built from the raw SEED release (fragmented lanes).

    Written by dataprep/build_original_gt.py and read by everything that compares the two
    annotation versions (Table VIII, Fig. 8). It sits beside the consolidated GT with a
    version suffix so the published path is never touched."""
    root, ext = os.path.splitext(coco_anno_path(split))
    return f"{root}_{ORIGINAL_GT_VERSION}{ext}"


def coco_image_dir(split):
    """Per-split satellite image directory in the built coco dataset (COCO 2017 layout)."""
    return os.path.join(COCO_PATH, COCO_IMG_DIR[split])


def result_dir(kind, key, split):
    """Per-condition output folder of the revision experiments.

    results/<RUN_ID>/<kind>/<key>/<split>/ — kind is the experiment family
    (methods | ablation | gsd | gt) and key its member (lanestitch, b2_skeldp, base, x2, ...)."""
    return os.path.join(RESULT_PATH, kind, key, split)


def split_result_path(split):
    """Algorithm result root. val/test are not split by path; they use the same RESULT_PATH.
    The two splits are distinguished only by filename (coco_pred_val_*/coco_pred_test_*) and CSV
    column suffix (…(val)/…(test)). (The argument is kept for caller compatibility, but the return
    value is identical regardless of split.)"""
    return RESULT_PATH


# ── validation default aliases for compatibility with existing scripts (Figure/Table, etc.) ── #
ANNO_DIR = RESULT_DIR
DATA_PATH = DATASET_PATH
LABEL_PATH = label_dir('validation')
COCO_MERGED_ANNO_PATH = coco_anno_path('validation')
COCO_ANNO_PATH = COCO_MERGED_ANNO_PATH

METAINFO = [
    {'id': 0, 'name': 'ignore', 'color': (0, 0, 0)},
    {'id': 1, 'name': 'center_line', 'color': (77, 77, 255)},
    {'id': 2, 'name': 'u_turn_zone_line', 'color': (77, 178, 255)},
    {'id': 3, 'name': 'lane_line', 'color': (77, 255, 77)},
    {'id': 4, 'name': 'bus_only_lane', 'color': (255, 153, 77)},
    {'id': 5, 'name': 'edge_line', 'color': (255, 77, 77)},
    {'id': 6, 'name': 'path_change_restriction_line', 'color': (178, 77, 255)},
    {'id': 7, 'name': 'no_parking_stopping_line', 'color': (77, 255, 178)},
    {'id': 8, 'name': 'guiding_line', 'color': (255, 178, 77)},
    {'id': 9, 'name': 'stop_line', 'color': (77, 102, 255)},
    {'id': 10, 'name': 'safety_zone', 'color': (255, 77, 128)},
    {'id': 11, 'name': 'bicycle_lane', 'color': (128, 255, 77)},
]
EXCLUDE_IDS = [0, 8, 10]   # bicycle_lane(11) included in evaluation
ID2BGR = {c['id']: (c['color'][2], c['color'][1], c['color'][0]) for c in METAINFO}
EVAL_CLASS_IDS = [c['id'] for c in METAINFO if c['id'] not in EXCLUDE_IDS]
ID2NAME = {c['id']: c['name'] for c in METAINFO}

RENDER_METAINFO = [
    {'id': 0, 'name': 'ignore', 'color': (0, 0, 0)},
    {'id': 1, 'name': 'center_line', 'color': (77, 77, 255)}, # original
    {'id': 2, 'name': 'u_turn_zone_line', 'color': (77, 178, 255)}, # original
    {'id': 3, 'name': 'lane_line', 'color': (77, 255, 77)}, # original
    {'id': 4, 'name': 'bus_only_lane', 'color': (255, 153, 77)}, # original
    {'id': 5, 'name': 'edge_line', 'color': (255, 77, 77)}, # original
    {'id': 6, 'name': 'path_change_restriction_line', 'color': (178, 77, 255)}, # original
    {'id': 7, 'name': 'no_parking_stopping_line', 'color': (77, 255, 178)}, # original
    {'id': 8, 'name': 'guiding_line', 'color': (255, 178, 77)}, # original
    {'id': 9, 'name': 'stop_line', 'color': (255, 215, 0)}, # Gold/Yellow color for high visual distinction against white background
    {'id': 10, 'name': 'safety_zone', 'color': (255, 77, 128)}, # original
    {'id': 11, 'name': 'bicycle_lane', 'color': (0, 139, 139)}, # Dark Cyan/Teal for high visual distinction against green and purple lines
]
RENDER_ID2BGR = {c['id']: (c['color'][2], c['color'][1], c['color'][0]) for c in RENDER_METAINFO}
MODEL_PREFIX = "satellite_ade20k_250925_"

# ────────────────────────────────────────────────────────────────────── #
# Published combination: the model and stitching hyperparameters selected on the validation
# split (highest F1@0.5) and reported in the paper. Used whenever no total_performance.csv of
# an own sweep is available, so a fresh checkout reproduces the published run directly.
# ────────────────────────────────────────────────────────────────────── #
BEST_MODEL = "mask2former_large"
BEST_PARAMS = {'thickness': 3, 'sample_stride': 5, 'extend_len': 10,
               'turn_penalty': 5.0, 'merge_count': 3,
               'class_extend_lens': {}}   # {class_id: px} overrides of extend_len, e.g. {7: 12}
