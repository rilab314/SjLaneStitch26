"""
Errors each post-processing stage can create on its own, counted on the stored outputs (stage_errors)

Reviewer 3 asked for the failures of segmentation, vectorization, refinement and merging to be shown
separately (R3-3d). Segmentation misses are the bulk and are easy to see. This script asks the
harder question about the three stages that follow it: what can each one break that was not
already broken, and how often does it actually happen on the test split?

Every question is answered by comparing two stored ablation conditions of the same run, so nothing
is re-run and every count refers to the reported predictions:

    res       vectorization complete (first pass + residual), nothing trimmed, nothing merged
    res_ref   + refinement (center_line overlap trimming)  = what merging receives
    full      + one merging pass                            = the reported result

Vectorization (res against GT and the segmentation mask)
    vec_fused      one traced line runs along two different GT lanes -- a fork or a crossing was
                   traced through as one object. Pairs whose GT lanes lie on top of each other
                   are GT duplicates, not tracing errors, and are counted apart (gt_dup).
    vec_lost       the mask paints most of a GT lane, yet no traced line touches it
    vec_split      the mask under a GT lane is one connected blob, yet two traced lines share it
                   end to end -- the trace stopped inside a continuous blob

Refinement (res against res_ref, center_line only)
    ref_lost       a GT lane matched before trimming and unmatched after it, with no other GT
                   center_line running beside it: the trim removed a lane that was on its own.
    gt_rail        the same, but another GT center_line lies along the lost one (side by side
                   within RAIL_GAP): the annotation holds both rails of a double line, and
                   keeping one representative is the design of Sec. III-C, not an error.

Merging (res_ref against full)
    mrg_serial     one merged lane runs along two GT lanes that follow one another with a gap
                   between them, and no pre-merge line ran along both -- the merge joined two
                   lanes that the annotation keeps apart. This is the one merging error that
                   only merging can make.
    gt_dup         the two GT lanes lie side by side (o_parallel high or mutual coverage high):
                   the annotation itself holds two lanes on one path
    pre_joined     a pre-merge line already ran along both: the join predates merging

"Runs along" uses the centerline-to-band distance of geometry_metrics.covers (3 px), but as a
fraction instead of a yes/no, so a merged line that spends a third of its length on each of three
lanes is still seen. The side-by-side test is the overlap ratio of Eq. (7) on the two GT lanes.

Output: RESULT_PATH/stats/stage_errors_<split>.csv         one row per case
        RESULT_PATH/stats/stage_errors_summary_<split>.csv counts per kind and class

Usage (from src/):
    MAXJOBS=5 python experiment/stage_errors.py --split test
"""
import os
import sys
import argparse
from itertools import combinations
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import evaluator
import geometry_metrics as gm
import figure_frames as ff
from util import load_json

CONDITIONS = {"res": ("ablation", "res"), "res_ref": ("ablation", "res_ref"),
              "full": ("ablation", "full")}
ALONG_DIST = 3.0       # px, the distance of geometry_metrics.covers
ALONG_SHARE = 0.15     # a line "runs along" a lane when this share of its points is within ALONG_DIST
PARALLEL_OVERLAP = 0.2  # Eq. (7) overlap ratio above which two GT lanes lie side by side
DUP_MUTUAL = 0.2       # or this share of one GT centerline lies on the other's band
RAIL_GAP = 30.0        # px, a GT center_line running this close beside the lost one makes it a rail case
SEG_COVER = 0.6        # the mask "paints most of" a GT lane
TOUCH_IOU = 0.1        # below this no line even brushes the lane
MATCH_IOU = cfg.F1_IOUS[0]
CENTER_LINE = 1
FIELDS = ("kind", "image_id", "class", "pred_id", "pred_b", "gt_a", "gt_b", "gap_px", "o_parallel",
          "angle_deg", "share_a", "share_b", "a_matched_before", "b_matched_before",
          "matched_after", "a_matched_final", "b_matched_final", "after_share")


class StageErrors:
    """Runs the three comparisons over every image of a split, in parallel."""

    def __init__(self, split: str):
        self._split = split
        self._gt = self._grouped(cfg.coco_anno_path(split))
        self._preds = {name: self._grouped(os.path.join(cfg.result_dir(kind, key, split),
                                                         "coco_pred.json"))
                       for name, (kind, key) in CONDITIONS.items()}
        self._segmentation_dir = ff.segmentation_dir(split)

    @staticmethod
    def _grouped(path: str) -> dict:
        data = load_json(path)
        annotations = data["annotations"] if isinstance(data, dict) else data
        return evaluator.group_anns_by_image_class(annotations)

    def run(self, jobs: int, limit: int = 0) -> pd.DataFrame:
        image_ids = sorted(self._gt)[:limit] if limit else sorted(self._gt)
        tasks = [(image_id, self._gt[image_id],
                  {name: preds.get(image_id, {}) for name, preds in self._preds.items()},
                  os.path.join(self._segmentation_dir, f"{image_id}.png"))
                 for image_id in image_ids]
        with Pool(jobs) as pool:
            rows = [row for chunk in pool.imap_unordered(analyse_image, tasks, chunksize=8)
                    for row in chunk]
        return pd.DataFrame(rows, columns=FIELDS)


def analyse_image(task) -> list:
    """All cases of one image: vectorization, refinement and merging, class by class."""
    image_id, gt_by_class, preds_by_class, segmentation_path = task
    segmentation = cv2.imread(segmentation_path)
    rows = []
    for class_id, gts in gt_by_class.items():
        frame = ClassFrame(image_id, class_id, gts,
                           {name: preds.get(class_id, []) for name, preds in preds_by_class.items()},
                           segmentation)
        rows += frame.vectorization() + frame.merging()
        if class_id == CENTER_LINE:
            rows += frame.refinement()
    return rows


class ClassFrame:
    """One image, one class: the GT lanes, the three prediction sets and their relations."""

    def __init__(self, image_id, class_id, gts, preds, segmentation):
        self._image_id = image_id
        self._class_id = class_id
        self._gt_anns = gts
        self._pred_anns = preds
        self._segmentation = segmentation
        self._gt = [gm.InstanceShape(a) for a in gts]
        self._pred = {name: [gm.InstanceShape(a) for a in anns] for name, anns in preds.items()}
        self._pair_cache = {}
        self._final_matched = self._matched_gt("full")

    # ---- vectorization ------------------------------------------------------------------
    def vectorization(self) -> list:
        rows = self._fused_lines("res", "vec_fused", "gt_dup_vec")
        coverage = self._segmentation_coverage()
        matched = self._matched_gt("res")
        iou = evaluator.iou_matrix(self._pred_anns["res"], self._gt_anns)
        for j, gt in enumerate(self._gt):
            if coverage[j] < SEG_COVER:
                continue
            best = float(iou[:, j].max()) if iou.size else 0.0
            if j not in matched and best < TOUCH_IOU \
                    and not self._lines_along(self._pred["res"], gt):
                rows.append(self._row("vec_lost", gt_a=j))
            else:
                rows += self._split_lines(j, gt)
        return rows

    def _split_lines(self, j: int, gt) -> list:
        """Two res lines end to end on one GT lane whose mask is a single connected blob."""
        along = [i for i, line in enumerate(self._pred["res"])
                 if self._share(line, gt) >= 0.5]
        if len(along) < 2 or self._blob_count(gt) != 1:
            return []
        rows = []
        for i, k in combinations(along, 2):
            a, b = self._pred["res"][i], self._pred["res"][k]
            if overlap_ratio(a, b) <= PARALLEL_OVERLAP:
                rows.append(self._row("vec_split", pred_id=i, pred_b=k, gt_a=j,
                                      gap_px=gap(a, b), o_parallel=overlap_ratio(a, b)))
        return rows

    def _blob_count(self, gt) -> int:
        """Connected pieces of this class's segmentation inside the GT band."""
        if self._segmentation is None:
            return 0
        painted = np.all(self._segmentation == np.array(cfg.ID2BGR[self._class_id]), axis=-1)
        band = cv2.dilate(gt.mask, np.ones((5, 5), np.uint8)) > 0
        return max(cv2.connectedComponents((painted & band).astype(np.uint8))[0] - 1, 0)

    def _segmentation_coverage(self) -> np.ndarray:
        if self._segmentation is None:
            return np.zeros(len(self._gt))
        painted = np.all(self._segmentation == np.array(cfg.ID2BGR[self._class_id]), axis=-1)
        return np.array([float((g.mask.astype(bool) & painted).sum()) / max(int(g.mask.sum()), 1)
                         for g in self._gt])

    # ---- refinement ---------------------------------------------------------------------
    def refinement(self) -> list:
        before, after = self._matched_gt("res"), self._matched_gt("res_ref")
        rows = []
        for j in sorted(before - after):
            rail = self._parallel_partner(j)
            kind = "gt_rail" if rail is not None else "ref_lost"
            left = max((self._share(line, self._gt[j]) for line in self._pred["res_ref"]),
                       default=0.0)
            rows.append(self._row(kind, gt_a=j, gt_b=rail, a_matched_before=True,
                                  matched_after=False, after_share=left))
        return rows

    def _parallel_partner(self, j: int):
        """Another GT center_line lying side by side with lane j, if any."""
        for k in range(len(self._gt)):
            if k == j:
                continue
            pair = self._gt_pair(j, k)
            if pair["parallel"] and pair["gap"] <= RAIL_GAP:
                return k
        return None

    # ---- merging ------------------------------------------------------------------------
    def merging(self) -> list:
        return self._fused_lines("full", "mrg_serial", "gt_dup_mrg", check_pre_merge=True)

    def _fused_lines(self, condition: str, serial_kind: str, dup_kind: str,
                     check_pre_merge=False) -> list:
        """Lines of `condition` that run along two or more GT lanes, classified pair by pair."""
        rows = []
        before = self._matched_gt("res_ref") if check_pre_merge else set()
        after = self._matched_lines(condition)
        for i, line in enumerate(self._pred[condition]):
            shares = [(j, self._share(line, gt)) for j, gt in enumerate(self._gt)]
            along = [(j, s) for j, s in shares if s >= ALONG_SHARE]
            if len(along) < 2:
                continue
            for (ja, sa), (jb, sb) in combinations(along, 2):
                pair = self._gt_pair(ja, jb)
                if pair["parallel"]:
                    kind = dup_kind
                elif check_pre_merge and self._lines_along_both(self._pred["res_ref"], ja, jb):
                    kind = "pre_joined"
                else:
                    kind = serial_kind
                rows.append(self._row(kind, pred_id=i, gt_a=ja, gt_b=jb, gap_px=pair["gap"],
                                      o_parallel=pair["o_parallel"], angle_deg=pair["angle"],
                                      share_a=sa, share_b=sb,
                                      a_matched_before=ja in before, b_matched_before=jb in before,
                                      matched_after=i in after))
        return rows

    def _lines_along_both(self, lines, ja, jb) -> bool:
        return any(self._share(line, self._gt[ja]) >= ALONG_SHARE
                   and self._share(line, self._gt[jb]) >= ALONG_SHARE for line in lines)

    # ---- shared relations ---------------------------------------------------------------
    def _gt_pair(self, ja: int, jb: int) -> dict:
        key = (min(ja, jb), max(ja, jb))
        if key not in self._pair_cache:
            a, b = self._gt[ja], self._gt[jb]
            o_par = overlap_ratio(a, b)
            mutual = max(self._share(a, b), self._share(b, a))
            self._pair_cache[key] = {"o_parallel": o_par, "gap": gap(a, b),
                                     "angle": axis_angle(a, b),
                                     "parallel": o_par >= PARALLEL_OVERLAP or mutual >= DUP_MUTUAL}
        return self._pair_cache[key]

    def _matched_gt(self, condition: str) -> set:
        return {j for _, _, j in self._matches(condition)}

    def _matched_lines(self, condition: str) -> set:
        return {i for _, i, _ in self._matches(condition)}

    def _matches(self, condition: str) -> list:
        iou = evaluator.iou_matrix(self._pred_anns[condition], self._gt_anns)
        return evaluator.greedy_match_pairs(iou, MATCH_IOU)

    def _lines_along(self, lines, gt) -> bool:
        return any(self._share(line, gt) >= ALONG_SHARE for line in lines)

    @staticmethod
    def _share(line, lane) -> float:
        return share_along(line, lane)

    def _row(self, kind, pred_id=None, pred_b=None, gt_a=None, gt_b=None, gap_px=None,
             o_parallel=None, angle_deg=None, share_a=None, share_b=None,
             a_matched_before=None, b_matched_before=None, matched_after=None,
             after_share=None) -> dict:
        return {"kind": kind, "image_id": self._image_id, "class": cfg.ID2NAME[self._class_id],
                "pred_id": pred_id, "pred_b": pred_b, "gt_a": gt_a, "gt_b": gt_b,
                "gap_px": None if gap_px is None else round(gap_px, 1),
                "o_parallel": None if o_parallel is None else round(o_parallel, 3),
                "angle_deg": None if angle_deg is None else round(angle_deg, 1),
                "a_matched_final": None if gt_a is None else gt_a in self._final_matched,
                "b_matched_final": None if gt_b is None else gt_b in self._final_matched,
                "share_a": None if share_a is None else round(share_a, 3),
                "share_b": None if share_b is None else round(share_b, 3),
                "a_matched_before": a_matched_before, "b_matched_before": b_matched_before,
                "matched_after": matched_after,
                "after_share": None if after_share is None else round(after_share, 3)}


def share_along(line, lane) -> float:
    """Share of the line's centerline points within ALONG_DIST of the lane's band.

    The fraction behind geometry_metrics.covers, exposed so a figure can ask "how much of this
    lane is still drawn" with the same rule the census used."""
    if line.n_points == 0 or lane.n_points == 0 \
            or not gm.boxes_near(line.box, lane.box, ALONG_DIST):
        return 0.0
    box = gm.pad_box(lane.box, int(np.ceil(ALONG_DIST)) + 1, lane.mask.shape)
    distances = gm.sample_field(gm.centerline_field(lane, box), line.points, box)
    return float(np.mean(distances <= ALONG_DIST))


def overlap_ratio(a, b) -> float:
    """Eq. (7): overlap of the two point sets' ranges along their joint principal axis."""
    if a.n_points < 2 or b.n_points < 2:
        return 0.0
    points = np.vstack([a.points, b.points]).astype(np.float64)
    centred = points - points.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    pa, pb = a.points @ axis, b.points @ axis
    shared = min(pa.max(), pb.max()) - max(pa.min(), pb.min())
    shortest = min(pa.max() - pa.min(), pb.max() - pb.min())
    return float(max(shared, 0.0) / shortest) if shortest > 0 else 0.0


def axis_angle(a, b) -> float:
    """Angle in degrees between the principal axes of the two point sets (0 = collinear)."""
    if a.n_points < 2 or b.n_points < 2:
        return 0.0
    axes = [np.linalg.svd(s.points - s.points.mean(axis=0), full_matrices=False)[2][0]
            for s in (a, b)]
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(axes[0], axes[1])), 0.0, 1.0))))


def gap(a, b) -> float:
    """Closest distance between the two centerlines, in pixels."""
    if a.n_points == 0 or b.n_points == 0:
        return float("inf")
    return float(cKDTree(b.points).query(a.points)[0].min())


def summarize(cases: pd.DataFrame) -> pd.DataFrame:
    """Cases per kind and class, with the totals the text quotes.

    A fused line that spans N lanes appears once per lane pair in the case list, so the fused
    kinds are counted per line here (one line = one case), which is the number a reader wants."""
    if cases.empty:
        return pd.DataFrame()
    per_line = line_cases(cases)
    counted = pd.concat([cases[~cases["kind"].isin(FUSED_KINDS)], per_line], ignore_index=True)
    table = counted.groupby(["kind", "class"]).size().unstack(fill_value=0)
    table["total"] = table.sum(axis=1)
    return table


FUSED_KINDS = ("vec_fused", "gt_dup_vec", "mrg_serial", "gt_dup_mrg", "pre_joined")
LINE_FIELDS = ("kind", "image_id", "class", "pred_id", "n_lanes", "min_gap_px", "max_gap_px",
               "lanes_matched_before", "line_matched_after")


def line_cases(cases: pd.DataFrame) -> pd.DataFrame:
    """One row per fused line: how many lanes it spans, the gaps between them, what it cost.

    A line is filed under the worst kind among its pairs (a serial join outranks a duplicate)."""
    fused = cases[cases["kind"].isin(FUSED_KINDS)]
    if fused.empty:
        return pd.DataFrame(columns=LINE_FIELDS)
    rank = {kind: i for i, kind in enumerate(("gt_dup_vec", "gt_dup_mrg", "pre_joined",
                                              "vec_fused", "mrg_serial"))}
    rows = []
    for (image_id, cls, pred_id), group in fused.groupby(["image_id", "class", "pred_id"]):
        lanes = set(group["gt_a"]) | set(group["gt_b"])
        matched_before = {g for g, m in zip(group["gt_a"], group["a_matched_before"]) if m} \
            | {g for g, m in zip(group["gt_b"], group["b_matched_before"]) if m}
        rows.append({"kind": max(group["kind"], key=lambda k: rank[k]), "image_id": image_id,
                     "class": cls, "pred_id": int(pred_id), "n_lanes": len(lanes),
                     "min_gap_px": group["gap_px"].min(), "max_gap_px": group["gap_px"].max(),
                     "lanes_matched_before": len(matched_before),
                     "line_matched_after": bool(group["matched_after"].iloc[0])})
    return pd.DataFrame(rows, columns=LINE_FIELDS)


def main():
    parser = argparse.ArgumentParser(description="Stage errors — what each stage breaks on its own")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("MAXJOBS", "5")))
    parser.add_argument("--limit", type=int, default=0, help="first N images only (smoke test)")
    parser.add_argument("--summarize-only", action="store_true",
                        help="re-aggregate the stored case list without scanning")
    args = parser.parse_args()
    out_dir = os.path.join(cfg.RESULT_PATH, "stats")
    os.makedirs(out_dir, exist_ok=True)
    cases_path = os.path.join(out_dir, f"stage_errors_{args.split}.csv")
    if args.summarize_only:
        cases = pd.read_csv(cases_path)
    else:
        cases = StageErrors(args.split).run(args.jobs, args.limit)
        cases.to_csv(cases_path, index=False)
    line_cases(cases).to_csv(os.path.join(out_dir, f"stage_errors_lines_{args.split}.csv"),
                             index=False)
    summary = summarize(cases)
    summary.to_csv(os.path.join(out_dir, f"stage_errors_summary_{args.split}.csv"))
    print(summary.to_string())
    print(f"[stage_errors] {len(cases)} cases -> {out_dir}")


if __name__ == "__main__":
    main()
