"""Figure 11 — the errors the post-processing makes on its own (three rows, 1x4 each).

Reviewer 3 asked for separate pictures of segmentation, vectorization, refinement and merging
errors (R3-3d). The census in experiment/stage_errors.py found what happens after segmentation
that the segmentation had not already done, and this figure shows one tile of each:

    row short   a lane the mask paints, whose traced line ends up under the minimum length
                l_min = 10 px and is dropped. The blob is long enough on its own: thinning and
                5 px sampling shorten it below the rule. Census kind vec_lost, narrowed here to
                the cases where the blob's skeleton is at least l_min long.
    row fork    a *center_line* that splits in two, where the annotation holds two lanes that
                touch at the fork and the trace runs one line along both: the first pass follows
                one branch and the annotation continues the other, or the annotation cuts all
                three arms of a Y apart. Census kind vec_fused, narrowed to lanes whose
                centerlines come within FORK_GAP of each other (a fork or crossing, not two
                lanes far apart), ranked by the Eq. (7) overlap of the two lanes: at a fork the
                branch runs beside the trunk for a while, where two lanes that merely meet end
                to end (a lateral jog of the center line) do not overlap at all.
    row merge   two *no_parking_stopping_line* lanes on either side of a side street, chained
                into one line by merging. Census kind mrg_serial, two lanes, a gap wider than
                the class's endpoint extension and narrow enough for two extensions to bridge.

Panels of both rows: (a) the tile with the GT of the class | (b) the segmentation mask of the
class | (c) what the stage works on | (d) what it leaves. For the short row (c) is the line traced
through the 5 px sample points of every blob of the class, drawn with a dot at each end only (the
interior points are not drawn: a row of dots read as a broken line), and (d) the vectorization output (`res`);
for the fork row (c) is the same traced skeleton with the skeleton the first pass left drawn in
orange at the trace width, and (d) the vectorization output recomputed with the current code (the stored `res` run predates
the class-wise erasure of the residual pass); for the merge row (c) is the input of
merging (`res_ref`) and (d) its output (`full`). In the short and merge rows the lanes of the case
are marked only in (d): the output line carries a white halo (merge row) and the GT is repeated
there as a thin white ghost, so the reader sees where the annotation ends. (a) to (c) are plain.
The fork row draws every line FORK_WIDTH wide with no halo or ghost, and its candidates carry a
fifth panel for reference only: the SEED v1.0 lanes of the class before consolidation. The paper
figure uses the first four panels. The fork row is cropped around the fork point itself, not around the two
lanes, which can span the tile.

Candidates are written per row to Figure_11/<row>/ as {rank}_{image_id}.png (the fork row adds
the number of GT lanes that end at the fork, the overlap in percent and the gap in px), the
first of each row is stacked into Figure_11/preview.png, and the per-case numbers behind the short
row (skeleton length, sampled length, points) go to Figure_11/short_lines.csv. Refinement has no row: the census
found no lane that trimming removed except stubs that then fell under the same l_min rule, and
segmentation misses are shown by Fig. 10 and counted in the text.

Usage (from src/):
    python figures/figure_11.py
    python figures/figure_11.py --split test --cap 20
"""
import os
import sys
import argparse

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import evaluator
import figure_render as fr
import figure_frames as ff
from evaluator import ann_to_mask
from figure_match import mask_strands
from util import load_json, thin_mask
from lane_stitcher import arc_length
from dataprep.seed_label import load_lane_objects

NAME = "Figure_11"
CAP = 20
FORK_CAP = 40              # the fork row keeps more candidates: the author picks the tile by eye
MERGE_CLASS = "no_parking_stopping_line"
FORK_CLASS = "center_line"
FORK_GAP = 20.0            # px, the two GT lanes of a fork come at least this close
FORK_END_DIST = 20.0       # px, a GT lane "ends at the fork" when an endpoint lies this close
FORK_CROP_SIDE = 200       # px, square crop centred on the fork point: the two arms lie ~15 px apart
BAND_DILATE = 5            # px, the GT band is widened this much to collect the blob under it
CROP_MARGIN = 60           # px around the case
CROP_SIDE = (256, 512)     # min/max side of the square crop, native px (merge row)
SHORT_CROP_SIDE = (160, 256)  # a short lane is a few pixels: crop tighter so the skeleton reads
PANEL = 512                # px, every panel is resized to this square
HALO = (255, 255, 255)
HALO_WIDTH, GHOST_WIDTH = 9, 2
SAMPLE_DOT = 3             # px, endpoint marker radius of a traced line in the short row
FORK_WIDTH = 2             # px, line width of every lane and trace in the fork row (no halo)
RESIDUAL_COLOR = (0, 165, 255)  # BGR orange: skeleton the first pass left untraced (fork row)
RESIDUAL_NEAR = 2.0        # px, a skeleton pixel this close to a traced line counts as traced
CROP_FIELDS = ("row", "rank", "image_id", "top", "bottom", "left", "right", "side_px")
SHORT_FIELDS = ("image_id", "class", "gt_a", "gt_len_px", "blob_skeleton_px", "sampled_points",
                "sampled_len_px", "bucket")


class StageErrorFigure:
    """Picks the readable cases of each row and renders them from the stored conditions."""

    def __init__(self, split: str, cap: int = CAP, fork_cap: int = FORK_CAP):
        self._split = split
        self._cap = cap
        self._fork_cap = fork_cap
        self._detector = ff.build_detector(split)
        self._gt = self._grouped(cfg.coco_anno_path(split))
        self._lines = {name: self._grouped(os.path.join(cfg.result_dir("ablation", name, split),
                                                         "coco_pred.json"))
                       for name in ("res", "res_ref", "full")}
        self._segmentation_dir = ff.segmentation_dir(split)
        cases = pd.read_csv(os.path.join(cfg.RESULT_PATH, "stats", f"stage_errors_{split}.csv"))
        self._cases = cases.rename(columns={"class": "class_name"})
        self._out_dir = os.path.join(cfg.RESULT_PATH, "Figure", NAME)
        self._crops = []       # one row per written collage: the tile window each panel shows
        self._min_len = self._detector.min_lane_len
        self._stride = self._detector.sample_stride
        # a side street: wider than one endpoint extension of the class, yet bridged by the two
        # extensions meeting in the gap (each drawn with the rasterization stroke)
        extension = self._detector.extend_len_for(self._class_id_of(MERGE_CLASS))
        self._mrg_gap = (float(extension), float(2 * extension + 2 * self._detector.thickness))

    @staticmethod
    def _grouped(path: str) -> dict:
        data = load_json(path)
        annotations = data["annotations"] if isinstance(data, dict) else data
        return evaluator.group_anns_by_image_class(annotations)

    def run(self):
        os.makedirs(self._out_dir, exist_ok=True)
        short = self._short_cases()
        firsts = [self._write_row("short", short, self._render_short),
                  self._write_row("fork", self._fork_cases(), self._render_fork,
                                  suffix=self._fork_suffix, cap=self._fork_cap),
                  self._write_row("merge", self._merge_cases(), self._render_merge)]
        firsts = [panel for panel in firsts if panel is not None]
        if firsts:
            cv2.imwrite(os.path.join(self._out_dir, "preview.png"), fr.concat_vertical(firsts))
        pd.DataFrame(self._crops, columns=CROP_FIELDS).to_csv(
            os.path.join(self._out_dir, "crops.csv"), index=False)

    def _write_row(self, row: str, cases: pd.DataFrame, render, suffix=None, cap=None):
        cap = self._cap if cap is None else cap
        out_dir = os.path.join(self._out_dir, row)
        os.makedirs(out_dir, exist_ok=True)
        first = None
        for rank, case in enumerate(cases.head(cap).itertuples(index=False), 1):
            collage, box = render(case)
            self._crops.append((row, rank, case.image_id, *box, box[1] - box[0]))
            tail = "" if suffix is None else "_" + suffix(case)
            cv2.imwrite(os.path.join(out_dir, f"{rank:03d}_{case.image_id}{tail}.png"), collage)
            first = collage if first is None else first
        print(f"[{NAME}] {row}: {min(len(cases), cap)} of {len(cases)} candidates -> {out_dir}")
        return first

    # ---- short row: traced under l_min --------------------------------------------------
    def _short_cases(self) -> pd.DataFrame:
        """vec_lost lanes whose blob skeleton is at least l_min long, yet the trace is shorter."""
        lost = self._cases[self._cases["kind"] == "vec_lost"].drop_duplicates(
            ["image_id", "class_name", "gt_a"])
        rows = [self._trace_numbers(case) for case in lost.itertuples(index=False)]
        table = pd.DataFrame(rows, columns=SHORT_FIELDS)
        table.to_csv(os.path.join(self._out_dir, "short_lines.csv"), index=False)
        print(f"[{NAME}] short-line buckets:\n{table['bucket'].value_counts().to_string()}")
        shortened = table[table["bucket"] == "shortened_by_trace"]
        # secondary keys make the ranks reproducible: many skeletons tie on length
        return shortened.sort_values(["blob_skeleton_px", "image_id", "gt_a"],
                                     ascending=[False, True, True]).rename(
            columns={"class": "class_name"})

    def _trace_numbers(self, case) -> dict:
        """Skeleton length of the blob under the lane and the length the 5 px sampling leaves."""
        class_id = self._class_id(case)
        gt_mask = ann_to_mask(self._gt[case.image_id][class_id][int(case.gt_a)],
                              cfg.TILE_SIZE_PX, cfg.TILE_SIZE_PX)
        skeleton = self._blob_skeleton(case.image_id, class_id, gt_mask)
        skeleton_px = int(skeleton.sum())
        points = self._detector._sample_points(skeleton, self._stride) if skeleton_px else \
            np.empty((0, 2))
        sampled = float(arc_length(points)) if len(points) >= 2 else 0.0
        if skeleton_px < self._min_len:
            bucket = "blob_under_lmin"
        elif len(points) < 2 or sampled < self._min_len:
            bucket = "shortened_by_trace"
        else:
            bucket = "other"
        return {"image_id": case.image_id, "class": case.class_name, "gt_a": int(case.gt_a),
                "gt_len_px": round(float(gt_mask.sum()) / self._detector.thickness, 1),
                "blob_skeleton_px": skeleton_px, "sampled_points": int(len(points)),
                "sampled_len_px": round(sampled, 1), "bucket": bucket}

    def _blob_skeleton(self, image_id: str, class_id: int, gt_mask: np.ndarray) -> np.ndarray:
        """Thinned skeleton (0/1) of the class mask under the widened GT band."""
        painted = self._painted(image_id, class_id)
        band = cv2.dilate(gt_mask, np.ones((BAND_DILATE, BAND_DILATE), np.uint8)) > 0
        blob = (painted & band).astype(np.uint8) * 255
        return (thin_mask(blob) > 0).astype(np.uint8) if blob.any() else blob

    def _painted(self, image_id: str, class_id: int) -> np.ndarray:
        seg = cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))
        if seg is None:
            return np.zeros((cfg.TILE_SIZE_PX, cfg.TILE_SIZE_PX), dtype=bool)
        return np.all(seg == np.array(cfg.ID2BGR[class_id]), axis=-1)

    def _render_short(self, case) -> np.ndarray:
        image = ff.read_image(self._split, case.image_id)
        class_id = self._class_id(case)
        self._detector._img_shape = image.shape[:2]
        gts = self._gt.get(case.image_id, {}).get(class_id, [])
        case_gt = [gts[int(case.gt_a)]]
        ghost = self._ghost(case_gt, image.shape[:2])
        gt_mask = ann_to_mask(case_gt[0], *image.shape[:2])
        panels = [self._lane_panel(image, gts, [], []),
                  self._segmentation_panel(image, case.image_id, class_id),
                  self._skeleton_panel(image, case.image_id, class_id, gt_mask),
                  self._lane_panel(image, self._lines["res"].get(case.image_id, {})
                                   .get(class_id, []), [], ghost)]
        box = self._crop_box(case_gt, image.shape[:2], SHORT_CROP_SIDE)
        return fr.concat_horizontal([self._crop(p, box) for p in panels]), box

    def _skeleton_panel(self, image, image_id, class_id, gt_mask, residual_color=None) -> np.ndarray:
        """Every blob of the class thinned and traced, in the class colour: the line through the
        sample points of each skeleton with a dot at each end, which is the input of vectorization
        as the pipeline sees it, not only the blob of the case. A skeleton too short to give two
        sample points is left as its bare pixels. With residual_color, the skeleton pixels away
        from every traced line (the branch the first pass left) are drawn in that colour at the
        trace width instead of as bare pixels."""
        canvas = image.copy()
        color = cfg.RENDER_ID2BGR.get(class_id, cfg.ID2BGR[class_id])
        seg = cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))
        if seg is None:
            return canvas
        self._detector._img_shape = seg.shape[:2]
        _, line_map, strands = self._detector.class_skeleton(seg, class_id)
        traced = []
        for strand in strands:
            skeleton = (line_map == strand.id).astype(np.uint8)
            points = self._detector._sample_points(skeleton, self._stride) if skeleton.any() else []
            points = np.asarray(points).reshape(-1, 2)
            if len(points) >= 2:
                traced.append(points)
        if residual_color is None:
            canvas[line_map > 0] = color
        else:
            self._draw_residual(canvas, line_map > 0, traced, residual_color)
        for points in traced:
            fr.draw_strand(canvas, points, color, thickness=2, dot_radius=SAMPLE_DOT)
        return canvas

    @staticmethod
    def _draw_residual(canvas, skeleton, traced, color):
        """Skeleton pixels farther than RESIDUAL_NEAR from every traced line, widened to the trace width."""
        lines = np.full(skeleton.shape, 255, np.uint8)
        for points in traced:
            cv2.polylines(lines, [np.rint(points).astype(np.int32).reshape(-1, 1, 2)], False, 0, 1)
        far = skeleton & (cv2.distanceTransform(lines, cv2.DIST_L2, 3) > RESIDUAL_NEAR)
        wide = cv2.dilate(far.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        canvas[wide] = color

    # ---- fork row: one line through a fork the annotation splits --------------------------
    def _fork_cases(self) -> pd.DataFrame:
        """vec_fused center_line pairs whose lanes touch, the ones that overlap side by side first."""
        cases = self._cases[(self._cases["kind"] == "vec_fused")
                            & (self._cases["class_name"] == FORK_CLASS)
                            & (self._cases["gap_px"] <= FORK_GAP)].copy()
        cases["min_share"] = cases[["share_a", "share_b"]].min(axis=1)
        cases = cases.sort_values(["o_parallel", "min_share", "image_id"],
                                  ascending=[False, False, True]).head(self._fork_cap)
        cases["n_at_fork"] = [self._count_at_fork(case) for case in cases.itertuples(index=False)]
        return cases

    def _count_at_fork(self, case) -> int:
        class_id = self._class_id(case)
        gts = self._gt.get(case.image_id, {}).get(class_id, [])
        shape = (cfg.TILE_SIZE_PX, cfg.TILE_SIZE_PX)
        fork = self._fork_point(self._ghost([gts[int(case.gt_a)], gts[int(case.gt_b)]], shape))
        return self._lanes_at_fork(case, gts, fork)

    @staticmethod
    def _fork_suffix(case) -> str:
        return f"n{int(case.n_at_fork)}_o{int(round(100 * case.o_parallel))}_g{int(round(case.gap_px))}"

    def _render_fork(self, case) -> np.ndarray:
        image = ff.read_image(self._split, case.image_id)
        class_id = self._class_id(case)
        self._detector._img_shape = image.shape[:2]
        gts = self._gt.get(case.image_id, {}).get(class_id, [])
        case_gt = [gts[int(case.gt_a)], gts[int(case.gt_b)]]
        ghost = self._ghost(case_gt, image.shape[:2])
        fork = self._fork_point(ghost)
        panels = [self._lane_panel(image, gts, [], [], FORK_WIDTH),
                  self._segmentation_panel(image, case.image_id, class_id),
                  self._skeleton_panel(image, case.image_id, class_id, None, RESIDUAL_COLOR),
                  self._vectorized_panel(image, case.image_id, class_id),
                  self._raw_panel(image, case.image_id, class_id)]
        box = self._point_box(fork, image.shape[:2], FORK_CROP_SIDE)
        return fr.concat_horizontal([self._crop(p, box) for p in panels]), box

    def _vectorized_panel(self, image, image_id, class_id) -> np.ndarray:
        """The vectorization output (first pass + residual pass, no refinement or merging, short
        lines dropped, smoothed) recomputed with the current code rather than read from the stored
        `res` run, so the panel follows the class-wise erasure of the residual pass."""
        canvas = image.copy()
        seg = cv2.imread(os.path.join(self._segmentation_dir, f"{image_id}.png"))
        if seg is None:
            return canvas
        det = self._detector
        det._img_shape = seg.shape[:2]
        det._id_count = det.id_offset
        first, _ = det.extract_lines(seg, f"{image_id}.png")
        residual, _ = det.extract_lines(det._residual_pred(seg, first), f"{image_id}.png")
        lines = det._smoothed_copies(det._filter_short(det._reindex_lines(first + residual)))
        fr.draw_strands(canvas, [line for line in lines if line.class_id == class_id],
                        thickness=FORK_WIDTH)
        return canvas

    @staticmethod
    def _raw_panel(image, image_id, class_id) -> np.ndarray:
        """Reference only: the SEED v1.0 lanes of the class, before consolidation merged them."""
        canvas = image.copy()
        path = os.path.join(cfg.RAW_SEED_PATH, "label", f"{image_id}.json")
        if not os.path.exists(path):
            return canvas
        color = cfg.RENDER_ID2BGR.get(class_id, cfg.ID2BGR[class_id])
        for lane in load_lane_objects(path):
            if lane.category_id == class_id:
                fr.draw_strand(canvas, lane.points, color, thickness=FORK_WIDTH)
        return canvas

    def _fork_point(self, ghost) -> tuple:
        """The point where the two GT lanes come closest (x, y)."""
        a = np.vstack([s.points for s in ghost[:1]]) if ghost else np.empty((0, 2))
        b = np.vstack([s.points for s in ghost[1:]]) if len(ghost) > 1 else np.empty((0, 2))
        if len(a) == 0 or len(b) == 0:
            return (cfg.TILE_SIZE_PX // 2, cfg.TILE_SIZE_PX // 2)
        dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
        i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
        return tuple(((a[i] + b[j]) / 2).tolist())

    def _lanes_at_fork(self, case, gts, fork) -> int:
        """GT lanes of the class with an endpoint at the fork point (3 = all arms of a Y cut apart)."""
        count = 0
        for ann in gts:
            for strand in self._strands(ann, (cfg.TILE_SIZE_PX, cfg.TILE_SIZE_PX)):
                tips = np.asarray([strand.points[0], strand.points[-1]], dtype=float)
                if np.linalg.norm(tips - np.asarray(fork), axis=1).min() <= FORK_END_DIST:
                    count += 1
                    break
        return count

    @staticmethod
    def _point_box(point, shape, side):
        height, width = shape
        x, y = point
        top = int(np.clip(round(y) - side // 2, 0, height - side))
        left = int(np.clip(round(x) - side // 2, 0, width - side))
        return top, top + side, left, left + side

    # ---- merge row: a side street bridged ------------------------------------------------
    def _merge_cases(self) -> pd.DataFrame:
        """Merged lines that span exactly two lanes, both matched before, across a bridgeable gap."""
        cases = self._cases[(self._cases["kind"] == "mrg_serial")
                            & (self._cases["class_name"] == MERGE_CLASS)]
        per_line = cases.groupby(["image_id", "pred_id"]).size().rename("n_pairs")
        cases = cases.join(per_line, on=["image_id", "pred_id"])
        keep = cases[(cases["n_pairs"] == 1) & cases["a_matched_before"].astype(bool)
                     & cases["b_matched_before"].astype(bool) & ~cases["matched_after"].astype(bool)
                     & cases["gap_px"].between(*self._mrg_gap)]
        return keep.sort_values("gap_px", ascending=False)

    def _render_merge(self, case) -> np.ndarray:
        image = ff.read_image(self._split, case.image_id)
        class_id = self._class_id(case)
        self._detector._img_shape = image.shape[:2]
        gts = self._gt.get(case.image_id, {}).get(class_id, [])
        case_gt = [gts[int(case.gt_a)], gts[int(case.gt_b)]]
        ghost = self._ghost(case_gt, image.shape[:2])
        after = self._lines["full"].get(case.image_id, {}).get(class_id, [])
        panels = [self._lane_panel(image, gts, [], []),
                  self._segmentation_panel(image, case.image_id, class_id),
                  self._lane_panel(image, self._lines["res_ref"].get(case.image_id, {})
                                   .get(class_id, []), [], []),
                  self._lane_panel(image, after, [after[int(case.pred_id)]], ghost)]
        box = self._crop_box(case_gt, image.shape[:2])
        return fr.concat_horizontal([self._crop(p, box) for p in panels]), box

    # ---- shared drawing -----------------------------------------------------------------
    @staticmethod
    def _class_id(case) -> int:
        return StageErrorFigure._class_id_of(case.class_name)

    @staticmethod
    def _class_id_of(class_name: str) -> int:
        return {name: cid for cid, name in cfg.ID2NAME.items()}[class_name]

    def _ghost(self, anns, shape) -> list:
        return [s for ann in anns for s in self._strands(ann, shape)]

    def _lane_panel(self, image, anns, halo_anns, ghost, width=3) -> np.ndarray:
        """All lanes in class colour with endpoint dots; the case lanes get a white halo first."""
        canvas = image.copy()
        shape = image.shape[:2]
        for ann in halo_anns:
            for strand in self._strands(ann, shape):
                fr.draw_strand(canvas, strand.points, HALO, thickness=HALO_WIDTH, draw_dots=False)
        for strand in ghost:
            fr.draw_strand(canvas, strand.points, HALO, thickness=GHOST_WIDTH, draw_dots=False)
        for ann in anns:
            fr.draw_strands(canvas, self._strands(ann, shape), thickness=width)
        return canvas

    def _segmentation_panel(self, image, image_id, class_id) -> np.ndarray:
        canvas = image.copy()
        canvas[self._painted(image_id, class_id)] = cfg.RENDER_ID2BGR.get(class_id,
                                                                          cfg.ID2BGR[class_id])
        return canvas

    def _strands(self, ann, shape) -> list:
        mask = ann_to_mask(ann, *shape)
        return mask_strands(self._detector, mask, int(ann["category_id"])) if mask.any() else []

    @staticmethod
    def _crop_box(anns, shape, side_range=CROP_SIDE):
        """A square window around the case lanes, clamped to the tile."""
        height, width = shape
        stacked = np.any([ann_to_mask(a, height, width) for a in anns], axis=0)
        rows, cols = np.nonzero(stacked)
        extent = max(rows.max() - rows.min(), cols.max() - cols.min()) + 2 * CROP_MARGIN
        side = int(np.clip(extent, *side_range))
        centre_r, centre_c = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
        top = int(np.clip(centre_r - side // 2, 0, height - side))
        left = int(np.clip(centre_c - side // 2, 0, width - side))
        return top, top + side, left, left + side

    @staticmethod
    def _crop(panel, box):
        top, bottom, left, right = box
        crop = panel[top:bottom, left:right]
        return cv2.resize(crop, (PANEL, PANEL),
                          interpolation=cv2.INTER_NEAREST if PANEL > crop.shape[0] else cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description="Figure 11 — the two post-processing errors")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--cap", type=int, default=CAP)
    parser.add_argument("--fork-cap", type=int, default=FORK_CAP)
    args = parser.parse_args()
    StageErrorFigure(args.split, args.cap, args.fork_cap).run()


if __name__ == "__main__":
    main()
