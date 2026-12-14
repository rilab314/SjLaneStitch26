"""
City review behind Table VII: are Incheon's lost lanes lost whole tiles at a time, or a few per tile? (city_review)

Table VII and table7_causes say Incheon loses more ground-truth lanes than Seoul without any
overlapping prediction. This script asks how those losses are distributed over tiles, from the
same stored per-image counts:

    unmatched        fn - near_miss: GT lanes of a class that no prediction of that class touches
    unmatched_share  unmatched / n_gt of one tile, all evaluated classes together
    loss_group       whole   share >= 0.8   (almost every GT lane of the tile is unmatched)
                     heavy   0.5 <= share < 0.8
                     partial share < 0.5
    unmatched_any    with --overlap: unmatched GT lanes that no prediction of ANY class touches,
                     so unmatched - unmatched_any is the part lost to a wrong class label

The per-tile table is written once, and the per-city summary counts tiles and unmatched lanes
per loss group. The tiles to look at by eye (10 random, 10 with the most unmatched lanes per
city) are printed so the review document can be reproduced.

Output: RESULT_PATH/stats/city_review_<split>.csv           one row per tile
        RESULT_PATH/stats/city_review_summary_<split>.csv   one row per (city, loss group)

Usage (from src/):
    python experiment/city_review.py
    python experiment/city_review.py --split test --overlap
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import config as cfg
import evaluator
import table_common as tc

METHOD = "lanestitch"
GROUP_EDGES = [("whole", 0.8), ("heavy", 0.5), ("partial", 0.0)]
DENSE_MIN_GT = 50
SAMPLE_PER_CITY = 10
SEED = 0


class CityReview:
    """Per-tile unmatched counts of the collected condition, grouped by city and loss severity."""

    def __init__(self, split: str, overlap: bool, method: str = METHOD):
        self._split = split
        self._overlap = overlap
        self._method = method

    def build(self) -> pd.DataFrame:
        counts = tc.condition_counts("methods", self._method, self._split)
        if counts is None:
            return pd.DataFrame()
        counts = counts.assign(unmatched=counts["fn"] - counts["near_miss"])
        tiles = counts.groupby("image_id")[["n_gt", "n_pred", "tp", "near_miss", "unmatched"]].sum()
        tiles["city"] = tiles.index.map(tc.load_cities(self._split))
        tiles["unmatched_share"] = tiles["unmatched"] / tiles["n_gt"].clip(lower=1)
        tiles["loss_group"] = tiles["unmatched_share"].map(loss_group)
        if self._overlap:
            tiles["unmatched_any"] = AnyClassOverlap(self._split, self._method).unmatched_any(tiles.index)
        return tiles.reset_index()

    def summary(self, tiles: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for city, of_city in tiles.groupby("city"):
            rows += [self._group_row(city, of_city, name) for name, _ in GROUP_EDGES]
            rows.append(self._density_row(city, of_city, "dense", of_city["n_gt"] >= DENSE_MIN_GT))
            rows.append(self._density_row(city, of_city, "sparse", of_city["n_gt"] < DENSE_MIN_GT))
            rows.append(self._density_row(city, of_city, "all", of_city["n_gt"] >= 0))
        return pd.DataFrame(rows)

    def _group_row(self, city, of_city, name) -> dict:
        of_group = of_city[of_city["loss_group"] == name]
        return self._row(city, name, of_city, of_group)

    def _density_row(self, city, of_city, name, mask) -> dict:
        return self._row(city, name, of_city, of_city[mask])

    def _row(self, city, name, of_city, subset) -> dict:
        row = {"city": city, "group": name, "tiles": len(subset),
               "tiles_pct": tc.pct(len(subset) / len(of_city)),
               "n_gt": int(subset["n_gt"].sum()), "unmatched": int(subset["unmatched"].sum()),
               "unmatched_pct_of_gt": tc.pct(subset["unmatched"].sum() / max(subset["n_gt"].sum(), 1)),
               "unmatched_pct_of_city": tc.pct(subset["unmatched"].sum() / max(of_city["unmatched"].sum(), 1))}
        if "unmatched_any" in subset:
            row["unmatched_any_pct_of_gt"] = tc.pct(subset["unmatched_any"].sum() / max(subset["n_gt"].sum(), 1))
        return row

    def samples(self, tiles: pd.DataFrame) -> pd.DataFrame:
        """10 random tiles and the 10 tiles with the most unmatched lanes, per city."""
        picked = []
        for city, of_city in tiles.groupby("city"):
            ids = np.random.default_rng(SEED).choice(sorted(of_city["image_id"]), SAMPLE_PER_CITY, replace=False)
            picked.append(of_city[of_city["image_id"].isin(ids)].assign(sample="random"))
            worst = of_city.sort_values(["unmatched", "n_gt"], ascending=False).head(SAMPLE_PER_CITY)
            picked.append(worst.assign(sample="top"))
        return pd.concat(picked)[["city", "sample", "image_id", "n_gt", "n_pred", "tp", "near_miss",
                                  "unmatched", "unmatched_share", "loss_group"]]


def loss_group(share: float) -> str:
    return next(name for name, low in GROUP_EDGES if share >= low)


class AnyClassOverlap:
    """Per tile, the unmatched GT lanes that no prediction of any class touches (needs the JSONs)."""

    def __init__(self, split: str, method: str):
        gt_json = evaluator.selected_annotation_path(cfg.coco_anno_path(split))
        self._gt = evaluator.group_anns_by_image_class(evaluator.load_json(gt_json)["annotations"])
        pred_json = os.path.join(cfg.result_dir("methods", method, split), "coco_pred.json")
        self._pred = evaluator.group_anns_by_image_class(evaluator.load_json(pred_json))
        self._threshold = min(cfg.F1_IOUS)

    def unmatched_any(self, image_ids) -> pd.Series:
        return pd.Series([self._count(image_id) for image_id in image_ids], index=image_ids)

    def _count(self, image_id: str) -> int:
        pred_of_class = self._pred.get(image_id, {})
        all_preds = [ann for anns in pred_of_class.values() for ann in anns]
        return sum(self._count_class(gts, pred_of_class.get(cid, []), all_preds)
                   for cid, gts in self._gt.get(image_id, {}).items())

    def _count_class(self, gts, own_preds, all_preds) -> int:
        matched = {g for _, _, g in evaluator.greedy_match_pairs(evaluator.iou_matrix(own_preds, gts),
                                                                 self._threshold)}
        touched = evaluator.iou_matrix(all_preds, gts).max(axis=0) > 0 if all_preds else np.zeros(len(gts), bool)
        return int(sum(1 for k in range(len(gts)) if k not in matched and not touched[k]))


def main():
    parser = argparse.ArgumentParser(description="City review — whole-tile vs partial loss per city")
    parser.add_argument("--split", default="test", choices=list(cfg.EVAL_SPLITS))
    parser.add_argument("--overlap", action="store_true",
                        help="also count unmatched lanes untouched by any class (reads the JSONs)")
    args = parser.parse_args()
    review = CityReview(args.split, args.overlap)
    tiles = review.build()
    if tiles.empty:
        print(f"[city_review] methods/{METHOD}/{args.split} not collected")
        return
    out_dir = os.path.join(cfg.RESULT_PATH, "stats")
    os.makedirs(out_dir, exist_ok=True)
    tiles.to_csv(os.path.join(out_dir, f"city_review_{args.split}.csv"), index=False)
    summary = review.summary(tiles)
    summary.to_csv(os.path.join(out_dir, f"city_review_summary_{args.split}.csv"), index=False)
    print(summary.to_string(index=False))
    print(review.samples(tiles).to_string(index=False))
    print(f"[city_review] {len(tiles)} tiles -> {out_dir}")


if __name__ == "__main__":
    main()
