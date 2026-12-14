"""
The baseline — skeleton tracing with Douglas-Peucker simplification (b2_skeldp)

The line-first route through raster-to-vector post-processing, and the conventional one in road
mapping: thin the mask, trace the longest path of each connected component, simplify it. This is
the post-processing of DeepRoadMapper (Máttyus et al., ICCV 2017) among others, so it stands in
the paper as an established method rather than a straw man (plan §6.3).

    connected components -> Zhang-Suen thinning -> longest-path tracing -> Douglas-Peucker -> resampling

Simplification uses `cv2.approxPolyDP`, which is the Douglas-Peucker algorithm, so the baseline
needs neither shapely nor networkx and shares its thinning operator with LaneStitch.

Against LaneStitch it lacks the curvature penalty (directions jump at junctions), the endpoint
extrapolation and merging (dashed lanes stay in pieces), and the overlap refinement (a doubled
line collapses into one thick blob).

Usage (from src/):
    python baselines/b2_skeldp.py
    python baselines/b2_skeldp.py --split test --epsilon 2.0
"""

import os
import sys
import argparse

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _bootstrap  # noqa: F401  # registers core/tables/figures on sys.path
import baseline_common
from skeleton_trace import SkeletonTracer


class SkeletonDPVectorizer:
    """One class mask -> ordered point paths, one per connected component, DP-simplified."""

    def __init__(self, epsilon: float = 2.0):
        self._epsilon = epsilon
        self._tracer = SkeletonTracer()

    def __call__(self, mask: np.ndarray):
        paths = self._tracer.trace(baseline_common.thin(mask))
        return [simplify(points, self._epsilon) for points in paths]


def simplify(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Douglas-Peucker simplification of an open polyline (cv2.approxPolyDP)."""
    contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
    return cv2.approxPolyDP(contour, epsilon, False).reshape((-1, 2)).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description='Baseline: skeleton tracing + Douglas-Peucker')
    baseline_common.add_common_arguments(parser)
    parser.add_argument('--epsilon', type=float, default=2.0,
                        help='Douglas-Peucker tolerance in px (default: 2)')
    args = parser.parse_args()
    baseline_common.run_splits(SkeletonDPVectorizer(args.epsilon), 'b2_skeldp', args)


if __name__ == '__main__':
    main()
