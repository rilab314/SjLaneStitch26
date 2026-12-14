"""
Ordered point paths from a 1-pixel skeleton (skeleton_trace)

A thinned blob has to become one ordered polyline. This module does only that, on the 8-connected
pixel graph of the skeleton.

Per connected component:
  - degree-1 pixels are endpoints, degree>=3 pixels are junctions;
  - the returned path is the longest endpoint-to-endpoint path, and every other branch is dropped;
  - a component without endpoints (a closed loop) is walked once from an arbitrary pixel.

The longest path is exact whenever the component has at most `exact_endpoints` endpoints (BFS from
every endpoint). Above that it falls back to the double-sweep (BFS from one endpoint to the
farthest pixel, then from there), which is exact on trees — skeletons are trees apart from rare
loops — and turns a quadratic scan into two passes.

No skimage and no networkx: the repository dropped scikit-image (commit 3c66ce4) and thinning
runs on cv2.ximgproc, so the baseline has to stay on the same stack as LaneStitch.
"""

from collections import deque

import cv2
import numpy as np

NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class SkeletonTracer:
    """Turn a 1-pixel skeleton into one ordered point path per connected component."""

    exact_endpoints = 16   # above this many endpoints, use the double-sweep instead of all pairs

    def trace(self, skeleton: np.ndarray):
        """[(N, 2) arrays of (x, y) points] — one polyline per connected component."""
        count, labels = cv2.connectedComponents(skeleton.astype(np.uint8), connectivity=8)
        paths = []
        for label in range(1, count):
            component = (labels == label).astype(np.uint8)
            points = self._longest_path(component)
            if points is not None and len(points) >= 2:
                paths.append(points)
        return paths

    def _longest_path(self, component: np.ndarray):
        """Pixels of the longest path through one component, as (x, y)."""
        pixels, neighbors = build_pixel_graph(component)
        if len(pixels) < 2:
            return None
        endpoints = np.flatnonzero((neighbors >= 0).sum(axis=1) == 1)
        if len(endpoints) == 0:
            order = walk_loop(neighbors)
        else:
            order = self._endpoint_path(neighbors, endpoints)
        return pixels[order][:, ::-1].astype(np.float64)   # (row, col) -> (x, y)

    def _endpoint_path(self, neighbors: np.ndarray, endpoints: np.ndarray):
        """Index path between the two endpoints that are farthest apart in the graph."""
        if len(endpoints) <= self.exact_endpoints:
            starts = endpoints
        else:
            starts = [farthest_from(neighbors, int(endpoints[0]))[0]]
        best = (-1, None)
        for start in starts:
            target, parents, distance = farthest_from(neighbors, int(start))
            if distance > best[0]:
                best = (distance, backtrack(parents, target))
        return best[1]


def build_pixel_graph(component: np.ndarray):
    """((N, 2) pixel rows/cols, (N, 8) neighbour indices with -1 for none)."""
    pixels = np.argwhere(component > 0)
    index = -np.ones(np.array(component.shape) + 2, dtype=np.int64)
    index[pixels[:, 0] + 1, pixels[:, 1] + 1] = np.arange(len(pixels))
    neighbors = np.stack([index[pixels[:, 0] + 1 + dy, pixels[:, 1] + 1 + dx]
                          for dy, dx in NEIGHBOR_OFFSETS], axis=1)
    return pixels, neighbors


def farthest_from(neighbors: np.ndarray, start: int):
    """(farthest node, parent array, its hop distance) by breadth-first search."""
    parents = -np.ones(len(neighbors), dtype=np.int64)
    distances = -np.ones(len(neighbors), dtype=np.int64)
    parents[start] = start
    distances[start] = 0
    queue = deque([start])
    farthest = start
    while queue:
        node = queue.popleft()
        if distances[node] > distances[farthest]:
            farthest = node
        for neighbor in neighbors[node]:
            if neighbor >= 0 and distances[neighbor] < 0:
                parents[neighbor] = node
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    return farthest, parents, int(distances[farthest])


def backtrack(parents: np.ndarray, node: int):
    """Index path from the BFS root to `node`."""
    path = [node]
    while parents[path[-1]] != path[-1]:
        path.append(int(parents[path[-1]]))
    return np.array(path[::-1], dtype=np.int64)


def walk_loop(neighbors: np.ndarray):
    """Index order of a component without endpoints, walked once from an arbitrary pixel."""
    order, visited, node = [], set(), 0
    while node is not None and node not in visited:
        order.append(node)
        visited.add(node)
        node = next((int(n) for n in neighbors[node] if n >= 0 and int(n) not in visited), None)
    return np.array(order, dtype=np.int64)
