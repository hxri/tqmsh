"""
Basin partitioning via the Morse-Smale complex.

Given the importance landscape and its critical points, we partition every
weight into a basin — the set of weights that flow to the same local maximum
under gradient ascent of the importance function.

Two methods are provided:
  - "watershed" : scipy/skimage watershed on inverted importance (accurate,
                  guaranteed Morse-Smale semantics, O(N log N))
  - "kmeans"    : k-means clustering on (importance, grad_r, grad_c, r, c)
                  features — faster, slightly less topologically precise
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import label as scipy_label
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from sklearn.cluster import MiniBatchKMeans

from .critical_points import CriticalPoint


@dataclass
class BasinInfo:
    basin_id: int
    critical_point: Optional[CriticalPoint]  # None for k-means basins
    importance_score: float    # aggregate importance of this basin
    size: int                  # number of weights in basin
    curvature: float           # curvature at the critical point (0 if unknown)


def partition_basins_watershed(
    importance_map: np.ndarray,
    min_distance: int = 3,
) -> Tuple[np.ndarray, List[CriticalPoint]]:
    """
    Partition importance_map into Morse-Smale basins using the watershed
    algorithm on the inverted importance surface.

    Each basin = connected region that flows to the same local maximum
    under gradient ascent of f.

    Args:
        importance_map: 2D float array [out, in]
        min_distance:   minimum separation between basin seeds (local maxima)

    Returns:
        basins: integer array [out, in] with basin IDs starting at 1
        seeds:  list of CriticalPoint (local maxima used as seeds)
    """
    from .critical_points import CriticalPoint, compute_curvature

    f = importance_map.astype(np.float64)
    f_norm = (f - f.min()) / (f.max() - f.min() + 1e-12)

    # Find local maxima as watershed seeds
    coords = peak_local_max(f_norm, min_distance=min_distance, exclude_border=True)
    if len(coords) == 0:
        # Fallback: single basin
        basins = np.ones_like(f, dtype=int)
        cp = CriticalPoint(row=0, col=0, kind="max",
                           value=float(f.max()), curvature=0.0)
        return basins, [cp]

    markers = np.zeros_like(f, dtype=int)
    for i, (r, c) in enumerate(coords):
        markers[r, c] = i + 1

    # Watershed on inverted importance: each basin drains to a maximum
    basins = watershed(-f_norm, markers, compactness=0.001)

    # Build CriticalPoint list from the seeds
    seeds: List[CriticalPoint] = []
    for i, (r, c) in enumerate(coords):
        curv = compute_curvature(f, int(r), int(c))
        seeds.append(CriticalPoint(
            row=int(r), col=int(c), kind="max",
            value=float(f[r, c]), curvature=curv,
        ))

    return basins.astype(int), seeds


def partition_basins_kmeans(
    importance_map: np.ndarray,
    n_basins: int = 20,
) -> Tuple[np.ndarray, List[CriticalPoint]]:
    """
    Fast basin partitioning via k-means on spatial + importance features.

    Features per weight: [norm_row, norm_col, norm_importance, norm_grad_r, norm_grad_c]

    Args:
        importance_map: 2D float array [out, in]
        n_basins:       number of clusters (basins)

    Returns:
        basins: integer array [out, in] with basin IDs starting at 1
        seeds:  list of CriticalPoint (k-means centroids mapped to nearest max)
    """
    from .critical_points import CriticalPoint, find_critical_points

    f = importance_map.astype(np.float64)
    m, n = f.shape

    # Compute gradients
    grad_r, grad_c = np.gradient(f)

    # Build feature matrix
    rows, cols = np.mgrid[0:m, 0:n]
    features = np.stack([
        rows.ravel() / max(m - 1, 1),
        cols.ravel() / max(n - 1, 1),
        (f - f.min()) / (f.max() - f.min() + 1e-12).ravel(),
        (grad_r - grad_r.mean()) / (grad_r.std() + 1e-12).ravel(),
        (grad_c - grad_c.mean()) / (grad_c.std() + 1e-12).ravel(),
    ], axis=1)

    n_basins = min(n_basins, m * n)
    km = MiniBatchKMeans(n_clusters=n_basins, random_state=42, n_init=3)
    labels = km.fit_predict(features)
    basins = (labels + 1).reshape(m, n)  # 1-indexed

    # Build dummy CriticalPoint list from centroids
    seeds: List[CriticalPoint] = []
    for bid in range(1, n_basins + 1):
        mask = basins == bid
        if mask.sum() == 0:
            continue
        basin_vals = f[mask]
        # Use location of max importance as the "critical point"
        flat_idx = np.argmax(f * mask)
        r, c = np.unravel_index(flat_idx, f.shape)
        seeds.append(CriticalPoint(
            row=int(r), col=int(c), kind="max",
            value=float(f[r, c]), curvature=0.0,
        ))

    return basins.astype(int), seeds


def compute_basin_scores(
    basins: np.ndarray,
    importance_map: np.ndarray,
    seeds: List[CriticalPoint],
    alpha: float = 0.3,
) -> Dict[int, BasinInfo]:
    """
    Compute aggregate importance score for each basin.

    Score formula:
        score(B_i) = mean(f[B_i]) * (1 + log(1 + curvature_i)) * size_i^alpha

    where:
      - mean(f[B_i]): average importance of weights in the basin
      - log(1 + curvature_i): curvature boost from the critical point
      - size_i^alpha: mild size penalty to avoid a single huge basin dominating

    Args:
        basins:         integer array of basin IDs
        importance_map: 2D float array of importance scores
        seeds:          CriticalPoint list from partitioning
        alpha:          size exponent (0 = ignore size, 1 = full size weight)

    Returns:
        Dict mapping basin_id -> BasinInfo
    """
    f = importance_map.astype(np.float64)
    seed_map: Dict[int, CriticalPoint] = {
        i + 1: cp for i, cp in enumerate(seeds)
    }

    basin_infos: Dict[int, BasinInfo] = {}
    for bid in np.unique(basins):
        if bid == 0:
            continue
        mask = basins == bid
        size = int(mask.sum())
        mean_imp = float(f[mask].mean())
        cp = seed_map.get(bid)
        curv = cp.curvature if cp is not None else 0.0
        score = mean_imp * (1.0 + np.log1p(curv)) * (size ** alpha)
        basin_infos[bid] = BasinInfo(
            basin_id=bid,
            critical_point=cp,
            importance_score=score,
            size=size,
            curvature=curv,
        )

    return basin_infos


def get_basin_adjacency(basins: np.ndarray) -> Dict[int, List[int]]:
    """
    Return adjacency list: which basins share a boundary in the 2D grid.

    Used by the homology module to build the simplicial complex.
    """
    adjacency: Dict[int, List[int]] = {}
    unique_ids = [int(b) for b in np.unique(basins) if b != 0]
    for bid in unique_ids:
        adjacency[bid] = []

    m, n = basins.shape
    # Check 4-connectivity
    for shift, axis in [((1, 0), 0), ((0, 1), 1)]:
        shifted = np.roll(basins, -1, axis=axis)
        # Boundary between different basins
        diff_mask = (basins != shifted)
        a_ids = basins[diff_mask]
        b_ids = shifted[diff_mask]
        for a, b in zip(a_ids.ravel(), b_ids.ravel()):
            a, b = int(a), int(b)
            if a == 0 or b == 0:
                continue
            if b not in adjacency[a]:
                adjacency[a].append(b)
            if a not in adjacency[b]:
                adjacency[b].append(a)

    return adjacency
