"""
Critical point detection for the Morse-Smale complex.

Given a 2D importance map f: R^{m×n} -> R (the per-weight importance scores
reshaped to 2D), we find:
  - Local maxima  (index 2 in 2D Morse theory — all curvatures negative)
  - Local minima  (index 0 — all curvatures positive)
  - Saddle points (index 1 — mixed curvature signs)

The Hessian eigenvalues at each critical point give the curvature, which
controls how much precision is allocated to the surrounding basin.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter


@dataclass
class CriticalPoint:
    row: int
    col: int
    kind: str          # "max", "min", or "saddle"
    value: float       # importance value at this point
    curvature: float   # |sum of Hessian eigenvalues| — higher = sharper peak/valley


def find_critical_points(
    importance_map: np.ndarray,
    neighborhood: int = 3,
    min_distance: int = 2,
) -> List[CriticalPoint]:
    """
    Find critical points of the importance landscape using discrete morphology.

    Strategy:
      1. Local maxima:  pixels where f == max_filter(f, neighborhood)
      2. Local minima:  pixels where f == min_filter(f, neighborhood)
      3. Saddles:       neither max nor min, but a local extremum along one axis

    Args:
        importance_map: 2D float array of shape [out_features, in_features]
        neighborhood:   size of the filter footprint (odd integer)
        min_distance:   minimum separation between critical points (pixels)

    Returns:
        List of CriticalPoint objects sorted by descending importance value.
    """
    f = importance_map.astype(np.float64)
    m, n = f.shape

    # Pad to avoid border artifacts, then unpad
    pad = neighborhood // 2

    local_max_mask = (f == maximum_filter(f, size=neighborhood))
    local_min_mask = (f == minimum_filter(f, size=neighborhood))

    # Exclude border (gradient undefined there)
    border = np.zeros_like(local_max_mask)
    border[pad:-pad, pad:-pad] = True
    local_max_mask &= border
    local_min_mask &= border

    # Saddle detection: critical in one axis direction, not both
    # Use discrete second derivatives
    # fxx: second derivative along rows, fyy: along columns
    fxx = np.gradient(np.gradient(f, axis=0), axis=0)
    fyy = np.gradient(np.gradient(f, axis=1), axis=1)
    fxy = np.gradient(np.gradient(f, axis=0), axis=1)

    # Hessian determinant: det < 0 indicates saddle
    det_H = fxx * fyy - fxy ** 2

    # Saddles: det_H < 0 AND not already a max/min
    # Also require them to be local extrema in at least one direction
    saddle_mask = (det_H < 0) & (~local_max_mask) & (~local_min_mask) & border

    # Enforce min_distance between critical points via non-max suppression
    def nms(mask: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Keep only the highest-value point within each min_distance window."""
        coords = np.argwhere(mask)
        if len(coords) == 0:
            return mask
        kept = np.zeros_like(mask)
        # Sort by value descending
        vals = values[coords[:, 0], coords[:, 1]]
        order = np.argsort(-vals)
        suppressed = set()
        for idx in order:
            r, c = coords[idx]
            key = (r, c)
            if key in suppressed:
                continue
            kept[r, c] = True
            # Suppress neighbors
            for dr in range(-min_distance, min_distance + 1):
                for dc in range(-min_distance, min_distance + 1):
                    if dr == 0 and dc == 0:
                        continue
                    suppressed.add((r + dr, c + dc))
        return kept

    local_max_mask = nms(local_max_mask, f)
    local_min_mask = nms(local_min_mask, f)
    saddle_mask = nms(saddle_mask, np.abs(det_H))

    critical_points: List[CriticalPoint] = []

    for kind, mask in [("max", local_max_mask), ("min", local_min_mask), ("saddle", saddle_mask)]:
        for r, c in np.argwhere(mask):
            curv = compute_curvature(f, int(r), int(c))
            critical_points.append(CriticalPoint(
                row=int(r),
                col=int(c),
                kind=kind,
                value=float(f[r, c]),
                curvature=curv,
            ))

    # Sort by descending importance value
    critical_points.sort(key=lambda cp: -cp.value)
    return critical_points


def compute_curvature(
    importance_map: np.ndarray,
    row: int,
    col: int,
) -> float:
    """
    Estimate curvature at (row, col) via finite-difference Hessian.

    Curvature = sqrt(λ₁² + λ₂²) where λ₁, λ₂ are eigenvalues of the
    2×2 Hessian matrix computed by central differences.

    High curvature at a maximum → the basin is "sharp" → weights in it
    are very sensitive → allocate more bits.
    """
    f = importance_map
    m, n = f.shape
    r, c = row, col

    # Clamp indices for boundary
    r0, r1 = max(r - 1, 0), min(r + 1, m - 1)
    c0, c1 = max(c - 1, 0), min(c + 1, n - 1)

    dr = r1 - r0  # 1 or 2 (for boundary points)
    dc = c1 - c0

    fxx = (f[r1, c] - 2 * f[r, c] + f[r0, c]) / max(dr, 1) ** 2
    fyy = (f[r, c1] - 2 * f[r, c] + f[r, c0]) / max(dc, 1) ** 2
    fxy = (f[r1, c1] - f[r1, c0] - f[r0, c1] + f[r0, c0]) / max(dr * dc, 1)

    H = np.array([[fxx, fxy], [fxy, fyy]])
    eigvals = np.linalg.eigvalsh(H)
    return float(np.sqrt((eigvals ** 2).sum()))


def summarize_critical_points(
    critical_points: List[CriticalPoint],
) -> Dict[str, int]:
    """Return count per type."""
    counts: Dict[str, int] = {"max": 0, "min": 0, "saddle": 0}
    for cp in critical_points:
        counts[cp.kind] += 1
    return counts
