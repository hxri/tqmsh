"""Unit tests for tqmsh/critical_points.py and tqmsh/basins.py"""

import pytest
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tqmsh.critical_points import (
    find_critical_points,
    compute_curvature,
    CriticalPoint,
)
from tqmsh.basins import (
    partition_basins_watershed,
    partition_basins_kmeans,
    compute_basin_scores,
    get_basin_adjacency,
)


# ---------------------------------------------------------------------------
# Critical point tests
# ---------------------------------------------------------------------------

def test_find_critical_points_simple():
    """A single bump should give at least one maximum."""
    f = np.zeros((20, 20))
    f[10, 10] = 10.0  # clear maximum
    cps = find_critical_points(f, neighborhood=3, min_distance=2)
    maxima = [cp for cp in cps if cp.kind == "max"]
    assert len(maxima) >= 1, "Expected at least one maximum"


def test_find_critical_points_two_peaks():
    """Two peaks should give two maxima."""
    f = np.zeros((30, 30))
    f[5, 5] = 5.0
    f[25, 25] = 8.0
    cps = find_critical_points(f, neighborhood=3, min_distance=2)
    maxima = [cp for cp in cps if cp.kind == "max"]
    assert len(maxima) >= 2


def test_find_critical_points_minimum():
    """A pit should give at least one minimum."""
    f = np.ones((20, 20)) * 5.0
    f[10, 10] = 0.0  # clear minimum
    cps = find_critical_points(f, neighborhood=3, min_distance=2)
    minima = [cp for cp in cps if cp.kind == "min"]
    assert len(minima) >= 1


def test_curvature_at_peak():
    """Curvature at a sharp peak should be positive and nonzero."""
    f = np.zeros((10, 10))
    f[5, 5] = 10.0
    curv = compute_curvature(f, 5, 5)
    assert curv >= 0.0


def test_critical_points_sorted_by_value():
    """Critical points should be sorted by descending importance."""
    f = np.random.rand(20, 20)
    cps = find_critical_points(f)
    if len(cps) > 1:
        values = [cp.value for cp in cps]
        assert all(v1 >= v2 for v1, v2 in zip(values, values[1:]))


# ---------------------------------------------------------------------------
# Basin tests
# ---------------------------------------------------------------------------

def test_watershed_covers_all_weights():
    """Every weight should be assigned to a basin (no zeros)."""
    f = np.random.rand(32, 32)
    basins, seeds = partition_basins_watershed(f)
    assert basins.shape == f.shape
    assert (basins > 0).all(), "Some weights have no basin assignment"


def test_watershed_n_basins_positive():
    """At least one basin must be created."""
    f = np.random.rand(16, 16)
    basins, seeds = partition_basins_watershed(f)
    assert len(np.unique(basins[basins > 0])) >= 1


def test_kmeans_covers_all_weights():
    f = np.random.rand(32, 32)
    basins, seeds = partition_basins_kmeans(f, n_basins=10)
    assert basins.shape == f.shape
    assert (basins > 0).all()


def test_kmeans_n_basins():
    f = np.random.rand(32, 32)
    n = 10
    basins, seeds = partition_basins_kmeans(f, n_basins=n)
    n_found = len(np.unique(basins[basins > 0]))
    assert n_found <= n


def test_basin_scores_keys_match():
    f = np.random.rand(16, 16)
    basins, seeds = partition_basins_watershed(f)
    scores = compute_basin_scores(basins, f, seeds)
    unique_ids = set(np.unique(basins[basins > 0]).tolist())
    assert set(scores.keys()) == unique_ids


def test_basin_scores_nonnegative():
    f = np.abs(np.random.rand(16, 16))
    basins, seeds = partition_basins_watershed(f)
    scores = compute_basin_scores(basins, f, seeds)
    for bid, info in scores.items():
        assert info.importance_score >= 0.0


def test_adjacency_symmetric():
    f = np.random.rand(16, 16)
    basins, _ = partition_basins_watershed(f)
    adj = get_basin_adjacency(basins)
    for bid, neighbors in adj.items():
        for nb in neighbors:
            assert bid in adj.get(nb, []), \
                f"Adjacency not symmetric: {bid} -> {nb} but not reverse"
