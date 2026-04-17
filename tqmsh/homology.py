"""
Persistent homology of the Morse-Smale basin complex.

The key topological insight:
  - Build a filtration over the basin adjacency graph ordered by importance
  - H_0 barcodes (connected components) tell us which basins must stay
    connected — breaking them degrades model topology
  - Long-lived features (high persistence = death - birth) are topologically
    essential and must receive higher quantization precision

Algorithm:
  1. Nodes  = basins, weighted by basin importance score
  2. Edges  = basin adjacency, weighted by min(importance of the two basins)
  3. Filter the simplicial complex from high importance to low importance
  4. Run Ripser to get H_0 and H_1 persistence diagrams
  5. Map persistence lifetime -> minimum quantization bits
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

try:
    from ripser import ripser
    RIPSER_AVAILABLE = True
except ImportError:
    RIPSER_AVAILABLE = False

from .basins import BasinInfo, get_basin_adjacency


@dataclass
class PersistenceFeature:
    basin_id: int
    birth: float
    death: float
    dimension: int   # 0 = component, 1 = cycle

    @property
    def lifetime(self) -> float:
        return self.death - self.birth


@dataclass
class HomologyResult:
    features: List[PersistenceFeature]
    min_precision_map: Dict[int, int]   # basin_id -> minimum bits
    max_lifetime: float


def compute_basin_distance_matrix(
    basin_infos: Dict[int, BasinInfo],
    adjacency: Dict[int, List[int]],
) -> Tuple[np.ndarray, List[int]]:
    """
    Build a distance matrix over basin representatives for Ripser.

    Distance metric:
        d(B_i, B_j) = 1 / (score_i + score_j)   if adjacent
        d(B_i, B_j) = inf (large constant)        otherwise

    High-importance adjacent basins have LOW distance (close in the filtration,
    they die last — high persistence).

    Returns:
        D:       symmetric distance matrix [n_basins, n_basins]
        ids:     list of basin_ids corresponding to rows/cols
    """
    ids = sorted(basin_infos.keys())
    n = len(ids)
    id_to_idx = {bid: i for i, bid in enumerate(ids)}

    # Use a large finite value for inf (Ripser doesn't handle true inf)
    INF = 1e6
    D = np.full((n, n), INF, dtype=np.float32)
    np.fill_diagonal(D, 0.0)

    for bid_i in ids:
        i = id_to_idx[bid_i]
        score_i = basin_infos[bid_i].importance_score
        for bid_j in adjacency.get(bid_i, []):
            if bid_j not in id_to_idx:
                continue
            j = id_to_idx[bid_j]
            score_j = basin_infos[bid_j].importance_score
            dist = 1.0 / max(score_i + score_j, 1e-12)
            D[i, j] = dist
            D[j, i] = dist

    return D, ids


def run_persistent_homology(
    basin_infos: Dict[int, BasinInfo],
    basins: np.ndarray,
    maxdim: int = 1,
) -> HomologyResult:
    """
    Run persistent homology on the basin adjacency complex.

    Args:
        basin_infos: per-basin importance scores and metadata
        basins:      2D integer array of basin assignments
        maxdim:      maximum homology dimension (0 = components, 1 = loops)

    Returns:
        HomologyResult with persistence features and minimum precision map.
    """
    adjacency = get_basin_adjacency(basins)
    D, ids = compute_basin_distance_matrix(basin_infos, adjacency)

    if not RIPSER_AVAILABLE or len(ids) < 2:
        return _fallback_homology(basin_infos, ids)

    result = ripser(D, distance_matrix=True, maxdim=maxdim)
    diagrams = result["dgms"]

    features: List[PersistenceFeature] = []
    for dim, dgm in enumerate(diagrams):
        for birth, death in dgm:
            if not np.isfinite(death):
                death = D.max() * 1.1
            features.append(PersistenceFeature(
                basin_id=-1,   # will be assigned below
                birth=float(birth),
                death=float(death),
                dimension=dim,
            ))

    # Assign basin_ids to H_0 features by matching birth values to basins
    _assign_basin_ids_to_features(features, ids, basin_infos, D)

    max_lifetime = max((f.lifetime for f in features), default=1.0)
    min_precision_map = _persistence_to_precision(features, basin_infos, max_lifetime)

    return HomologyResult(
        features=features,
        min_precision_map=min_precision_map,
        max_lifetime=max_lifetime,
    )


def _assign_basin_ids_to_features(
    features: List[PersistenceFeature],
    ids: List[int],
    basin_infos: Dict[int, BasinInfo],
    D: np.ndarray,
) -> None:
    """
    Heuristic: assign the basin with the closest distance birth value to each
    H_0 feature. H_0 features correspond to components dying when two basins
    merge, so we associate them with the less-important basin in each merge.
    """
    id_to_idx = {bid: i for i, bid in enumerate(ids)}
    # For H_0: sort basins by importance, associate in order
    sorted_by_imp = sorted(ids, key=lambda b: basin_infos[b].importance_score)
    h0_features = [f for f in features if f.dimension == 0]
    h0_features.sort(key=lambda f: f.birth)

    for i, feat in enumerate(h0_features):
        if i < len(sorted_by_imp):
            feat.basin_id = sorted_by_imp[i]
        else:
            feat.basin_id = sorted_by_imp[-1]

    # For H_1: assign to the most important basin in the cycle
    # (simplified — use the highest importance basin)
    for feat in features:
        if feat.dimension == 1:
            feat.basin_id = sorted_by_imp[-1] if sorted_by_imp else -1


def _persistence_to_precision(
    features: List[PersistenceFeature],
    basin_infos: Dict[int, BasinInfo],
    max_lifetime: float,
    min_bits: int = 2,
    max_bits: int = 8,
) -> Dict[int, int]:
    """
    Map persistence lifetime -> minimum quantization bits for each basin.

    Longer lifetime = more topologically essential = higher precision.

    Mapping:
        bits = round(min_bits + (lifetime / max_lifetime) * (max_bits - min_bits))
    """
    min_precision: Dict[int, int] = {
        bid: min_bits for bid in basin_infos
    }

    for feat in features:
        if feat.basin_id < 0 or feat.basin_id not in min_precision:
            continue
        ratio = feat.lifetime / max(max_lifetime, 1e-12)
        bits = round(min_bits + ratio * (max_bits - min_bits))
        bits = int(np.clip(bits, min_bits, max_bits))
        # Keep the maximum constraint across all features for this basin
        min_precision[feat.basin_id] = max(min_precision[feat.basin_id], bits)

    return min_precision


def _fallback_homology(
    basin_infos: Dict[int, BasinInfo],
    ids: List[int],
) -> HomologyResult:
    """
    Fallback when Ripser is unavailable or there is only 1 basin:
    assign precision purely from importance scores.
    """
    if not ids:
        return HomologyResult(features=[], min_precision_map={}, max_lifetime=1.0)

    scores = np.array([basin_infos[bid].importance_score for bid in ids])
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)

    min_precision: Dict[int, int] = {}
    for bid, s in zip(ids, scores_norm):
        bits = round(2 + s * 6)   # maps [0,1] -> [2, 8] bits
        min_precision[bid] = int(np.clip(bits, 2, 8))

    return HomologyResult(
        features=[],
        min_precision_map=min_precision,
        max_lifetime=1.0,
    )
