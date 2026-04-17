"""
TQMSHQuantizer — Topological Quantization via Morse-Smale-Homology.

Integrates all TQMSH modules into a single calibrate → quantize API that
mirrors the interface of GPTQ/AWQ baselines for easy comparison.

Quantization strategy:
  - Uniform target bits (e.g., 4) across the model
  - Within that budget, allocate finer scales (more resolution) to
    high-importance basins and coarser scales to low-importance basins
  - The topology constraints from persistent homology enforce minimum
    bit floors for topologically essential basins
  - Layer-wise information flow refines importance scores cross-layer

Each weight in basin B_i with assigned bits p_i is quantized as:
    scale_i = max(|W[B_i]|) / (2^(p_i - 1) - 1)
    Q[B_i] = round(W[B_i] / scale_i) * scale_i

For mixed-precision ablation, p_i varies per basin (subject to budget).
For uniform comparison, p_i = target_bits (topology only affects scale alloc).
"""

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .importance import compute_activation_hessian, compute_fisher_diagonal, combine_importance
from .basins import (
    partition_basins_watershed,
    partition_basins_kmeans,
    compute_basin_scores,
    BasinInfo,
)
from .homology import run_persistent_homology, HomologyResult
from .information_flow import build_flow_weights

logger = logging.getLogger(__name__)


@dataclass
class LayerQuantData:
    """All computed data for one weight layer."""
    name: str
    shape: Tuple[int, ...]
    importance: np.ndarray        # [out, in] importance map
    basins: np.ndarray            # [out, in] basin IDs
    basin_infos: Dict[int, BasinInfo]
    homology: HomologyResult
    flow_weight: float            # layer-level cross-layer sensitivity
    precision_map: Dict[int, int] # basin_id -> bits
    scale_map: Dict[int, float]   # basin_id -> quantization scale


@dataclass
class TQMSHConfig:
    target_bits: int = 4
    min_bits: int = 2
    max_bits: int = 8
    basin_method: str = "watershed"  # "watershed" or "kmeans"
    n_basins_kmeans: int = 20        # only used when basin_method="kmeans"
    use_homology: bool = True
    use_info_flow: bool = True
    importance_type: str = "activation"  # "activation", "fisher", or "combined"
    combined_alpha: float = 0.5          # only for "combined"
    size_alpha: float = 0.3              # basin size exponent in scoring
    flow_gradient_weight: float = 0.5
    mixed_precision: bool = True         # if False: uniform bits, basin-aware scales only
    sym: bool = True                     # symmetric quantization


class TQMSHQuantizer:
    """
    Topological Quantization via Morse-Smale-Homology.

    Usage:
        quantizer = TQMSHQuantizer(config)
        quantizer.calibrate(model, calibration_loader)
        quantized_model = quantizer.quantize(model)
    """

    def __init__(self, config: Optional[TQMSHConfig] = None):
        self.config = config or TQMSHConfig()
        self.layer_data: Dict[str, LayerQuantData] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calibrate(
        self,
        model: nn.Module,
        calibration_loader,
        device: str = "cuda",
    ) -> None:
        """
        Run all analysis passes (importance, basins, homology, flow).
        Must be called before quantize().
        """
        logger.info("TQMSH calibration starting...")
        cfg = self.config

        # 1. Importance scores
        logger.info("  [1/4] Computing importance maps...")
        if cfg.importance_type == "activation":
            importance = compute_activation_hessian(model, calibration_loader, device)
        elif cfg.importance_type == "fisher":
            importance = compute_fisher_diagonal(model, calibration_loader, device)
        else:  # combined
            ah = compute_activation_hessian(model, calibration_loader, device)
            fi = compute_fisher_diagonal(model, calibration_loader, device)
            importance = combine_importance(ah, fi, alpha=cfg.combined_alpha)

        # 2. Layer-wise information flow
        flow_weights: Dict[str, float] = {}
        if cfg.use_info_flow:
            logger.info("  [2/4] Computing information flow...")
            flow_weights = build_flow_weights(
                model, calibration_loader, device, cfg.flow_gradient_weight
            )

        # 3. Per-layer: basins + homology
        logger.info("  [3/4] Computing Morse-Smale basins + persistent homology...")
        linear_layers = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        }

        for name, module in tqdm(linear_layers.items(), desc="Layers"):
            weight_key = f"{name}.weight"
            if weight_key not in importance:
                continue

            imp_tensor = importance[weight_key].cpu().numpy().astype(np.float64)
            # Treat the weight matrix as a 2D importance map
            imp_2d = imp_tensor.reshape(module.weight.shape[0], -1)

            # Basin partitioning
            if cfg.basin_method == "watershed":
                basins, seeds = partition_basins_watershed(imp_2d)
            else:
                basins, seeds = partition_basins_kmeans(imp_2d, cfg.n_basins_kmeans)

            # Basin scores (curvature-weighted importance)
            basin_infos = compute_basin_scores(
                basins, imp_2d, seeds, alpha=cfg.size_alpha
            )

            # Persistent homology
            if cfg.use_homology and len(basin_infos) >= 2:
                homology = run_persistent_homology(basin_infos, basins)
            else:
                from .homology import _fallback_homology
                homology = _fallback_homology(basin_infos, list(basin_infos.keys()))

            flow_w = flow_weights.get(weight_key, 0.5)

            # Precision assignment
            precision_map = self._assign_precision(basin_infos, homology, flow_w)

            # Scale computation
            scale_map = self._compute_scales(
                module.weight.data.float().cpu().numpy().reshape(imp_2d.shape),
                basins,
                precision_map,
            )

            self.layer_data[weight_key] = LayerQuantData(
                name=weight_key,
                shape=tuple(module.weight.shape),
                importance=imp_2d,
                basins=basins,
                basin_infos=basin_infos,
                homology=homology,
                flow_weight=flow_w,
                precision_map=precision_map,
                scale_map=scale_map,
            )

        logger.info("  [4/4] Calibration complete. %d layers prepared.", len(self.layer_data))

    def quantize(self, model: nn.Module) -> nn.Module:
        """
        Apply TQMSH quantization in-place and return the model.

        Call calibrate() first.
        """
        if not self.layer_data:
            raise RuntimeError("Call calibrate() before quantize().")

        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            weight_key = f"{name}.weight"
            if weight_key not in self.layer_data:
                continue

            data = self.layer_data[weight_key]
            W = module.weight.data.float()
            W_2d = W.reshape(data.importance.shape)

            Q_2d = self._quantize_layer(W_2d, data.basins, data.scale_map)
            module.weight.data = Q_2d.reshape(module.weight.shape).to(module.weight.dtype)

        return model

    def get_precision_summary(self) -> Dict[str, Any]:
        """Return per-layer precision statistics for reporting."""
        summary: Dict[str, Any] = {}
        for key, data in self.layer_data.items():
            bits_list = list(data.precision_map.values())
            summary[key] = {
                "n_basins": len(data.basin_infos),
                "mean_bits": float(np.mean(bits_list)) if bits_list else self.config.target_bits,
                "min_bits": int(min(bits_list)) if bits_list else self.config.target_bits,
                "max_bits": int(max(bits_list)) if bits_list else self.config.target_bits,
                "flow_weight": data.flow_weight,
            }
        return summary

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assign_precision(
        self,
        basin_infos: Dict[int, BasinInfo],
        homology: HomologyResult,
        flow_weight: float,
    ) -> Dict[int, int]:
        """
        Assign integer bit-widths to each basin.

        Rules:
          1. Start from homology.min_precision_map (topology-enforced floor)
          2. Rank basins by (importance_score * (1 + flow_weight))
          3. If mixed_precision: allocate extra bits to top-k basins
             staying within the target budget
          4. If not mixed_precision: uniform target bits for all
        """
        cfg = self.config
        precision: Dict[int, int] = {}

        if not cfg.mixed_precision:
            for bid in basin_infos:
                precision[bid] = cfg.target_bits
            return precision

        # Get topology floors
        floors = homology.min_precision_map

        # Rank by adjusted score
        adjusted_scores = {
            bid: info.importance_score * (1.0 + flow_weight)
            for bid, info in basin_infos.items()
        }
        total_score = sum(adjusted_scores.values()) + 1e-12

        # Budget: target_bits * n_weights  (in total bit-tokens)
        n_weights = sum(info.size for info in basin_infos.values())
        total_budget = cfg.target_bits * n_weights

        # Start everyone at min_bits, then allocate remaining budget
        for bid in basin_infos:
            precision[bid] = max(cfg.min_bits, floors.get(bid, cfg.min_bits))

        used = sum(precision[bid] * basin_infos[bid].size for bid in basin_infos)
        remaining = total_budget - used

        if remaining <= 0:
            return precision

        # Greedily add 1-bit increments to highest-score basins
        sorted_basins = sorted(
            basin_infos.keys(),
            key=lambda b: -adjusted_scores[b]
        )

        for bid in sorted_basins:
            size = basin_infos[bid].size
            while precision[bid] < cfg.max_bits:
                if remaining >= size:
                    precision[bid] += 1
                    remaining -= size
                else:
                    break

        return precision

    def _compute_scales(
        self,
        W_2d: np.ndarray,
        basins: np.ndarray,
        precision_map: Dict[int, int],
    ) -> Dict[int, float]:
        """
        Compute per-basin quantization scale:
            scale = max(|W[basin]|) / (2^(bits-1) - 1)
        """
        scales: Dict[int, float] = {}
        for bid, bits in precision_map.items():
            mask = basins == bid
            if not mask.any():
                scales[bid] = 1.0
                continue
            w_abs_max = float(np.abs(W_2d[mask]).max())
            n_levels = 2 ** (bits - 1) - 1
            scales[bid] = w_abs_max / max(n_levels, 1)
        return scales

    def _quantize_layer(
        self,
        W_2d: torch.Tensor,
        basins: np.ndarray,
        scale_map: Dict[int, float],
    ) -> torch.Tensor:
        """
        Quantize a 2D weight matrix basin-by-basin using per-basin scales.
        """
        Q = W_2d.clone()
        basins_t = torch.from_numpy(basins).to(W_2d.device)

        for bid, scale in scale_map.items():
            if scale <= 0:
                continue
            mask = basins_t == bid
            if not mask.any():
                continue
            bits = self.config.target_bits  # used only for clamp range
            n_levels = 2 ** (bits - 1) - 1
            w = W_2d[mask]
            q = torch.clamp(torch.round(w / scale), -n_levels, n_levels) * scale
            Q[mask] = q

        return Q
