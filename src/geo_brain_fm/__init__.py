"""Geometric operators for EEG/MEG foundation models. PyTorch is loaded lazily."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .alignment import (
    BiophysicsRegime,
    LatentSessionAligner,
    RegimePolicy,
    SymmetricAIRMAligner,
    get_regime_policy,
)
from .fusion import EntropyGatedSPDFusion
from .recipe import GeoBrainFM_v02_Frozen, GeoBrainRecipe

__version__ = "0.2.0"

if TYPE_CHECKING:
    from .adapter import GeoBrainFMAdapter
    from .geometry_modules import (
        AnalyticalFourierMarginalizer,
        AutoSigmaEstimator,
        RegisterSubspaceOrthogonalizer,
        SphericalHarmonicMultipolePooler,
    )
    from .readout import FrozenRidgeHead

__all__ = [
    "AnalyticalFourierMarginalizer",
    "AutoSigmaEstimator",
    "BiophysicsRegime",
    "EntropyGatedSPDFusion",
    "FrozenRidgeHead",
    "GeoBrainFMAdapter",
    "GeoBrainFM_v02_Frozen",
    "GeoBrainRecipe",
    "LatentSessionAligner",
    "RegimePolicy",
    "RegisterSubspaceOrthogonalizer",
    "SphericalHarmonicMultipolePooler",
    "SymmetricAIRMAligner",
    "get_regime_policy",
]


def __getattr__(name: str) -> Any:
    if name == "GeoBrainFMAdapter":
        from .adapter import GeoBrainFMAdapter

        return GeoBrainFMAdapter
    if name == "FrozenRidgeHead":
        from .readout import FrozenRidgeHead

        return FrozenRidgeHead
    if name in (
        "AnalyticalFourierMarginalizer",
        "AutoSigmaEstimator",
        "RegisterSubspaceOrthogonalizer",
        "SphericalHarmonicMultipolePooler",
    ):
        from . import geometry_modules

        return getattr(geometry_modules, name)
    raise AttributeError(name)
