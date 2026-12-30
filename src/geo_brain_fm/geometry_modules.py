"""Geometric PyTorch modules: Fourier marginalization, Auto-Sigma, register orthogonalization, and spherical-harmonic pooling."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .fusion import EntropyGatedSPDFusion

__all__ = [
    "AnalyticalFourierMarginalizer",
    "AutoSigmaEstimator",
    "EntropyGatedSPDFusion",
    "RegisterSubspaceOrthogonalizer",
    "SphericalHarmonicMultipolePooler",
]


@lru_cache(maxsize=1)
def _mni305_template() -> torch.Tensor:
    """Standard 10-20/10-10 montage transformed to MNI305 head coordinates in metres."""
    import mne

    names = mne.channels.get_builtin_montages()
    montage = mne.channels.make_standard_montage(
        "colin27_1020" if "colin27_1020" in names else "standard_1020"
    )
    xyz = list(montage.get_positions()["ch_pos"].values())
    to_head = mne.channels.compute_native_head_t(montage)["trans"]
    path = Path(mne.__file__).parent / "data" / "fsaverage" / "fsaverage-trans.fif"
    trans = mne.read_trans(path)["trans"] @ to_head
    return torch.as_tensor(mne.transforms.apply_trans(trans, xyz), dtype=torch.float32)


class AutoSigmaEstimator(nn.Module):
    """Estimate sensor-position mismatch against a reference montage and choose Fourier damping sigma.

    Returns 0 whenever nearest-neighbor RMS displacement is below 1.5 mm so clean
    standard montages pay zero penalty. For displaced EEG montages in paired mode,
    routes to a fixed 10 mm damping anchor matching a paired damped readout head.
    """

    eeg_anchor_m = 0.010
    candidates_m = (0.0, 0.005, 0.010, 0.015, 0.020)
    threshold_m = 0.0015
    maximum_m = 0.025

    def __init__(
        self,
        reference_positions: Any = None,
        *,
        alpha: float = 1 / math.sqrt(3),
        paired_eeg: bool = False,
    ) -> None:
        super().__init__()
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Expected finite positive displacement multiplier")
        self.alpha = float(alpha)
        self.paired_eeg = paired_eeg
        self.register_buffer("reference", torch.empty(0, 3))
        self.register_buffer("norm_stats", torch.empty(0))
        if reference_positions is not None:
            self.fit(reference_positions)

    @staticmethod
    def _xyz(positions: Any) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.as_tensor(positions)
        if pos.ndim not in (2, 3) or pos.shape[-1] not in (3, 8) or min(pos.shape) == 0:
            raise ValueError("Expected nonempty (C,3/8) or (B,C,3/8) positions in metres")
        xyz = pos[..., :3].detach().float().reshape(-1, pos.shape[-2], 3)
        valid = torch.isfinite(xyz).all(-1) & (xyz != 0).any(-1) & (xyz != -0.1).any(-1)
        return xyz, valid

    @torch.no_grad()
    def fit(self, positions: Any) -> AutoSigmaEstimator:
        """Store unique valid 3D sensor coordinates from training recordings."""
        xyz, valid = self._xyz(positions)
        ref = torch.unique(xyz[valid], dim=0)
        if not len(ref):
            raise ValueError("Training montage has no valid reference positions")
        self.reference = ref.to(self.reference.device)
        return self

    @torch.no_grad()
    def rms_displacement(self, positions: Any) -> torch.Tensor:
        """Return nearest-neighbor RMS displacement (metres) per example."""
        xyz, valid = self._xyz(positions)
        ref = self.reference if len(self.reference) else _mni305_template()
        ref = ref.to(xyz.device, dtype=torch.float32)
        queries = xyz.masked_fill(~valid[..., None], 0).reshape(-1, 3)
        with torch.autocast(device_type=xyz.device.type, enabled=False):
            distances = torch.cat(
                [
                    torch.cdist(q, ref, compute_mode="donot_use_mm_for_euclid_dist").amin(1)
                    for q in queries.split(max(1, 2_000_000 // len(ref)))
                ]
            )
        residual = distances.view_as(valid).masked_fill(~valid, 0)
        return (residual.square().sum(1) / valid.sum(1).clamp_min(1)).sqrt()

    def estimate(self, positions: Any) -> torch.Tensor:
        d = self.rms_displacement(positions)
        active = (
            torch.full_like(d, self.eeg_anchor_m)
            if self.paired_eeg
            else (d * self.alpha).clamp_max(self.maximum_m)
        )
        return torch.where(d < self.threshold_m, 0.0, active)

    def forward(self, positions: Any) -> torch.Tensor:
        return self.estimate(positions)

    @torch.no_grad()
    def fit_embeddings(self, embeddings: Any) -> AutoSigmaEstimator:
        z = torch.as_tensor(embeddings).detach().float()
        if z.ndim != 2 or min(z.shape) < 1 or not torch.isfinite(z).all():
            raise ValueError("Supply finite nonempty clean training embeddings (N,D)")
        norms = torch.linalg.vector_norm(z, dim=-1)
        stats = torch.stack((norms.mean(), norms.std(unbiased=False).clamp_min(1e-8)))
        self.norm_stats = stats.to(self.norm_stats.device)
        return self

    def select(self, candidates: torch.Tensor) -> torch.Tensor:
        """Select the candidate sigma whose embedding norm best matches clean training norms."""
        if self.norm_stats.numel() != 2:
            raise RuntimeError("Call fit_embeddings on clean training embeddings first")
        if (
            candidates.ndim != 3
            or candidates.shape[0] != len(self.candidates_m)
            or min(candidates.shape) == 0
        ):
            raise ValueError("Expected (5,B,D) candidate embeddings")
        norms = torch.linalg.vector_norm(candidates.float(), dim=-1)
        if not torch.isfinite(norms).all():
            raise ValueError("Nonfinite candidate norm")
        mu, sd = self.norm_stats.to(norms.device)
        return ((norms - mu) / sd).abs().argmin(0)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("reference", "norm_stats"):
            if prefix + name in state_dict:
                current = getattr(self, name)
                setattr(self, name, current.new_empty(state_dict[prefix + name].shape))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class AnalyticalFourierMarginalizer(nn.Module):
    """Exact closed-form Gaussian marginalization of 3D sinusoidal position encodings.

    Under isotropic 3D position uncertainty delta ~ N(0, sigma_m^2 I_3):
        E[sin(w_k * (x + delta))] = exp(-0.5 * (w_k * sigma_m)^2) * sin(w_k * x)
        E[cos(w_k * (x + delta))] = exp(-0.5 * (w_k * sigma_m)^2) * cos(w_k * x)
    where w_k = 2 * pi * coordinate_scale * f_k.
    """

    def __init__(
        self,
        *,
        frequencies: torch.Tensor,
        coordinate_scale: float = 5.0,
        hidden_dim: int | None = None,
        n_spatial_dims: int = 3,
        sigma_m: float = 0.015,
        learnable: bool = False,
    ) -> None:
        super().__init__()
        if frequencies.ndim != 1 or frequencies.numel() == 0 or not torch.isfinite(frequencies).all():
            raise ValueError("frequencies must be a finite nonempty vector")
        if not math.isfinite(sigma_m) or sigma_m < 0 or (learnable and sigma_m == 0):
            raise ValueError("Expected a nonnegative finite sigma_m, positive if learnable")
        self.register_buffer("frequencies", frequencies.detach().float().clone())
        self.coordinate_scale = float(coordinate_scale)
        self.n_spatial_dims = int(n_spatial_dims)
        self.hidden_dim = (
            int(hidden_dim) if hidden_dim is not None else int(2 * n_spatial_dims * len(frequencies))
        )
        initial = self.frequencies.new_tensor(sigma_m)
        if learnable:
            self.log_sigma = nn.Parameter(initial.log())
        else:
            self.register_buffer("fixed_sigma", initial)

    @property
    def sigma_m(self) -> torch.Tensor:
        return self.log_sigma.exp() if hasattr(self, "log_sigma") else self.fixed_sigma

    def damping_weights(self, sigma: torch.Tensor | None = None) -> torch.Tensor:
        """Compute per-frequency Gaussian damping exp(-0.5 * (2*pi*s*f_k*sigma)^2)."""
        omega = 2.0 * math.pi * self.coordinate_scale * self.frequencies
        scale = self.sigma_m if sigma is None else sigma.reshape(-1, 1, 1, 1)
        return torch.exp(-0.5 * (omega * scale) ** 2)

    def forward(self, coordinates: torch.Tensor, sigma: torch.Tensor | None = None) -> torch.Tensor:
        """Compute marginalized Fourier PE for coordinates (B, C, 3) -> (B, C, hidden_dim)."""
        if coordinates.ndim != 3 or coordinates.shape[-1] != self.n_spatial_dims:
            raise ValueError(f"Expected (B,C,{self.n_spatial_dims}) coordinates")
        coords = coordinates.float()
        angles = 2.0 * math.pi * self.coordinate_scale * coords.unsqueeze(-1) * self.frequencies
        damp = self.damping_weights(sigma)
        sin_e = angles.sin() * damp
        cos_e = angles.cos() * damp
        emb = torch.cat([sin_e, cos_e], dim=-1).flatten(2)
        if emb.shape[-1] < self.hidden_dim:
            emb = nn.functional.pad(emb, (0, self.hidden_dim - emb.shape[-1]))
        return emb[..., : self.hidden_dim]

    @classmethod
    def wrap_ubm_space_module(
        cls,
        space_mod: nn.Module,
        *,
        sigma_m: float = 0.015,
        learnable: bool = False,
    ) -> nn.Module:
        """Wrap Meta UBM's channel position embedding module in a deepcopy-safe way."""
        return _MarginalizedUBMSpaceEmbed(space_mod, sigma_m=sigma_m, learnable=learnable)


try:
    from neuraltrain.pretrain.pos_embedding import (
        _PositionalEmbeddingModule as _UBMPEBase,
    )
except ImportError:
    _UBMPEBase = nn.Module  # type: ignore[misc, assignment]


class _MarginalizedUBMSpaceEmbed(_UBMPEBase):  # type: ignore[valid-type, misc]
    """Deepcopy-safe and isinstance-safe wrapper around UBM's channel position embedder."""

    def __init__(
        self, base_space: nn.Module, *, sigma_m: float = 0.015, learnable: bool = False
    ) -> None:
        super().__init__()
        self.base_space = base_space
        self.auto_coord: AutoSigmaEstimator | None = None
        self.override_m: float | None = None
        freqs = getattr(base_space, "frequencies", None)
        if freqs is None:
            raise TypeError(
                f"Expected UBM space embed with .frequencies buffer, got {type(base_space)}"
            )
        self.marginalizer = AnalyticalFourierMarginalizer(
            frequencies=freqs,
            coordinate_scale=float(getattr(base_space, "coordinate_scale", 5.0)),
            hidden_dim=int(getattr(base_space, "hidden", 128)),
            n_spatial_dims=int(getattr(base_space, "n_spatial_dims", 3)),
            sigma_m=sigma_m,
            learnable=learnable,
        )

    def add(self, tokens: Any, dim_name: str) -> Any:
        from neuralset.extractors import ChannelPositions
        from neuraltrain.pretrain import named

        channel_positions = tokens.dim_positions.get(dim_name)
        if channel_positions is None:
            raise ValueError(f"ChannelPositionEmbeddings requires positions for {dim_name!r}")
        coords = channel_positions.to(device=tokens.tensor.device, dtype=torch.float32)
        invalid = (coords == ChannelPositions.INVALID_VALUE).all(dim=-1)
        sigma = None
        if self.override_m is not None:
            if self.override_m == 0:
                return self.base_space.add(tokens, dim_name)
            sigma = coords.new_tensor(self.override_m)
        elif self.auto_coord is not None:
            sigma = self.auto_coord.estimate(coords)
            if not sigma.any():
                return self.base_space.add(tokens, dim_name)
        emb = self.marginalizer(coords, sigma)
        emb = emb.masked_fill(invalid.unsqueeze(-1), 0.0)
        unk = getattr(self.base_space, "unknown", None)
        if unk is not None:
            is_unk = (coords == 0).all(dim=-1).unsqueeze(-1)
            emb = torch.where(is_unk, unk.to(emb.dtype), emb)
        emb = emb.to(tokens.tensor.dtype)

        batch, channels = coords.shape[:2]
        original_dims = tokens.dims
        other_dims = tokens.dims_except(named.BATCH, dim_name, named.HIDDEN)
        aligned = tokens.align_to(named.BATCH, dim_name, *other_dims, named.HIDDEN)
        shape = (batch, channels, *([1] * len(other_dims)), emb.shape[-1])
        out = aligned.like(aligned.tensor + emb.reshape(shape))
        return out.align_to(*original_dims)


class RegisterSubspaceOrthogonalizer(nn.Module):
    """Project patch tokens orthogonally to the span of transformer register tokens."""

    def __init__(self, *, alpha: float = 1.0, eps: float = 1e-6) -> None:
        super().__init__()
        if not 0 <= alpha <= 1 or eps <= 0:
            raise ValueError("Expected 0 <= alpha <= 1 and positive eps")
        self.alpha = float(alpha)
        self.eps = float(eps)

    def extra_repr(self) -> str:
        return f"alpha={self.alpha}, eps={self.eps}, projection_dtype=float32"

    def forward(self, patch_tokens: torch.Tensor, register_tokens: torch.Tensor) -> torch.Tensor:
        """Project patch_tokens (B, ..., D) orthogonally to register_tokens (B, K, D)."""
        orig_shape = patch_tokens.shape
        orig_dtype = patch_tokens.dtype
        bsz = orig_shape[0]
        dim = orig_shape[-1]

        with torch.autocast(device_type=patch_tokens.device.type, enabled=False):
            H = patch_tokens.reshape(bsz, -1, dim).float()
            R = register_tokens.float()
            gram = torch.bmm(R, R.transpose(1, 2))
            evals, evecs = torch.linalg.eigh(gram)
            cutoff = self.eps * evals[..., -1:].clamp_min(0)
            inv_sqrt = torch.where(
                evals > cutoff, evals.clamp_min(torch.finfo(evals.dtype).tiny).rsqrt(), 0.0
            )
            Q = torch.bmm((evecs * inv_sqrt.unsqueeze(1)).transpose(1, 2), R)
            proj = torch.bmm(torch.bmm(H, Q.transpose(1, 2)), Q)
            out = H - self.alpha * proj
            return out.reshape(orig_shape).to(orig_dtype)


class SphericalHarmonicMultipolePooler(nn.Module):
    """Project channel tokens onto real spherical harmonics up to degree 2 (monopole + dipole + quadrupole).

    Prevents flat spatial averaging from canceling opposite-polarity tangential MEG dipoles.
    Set ``invariant=True`` to take degree-wise Euclidean norms for SO(3) rotation invariance.
    """

    def __init__(self, *, max_degree: int = 2, eps: float = 1e-8, invariant: bool = False) -> None:
        super().__init__()
        if max_degree not in (0, 1, 2) or eps <= 0:
            raise ValueError("Expected max_degree in {0,1,2} and positive eps")
        self.max_degree = max_degree
        self.eps = eps
        self.invariant = invariant

    @property
    def n_modes(self) -> int:
        """Number of spatial output modes."""
        return self.max_degree + 1 if self.invariant else (self.max_degree + 1) ** 2

    def basis(
        self, channel_positions: torch.Tensor, valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return signed real spherical-harmonic basis modes of shape (B, C, M)."""
        if channel_positions.ndim != 3 or channel_positions.shape[-1] < 3:
            raise ValueError("Expected channel_positions (B,C,P) with P >= 3")
        xyz = channel_positions[..., :3].float()
        if valid is None:
            valid = torch.ones_like(xyz[..., 0], dtype=torch.bool)
        xyz = xyz.masked_fill(~valid[..., None], 0)
        center = xyz.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)[..., None]
        u = nn.functional.normalize(xyz - center, dim=-1, eps=self.eps)
        x, y, z = u.unbind(-1)
        cols = [torch.ones_like(x)]
        if self.max_degree >= 1:
            cols.extend(math.sqrt(3) * v for v in (x, y, z))
        if self.max_degree >= 2:
            k = math.sqrt(15)
            cols.extend(
                (
                    k * x * y,
                    k * y * z,
                    math.sqrt(5) / 2 * (2 * z * z - x * x - y * y),
                    k * x * z,
                    k / 2 * (x * x - y * y),
                )
            )
        return torch.stack(cols, dim=-1).masked_fill(~valid[..., None], 0)

    def forward(
        self,
        tokens: torch.Tensor,
        channel_positions: torch.Tensor,
        *,
        preserve_time: bool = True,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool (B, C, T, D) tokens to (B, T, M*D) or (B, M*D), skipping masked patches."""
        if (
            tokens.ndim != 4
            or tokens.shape[:2] != channel_positions.shape[:2]
            or min(tokens.shape) == 0
        ):
            raise ValueError("Expected nonempty (B,C,T,D) tokens and matching channel positions")
        if valid is None:
            valid = torch.ones_like(tokens[..., 0], dtype=torch.bool)
        elif valid.shape != tokens.shape[:3]:
            raise ValueError("Expected valid mask (B,C,T)")
        modes = self.basis(channel_positions, valid.any(dim=-1)).to(tokens.dtype)
        pooled = torch.einsum("bcm,bctd->btmd", modes, tokens.masked_fill(~valid[..., None], 0))
        pooled = pooled / valid.sum(1).clamp_min(1)[..., None, None]
        if not preserve_time:
            present = valid.any(dim=1)
            pooled = pooled.sum(1) / present.sum(1).clamp_min(1)[:, None, None]
        if self.invariant:
            parts = [pooled[..., :1, :]]
            for degree in range(1, self.max_degree + 1):
                block = pooled[..., degree**2 : (degree + 1) ** 2, :]
                parts.append(torch.linalg.vector_norm(block, dim=-2, keepdim=True))
            pooled = torch.cat(parts, dim=-2)
        return pooled.flatten(-2)
