"""Drop-in feature adapter for Meta Universal Brain (UBM) EEG and MEG encoders."""

from __future__ import annotations

import copy
import hashlib
import math
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from .alignment import BiophysicsRegime, get_regime_policy
from .geometry_modules import (
    AnalyticalFourierMarginalizer,
    AutoSigmaEstimator,
    RegisterSubspaceOrthogonalizer,
    SphericalHarmonicMultipolePooler,
)


class GeoBrainFMAdapter(nn.Module):
    """Wrap a copy of a Universal Brain encoder without mutating the original.

    Handles coordinate-uncertainty damping (Auto-Sigma), optional register-token
    intervention, and dipole-preserving spherical-harmonic pooling for MEG.
    Layer numbers are 1-based. Pass ``register_knockout_from_layer=None`` to
    disable register knockout for any regime.
    """

    def __init__(
        self,
        encoder: nn.Module,
        *,
        device_modality: Literal["eeg", "meg"] | None = None,
        regime: BiophysicsRegime = "within_subject_eeg",
        fourier_sigma_m: float
        | Literal["auto", "auto_coord", "auto_manifold", "multiscale"] = "auto",
        reference_positions: Any = None,
        coord_alpha: float = 1 / math.sqrt(3),
        learnable_sigma: bool = False,
        register_ortho_alpha: float = 0.0,
        register_knockout_from_layer: int | None | Literal["policy"] = "policy",
        use_multipole_pooling: bool | None = None,
        multipole_degree: int = 2,
        multipole_invariant: bool = False,
    ) -> None:
        super().__init__()
        if regime == "micro_spikes":
            raise ValueError("Use policy.align_latents for spike embeddings")
        self.policy = get_regime_policy(
            regime,
            depth=len(encoder.model.encoder.layers),
            width=int(encoder.model.config.encoder_dim),
            register_ortho_alpha=register_ortho_alpha,
        )
        expected = "meg" if regime == "meg_dipole_preserving" else "eeg"
        if device_modality is not None and device_modality != expected:
            raise ValueError(f"{regime} expects device_modality={expected!r}")
        self.device_modality = expected
        self.encoder = copy.deepcopy(encoder)
        self.time_patch_size = int(self.encoder.time_patch_size)
        model = self.encoder.model
        self.n_registers = int(model.config.n_register_tokens)
        spaces = model.tokenizers[expected].encoder_pos_embeds
        space = spaces["space"]
        self.position_width = (
            3 if expected == "eeg" else 3 + int(getattr(space, "n_sensor_features", 5))
        )
        dynamic = isinstance(fourier_sigma_m, str)
        if dynamic and fourier_sigma_m not in ("auto", "auto_coord", "auto_manifold", "multiscale"):
            raise ValueError("Unknown Fourier marginalization mode")
        sigma = 0.0 if dynamic else float(fourier_sigma_m)
        if not math.isfinite(sigma) or sigma < 0 or (sigma == 0 and learnable_sigma):
            raise ValueError("sigma must be finite and nonnegative, strictly positive if learned")
        self.fourier_sigma_m = fourier_sigma_m
        self.policy = replace(self.policy, fourier_sigma_m=fourier_sigma_m)
        self.learnable_sigma = learnable_sigma
        self._gate = None
        if sigma or dynamic:
            pe = space if expected == "eeg" else space.positions
            wrapped = AnalyticalFourierMarginalizer.wrap_ubm_space_module(
                pe, sigma_m=sigma, learnable=learnable_sigma
            )
            if fourier_sigma_m in ("auto", "auto_coord"):
                paired = expected == "eeg" and fourier_sigma_m == "auto"
                if paired and coord_alpha != 1 / math.sqrt(3):
                    raise ValueError(
                        "Use auto_coord to change the continuous displacement multiplier"
                    )
                wrapped.auto_coord = AutoSigmaEstimator(
                    reference_positions, alpha=coord_alpha, paired_eeg=paired
                )
            elif dynamic:
                self._gate = AutoSigmaEstimator(reference_positions, alpha=coord_alpha)
            if expected == "eeg":
                spaces["space"] = wrapped
            else:
                space.positions = wrapped

        start = (
            self.policy.register_knockout_from_layer
            if register_knockout_from_layer == "policy"
            else register_knockout_from_layer
        )
        if start is not None and (
            type(start) is not int or not 1 <= start <= len(model.encoder.layers)
        ):
            raise ValueError(
                "register_knockout_from_layer must be a one-based layer index or None"
            )
        self.register_knockout_from_layer = start
        self.use_register_ortho = self.policy.apply_register_ortho
        self.reg_ortho = RegisterSubspaceOrthogonalizer(alpha=self.policy.register_ortho_alpha)
        self.use_multipole = (
            self.policy.use_multipole_pooling
            if use_multipole_pooling is None
            else bool(use_multipole_pooling)
        )
        self.multipole = SphericalHarmonicMultipolePooler(
            max_degree=multipole_degree, invariant=multipole_invariant
        )
        self.train(encoder.training)

    @property
    def _space(self) -> nn.Module:
        space = self.encoder.model.tokenizers[self.device_modality].encoder_pos_embeds["space"]
        return space if self.device_modality == "eeg" else space.positions

    @property
    def estimator(self) -> AutoSigmaEstimator:
        if self._gate is not None:
            return self._gate
        if self.fourier_sigma_m in ("auto", "auto_coord"):
            return self._space.auto_coord
        raise ValueError("A fixed sigma does not need a training reference")

    def fit_reference(self, *, positions: Any = None, embeddings: Any = None) -> GeoBrainFMAdapter:
        """Bind calibration positions or clean training embeddings explicitly."""
        if positions is None and embeddings is None:
            raise ValueError("Supply training positions or clean training embeddings")
        if positions is not None:
            self.estimator.fit(positions)
        if embeddings is not None:
            self.estimator.fit_embeddings(embeddings)
        return self

    def forward_with_heads(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        clean_head: nn.Module,
        shifted_head: nn.Module | None = None,
    ) -> torch.Tensor:
        """Run one encoder pass and route each example to its matched readout head.

        For EEG with ``fourier_sigma_m="auto"``, train ``clean_head`` on features
        encoded at ``sigma=0`` and ``shifted_head`` on the same training split
        encoded at ``sigma=0.010`` (10 mm). Clean montages use ``clean_head``
        with zero loss; shifted montages automatically use ``shifted_head``.
        MEG uses ``clean_head`` alone.
        """
        if self.fourier_sigma_m != "auto":
            raise ValueError("Paired readouts require fourier_sigma_m='auto'")
        if self.device_modality == "meg":
            return clean_head(self(x, channel_positions))
        mask = self.estimator.estimate(channel_positions) > 0
        if not mask.any():
            return clean_head(self(x, channel_positions))
        if shifted_head is None:
            raise ValueError("A displaced EEG montage needs the 10 mm training head")
        features = self(x, channel_positions)
        mask = mask.to(features.device)
        if mask.all():
            return shifted_head(features)
        z0, z1 = clean_head(features[~mask]), shifted_head(features[mask])
        if z0.shape[1:] != z1.shape[1:] or z0.dtype != z1.dtype:
            raise ValueError("Incompatible paired head outputs")
        out = z0.new_empty((len(x), *z0.shape[1:]))
        out[~mask], out[mask] = z0, z1
        return out

    def _reference_key(self) -> str:
        if not isinstance(self.fourier_sigma_m, str):
            return "fixed"
        est = self.estimator
        h = hashlib.sha256(
            str((est.alpha, est.paired_eeg, est.threshold_m, est.eeg_anchor_m)).encode()
        )
        for v in (est.reference, est.norm_stats):
            h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    @staticmethod
    def with_recording_airm_ra(
        data: Any,
        path: str | Path,
        *,
        calibration: Literal["train_only", "offline_subject"] = "train_only",
    ) -> dict[str, str]:
        """Fit and save a NeuralSet/NeuralBench EEG whitening manifest and return config overrides."""
        from .recording import recording_airm_overrides

        return recording_airm_overrides(data, path, calibration=calibration)

    def extra_repr(self) -> str:
        """Include configuration and reference digest so feature caches stay keyed properly."""
        return (
            f"regime={self.policy.regime}, device_modality={self.device_modality}, "
            f"reference={self._reference_key()}, fourier_sigma_m={self.fourier_sigma_m}, "
            f"learnable_sigma={self.learnable_sigma}, "
            f"register_ortho_alpha={self.reg_ortho.alpha}, "
            f"register_knockout_from_layer={self.register_knockout_from_layer}, "
            f"use_multipole_pooling={self.use_multipole}, "
            f"multipole_degree={self.multipole.max_degree}, "
            f"multipole_invariant={self.multipole.invariant}"
        )

    def _positions(self, pos: torch.Tensor) -> torch.Tensor:
        if self.device_modality == "meg" and pos.shape[-1] == 3:
            from neuralset.extractors import ChannelPositions

            invalid = (pos == ChannelPositions.INVALID_VALUE).all(dim=-1, keepdim=True)
            pos = nn.functional.pad(pos, (0, self.position_width - 3))
            pos = pos.masked_fill(invalid, ChannelPositions.INVALID_VALUE)
        if pos.shape[-1] != self.position_width:
            raise ValueError(f"Expected {self.position_width} sensor features, got {pos.shape[-1]}")
        return pos

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        *,
        return_tokens: bool = False,
    ) -> torch.Tensor:
        """Encode (B, C, samples) and (B, C, 3 or 8) into (B, features) or (B, C, patches, D)."""
        if (
            x.ndim != 3
            or min(x.shape) == 0
            or channel_positions.ndim != 3
            or x.shape[:2] != channel_positions.shape[:2]
        ):
            raise ValueError("Expected matching nonempty x (B,C,T) and channel_positions (B,C,P)")
        if self.fourier_sigma_m in ("auto_manifold", "multiscale"):
            return self._sweep(x, channel_positions, return_tokens)
        return self._encode(x, channel_positions, return_tokens)

    def _sweep(self, x: torch.Tensor, pos: torch.Tensor, return_tokens: bool) -> torch.Tensor:
        gate = self.estimator
        manifold = self.fourier_sigma_m == "auto_manifold"
        if manifold and not gate.norm_stats.numel():
            raise RuntimeError("Call fit_embeddings on clean training embeddings first")
        scales = gate.candidates_m if manifold else (0.0, 0.015)
        outputs, pooled = [], []
        space = self._space
        previous = space.override_m
        try:
            for scale in scales:
                space.override_m = scale
                if return_tokens and manifold:
                    patches, features = self._encode(x, pos, True, also_pool=True)
                    outputs.append(patches)
                    pooled.append(features)
                else:
                    outputs.append(self._encode(x, pos, return_tokens))
        finally:
            space.override_m = previous
        if not manifold:
            return (outputs[0] + outputs[1]) * 0.5
        values = torch.stack(outputs)
        best = gate.select(torch.stack(pooled) if return_tokens else values)
        return values[best, torch.arange(len(x), device=best.device)]

    def _encode(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        return_tokens: bool,
        *,
        also_pool: bool = False,
    ) -> Any:
        device = next(self.encoder.parameters()).device
        x = nn.functional.pad(x.to(device), (0, -x.shape[-1] % self.time_patch_size))
        pos = self._positions(channel_positions.to(device))
        batch, channels, samples = x.shape
        steps = samples // self.time_patch_size
        n_patch = channels * steps
        transformer = self.encoder.model.encoder
        layers = transformer.layers
        masks: list[torch.Tensor] = []
        registers: list[torch.Tensor] = []
        packed_reg: torch.Tensor | None = None

        def layout(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            nonlocal packed_reg
            seq = args[0]
            mask = kwargs.get("mask", args[1] if len(args) > 1 else None)
            valid = seq.new_ones(seq.shape[:2], dtype=torch.bool) if mask is None else mask.bool()
            if valid.shape[1] != n_patch + self.n_registers:
                raise RuntimeError("Unexpected UBM patch/register layout")
            masks.append(valid[:, :n_patch])
            if self.use_register_ortho or self.register_knockout_from_layer is not None:
                is_reg = torch.zeros_like(valid)
                is_reg[:, n_patch:] = True
                packed_reg = is_reg[valid]

        def knockout(_mod: nn.Module, _args: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
            if packed_reg is None or out.shape[:2] != (1, packed_reg.numel()):
                raise RuntimeError("Unexpected packed UBM register layout")
            return out.masked_fill(packed_reg[None, :, None], 0.0)

        def collect(_mod: nn.Module, _args: tuple[Any, ...], out: torch.Tensor) -> None:
            if packed_reg is None or out.shape[:2] != (1, packed_reg.numel()):
                raise RuntimeError("Unexpected packed UBM register layout")
            reg = out[0, packed_reg].reshape(masks[-1].shape[0], self.n_registers, out.shape[-1])
            norm = getattr(transformer, "norm", None)
            registers.append(norm(reg) if norm is not None else reg)

        with ExitStack() as stack:
            stack.enter_context(transformer.register_forward_pre_hook(layout, with_kwargs=True))
            if self.register_knockout_from_layer is not None:
                for i in range(self.register_knockout_from_layer - 1, len(layers)):
                    stack.enter_context(layers[str(i)].register_forward_hook(knockout))
            if self.use_register_ortho:
                stack.enter_context(layers[str(len(layers) - 1)].register_forward_hook(collect))
            raw = self.encoder(x=x, channel_positions=pos)
        if raw.ndim != 3 or raw.shape[:2] != (batch, n_patch):
            raise RuntimeError(
                f"Expected UBM output ({batch}, {n_patch}, D), got {tuple(raw.shape)}"
            )
        patch = raw.reshape(batch, channels, steps, -1)
        valid = torch.cat(masks).reshape(batch, channels, steps)
        if self.use_register_ortho:
            patch = self.reg_ortho(patch, torch.cat(registers))
        patch = patch.masked_fill(~valid[..., None], 0)
        if return_tokens and not also_pool:
            return patch
        if self.use_multipole:
            features = self.multipole(patch, pos, preserve_time=False, valid=valid)
        else:
            flat = patch.flatten(1, 2)
            real = (flat.abs().amax(-1, keepdim=True) > 0).to(flat.dtype)
            features = (flat * real).sum(1) / real.sum(1).clamp_min(1)
        return (patch, features) if also_pool else features
