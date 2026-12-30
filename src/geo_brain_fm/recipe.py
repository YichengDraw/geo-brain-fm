"""Convenience recipe for setting up GeoBrainFMAdapter, readouts, and backbone-specific scaling."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar, Literal

import numpy as np

from .alignment import (
    BiophysicsRegime,
    RegimePolicy,
    SymmetricAIRMAligner,
    get_regime_policy,
)


@dataclass(frozen=True)
class GeoBrainRecipe:
    """Automatic regime selection and helper wrappers for EEG and MEG foundation models.

    Selects ``within_subject_eeg``, ``clinical_subject_eeg``, or ``meg_dipole_preserving``
    solely from modality and whether training labels vary within each subject.

    Note: ``fit_whitener`` fits a single training-set-only whitener. When 16–60 s of
    unlabeled EEG per new subject is available on within-subject tasks (e.g. motor
    imagery or cognitive workload), prefer per-subject alignment via
    ``SymmetricAIRMAligner().fit_transform_grouped(...)`` directly.
    """

    regime: BiophysicsRegime
    ridge_alpha: ClassVar[float] = 100.0
    fourier_sigma_m: ClassVar[Literal["auto"]] = "auto"
    max_calibration_windows: ClassVar[int] = 32
    backbone: ClassVar[str] = "facebook/universal-brain-base"

    @classmethod
    def from_training(
        cls, modality: Literal["eeg", "meg"], subjects: np.ndarray, y: np.ndarray
    ) -> GeoBrainRecipe:
        subjects, y = np.asarray(subjects), np.asarray(y)
        if subjects.ndim != 1 or not len(subjects) or subjects.shape != y.shape:
            raise ValueError("Supply one subject and label per training window")
        labels: dict[Any, set[Any]] = {}
        for subject, label in zip(subjects.tolist(), y.tolist(), strict=True):
            for value in (subject, label):
                if (
                    value is None
                    or value == ""
                    or (isinstance(value, float) and not np.isfinite(value))
                ):
                    raise ValueError("Missing training subject or label")
            labels.setdefault(subject, set()).add(label)
        if modality == "meg":
            return cls("meg_dipole_preserving")
        if modality != "eeg":
            raise ValueError("Supported modalities are 'eeg' and 'meg'")
        return cls(
            "clinical_subject_eeg"
            if all(len(v) == 1 for v in labels.values())
            else "within_subject_eeg"
        )

    @property
    def policy(self) -> RegimePolicy:
        return replace(
            get_regime_policy(self.regime, depth=12, width=768),
            fourier_sigma_m="auto",
            apply_latent_zscore=False,
            preserve_time_axis=False,
        )

    def fit_whitener(self, X_train: np.ndarray, subjects_train: np.ndarray) -> np.ndarray | None:
        """Fit a single training-split whitener (returns None for clinical EEG and MEG)."""
        if not self.policy.apply_sensor_airm_ra:
            return None
        ids = np.asarray(subjects_train)
        if X_train.ndim != 3 or ids.shape != (len(X_train),) or not len(ids):
            raise ValueError("Expected training windows (N,C,T) with matching subject IDs")
        selected = []
        for subject in np.unique(ids):
            rows = np.flatnonzero(ids == subject)
            n = min(self.max_calibration_windows, len(rows))
            selected.append(rows[np.linspace(0, len(rows) - 1, n, dtype=int)])
        return SymmetricAIRMAligner(shrink=0.05).fit_whitener(X_train[np.concatenate(selected)])

    def adapter(self, enc: Any, reference_positions: Any) -> Any:
        """Wrap a Meta UBM encoder with Auto-Sigma bound to the training montage."""
        from .adapter import GeoBrainFMAdapter

        return (
            GeoBrainFMAdapter(
                enc,
                regime=self.regime,
                reference_positions=reference_positions,
                fourier_sigma_m=self.fourier_sigma_m,
            )
            .eval()
            .requires_grad_(False)
        )

    def fit_readout(self, embeddings: np.ndarray, labels: np.ndarray) -> Any:
        """Fit a class-balanced ridge readout module on training embeddings."""
        from .readout import FrozenRidgeHead

        return FrozenRidgeHead.fit(embeddings, labels, alpha=self.ridge_alpha)

    def prepare_sensors(
        self,
        X: np.ndarray,
        whitener: np.ndarray | None,
        *,
        backbone: Literal["ubm", "reve", "cbramod", "labram"] = "ubm",
    ) -> np.ndarray:
        """Apply a fitted whitener with amplitude scaling matched to each EEG foundation model."""
        if backbone not in ("ubm", "reve", "cbramod", "labram"):
            raise ValueError("Unknown backbone")
        if self.regime == "meg_dipole_preserving" and backbone != "ubm":
            raise ValueError("Only UBM supports MEG in prepare_sensors")
        if X.ndim != 3 or min(X.shape) == 0 or not np.isfinite(X).all():
            raise ValueError("Supply finite (N,C,T) windows")
        if self.policy.apply_sensor_airm_ra != (whitener is not None):
            raise ValueError("Provide a whitener only for within_subject_eeg")
        if whitener is None:
            return X.copy()
        aligned = SymmetricAIRMAligner().transform_recording(X, whitener)
        if backbone == "reve":
            return aligned.clip(-15, 15)
        if backbone in ("cbramod", "labram"):
            return (aligned * 0.25).clip(-20, 20)
        return aligned


# Backward-compatible alias
GeoBrainFM_v02_Frozen = GeoBrainRecipe
