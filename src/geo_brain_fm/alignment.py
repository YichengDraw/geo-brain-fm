"""Recording-wise symmetric Riemannian whitening, latent alignment, and regime policies."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

BiophysicsRegime = Literal[
    "within_subject_eeg",
    "clinical_subject_eeg",
    "between_subject_clinical_eeg",
    "meg_dipole_preserving",
    "micro_spikes",
]


@dataclass(frozen=True)
class RegimePolicy:
    """Default geometric settings for a neural recording modality and task structure."""

    regime: BiophysicsRegime
    apply_sensor_airm_ra: bool
    fourier_sigma_m: float | Literal["auto", "auto_coord", "auto_manifold", "multiscale"]
    register_ortho_alpha: float
    register_knockout_from_layer: int | None
    use_multipole_pooling: bool
    preserve_time_axis: bool
    apply_latent_zscore: bool
    rationale: str

    @property
    def apply_register_ortho(self) -> bool:
        """Whether to project output patches orthogonally to register tokens."""
        return self.register_ortho_alpha > 0

    def align_sensors(
        self,
        X: np.ndarray,
        subjects: np.ndarray,
        sessions: np.ndarray | None = None,
        *,
        causal_n_windows: int | None = None,
    ) -> np.ndarray:
        """Apply sensor-space symmetric Riemannian alignment to (N, C, T) windows if enabled."""
        if self.regime == "micro_spikes":
            raise ValueError("Use align_latents on spike embeddings")
        if self.apply_sensor_airm_ra:
            return SymmetricAIRMAligner().fit_transform_grouped(
                X, subjects, sessions, causal_n_windows=causal_n_windows
            )
        return _array(X, 3).copy()

    def align_latents(
        self,
        Z: np.ndarray,
        subjects: np.ndarray,
        sessions: np.ndarray | None = None,
        *,
        causal_n_windows: int | None = None,
    ) -> np.ndarray:
        """Apply per-recording latent normalization to (N, D) features if enabled."""
        if self.apply_latent_zscore:
            return LatentSessionAligner().transform_grouped(
                Z, subjects, sessions, causal_n_windows=causal_n_windows
            )
        return _array(Z, 2).copy()


_REGIME_POLICIES: dict[BiophysicsRegime, RegimePolicy] = {
    "within_subject_eeg": RegimePolicy(
        regime="within_subject_eeg",
        apply_sensor_airm_ra=True,
        fourier_sigma_m=0.010,
        register_ortho_alpha=0.0,
        register_knockout_from_layer=None,
        use_multipole_pooling=False,
        preserve_time_axis=True,
        apply_latent_zscore=True,
        rationale="Labels vary within a person (e.g. motor imagery, cognitive state); use symmetric spatial whitening.",
    ),
    "clinical_subject_eeg": RegimePolicy(
        regime="clinical_subject_eeg",
        apply_sensor_airm_ra=False,
        fourier_sigma_m=0.015,
        register_ortho_alpha=0.0,
        register_knockout_from_layer=None,
        use_multipole_pooling=False,
        preserve_time_axis=False,
        apply_latent_zscore=False,
        rationale="Labels are patient-level (e.g. clinical diagnosis); preserve between-subject covariance and amplitude.",
    ),
    "meg_dipole_preserving": RegimePolicy(
        regime="meg_dipole_preserving",
        apply_sensor_airm_ra=False,
        fourier_sigma_m=0.005,
        register_ortho_alpha=0.0,
        register_knockout_from_layer=None,
        use_multipole_pooling=True,
        preserve_time_axis=True,
        apply_latent_zscore=True,
        rationale="Preserve signed tangential magnetic dipoles; enable L1+ register knockout for large backbones (depth >= 12, width >= 768).",
    ),
    "micro_spikes": RegimePolicy(
        regime="micro_spikes",
        apply_sensor_airm_ra=False,
        fourier_sigma_m=0.0,
        register_ortho_alpha=0.0,
        register_knockout_from_layer=None,
        use_multipole_pooling=False,
        preserve_time_axis=False,
        apply_latent_zscore=True,
        rationale="Align session-level spike embeddings across recordings with different unit sets.",
    ),
}


def get_regime_policy(
    regime: BiophysicsRegime | None = None,
    *,
    modality: Literal["eeg", "meg", "spikes"] | None = None,
    target: Literal["within_subject", "between_subject"] | None = None,
    depth: int | None = None,
    width: int | None = None,
    register_ortho_alpha: float = 0.0,
) -> RegimePolicy:
    """Select a preset by name or recording metadata without inspecting labels."""
    if regime is not None and (modality is not None or target is not None):
        raise ValueError("Choose a preset name or supply the acquisition metadata")
    if target not in (None, "within_subject", "between_subject"):
        raise ValueError("Unknown target level")
    if regime is None:
        if modality == "eeg" and target is not None:
            regime = "within_subject_eeg" if target == "within_subject" else "clinical_subject_eeg"
        elif modality == "meg":
            regime = "meg_dipole_preserving"
        elif modality == "spikes":
            regime = "micro_spikes"
        else:
            raise ValueError("Specify a modality and, for EEG, the target level")
    if regime == "between_subject_clinical_eeg":
        regime = "clinical_subject_eeg"
    if regime not in _REGIME_POLICIES:
        raise ValueError(
            f"Unknown BiophysicsRegime '{regime}'; expected one of {list(_REGIME_POLICIES)}"
        )
    if not 0 <= register_ortho_alpha <= 1:
        raise ValueError("Expected 0 <= register_ortho_alpha <= 1")
    if regime == "micro_spikes" and register_ortho_alpha:
        raise ValueError("Spike embeddings have no UBM register tokens")
    policy = _REGIME_POLICIES[regime]
    if regime == "meg_dipole_preserving" and (depth or 0) >= 12 and (width or 0) >= 768:
        policy = replace(policy, register_knockout_from_layer=1)
    if register_ortho_alpha:
        policy = replace(policy, register_ortho_alpha=float(register_ortho_alpha))
    return policy


def _array(x: np.ndarray, ndim: int) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != ndim or min(arr.shape) < 1 or not np.isfinite(arr).all():
        raise ValueError(f"Expected a nonempty finite {ndim}D array")
    return arr


def _recordings(
    n: int,
    subjects: np.ndarray,
    sessions: np.ndarray | None,
    prefix: int | None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield row indices and their calibration subset per recording."""
    if prefix is not None and (not isinstance(prefix, (int, np.integer)) or prefix < 1):
        raise ValueError("causal_n_windows must be a positive integer")
    sub = np.asarray(subjects, dtype=object)
    sess = np.asarray(sessions, dtype=object) if sessions is not None else np.zeros(n, dtype=int)
    if sub.shape != (n,) or sess.shape != (n,):
        raise ValueError("Provide one subject and one session ID per row")
    rows: dict[tuple[object, object], list[int]] = {}
    for i, key in enumerate(zip(sub, sess, strict=True)):
        if any(
            v is None or v == "" or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
            for v in key
        ):
            raise ValueError("Missing subject or session ID")
        rows.setdefault(key, []).append(i)
    for ids in rows.values():
        idx = np.asarray(ids)
        yield idx, idx[:prefix]


def _spectral(vecs: np.ndarray, vals: np.ndarray) -> np.ndarray:
    return (vecs * vals[..., None, :]) @ vecs.swapaxes(-1, -2)


def _spd_eigh(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh((mat + mat.swapaxes(-1, -2)) * 0.5)
    if not np.all(vals > 0):
        raise ValueError("Expected positive definite matrices. Increase shrinkage or ridge.")
    return vals, vecs


def _airm_mean(covs: np.ndarray, maxiter: int, tol: float) -> np.ndarray:
    """Riemannian (AIRM) Karcher mean of symmetric positive-definite matrices."""
    mean = covs.mean(axis=0)
    previous = np.inf
    step = 1.0
    for _ in range(maxiter):
        vals, vecs = _spd_eigh(mean)
        inv = _spectral(vecs, vals**-0.5)
        eig, basis = _spd_eigh(inv @ covs @ inv)
        tangent = _spectral(basis, np.log(eig)).mean(axis=0)
        residual = float(np.linalg.norm(tangent))
        if residual <= tol:
            return mean
        if residual > previous:
            step *= 0.5
        previous = residual
        root = _spectral(vecs, np.sqrt(vals))
        t, q = np.linalg.eigh(tangent)
        mean = root @ _spectral(q, np.exp(step * t)) @ root
    raise RuntimeError(f"AIRM residual {residual:.3g} exceeds tolerance after {maxiter} iterations")


class SymmetricAIRMAligner:
    """Topology-preserving symmetric (ZCA) Riemannian whitening for multichannel EEG.

    Computes the AIRM Karcher mean covariance M of a recording's unlabeled
    windows and applies the symmetric inverse square root M^{-1/2}. Because
    M^{-1/2} is the unique whitening matrix closest to the identity in
    Frobenius norm, electrode channels stay aligned with their 3D scalp
    coordinates instead of being rotated like PCA or Cholesky whitening.

    Scale-invariant across physical units (Volts, microvolts, or Tesla).
    """

    def __init__(
        self,
        *,
        shrink: float | Literal["lwf"] = 0.05,
        maxiter: int = 50,
        tol: float = 1e-6,
        eps: float = 1e-6,
        output_rms_scale: float = 1.0,
    ) -> None:
        if shrink != "lwf" and not 0 <= shrink <= 1:
            raise ValueError("shrink must be in [0,1] or 'lwf'")
        if maxiter < 1 or not (eps >= 0 and tol > 0 and output_rms_scale > 0):
            raise ValueError("Expected nonnegative eps and positive maxiter, tol, output_rms_scale")
        self.shrink = shrink
        self.maxiter = maxiter
        self.tol = tol
        self.eps = eps
        self.output_rms_scale = output_rms_scale

    def fit_whitener(self, X_rec: np.ndarray) -> np.ndarray:
        """Fit a (C, C) symmetric whitener from one recording or calibration prefix (N, C, T)."""
        arr = _array(X_rec, 3).astype(np.float64, copy=False)
        centered = arr - arr.mean(axis=-1, keepdims=True)
        scale = float(centered.std())
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Cannot whiten a recording with zero or nonfinite temporal variance")
        x = centered / scale
        eye = np.eye(x.shape[1])
        if self.shrink == "lwf":
            from sklearn.covariance import ledoit_wolf

            covs = np.stack([ledoit_wolf(trial.T)[0] for trial in x])
        else:
            covs = x @ x.swapaxes(1, 2) / (x.shape[2] - 1)
            trace = covs.trace(axis1=1, axis2=2) / x.shape[1]
            covs = (1 - self.shrink) * covs + self.shrink * trace[:, None, None] * eye
        mean = _airm_mean(covs + self.eps * eye, self.maxiter, self.tol)
        vals, vecs = _spd_eigh(mean)
        return _spectral(vecs, vals**-0.5) * (self.output_rms_scale / scale)

    def transform_recording(self, X_rec: np.ndarray, whitener: np.ndarray) -> np.ndarray:
        """Apply a previously fitted (C, C) whitener to windows in the same channel order."""
        arr = _array(X_rec, 3).astype(np.float64, copy=False)
        if _array(whitener, 2).shape != (arr.shape[1], arr.shape[1]):
            raise ValueError("Whitener must match both channel dimensions")
        dm = arr - arr.mean(axis=-1, keepdims=True)
        return _array((whitener @ dm).astype(np.float32), 3)

    def fit_transform_grouped(
        self,
        X: np.ndarray,
        subjects: np.ndarray,
        sessions: np.ndarray | None = None,
        *,
        causal_n_windows: int | None = None,
    ) -> np.ndarray:
        """Fit and apply a separate whitener per subject/session, optionally using only the first K windows."""
        arr = _array(X, 3)
        out = np.empty(arr.shape, dtype=np.float32)
        for idx, cal in _recordings(len(arr), subjects, sessions, causal_n_windows):
            out[idx] = self.transform_recording(arr[idx], self.fit_whitener(arr[cal]))
        return out


class LatentSessionAligner:
    """Per-recording feature alignment (z-score, ZCA, or training-anchored CORAL)."""

    def __init__(
        self,
        mode: Literal["a3_zscore", "latent_zca", "a4_coral"] = "a3_zscore",
        *,
        shrink: float = 0.1,
        eps: float = 1e-4,
    ) -> None:
        if mode not in ("a3_zscore", "latent_zca", "a4_coral"):
            raise ValueError(f"Unknown latent alignment mode {mode!r}")
        if not 0 <= shrink <= 1 or not eps > 0:
            raise ValueError("Expected 0 <= shrink <= 1 and positive eps")
        self.mode = mode
        self.shrink = shrink
        self.eps = eps
        self._train_cov_sqrt: np.ndarray | None = None

    def _root(self, centered: np.ndarray, power: float) -> np.ndarray:
        cov = centered.T @ centered / max(len(centered) - 1, 1)
        d = cov.shape[0]
        target = max(float(cov.trace()) / d, 1e-6)
        vals, vecs = np.linalg.eigh((1 - self.shrink) * cov + self.shrink * target * np.eye(d))
        return _spectral(vecs, np.maximum(vals, self.eps) ** power)

    def fit(self, Z_train: np.ndarray) -> LatentSessionAligner:
        """Fit the CORAL target covariance on training features only."""
        if self.mode == "a4_coral":
            train = _array(Z_train, 2).astype(np.float64, copy=False)
            self._train_cov_sqrt = self._root(train - train.mean(axis=0), 0.5)
        return self

    def transform_grouped(
        self,
        Z: np.ndarray,
        groups: np.ndarray,
        sessions: np.ndarray | None = None,
        *,
        causal_n_windows: int | None = None,
    ) -> np.ndarray:
        """Align feature rows within each recording, optionally fitted on only the first K rows."""
        z = _array(Z, 2).astype(np.float64, copy=False)
        if self.mode == "a4_coral" and self._train_cov_sqrt is None:
            raise RuntimeError("Fit CORAL on training features before transforming")
        out = np.empty_like(z)
        for idx, cal in _recordings(len(z), groups, sessions, causal_n_windows):
            mu = z[cal].mean(axis=0)
            centered = z[idx] - mu
            if self.mode == "a3_zscore":
                out[idx] = centered / np.maximum(z[cal].std(axis=0), 1e-6)
            else:
                white = centered @ self._root(z[cal] - mu, -0.5)
                out[idx] = white if self._train_cov_sqrt is None else white @ self._train_cov_sqrt
        return _array(out.astype(np.float32), 2)
