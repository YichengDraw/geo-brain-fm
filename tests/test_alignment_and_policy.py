"""Pure NumPy/SciPy mathematical and API tests for alignment, policies, fusion, and recipes."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.linalg import logm

import geo_brain_fm as geo


def _blocks() -> np.ndarray:
    """Full-rank random multichannel windows with noncommuting covariances."""
    rng = np.random.default_rng(951)
    return rng.normal(size=(12, 4, 40)) * np.array([1, 3, 0.5, 1.5])[None, :, None]


@pytest.mark.parametrize("variance", [1e-10, 1e-24], ids=["volt-squared", "tesla-squared"])
def test_airm_physical_scale_and_stationarity(variance: float) -> None:
    x = _blocks()
    scale = np.sqrt(variance)
    al = geo.SymmetricAIRMAligner(shrink=0, eps=0, tol=1e-11)
    w = al.fit_whitener(x * scale)
    np.testing.assert_allclose(w * scale, al.fit_whitener(x), atol=1e-11)
    assert np.linalg.eigvalsh(w).min() > 0
    aligned = al.transform_recording(x * scale, w)
    tangent = np.mean([logm(np.cov(row)) for row in aligned], axis=0)
    np.testing.assert_allclose(tangent, np.zeros((4, 4)), atol=3e-7)
    np.testing.assert_allclose(aligned.mean(-1), 0, atol=1e-7)
    default = geo.SymmetricAIRMAligner()
    np.testing.assert_allclose(
        default.fit_whitener(x * scale) * scale, default.fit_whitener(x), atol=1e-11
    )


@pytest.mark.parametrize("amplitude", [1e-10, 1e-24], ids=["volts", "tesla"])
def test_airm_extreme_input_amplitudes(amplitude: float) -> None:
    x = _blocks().astype(np.float32)
    groups = np.arange(len(x)) % 2
    al = geo.SymmetricAIRMAligner()
    aligned = al.fit_transform_grouped(x * amplitude, groups)
    np.testing.assert_allclose(aligned, al.fit_transform_grouped(x, groups), rtol=2e-6, atol=5e-7)
    w = al.fit_whitener(x * amplitude)
    assert np.isfinite(w).all() and np.linalg.eigvalsh(w).min() > 0
    np.testing.assert_allclose(w * amplitude, al.fit_whitener(x), atol=1e-7)


def test_lwf_cross_model_scale() -> None:
    pytest.importorskip("sklearn.covariance")
    x = _blocks()
    model = geo.SymmetricAIRMAligner(shrink="lwf", output_rms_scale=0.25)
    ref = geo.SymmetricAIRMAligner(shrink="lwf").fit_whitener(x)
    np.testing.assert_allclose(model.fit_whitener(x * 1e-10) * 1e-10, 0.25 * ref, atol=1e-9)


def test_zca_polar_optimum() -> None:
    x = _blocks()[:1]
    cov = np.cov(x[0])
    w = geo.SymmetricAIRMAligner(shrink=0, eps=0).fit_whitener(x)
    np.testing.assert_allclose(w @ cov @ w.T, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(w, w.T, atol=1e-13)
    optimum = np.sum(w * w) + 4 - 2 * np.linalg.svd(w, compute_uv=False).sum()
    np.testing.assert_allclose(np.linalg.norm(w - np.eye(4)) ** 2, optimum, atol=1e-12)
    rng = np.random.default_rng(2)
    for _ in range(32):
        q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        assert np.linalg.norm(q @ w - np.eye(4)) ** 2 > optimum


def test_policy_switch_uses_experiment_design_only() -> None:
    select = geo.get_regime_policy
    assert select(modality="eeg", target="within_subject") is select("within_subject_eeg")
    assert select(modality="eeg", target="between_subject") is select("between_subject_clinical_eeg")
    assert select("clinical_subject_eeg") is select("between_subject_clinical_eeg")
    assert select(modality="meg") is select("meg_dipole_preserving")
    assert select(modality="spikes") is select("micro_spikes")
    with pytest.raises(ValueError, match="target"):
        select(modality="eeg")
    with pytest.raises(ValueError, match="metadata"):
        select("within_subject_eeg", modality="meg")


def test_recording_isolation_and_calibration_prefix() -> None:
    x = _blocks()
    subjects = np.array(["A::B", "A", "A"] * 4)
    sessions = np.array(["C", "B::C", "D"] * 4)
    al = geo.SymmetricAIRMAligner()
    y = al.fit_transform_grouped(x, subjects, sessions, causal_n_windows=2)
    for i in range(3):
        group = x[i::3]
        ref = al.transform_recording(group, al.fit_whitener(group[:2]))
        np.testing.assert_array_equal(y[i::3], ref)
    changed = x.copy()
    changed[6:] *= 100
    changed[0::3] *= 2
    z = al.fit_transform_grouped(changed, subjects, sessions, causal_n_windows=2)
    np.testing.assert_array_equal(y[[1, 2, 4, 5]], z[[1, 2, 4, 5]])


def test_reject_invalid_or_unconverged_inputs() -> None:
    x = _blocks()
    al = geo.SymmetricAIRMAligner()
    for bad in (x[:0], np.zeros_like(x), x[0], x * np.nan):
        with pytest.raises(ValueError):
            al.fit_whitener(bad)
    with pytest.raises(RuntimeError, match="residual"):
        geo.SymmetricAIRMAligner(maxiter=1).fit_whitener(x)
    with pytest.raises(ValueError):
        al.fit_transform_grouped(x, np.arange(11))
    with pytest.raises(ValueError):
        al.fit_transform_grouped(x, np.arange(12), causal_n_windows=0)
    with pytest.raises(ValueError):
        geo.get_regime_policy("typo")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "name,sensor,sigma,ortho,ko,multipole,latent",
    [
        ("within_subject_eeg", True, 0.010, False, None, False, True),
        ("clinical_subject_eeg", False, 0.015, False, None, False, False),
        ("between_subject_clinical_eeg", False, 0.015, False, None, False, False),
        ("meg_dipole_preserving", False, 0.005, False, None, True, True),
        ("micro_spikes", False, 0.0, False, None, False, True),
    ],
)
def test_regime_actions(
    name: geo.BiophysicsRegime,
    sensor: bool,
    sigma: float,
    ortho: bool,
    ko: int | None,
    multipole: bool,
    latent: bool,
) -> None:
    p = geo.get_regime_policy(name)
    assert (
        p.apply_sensor_airm_ra,
        p.fourier_sigma_m,
        p.apply_register_ortho,
        p.register_knockout_from_layer,
        p.use_multipole_pooling,
        p.apply_latent_zscore,
    ) == (sensor, sigma, ortho, ko, multipole, latent)
    x = _blocks()
    groups = np.arange(len(x)) % 2
    if name == "micro_spikes":
        with pytest.raises(ValueError, match="spike"):
            p.align_sensors(x, groups)
    elif sensor:
        np.testing.assert_array_equal(
            p.align_sensors(x, groups), geo.SymmetricAIRMAligner().fit_transform_grouped(x, groups)
        )
    else:
        np.testing.assert_array_equal(p.align_sensors(x, groups), x)
    z = x[:, :, 0]
    transformed = p.align_latents(z, groups)
    if latent:
        for group in (0, 1):
            np.testing.assert_allclose(transformed[groups == group].mean(0), 0, atol=1e-6)
            np.testing.assert_allclose(transformed[groups == group].std(0), 1, atol=1e-6)
    else:
        np.testing.assert_array_equal(transformed, z)


@pytest.mark.parametrize(
    "depth,width,expected",
    [
        (None, 768, None),
        (12, None, None),
        (11, 768, None),
        (12, 767, None),
        (12, 768, 1),
        (24, 1024, 1),
    ],
)
def test_meg_automatic_knockout(depth: int | None, width: int | None, expected: int | None) -> None:
    policy = geo.get_regime_policy(modality="meg", depth=depth, width=width)
    assert policy.register_knockout_from_layer == expected
    assert policy.use_multipole_pooling and policy.register_ortho_alpha == 0
    for name in ("within_subject_eeg", "clinical_subject_eeg"):
        policy = geo.get_regime_policy(name, depth=depth, width=width)
        assert policy.register_knockout_from_layer is None and not policy.apply_register_ortho


def test_projection_requires_explicit_opt_in() -> None:
    select = geo.get_regime_policy
    assert select("within_subject_eeg", register_ortho_alpha=1).apply_register_ortho
    assert select("clinical_subject_eeg", register_ortho_alpha=0.5).register_ortho_alpha == 0.5
    assert select("within_subject_eeg").register_ortho_alpha == 0
    for alpha in (np.nan, -1, 1.1):
        with pytest.raises(ValueError, match="register_ortho_alpha"):
            select("within_subject_eeg", register_ortho_alpha=alpha)


def test_latent_prefix_and_coral_training_target() -> None:
    z = _blocks()[:, :, 0]
    train = _blocks()[:, :, 1]
    ids = np.zeros(len(z))
    a = geo.LatentSessionAligner()
    expected = (z - z[:4].mean(0)) / z[:4].std(0)
    np.testing.assert_allclose(a.transform_grouped(z, ids, causal_n_windows=4), expected, rtol=2e-6)
    coral = geo.LatentSessionAligner("a4_coral", shrink=0)
    with pytest.raises(RuntimeError, match="Fit"):
        coral.transform_grouped(z, ids)
    aligned = coral.fit(train).transform_grouped(z, ids)
    np.testing.assert_allclose(np.cov(aligned.T), np.cov(train.T), atol=1e-6)


def test_fusion_probabilities() -> None:
    z = _blocks()[:, :, 0]
    other = _blocks()[:, :, 1]
    fuser = geo.EntropyGatedSPDFusion().fit(z[:8], other[:8], np.arange(8) % 4)
    p = fuser.predict_proba(z[8:], other[8:])
    assert p.shape == (4, 4) and np.all(p >= 0)
    np.testing.assert_allclose(p.sum(1), 1)


@pytest.mark.parametrize(
    "modality,labels,regime",
    [
        ("eeg", [1, 1, 0, 0], "clinical_subject_eeg"),
        ("eeg", [0, 1, 0, 0], "within_subject_eeg"),
        ("meg", [1, 1, 0, 0], "meg_dipole_preserving"),
    ],
)
def test_recipe_policy(modality: str, labels: list[int], regime: str) -> None:
    ids = np.array([10, 10, 11, 11])
    recipe = geo.GeoBrainRecipe.from_training(modality, ids, np.array(labels))
    assert recipe == geo.GeoBrainFM_v02_Frozen.from_training(modality, ids, np.array(labels))
    assert recipe.regime == regime and recipe.ridge_alpha == 100 and recipe.fourier_sigma_m == "auto"
    assert recipe.policy.apply_sensor_airm_ra == (regime == "within_subject_eeg")
    assert recipe.policy.use_multipole_pooling == (modality == "meg")
    assert recipe.policy.register_knockout_from_layer == (1 if modality == "meg" else None)
    with pytest.raises(FrozenInstanceError):
        recipe.regime = "clinical_subject_eeg"  # type: ignore[misc]
    if not recipe.policy.apply_sensor_airm_ra:
        x = _blocks()[:4]
        assert recipe.fit_whitener(x, ids) is None
        np.testing.assert_array_equal(recipe.prepare_sensors(x, None), x)
    with pytest.raises(ValueError):
        geo.GeoBrainRecipe.from_training(modality, ids[:1], np.array(labels))


@pytest.mark.parametrize("fm", ["ubm", "reve", "cbramod", "labram"])
def test_recipe_cross_model_scaling(fm: str) -> None:
    x = _blocks()
    ids = np.arange(8) // 4
    recipe = geo.GeoBrainRecipe.from_training("eeg", ids, np.arange(8) % 2)
    ref = geo.SymmetricAIRMAligner()
    w = ref.fit_whitener(x[:8])
    z = ref.transform_recording(x[8:], w)
    target = z if fm == "ubm" else z.clip(-15, 15) if fm == "reve" else (z * 0.25).clip(-20, 20)
    for scale in [1.0, 1e-6, 1e-12]:
        fitted = recipe.fit_whitener(x[:8] * scale, ids)
        np.testing.assert_allclose(fitted * scale, w, atol=1e-10)
        actual = recipe.prepare_sensors(x[8:] * scale, fitted, backbone=fm)
        np.testing.assert_allclose(actual, target, rtol=1e-6, atol=1e-7)
