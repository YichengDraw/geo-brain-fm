"""PyTorch operator tests: Fourier marginalization, Auto-Sigma, multipole pooling, register projection, ridge head."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import geo_brain_fm as geo


def _blocks() -> np.ndarray:
    rng = np.random.default_rng(951)
    return rng.normal(size=(12, 4, 40)) * np.array([1, 3, 0.5, 1.5])[None, :, None]


@pytest.fixture
def torch() -> Any:
    return pytest.importorskip("torch")


@pytest.mark.parametrize("sigma", [0.005, 0.015])
def test_fourier_expectation_against_monte_carlo(torch: Any, sigma: float) -> None:
    torch.manual_seed(931)
    f = torch.tensor([1.0, 3.0, 7.0, 15.0, 32.0])
    xyz = torch.tensor([[[0.03, -0.06, 0.08]]])
    omega = 2 * torch.pi * 5 * f
    module = geo.AnalyticalFourierMarginalizer(frequencies=f, sigma_m=sigma)
    torch.testing.assert_close(module.damping_weights(), torch.exp(-0.5 * (omega * sigma) ** 2))
    noise = torch.randn(65536, 1, 3) * sigma
    phase = (xyz + noise).unsqueeze(-1) * omega
    mc = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(2).mean(0, keepdim=True)
    torch.testing.assert_close(module(xyz), mc, rtol=0, atol=0.015)
    exact = geo.AnalyticalFourierMarginalizer(frequencies=f, sigma_m=0)
    torch.testing.assert_close(exact.damping_weights(), torch.ones_like(f), rtol=0, atol=0)


def test_register_projection_rank_deficiency(torch: Any) -> None:
    torch.manual_seed(2)
    h = torch.randn(2, 6, 3, 32)
    r = torch.randn(2, 4, 32)
    r[:, 3] = r[:, 1]
    op = geo.RegisterSubspaceOrthogonalizer()
    clean = op(h, r)
    assert (clean.flatten(1, 2) @ r.transpose(1, 2)).abs().max() < 5e-5
    torch.testing.assert_close(op(clean, r), clean, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(op(h, torch.zeros_like(r)), h)


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_multipole_so3_and_permutation(torch: Any, degree: int) -> None:
    torch.manual_seed(7)
    pos = torch.randn(2, 13, 8)
    pos[:, :, :3] *= 0.07
    h = torch.randn(2, 13, 4, 5)
    valid = torch.ones(2, 13, 4, dtype=torch.bool)
    valid[0, 3] = False
    valid[1, 9] = False
    raw = geo.SphericalHarmonicMultipolePooler(max_degree=degree)
    inv = geo.SphericalHarmonicMultipolePooler(max_degree=degree, invariant=True)
    coeff = raw(h, pos, valid=valid)
    assert coeff.shape == (2, 4, (degree + 1) ** 2 * 5)
    norms = inv(h, pos, valid=valid)
    assert norms.shape == (2, 4, (degree + 1) * 5)
    perm = torch.randperm(13)
    torch.testing.assert_close(raw(h[:, perm], pos[:, perm], valid=valid[:, perm]), coeff)
    for _ in range(4):
        q, _ = torch.linalg.qr(torch.randn(3, 3))
        q[:, 0] *= torch.linalg.det(q).sign()
        rotated = pos.clone()
        rotated[:, :, :3] = pos[:, :, :3] @ q
        new = raw(h, rotated, valid=valid).reshape(2, 4, -1, 5)
        torch.testing.assert_close(inv(h, rotated, valid=valid), norms, atol=2e-6, rtol=2e-5)
        expected = coeff.reshape(2, 4, -1, 5)
        for ell in range(degree + 1):
            sl = slice(ell**2, (ell + 1) ** 2)
            torch.testing.assert_close(
                new[:, :, sl].norm(dim=2), expected[:, :, sl].norm(dim=2), atol=2e-6, rtol=2e-5
            )
        if degree > 0:
            torch.testing.assert_close(
                new[:, :, 1:4], q.T @ expected[:, :, 1:4], atol=2e-6, rtol=2e-5
            )


def test_antipodal_dipole_survives_pooling(torch: Any) -> None:
    axes = torch.eye(3)
    xyz = torch.cat((axes, -axes))[None]
    field = xyz[..., 0, None, None]
    pooled = geo.SphericalHarmonicMultipolePooler()(field, xyz, preserve_time=False)
    assert pooled.shape == (1, 9)
    assert pooled[0, 0] == 0 and pooled[0, 1] > 0
    assert pooled[0, 2:].abs().max() < 1e-6


def test_auto_sigma_nearest_montage_and_validity(torch: Any) -> None:
    ref = torch.tensor([[0.09, 0, 0], [0, 0.1, 0], [0, 0, 0], [-0.1] * 3])
    est = geo.AutoSigmaEstimator(torch.stack([ref, ref]))
    assert est.reference.shape == (2, 3)
    assert est.estimate(ref).item() == 0
    assert est.estimate(ref.flip(0)).item() == 0
    assert est.estimate(ref[2:]).item() == 0
    changed = ref.clone()
    changed[:2, 2] = torch.tensor([0.006, 0.008])
    d = np.sqrt((0.006**2 + 0.008**2) / 2)
    assert est.rms_displacement(changed).item() == pytest.approx(d)
    assert est(changed).item() == pytest.approx(d / np.sqrt(3))
    assert geo.AutoSigmaEstimator(ref, alpha=1)(changed).item() == pytest.approx(d)
    p = torch.stack([ref[:2]] * 4)
    p[:, :, 2] += torch.tensor([0, 0.00149, 0.0015, 0.08])[:, None]
    torch.testing.assert_close(est(p), torch.tensor([0.0, 0.0, 0.0015 / 3**0.5, 0.025]))
    meg = torch.nn.functional.pad(p, (0, 5))
    meg[..., 3:] = torch.arange(5).float()
    torch.testing.assert_close(est(meg), est(p), atol=0, rtol=0)
    changed[-1] = torch.nan
    assert est(changed).item() == pytest.approx(d / np.sqrt(3))
    with pytest.raises(ValueError):
        est.fit(ref[2:])


def test_auto_manifold_state_roundtrip(torch: Any) -> None:
    est = geo.AutoSigmaEstimator(torch.eye(3) / 10)
    candidates = torch.tensor([[4, 3], [0, 2], [2, 6], [3, 2], [2, 4]]).float()[..., None]
    with pytest.raises(RuntimeError, match="fit_embeddings"):
        est.select(candidates)
    est.fit_embeddings(torch.tensor([[1.0], [3.0]]))
    torch.testing.assert_close(est.select(candidates), torch.tensor([2, 1]))
    clone = geo.AutoSigmaEstimator()
    clone.load_state_dict(est.state_dict())
    torch.testing.assert_close(clone.reference, est.reference)
    torch.testing.assert_close(clone.select(candidates[:, :1]), torch.tensor([2]))


def test_auto_atlas_is_mni_in_metres(torch: Any) -> None:
    mne = pytest.importorskip("mne")
    name = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    m = mne.channels.make_standard_montage(name)
    loc = m.get_positions()["ch_pos"]["Cz"]
    h = mne.transforms.apply_trans(mne.channels.compute_native_head_t(m), loc)
    tr = mne.read_trans(Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif")
    xyz = torch.as_tensor(mne.transforms.apply_trans(tr, h))[None]
    assert geo.AutoSigmaEstimator().estimate(xyz).item() == 0


def test_binary_anchors_and_continuous_calibration_are_distinct(torch: Any) -> None:
    ref = torch.tensor([[0.09, 0, 0], [0, 0.07, 0]])
    x = torch.stack([ref, ref, ref])
    x[:, :, 2] = torch.tensor([0.0, 0.0015, 0.02])[:, None]
    assert geo.AutoSigmaEstimator(ref, paired_eeg=True)(x).tolist() == pytest.approx([0, 0.010, 0.010])
    assert geo.AutoSigmaEstimator(ref)(x).tolist() == pytest.approx(
        [0, 0.0015 / 3**0.5, 0.02 / 3**0.5]
    )


@pytest.mark.parametrize("classes", [2, 3])
def test_frozen_ridge_matches_closed_form(torch: Any, classes: int) -> None:
    pytest.importorskip("sklearn")
    z = _blocks().reshape(12, -1)[:, :4]
    labels = np.arange(10) % classes
    recipe = geo.GeoBrainRecipe.from_training("eeg", np.arange(10) // 2, labels)
    head = recipe.fit_readout(z[:10], labels)
    ref = (z - z[:10].mean(0)) / z[:10].std(0)
    x = np.column_stack([ref, np.ones(len(z))])
    target = 2 * np.eye(classes)[labels] - 1
    w = len(labels) / (classes * np.bincount(labels)[labels])
    gram = x[:10].T @ (w[:, None] * x[:10]) + np.diag([100, 100, 100, 100, 0])
    solution = np.linalg.solve(gram, x[:10].T @ (w[:, None] * target))
    np.testing.assert_allclose(head(torch.from_numpy(z[10:])).numpy(), x[10:] @ solution, atol=1e-10)
