"""Packaging hygiene, lazy PyTorch import, and CLI tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import geo_brain_fm as geo

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lazy_import_and_cli_policy(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    check = """import geo_brain_fm as g, sys
assert g.__version__ == "0.2.0"
assert "torch" not in sys.modules
assert g.get_regime_policy("within_subject_eeg").apply_sensor_airm_ra
assert g.get_regime_policy("micro_spikes").apply_latent_zscore
"""
    subprocess.run([sys.executable, "-c", check], check=True, cwd=tmp_path, env=env)
    raw = subprocess.check_output(
        [sys.executable, "-m", "geo_brain_fm", "meg_dipole_preserving"],
        cwd=tmp_path,
        env=env,
        text=True,
    )
    config = json.loads(raw)
    assert config["register_knockout_from_layer"] is None and config["use_multipole_pooling"]
    base = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "geo_brain_fm",
            "meg_dipole_preserving",
            "--depth",
            "12",
            "--width",
            "768",
        ],
        cwd=tmp_path,
        env=env,
        text=True,
    )
    assert json.loads(base)["register_knockout_from_layer"] == 1


def test_cli_aligns_npz(tmp_path: Path, monkeypatch) -> None:
    from geo_brain_fm import __main__ as cli

    rng = np.random.default_rng(7)
    z = rng.normal(size=(12, 6))
    groups = np.arange(len(z)) % 2
    src = tmp_path / "input.npz"
    dst = tmp_path / "output.npy"
    np.savez(src, Z=z, subjects=groups)
    monkeypatch.setattr(
        sys, "argv", ["geo-brain-fm", "micro_spikes", "--input", str(src), "--output", str(dst)]
    )
    cli.main()
    np.testing.assert_array_equal(
        np.load(dst), geo.LatentSessionAligner().transform_grouped(z, groups)
    )
