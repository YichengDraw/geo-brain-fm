"""Minimal end-to-end example for Meta UBM with Auto-Sigma (EEG) and multipole pooling (MEG).

Requires: pip install "geo-brain-fm[ubm,probe]"
"""

from __future__ import annotations

import numpy as np
import torch
import universal_brain as ub

from geo_brain_fm import FrozenRidgeHead, GeoBrainFMAdapter


def run_eeg_autosigma(
    x_train: torch.Tensor,
    pos_train: torch.Tensor,
    y_train: np.ndarray,
    x_test: torch.Tensor,
    pos_test: torch.Tensor,
) -> torch.Tensor:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = ub.load_encoder("facebook/universal-brain-base", device="eeg").to(device).eval()

    # 1. Extract training embeddings at 0 mm (clean) and 10 mm (damped)
    enc_clean = GeoBrainFMAdapter(enc, fourier_sigma_m=0.0).to(device).eval()
    enc_damped = GeoBrainFMAdapter(enc, fourier_sigma_m=0.010).to(device).eval()
    with torch.inference_mode():
        z_clean = enc_clean(x_train.to(device), pos_train.to(device)).cpu().numpy()
        z_damped = enc_damped(x_train.to(device), pos_train.to(device)).cpu().numpy()

    # 2. Fit paired lightweight linear heads
    head_clean = FrozenRidgeHead.fit(z_clean, y_train, alpha=100.0).to(device)
    head_damped = FrozenRidgeHead.fit(z_damped, y_train, alpha=100.0).to(device)

    # 3. Deploy Auto-Sigma adapter bound to the training montage
    adapter = GeoBrainFMAdapter(enc, reference_positions=pos_train).to(device).eval()
    with torch.inference_mode():
        return adapter.forward_with_heads(
            x_test.to(device), pos_test.to(device), head_clean, head_damped
        )


def run_meg_multipole(x_meg: torch.Tensor, pos_meg: torch.Tensor) -> torch.Tensor:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = ub.load_encoder("facebook/universal-brain-base", device="meg").to(device).eval()
    adapter = GeoBrainFMAdapter(enc, regime="meg_dipole_preserving").to(device).eval()
    with torch.inference_mode():
        return adapter(x_meg.to(device), pos_meg.to(device))


if __name__ == "__main__":
    print("Import run_eeg_autosigma or run_meg_multipole with your own EEG/MEG tensors.")
