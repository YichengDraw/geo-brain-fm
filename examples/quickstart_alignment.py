"""Pure-NumPy quickstart for per-subject symmetric Riemannian alignment (CPU, <1 s)."""

from __future__ import annotations

import numpy as np

from geo_brain_fm import SymmetricAIRMAligner


def main() -> None:
    rng = np.random.default_rng(42)

    # Simulate 2 subjects with very different channel mixing & physical units (Volts ~ 1e-5)
    n_win, n_ch, n_t = 30, 8, 200
    mix_a = rng.normal(size=(n_ch, n_ch)) * 1e-5
    mix_b = rng.normal(size=(n_ch, n_ch)) * 5e-5
    X_a = np.einsum("ij,njt->nit", mix_a, rng.normal(size=(n_win, n_ch, n_t)))
    X_b = np.einsum("ij,njt->nit", mix_b, rng.normal(size=(n_win, n_ch, n_t)))

    X = np.concatenate([X_a, X_b], axis=0)
    subjects = np.array(["sub-01"] * n_win + ["sub-02"] * n_win)

    # Fit each subject's symmetric ZCA whitener on only their first 10 unlabeled windows
    aligner = SymmetricAIRMAligner(shrink=0.05)
    X_aligned = aligner.fit_transform_grouped(X, subjects, causal_n_windows=10)

    print(f"Input shape:   {X.shape}, RMS(sub-01)={X_a.std():.2e}, RMS(sub-02)={X_b.std():.2e}")
    print(
        f"Aligned shape: {X_aligned.shape}, "
        f"RMS(sub-01)={X_aligned[:n_win].std():.3f}, RMS(sub-02)={X_aligned[n_win:].std():.3f}"
    )


if __name__ == "__main__":
    main()
