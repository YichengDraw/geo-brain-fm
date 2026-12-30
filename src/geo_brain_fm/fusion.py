"""Validation-calibrated entropy-gated fusion of two logit streams."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class EntropyGatedSPDFusion:
    """Fuse neural foundation model logits with Riemannian/SPD logits via entropy gating.

    Fits scalar temperatures and a 2-parameter sigmoid gate on held-out
    validation logits:
        w = sigmoid(a + b * (H(p_spd) - H(p_fm)))
        p_fused = w * p_fm + (1 - w) * p_spd
    """

    def __init__(self) -> None:
        self.temp_fm: float = 1.0
        self.temp_spd: float = 1.0
        self.gate_a: float = 0.0
        self.gate_b: float = 1.0

    @staticmethod
    def _softmax(logits: np.ndarray, temp: float) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-3)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)

    @staticmethod
    def _entropy(probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-12, 1.0)
        return -np.sum(p * np.log(p), axis=1)

    @staticmethod
    def _nll(probs: np.ndarray, y: np.ndarray) -> float:
        p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))

    def fit(
        self, val_logits_fm: np.ndarray, val_logits_spd: np.ndarray, y_val: np.ndarray
    ) -> EntropyGatedSPDFusion:
        """Fit temperatures and entropy-gate parameters (a, b) by minimizing validation NLL."""
        y = np.asarray(y_val, dtype=np.int64)
        res_t1 = minimize(
            lambda t: self._nll(self._softmax(val_logits_fm, float(np.exp(t[0]))), y),
            x0=np.array([0.0]),
            method="Nelder-Mead",
        )
        res_t2 = minimize(
            lambda t: self._nll(self._softmax(val_logits_spd, float(np.exp(t[0]))), y),
            x0=np.array([0.0]),
            method="Nelder-Mead",
        )
        self.temp_fm = float(np.clip(np.exp(res_t1.x[0]), 0.1, 20.0))
        self.temp_spd = float(np.clip(np.exp(res_t2.x[0]), 0.1, 20.0))

        p_fm = self._softmax(val_logits_fm, self.temp_fm)
        p_spd = self._softmax(val_logits_spd, self.temp_spd)
        dh = self._entropy(p_spd) - self._entropy(p_fm)

        def _gate_loss(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            w = 1.0 / (1.0 + np.exp(-np.clip(a + b * dh, -20.0, 20.0)))
            pf = w[:, None] * p_fm + (1.0 - w[:, None]) * p_spd
            return self._nll(pf, y) + 1e-3 * (a * a + b * b)

        res_g = minimize(_gate_loss, x0=np.array([0.0, 1.0]), method="BFGS")
        self.gate_a = float(res_g.x[0])
        self.gate_b = float(res_g.x[1])
        return self

    def predict_proba(self, logits_fm: np.ndarray, logits_spd: np.ndarray) -> np.ndarray:
        """Return calibrated fused class probabilities of shape (N, K)."""
        p_fm = self._softmax(logits_fm, self.temp_fm)
        p_spd = self._softmax(logits_spd, self.temp_spd)
        dh = self._entropy(p_spd) - self._entropy(p_fm)
        w = 1.0 / (1.0 + np.exp(-np.clip(self.gate_a + self.gate_b * dh, -20.0, 20.0)))
        return w[:, None] * p_fm + (1.0 - w[:, None]) * p_spd
