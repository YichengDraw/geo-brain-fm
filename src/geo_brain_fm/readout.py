"""Class-balanced ridge readout module for frozen neural foundation model features."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class FrozenRidgeHead(nn.Module):
    """Standardization + class-balanced ridge classifier wrapped as a PyTorch nn.Module."""

    def __init__(
        self, center: np.ndarray, scale: np.ndarray, weight: np.ndarray, bias: np.ndarray
    ):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float64))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float64))
        self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float64))
        self.register_buffer("bias", torch.as_tensor(bias, dtype=torch.float64))

    @classmethod
    def fit(cls, embeddings: np.ndarray, labels: np.ndarray, *, alpha: float) -> FrozenRidgeHead:
        from sklearn.linear_model import RidgeClassifier
        from sklearn.preprocessing import StandardScaler

        z = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels)
        if z.ndim != 2 or min(z.shape) == 0 or y.shape != (len(z),) or not np.isfinite(z).all():
            raise ValueError("Supply finite (N,D) embeddings and one training label per row")
        classes = np.unique(y)
        if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("Encode the training classes as consecutive integers starting at zero")
        standard = StandardScaler()
        model = RidgeClassifier(alpha=alpha, class_weight="balanced", solver="cholesky")
        model.fit(standard.fit_transform(z), y)
        w, b = np.atleast_2d(model.coef_), np.atleast_1d(model.intercept_)
        if len(classes) == 2:
            w, b = np.concatenate([-w, w]), np.concatenate([-b, b])
        return cls(standard.mean_, standard.scale_, w, b).eval()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.center.numel():
            raise ValueError("Embedding width differs from this head's training data")
        z = (features.double() - self.center) / self.scale
        return nn.functional.linear(z, self.weight, self.bias)
