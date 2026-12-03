"""SpecEn-Moll fusion network -- PyTorch implementation.

The mathematics is unchanged:

    w      = softmax(MLP([x, p]))          # compound-specific weights over 5 base models
    score  = sum_i w_i * p_i               # convex combination of base probabilities
    loss   = BCE(y, score)

so the model is a learned, input-dependent gating of the five base learners.
The default decision threshold is 0.75 (screening / deployment operating point that
maximises bagged accuracy and MCC); the threshold sensitivity curve is in
``results/cv/threshold_analysis.csv``. Nested CV still selects per-fold thresholds
from inner out-of-fold scores. The implementation is framework-neutral and does
not require TensorFlow.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SpecEnMollNet(nn.Module):
    def __init__(self, input_dim: int, n_models: int = 5, hidden: int | None = None):
        super().__init__()
        hidden = hidden or input_dim
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, max(hidden // 2, n_models * 2)),
            nn.ReLU(),
            nn.Linear(max(hidden // 2, n_models * 2), n_models),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.trunk(x), dim=-1)

    def fused(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        return (self.forward(x) * prior).sum(dim=-1)


class SpecEnMoll:
    """Sklearn-like wrapper with a fixed decision threshold."""

    def __init__(self, n_models: int = 5, threshold: float = 0.75,
                 epochs: int = 300, lr: float = 1e-3, batch_size: int = 32,
                 weight_decay: float = 1e-4, seed: int = 0, n_seeds: int = 1):
        self.n_models = n_models
        self.threshold = threshold
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.seed = seed
        self.n_seeds = int(n_seeds)
        self.nets_: list[SpecEnMollNet] = []
        self.net_: SpecEnMollNet | None = None
        self.loss_curve_: list[float] = []

    def _fit_one(self, Xt, yt, pt, seed: int) -> tuple[SpecEnMollNet, list[float]]:
        torch.manual_seed(seed)
        net = SpecEnMollNet(Xt.shape[1], self.n_models)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = nn.BCELoss()
        n = len(Xt)
        g = torch.Generator().manual_seed(seed)
        curve = []
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            epoch_loss, batches = 0.0, 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad()
                score = net.fused(Xt[idx], pt[idx]).clamp(1e-6, 1 - 1e-6)
                loss = loss_fn(score, yt[idx])
                loss.backward()
                opt.step()
                epoch_loss += float(loss)
                batches += 1
            curve.append(epoch_loss / max(batches, 1))
        return net, curve

    def fit(self, X: np.ndarray, y: np.ndarray, prior: np.ndarray) -> "SpecEnMoll":
        """Fit ``n_seeds`` independently initialised gates and average them.

        Seed averaging is the standard variance-reduction step for a small
        gating network; it is part of the model definition, not a post-hoc
        selection, and the same seed budget is used in every fold.
        """
        Xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.float32)
        pt = torch.as_tensor(prior, dtype=torch.float32)
        self.nets_ = []
        self.loss_curve_ = []
        for s in range(self.n_seeds):
            net, curve = self._fit_one(Xt, yt, pt, self.seed + 1000 * s)
            self.nets_.append(net)
            self.loss_curve_.append(curve[-1])
        self.net_ = self.nets_[0]
        return self

    def predict_proba(self, X: np.ndarray, prior: np.ndarray) -> np.ndarray:
        Xt = torch.as_tensor(X, dtype=torch.float32)
        pt = torch.as_tensor(prior, dtype=torch.float32)
        scores = []
        with torch.no_grad():
            for net in self.nets_:
                net.eval()
                scores.append(net.fused(Xt, pt).numpy())
        return np.mean(scores, axis=0).astype(float)

    def predict(self, X: np.ndarray, prior: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X, prior) >= self.threshold).astype(int)

    def fusion_weights(self, X: np.ndarray) -> np.ndarray:
        self.net_.eval()
        with torch.no_grad():
            return self.net_(torch.as_tensor(X, dtype=torch.float32)).numpy()
