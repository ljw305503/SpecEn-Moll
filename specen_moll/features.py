"""Leak-free feature construction.

Two defects in the original pipeline are removed here:

1. Thirteen object (string) columns -- SMILES, InChI, five fingerprint bit
   strings and three Morgan bit strings -- were passed through ``LabelEncoder``.
   On the screening library 99.74 % of those cells were unseen and therefore
   mapped to -1, so the encoder only contributed a compound identifier, not
   chemistry.  They are dropped entirely.

2. The 2-D spectral embedding was fitted independently on the training set and
   on the query set, so the query embedding had no relation to the training
   geometry.  Here the embedding is fitted once on the reference (training)
   compounds and extended to new compounds with the Nystrom out-of-sample
   formula, which keeps the training geometry fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Columns that must never enter the model as numeric features.
OBJECT_COLS = [
    "smiles", "Mol", "MolFormula", "InChI", "InChIKey",
    "RDKFingerprint", "TopologicalFP", "MACCS", "AtomPairsFP",
    "TopologicalTorsionsFP", "MorganFP_2", "MorganFP_3", "molprint2D",
]


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric RDKit descriptor columns, in on-disk order."""
    cols = []
    for c in df.columns:
        if c in OBJECT_COLS or c == "lable":
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


class SpectralProjector:
    """Out-of-sample spectral embedding of a descriptor-similarity graph.

    Fit
        standardise -> PCA (95 % variance) -> row-normalise -> cosine affinity
        W (clipped to [0, 1]) -> degree normalisation
        S = D^-1/2 W D^-1/2 -> symmetric eigendecomposition -> top-k
        eigen-coordinates E_ref = U_k * sqrt(lambda_k)
    Transform
        E_new = B @ (U_k / sqrt(lambda_k)), with B the degree-normalised
        affinity between the new rows and the reference rows (Nystrom).
    """

    def __init__(self, n_components: int = 2, variance: float = 0.95, random_state: int = 0):
        self.n_components = n_components
        self.variance = variance
        self.random_state = random_state
        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None
        self.ref_norm_: np.ndarray | None = None
        self.U_: np.ndarray | None = None
        self.lam_: np.ndarray | None = None
        self.deg_: np.ndarray | None = None

    @staticmethod
    def _l2(X: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.clip(n, 1e-12, None)

    def fit(self, X: np.ndarray) -> "SpectralProjector":
        X = np.asarray(X, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        z = self.scaler_.transform(X)
        self.pca_ = PCA(n_components=self.variance, random_state=self.random_state).fit(z)
        z = self.pca_.transform(z)
        self.ref_norm_ = self._l2(z)
        affinity = np.clip(self.ref_norm_ @ self.ref_norm_.T, 0.0, 1.0)
        # symmetric normalised graph Laplacian: S = D^-1/2 W D^-1/2
        deg = np.clip(affinity.sum(axis=1), 1e-12, None)
        inv_sqrt = 1.0 / np.sqrt(deg)
        norm_aff = inv_sqrt[:, None] * affinity * inv_sqrt[None, :]
        eigval, eigvec = np.linalg.eigh(norm_aff)
        order = np.argsort(eigval)[::-1][: self.n_components]
        self.lam_ = np.clip(eigval[order], 1e-8, None)
        self.U_ = eigvec[:, order]
        self.deg_ = deg
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        z = self.pca_.transform(self.scaler_.transform(np.asarray(X, dtype=float)))
        z = self._l2(z)
        cross = np.clip(z @ self.ref_norm_.T, 0.0, 1.0)
        # degree-normalised cross affinity, degrees counted against the reference
        deg_new = np.clip(cross.sum(axis=1), 1e-12, None)
        b = (cross * (1.0 / np.sqrt(deg_new))[:, None]
             * (1.0 / np.sqrt(self.deg_))[None, :])
        return b @ (self.U_ / np.sqrt(self.lam_)[None, :])

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.U_ * np.sqrt(self.lam_)[None, :]


class FeatureBlock:
    """Scaled descriptor + spectral block used by the scale-sensitive models."""

    def __init__(self, n_components: int = 2):
        self.spectral = SpectralProjector(n_components=n_components)
        self.scaler = StandardScaler()

    def fit(self, X_desc: np.ndarray) -> "FeatureBlock":
        self.scaler.fit(X_desc)
        self.spectral.fit(X_desc)
        return self

    def transform(self, X_desc: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(X_desc)
        emb = self.spectral.transform(X_desc)
        return np.hstack([scaled, emb])

    def fit_transform(self, X_desc: np.ndarray) -> np.ndarray:
        self.fit(X_desc)
        return self.transform(X_desc)


def build_matrix(scaled_desc: np.ndarray, emb: np.ndarray) -> np.ndarray:
    return np.hstack([scaled_desc, emb])
