"""PCA of barcode summary vectors (Exp 1 separation plot). Pure (no torch)."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_summaries(X, n_components: int = 2):
    """Standardize then PCA. Returns ``(coords (n, n_components), fitted_pca)``.

    ``fitted_pca.explained_variance_ratio_`` and ``.components_`` give variance and loadings
    (loadings are in standardized-feature space).
    """
    X = np.asarray(X, dtype=float)
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(n_components, *Xs.shape))
    coords = pca.fit_transform(Xs)
    return coords, pca
