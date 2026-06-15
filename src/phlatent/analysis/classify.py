"""Clean-vs-adversarial classification on barcode summary vectors (Exp 1).

Features have very different scales (counts vs entropies vs sums), so always standardize.
Each (condition, layer) point cloud yields many summary vectors via subsampling, so there are
enough samples to train and cross-validate a logistic regression at each layer.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def make_classifier(C: float = 1.0, max_iter: int = 2000) -> Pipeline:
    """Standardize -> logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=max_iter))


def cross_val_accuracy(X, y, n_splits: int = 5, seed: int = 0, C: float = 1.0) -> np.ndarray:
    """Stratified k-fold accuracy. Falls back to resubstitution if classes are too small (smoke)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    min_class = int(np.bincount(y).min()) if y.size else 0
    n_splits = min(n_splits, min_class)
    if n_splits < 2:
        clf = make_classifier(C=C).fit(X, y)
        return np.array([clf.score(X, y)])
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_score(make_classifier(C=C), X, y, cv=cv, scoring="accuracy")


def fit_full(X, y, C: float = 1.0) -> Pipeline:
    return make_classifier(C=C).fit(np.asarray(X, dtype=float), np.asarray(y).astype(int))


def top_coefficients(clf: Pipeline, feature_names, k: int | None = None):
    """Return (feature_name, coefficient) pairs sorted by |coefficient| (most discriminative first)."""
    coefs = clf[-1].coef_.ravel()
    order = np.argsort(np.abs(coefs))[::-1]
    pairs = [(feature_names[i], float(coefs[i])) for i in order]
    return pairs if k is None else pairs[:k]
