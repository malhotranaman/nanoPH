"""Pure analysis layer (no torch): classification, PCA, permutation tests, trajectories."""
from .classify import cross_val_accuracy, fit_full, make_classifier, top_coefficients
from .pca import pca_summaries
from .stats import bootstrap_ci, permutation_test

__all__ = [
    "make_classifier", "cross_val_accuracy", "fit_full", "top_coefficients",
    "pca_summaries", "permutation_test", "bootstrap_ci",
]
