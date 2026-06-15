"""Plotting (matplotlib, Agg backend). Pure (no torch)."""
from .plots import plot_barcodes, plot_feature_comparison, plot_pca

__all__ = ["plot_pca", "plot_barcodes", "plot_feature_comparison"]
