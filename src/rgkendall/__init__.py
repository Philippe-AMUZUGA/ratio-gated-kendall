"""Ratio-gated Kendall agreement for ranking engineering alternatives."""
from .core import RGKResult, tau_g, tau_curve, g_star, bootstrap_ci

__version__ = "1.0.0"
__all__ = ["RGKResult", "tau_g", "tau_curve", "g_star", "bootstrap_ci"]
