"""Ratio-gated Kendall agreement for ranking engineering alternatives."""
from .core import (RGKResult, RStarResult, tau_g, tau_curve, g_star, bootstrap_ci,
                   ordering_reliability, ratio_for_reliability)

__version__ = "1.1.0"
__all__ = ["RGKResult", "RStarResult", "tau_g", "tau_curve", "g_star", "bootstrap_ci",
           "ordering_reliability", "ratio_for_reliability"]
