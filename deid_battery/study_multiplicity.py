"""Exploratory paired bootstrap inference, preserving within-site dependence."""

from __future__ import annotations

import numpy as np


def bh(p):
    """BH-adjusted p-values in input order for one complete exploratory family."""
    p = np.asarray(p, dtype=float)
    if (
        p.ndim != 1
        or not p.size
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Supply the complete vector of probabilities")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    raw = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted[order] = np.minimum.accumulate(raw[::-1])[::-1].clip(max=1)
    return adjusted


def joint_limits(estimates, draws, sites):
    """Scale each centered contrast by its bootstrap SD, then take the row maximum."""
    if sites < 1 or len(draws) * 0.05 / sites < 10:
        raise ValueError(
            "Need positive site count and at least ten expected tail draws"
        )
    if not np.isfinite(draws).all() or not np.isfinite(estimates).all():
        raise ValueError("Incomplete paired family")
    sd = draws.std(axis=0, ddof=1)
    if np.any(sd <= 1e-14):
        raise ValueError("Degenerate contrast, joint inference unavailable")
    deviations = np.abs(draws - estimates)
    critical = np.quantile(
        (deviations / sd).max(axis=1), 1 - 0.05 / sites, method="higher"
    )
    # Two-sided, centered bootstrap. The finite Monte Carlo floor is 1/(B+1).
    p = (1 + (deviations >= np.abs(estimates)).sum(axis=0)) / (len(draws) + 1)
    return (
        np.column_stack((estimates - critical * sd, estimates + critical * sd)),
        p,
        bh(p),
    )
