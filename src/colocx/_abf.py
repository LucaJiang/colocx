"""Configuration sums from the published coloc model; no pycoloc dependency.

H3 enumerates distinct causal indices with each unordered pair contributing
both trait orientations. Prefix sums give linear time without subtracting
nearly equal total and shared evidence. See docs/method.md.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.special import logsumexp


def _is_real_scalar(value) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and np.ndim(value) == 0
        and isinstance(value, (int, float, np.integer, np.floating))
        and bool(np.isfinite(value))
    )


def estimate_sdY(V, maf, n):
    """Estimate quantitative phenotype SD by no-intercept regression.

    No-intercept least squares of 2 N f (1 - f) on 1 / varbeta, with the design
    scaled by min(varbeta) to avoid squaring huge precisions.
    """
    if maf is None or n is None:
        raise ValueError("quant traits need sdY, or MAF and N to estimate it")
    V = np.asarray(V, float)
    if not np.isfinite(V).all() or np.any(V <= 0):
        raise ValueError("sampling variances must be finite and positive")
    maf = np.asarray(maf, float)
    if np.any((maf <= 0) | (maf >= 1)):
        raise ValueError("MAF must lie strictly between zero and one")
    vmin = np.min(V)
    x = vmin / V
    y = 2 * n * maf * (1 - maf)
    return float(np.sqrt(vmin * np.dot(x, y) / np.dot(x, x)))


def wakefield(z, V, sd_prior):
    """Wakefield log ABF for a Gaussian effect prior."""
    log_ratio = 2 * np.log(sd_prior) - np.log(V)
    r = np.exp(-np.logaddexp(0, -log_ratio))
    out = 0.5 * (-np.logaddexp(0, log_ratio) + r * z**2)
    if not np.isfinite(out).all():
        raise ValueError("ABFs exceed float64 range; check effect and variance units")
    return r, out


def hypothesis_posterior(logbf1, logbf2, p1, p2, p12):
    m = len(logbf1)
    adjusted = []
    for name, prior in zip(("p1", "p2", "p12"), (p1, p2, p12)):
        if not _is_real_scalar(prior) or not 0 < prior <= 1:
            raise ValueError(f"{name} must be a finite scalar in (0, 1]")
        prior = float(prior)
        if m * prior >= 1:
            warnings.warn(
                f"{name} * nsnps >= 1; setting {name}=1/(nsnps+1)",
                UserWarning,
                stacklevel=3,
            )
            prior = 1 / (m + 1)
        adjusted.append(prior)
    lp1, lp2, lp12 = np.log(adjusted)
    evidence = np.column_stack((logbf1, logbf2))
    # For index j, combine each trait's evidence with the other trait at i < j.
    prefix = np.logaddexp.accumulate(evidence, axis=0)
    distinct = logsumexp(evidence[1:, ::-1] + prefix[:-1]) if m > 1 else -np.inf
    logmass = np.array(
        [
            0.0,
            lp1 + logsumexp(logbf1),
            lp2 + logsumexp(logbf2),
            lp1 + lp2 + distinct,
            lp12 + logsumexp(logbf1 + logbf2),
        ]
    )
    return np.exp(logmass - logsumexp(logmass))
