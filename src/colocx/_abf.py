"""Wakefield ABF, phenotype-SD estimator, and O(m) unweighted hypothesis posteriors."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from . import _validation as val


def estimate_sdY(V, maf, n) -> float:
    """Estimate quantitative phenotype SD via no-intercept regression of 2Nf(1-f) on 1/V."""
    if maf is None or n is None:
        raise ValueError("quant traits need sdY, or MAF and N to estimate it")
    V = np.asarray(V, dtype=float)
    if not np.isfinite(V).all() or np.any(V <= 0):
        raise ValueError("sampling variances must be finite and positive")
    maf = np.asarray(maf, dtype=float)
    if maf.shape != V.shape or not np.isfinite(maf).all() or np.any((maf <= 0) | (maf >= 1)):
        raise ValueError("MAF must be a finite vector in (0, 1) matching varbeta")
    n = val.scalar(n, "n")
    vmin = np.min(V)
    x = vmin / V
    y = 2 * n * maf * (1 - maf)
    return float(np.sqrt(vmin * np.dot(x, y) / np.dot(x, x)))


def wakefield(z, V, sd_prior):
    """Wakefield shrinkage r and natural-log ABF under a Gaussian effect prior."""
    log_ratio = 2 * np.log(sd_prior) - np.log(V)
    r = np.exp(-np.logaddexp(0, -log_ratio))
    out = 0.5 * (-np.logaddexp(0, log_ratio) + r * z**2)
    if not np.isfinite(out).all():
        raise ValueError("ABFs exceed float64 range; check effect and variance units")
    return r, out


def hypothesis_posterior(logbf1, logbf2, p1, p2, p12):
    """Unweighted coloc H0..H4 posteriors with large-region prior adjustment."""
    m = len(logbf1)
    pri = val.priors(p1, p2, p12)
    lp1, lp2, lp12 = np.log([val.adjust_prior(pri[k], m, k) for k in ("p1", "p2", "p12")])
    evidence = np.column_stack((logbf1, logbf2))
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
