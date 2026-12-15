# Adapted from Wenxin Jiang’s pycoloc 0.2.2 (GPL-3.0-or-later).
"""Wakefield ABFs, the sdY estimator and stable O(m) coloc hypothesis sums.

Natural logs and float64 throughout.
"""

import numpy as np

from . import _validation as val


def logsumexp(x, axis=None):
    """``scipy.special.logsumexp`` for real input, without its per-call overhead.

    Same algorithm: the maximal terms are summed separately for precision.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -np.inf
    top = np.max(x, axis=axis, keepdims=True)
    at_top = x == top
    count = np.sum(at_top, axis=axis, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        rest = np.sum(np.where(at_top, 0.0, np.exp(x - top)), axis=axis, keepdims=True)
        out = np.log1p(rest / count) + np.log(count) + top
    return np.squeeze(out, axis=axis)[()]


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
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_ratio = 2 * np.log(sd_prior) - np.log(V)
        r = np.exp(-np.logaddexp(0, -log_ratio))
        out = 0.5 * (-np.logaddexp(0, log_ratio) + r * z**2)
    if not np.isfinite(out).all():
        raise ValueError("ABFs exceed float64 range; check effect and variance units")
    return r, out


def offdiag_logsum(a, b):
    """log sum over j != k of exp(a_j + b_k).

    Sums each a_j against the b mass before and after j, rather than
    subtracting the diagonal from the total, so H3 survives extreme
    coincident leads.
    """
    before = np.r_[-np.inf, np.logaddexp.accumulate(b)[:-1]]
    after = np.r_[np.logaddexp.accumulate(b[::-1])[-2::-1], -np.inf]
    return logsumexp(a + np.logaddexp(before, after))


def log_weights(w, m):
    if w is None:
        return np.zeros(m)
    # Work in log space to remain invariant to enormous overall scaling.
    with np.errstate(divide="ignore"):
        lw = np.log(np.asarray(w, dtype=np.float64))
    return np.log(float(m)) + lw - logsumexp(lw)


def conditional(logmass, norm=None):
    if norm is None:
        norm = logsumexp(logmass)
    return np.exp(logmass - norm) if np.isfinite(norm) else np.full(len(logmass), np.nan)


def h4_status(log_u4, pp_h4):
    """Separate zero configuration support from a representational underflow."""
    if np.isneginf(log_u4):
        return "zero_shared_evidence"
    return "posterior_underflow" if pp_h4 == 0 else "defined"


def combine(l1, l2, priors, w1=None, w2=None):
    """Return H0–H4, conditional shared SNP PP, and log(U0), ..., log(U4).

    The shared mass uses q12 = q1*q2*p12/(p1*p2), with no further prior
    normalization. The conditional is defined by logU4, not floating PP.H4.
    """
    m = len(l1)
    lw1, lw2 = log_weights(w1, m), log_weights(w2, m)
    a = l1 + np.log(priors["p1"]) + lw1
    b = l2 + np.log(priors["p2"]) + lw2
    shared = l1 + l2 + lw1 + lw2
    shared_norm = logsumexp(shared)
    h = np.array(
        [
            0.0,
            logsumexp(a),
            logsumexp(b),
            offdiag_logsum(a, b),
            np.log(priors["p12"]) + shared_norm,
        ]
    )
    return np.exp(h - logsumexp(h)), conditional(shared, shared_norm), h
