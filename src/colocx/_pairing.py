# Adapted from Wenxin Jiang’s pycoloc 0.2.2 (GPL-3.0-or-later).
"""Pair component log-BF rows: coloc.bf_bf, coloc.susie and coloc.susie_bf (coloc 6.0.3)."""

import warnings
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import _validation as val
from ._abf import combine, h4_status, logsumexp
from .result import HYPOTHESES, ColocResult


def _matrix(bf, snps, null_index, name):
    if isinstance(bf, Mapping):
        bf = pd.Series(bf)
    if snps is None and isinstance(bf, (pd.Series, pd.DataFrame)):
        labels = bf.index if isinstance(bf, pd.Series) else bf.columns
        snps = labels if null_index is None else labels[:-1]
    if snps is None:
        raise ValueError(f"{name} needs SNP IDs or a labeled Series/DataFrame")
    snps = val.ids(snps, name + " SNP IDs")
    a = np.asarray(bf, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    n = len(snps)
    if null_index is not None and null_index != n:
        raise ValueError("an explicit null must be the last column, index len(snps)")
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] != n + (null_index is not None):
        raise ValueError(f"{name} must have shape (L, m), or (L, m+1) with explicit null_index=m")
    if np.isnan(a).any() or np.isposinf(a).any():
        raise ValueError(f"{name} permits finite logBF or -inf, but not NaN or +inf")
    if null_index is not None:
        if not np.isfinite(a[:, -1]).all():
            raise ValueError("null logBF must be finite")
        a = a - a[:, -1, None]
    if not np.isfinite(a[:, :n]).any(axis=1).all():
        raise ValueError("every component must have some finite biological logBF")
    return a, snps


def _posterior_support(a, common_indices, n, p, has_null):
    # Conditioning on a biological association cancels the null mass exactly.
    # Compute this ratio on the full support, before SNP intersection.
    bio_norm = logsumexp(a[:, :n], axis=1)
    overlap = np.exp(logsumexp(a[:, common_indices], axis=1) - bio_norm)
    if not has_null:
        return overlap, np.zeros(len(a)), np.argmax(a[:, :n], axis=1)
    pi = min(p, 1 / n)
    prior = np.r_[np.repeat(pi, n), 1 - n * pi]
    prior[prior == 0] = 1e-16  # pinned logbf_to_pp zero-prior floor
    prior /= prior.sum()
    logpost = a + np.log(prior)
    norm = logsumexp(logpost, axis=1)
    return overlap, np.exp(logpost[:, -1] - norm), np.argmax(logpost, axis=1)


def coloc_bf_bf(
    bf1,
    bf2,
    *,
    snps1=None,
    snps2=None,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 5e-6,
    prior_weights1=None,
    prior_weights2=None,
    null_index1: int | None = None,
    null_index2: int | None = None,
    overlap_min: float = 0.5,
    trim_by_posterior: bool = True,
) -> ColocResult:
    """Colocalise every pair of natural-log Bayes-factor rows.

    Parameters
    ----------
    bf1, bf2 : array-like, shape (L, m) or (m,)
        Component rows of log BF (-inf for a zero BF), with a final null
        column when ``null_index`` is given.
    snps1, snps2 : sequence of str, optional
        SNP IDs of the columns, excluding the null. Default: Series or
        mapping keys, or DataFrame column labels.
    p1, p2, p12 : float
        Per-SNP priors; unlike coloc.abf, not adjusted for region size.
    prior_weights1, prior_weights2 : mapping, Series or array, optional
        Nonnegative SNP weights keyed by ID (arrays follow the SNP order).
    null_index1, null_index2 : int, optional
        Must equal m: the null is the last column. It is never inferred.
    overlap_min : float
        With ``trim_by_posterior``, a pair is dropped when the common SNPs
        hold less than this fraction of either component's posterior.
    trim_by_posterior : bool
        If every pair is dropped, the rows are kept with H1–H4 missing and
        status 'insufficient_overlap'.

    Returns
    -------
    ColocResult
        One row per pair, trait-1 rows varying fastest as in R expand.grid.
        idx1/idx2 are zero based, idx1_r/idx2_r one based. ``snp_pp_column``
        names each pair's SNP.PP.H4 column (P(shared SNP | H4)) in results.

    Examples
    --------
    >>> r = coloc_bf_bf([1., 3.], [2., 4.], snps1=['a', 'b'], snps2=['a', 'b'])
    >>> r.summary.idx1.tolist()
    [0]
    """
    pri = val.priors(p1, p2, p12)
    cutoff = val.prob(overlap_min, "overlap_min", allow_zero=True)
    a, s1 = _matrix(bf1, snps1, null_index1, "bf1")
    b, s2 = _matrix(bf2, snps2, null_index2, "bf2")
    w1 = val.weights(prior_weights1, s1, "prior_weights1")
    w2 = val.weights(prior_weights2, s2, "prior_weights2")
    index2 = {s: j for j, s in enumerate(s2)}
    common = np.array([s for s in s1 if s in index2], dtype=str)
    meta = {
        "input_nsnps": [len(s1), len(s2)],
        "null_indices": [null_index1, null_index2],
        "overlap_min": cutoff,
        "trim_by_posterior": bool(trim_by_posterior),
    }
    if not len(common):
        return ColocResult(
            pd.DataFrame(columns=["nsnps", *HYPOTHESES, "idx1", "idx2"]),
            pd.DataFrame({"snp": common}),
            pri,
            "coloc.bf_bf",
            "no_overlap",
            metadata=meta,
        )
    index1 = {s: j for j, s in enumerate(s1)}
    i1, i2 = [index1[s] for s in common], [index2[s] for s in common]
    prop1, ph01, hit1 = _posterior_support(a, i1, len(s1), p1, null_index1 is not None)
    prop2, ph02, hit2 = _posterior_support(b, i2, len(s2), p2, null_index2 is not None)
    todo = [(i, j) for j in range(len(b)) for i in range(len(a))]
    keep = [
        (i, j)
        for i, j in todo
        if not trim_by_posterior or (prop1[i] >= cutoff and prop2[j] >= cutoff)
    ]
    meta["dropped_pairs"] = [list(pair) for pair in todo if pair not in keep]
    meta["overlap1"], meta["overlap2"] = prop1.tolist(), prop2.tolist()
    w1, w2 = val.subset_weights(w1, common), val.subset_weights(w2, common)
    weights = {"prior_weights1": w1, "prior_weights2": w2}
    if not keep:
        warnings.warn(
            "common SNPs carry insufficient posterior support",
            UserWarning,
            stacklevel=2,
        )
        names1, names2 = list(s1) + ["null"], list(s2) + ["null"]
        rows = [
            dict(
                nsnps=len(common),
                hit1=names1[hit1[i]],
                hit2=names2[hit2[j]],
                idx1=i,
                idx2=j,
                idx1_r=i + 1,
                idx2_r=j + 1,
                overlap1=prop1[i],
                overlap2=prop2[j],
                status="insufficient_overlap",
                **dict(zip(HYPOTHESES, [min(ph01[i], ph02[j]), *[np.nan] * 4])),
            )
            for i, j in todo
        ]
        return ColocResult(
            pd.DataFrame(rows),
            pd.DataFrame({"snp": common}),
            pri,
            "coloc.bf_bf",
            "insufficient_overlap",
            weights,
            meta,
        )
    a, b = a[:, i1], b[:, i2]
    rows, columns = [], {"snp": common}
    for k, (i, j) in enumerate(keep):
        pp, spp, log_u = combine(a[i], b[j], pri, w1, w2)
        column = "SNP.PP.H4.abf" if len(keep) == 1 else f"SNP.PP.H4.row{k + 1}"
        columns[column], columns[column + ".weighted"] = spp, spp
        rows.append(
            dict(
                nsnps=len(common),
                hit1=common[np.argmax(a[i])],
                hit2=common[np.argmax(b[j])],
                idx1=i,
                idx2=j,
                idx1_r=i + 1,
                idx2_r=j + 1,
                overlap1=prop1[i],
                overlap2=prop2[j],
                status="ok",
                logU3=log_u[3],
                logU4=log_u[4],
                h4_status=h4_status(log_u[4], pp[4]),
                snp_pp_column=column,
                **dict(zip(HYPOTHESES, pp)),
            )
        )
    status = "ok" if len(keep) == len(todo) else "partially_trimmed"
    return ColocResult(
        pd.DataFrame(rows), pd.DataFrame(columns), pri, "coloc.bf_bf", status, weights, meta
    )


class _Fit(NamedTuple):
    lbf: np.ndarray  # (L, m) or (L, m + 1), null column shifted to zero
    snps: np.ndarray
    null_index: int | None
    cs_index: np.ndarray  # zero-based components that have a credible set
    cs: list  # SNP indices of each credible set
    converged: bool | None


def _fit_dict(fit):
    if isinstance(fit, Mapping):
        return fit
    if hasattr(fit, "as_dict"):
        return fit.as_dict()
    if hasattr(fit, "__dict__"):
        return vars(fit)
    raise TypeError("fit must be a mapping or an object with as_dict()")


def _fit(fit) -> _Fit:
    d = _fit_dict(fit)
    required = {"variant_ids", "lbf_variable", "sets", "converged"}
    if not required <= d.keys():
        raise ValueError(f"fit is missing {sorted(required - d.keys())}")
    lbf, snps = _matrix(d["lbf_variable"], d["variant_ids"], d.get("null_index"), "lbf_variable")
    cs = d["sets"].get("cs")
    cs = [] if cs is None else list(cs.values() if isinstance(cs, Mapping) else cs)
    members = [np.asarray(c, dtype=int) for c in cs]
    idx = np.asarray(d["sets"].get("cs_index", []), dtype=int)
    if (
        idx.ndim != 1
        or len(idx) != len(members)
        or len(set(idx.tolist())) != len(idx)
        or np.any((idx < 0) | (idx >= len(lbf)))
    ):
        raise ValueError("cs_index must contain distinct zero-based component IDs, one per CS")
    if any(c.ndim != 1 or not c.size or np.any((c < 0) | (c >= len(snps))) for c in members):
        raise ValueError("credible sets require nonempty biological SNP indices")
    return _Fit(lbf, snps, d.get("null_index"), idx, members, bool(d["converged"]))


def _as_fit(value, susie_args):
    if isinstance(value, Mapping) and "lbf_variable" not in value and "LD" in value:
        value = runsusie(value, **(susie_args or {}))
    return _fit(value)


def susie(
    fit1,
    fit2,
    *,
    susie_args=None,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 5e-6,
    prior_weights1=None,
    prior_weights2=None,
    overlap_min: float = 0.5,
    trim_by_posterior: bool = True,
) -> ColocResult:
    """Colocalise the credible-set components of two SuSiE fits.

    A fit is a mapping, or an object with ``as_dict()`` such as the prusie
    ``SusieResult``, holding ``variant_ids``, ``lbf_variable`` (L, m), or
    (L, m+1) with ``null_index=m``, ``sets`` (``cs`` and zero-based
    ``cs_index``) and ``converged``. A raw dataset with LD and N is first
    fitted with ``runsusie(dataset, **susie_args)``, which requires prusie.

    Every pair of components with a credible set is compared over all SNP
    columns; see ``bf_bf`` for the priors, weights and overlap trimming.
    idx1/idx2 are the original component IDs. Status is 'no_cs' when a fit
    has no credible set.
    """
    priors = val.priors(p1, p2, p12)
    f1 = _as_fit(fit1, susie_args)
    f2 = _as_fit(fit2, susie_args)
    options = dict(
        prior_weights1=prior_weights1,
        prior_weights2=prior_weights2,
        overlap_min=overlap_min,
        trim_by_posterior=trim_by_posterior,
    )
    return _pair(f1, f2, "coloc.susie", priors, options)


def susie_bf(
    fit1,
    bf2,
    *,
    snps2=None,
    null_index2=None,
    susie_args=None,
    p1=1e-4,
    p2=1e-4,
    p12=5e-6,
    prior_weights1=None,
    prior_weights2=None,
    overlap_min=0.5,
    trim_by_posterior=True,
):
    """Pair the credible-set components of one fit with every log-BF row of trait 2."""
    priors = val.priors(p1, p2, p12)
    f1 = _as_fit(fit1, susie_args)
    b, s2 = _matrix(bf2, snps2, null_index2, "bf2")
    f2 = _Fit(b, s2, null_index2, np.arange(len(b)), [], None)
    options = dict(
        prior_weights1=prior_weights1,
        prior_weights2=prior_weights2,
        overlap_min=overlap_min,
        trim_by_posterior=trim_by_posterior,
    )
    return _pair(f1, f2, "coloc.susie_bf", priors, options)


def _pair(f1, f2, method, priors, options):
    converged = [f.converged for f in (f1, f2) if f.converged is not None]
    if not all(converged):
        warnings.warn(
            "at least one SuSiE fit did not converge; inspect fit diagnostics",
            UserWarning,
            stacklevel=3,
        )
    meta = {
        "converged": converged,
        "credible_sets1": {int(i): f1.snps[c].tolist() for i, c in zip(f1.cs_index, f1.cs)},
        "credible_sets2": {int(i): f2.snps[c].tolist() for i, c in zip(f2.cs_index, f2.cs)},
    }
    if not len(f1.cs_index) or not len(f2.cs_index):
        warnings.warn("at least one fit has no credible sets", UserWarning, stacklevel=3)
        return ColocResult(
            pd.DataFrame(columns=["nsnps", *HYPOTHESES, "idx1", "idx2"]),
            pd.DataFrame(columns=["snp"]),
            priors,
            method,
            "no_cs",
            metadata=meta,
        )
    result = coloc_bf_bf(
        f1.lbf[f1.cs_index],
        f2.lbf[f2.cs_index],
        snps1=f1.snps,
        snps2=f2.snps,
        null_index1=f1.null_index,
        null_index2=f2.null_index,
        **priors,
        **options,
    )
    # Map credible-set ordinals back to the original component IDs.
    if len(result.summary):
        for k, f in ((1, f1), (2, f2)):
            original = f.cs_index[result.summary[f"idx{k}"].to_numpy(dtype=int)]
            result.summary[f"idx{k}"] = original
            result.summary[f"idx{k}_r"] = original + 1
    if "dropped_pairs" in result.metadata:
        result.metadata["dropped_pairs"] = [
            [int(f1.cs_index[i]), int(f2.cs_index[j])] for i, j in result.metadata["dropped_pairs"]
        ]
    result.method = method
    result.metadata.update(meta)
    return result


def annotate_susie(res, snp, LD):
    """Return a fit mapping with SNP IDs, named credible sets and between-set LD.

    As in R, ``sld`` holds below its diagonal the maximum r² between the
    members of two credible sets. The input fit is not modified.
    """
    ids = val.ids(snp)
    d = dict(_fit_dict(res))
    existing = d.get("variant_ids")
    if existing is not None and not np.array_equal(np.asarray(existing, str), ids):
        raise ValueError("existing variant_ids must match snp in order")
    d["variant_ids"] = ids.tolist()
    if np.shape(d.get("lbf_variable"))[-1:] == (len(ids) + 1,) and d.get("null_index") is None:
        d["null_index"] = len(ids)
    f = _fit(d)
    R = val.correlation(LD, len(ids), ids)
    sld = np.zeros((len(f.cs), len(f.cs)))
    for i, left in enumerate(f.cs):
        for j in range(i):
            sld[i, j] = np.max(R[np.ix_(left, f.cs[j])] ** 2)
    d.update(
        credible_sets={int(i): ids[c].tolist() for i, c in zip(f.cs_index, f.cs)},
        sld=pd.DataFrame(sld, index=f.cs_index, columns=f.cs_index),
        pruned=False,
    )
    return d


def runsusie(d, *, maxit=100, **kwargs):
    """Fit ``prusie.susie_rss`` to a dataset and return the annotated fit mapping.

    Needs snp, scalar N, signed LD in SNP order and z or beta/varbeta. Other
    keyword arguments (e.g. ``L``) go to prusie; check ``converged`` before use.
    """
    if not {"snp", "LD", "N"} <= d.keys():
        raise ValueError("runsusie requires snp, LD and N")
    ids = val.ids(d["snp"])
    n = val.scalar(d["N"], "N")
    if n <= 1:
        raise ValueError("runsusie requires N > 1")
    R = val.correlation(d["LD"], len(ids), ids)
    z = val.signed_z(d, len(ids))
    try:
        from prusie import susie_rss
    except ImportError as exc:
        raise ImportError("Install colocx[susie] to fit SuSiE, or pass existing fits") from exc
    kwargs.setdefault("max_iter", maxit)
    kwargs.setdefault("n_threads", 1)
    if kwargs.get("overwrite_ld"):
        raise ValueError("runsusie needs intact LD for annotation; omit overwrite_ld")
    fit = susie_rss(z=z, R=R, n=n, variant_ids=ids.tolist(), **kwargs)
    return annotate_susie(fit, ids, R)
