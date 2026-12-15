"""Single-trait fine mapping following R coloc's finemap and credible.sets APIs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtri_exp, softmax

from . import _validation as val
from ._abf import wakefield
from ._math import log_weights
from ._pairing import _matrix
from ._signals import _condition, _fine_map, _linear_model, _selection_options
from ._single import process_dataset as _process


@dataclass
class FineMapResult:
    """Component-level hits and SNP posteriors conditional on association."""

    summary: pd.DataFrame
    results: pd.DataFrame
    priors: dict[str, float]


def process_dataset(dataset, suffix="", *, effect_priors=None):
    """Return SNP statistics and natural log ABFs; metadata live in DataFrame.attrs."""
    df, meta = _process(dataset, effect_priors)
    if suffix:
        df = df.rename(columns={k: f"{k}.{suffix}" for k in df if k not in ("snp", "position")})
    df.attrs.update(meta)
    return df


def _with_null(df, p1, prior_weights=None):
    n = len(df)
    p1 = val.scalar(p1, "p1")
    if p1 > 1:
        raise ValueError("p1 must lie in (0, 1]")
    p1 = val.adjust_prior(p1, n, "p1")
    w = val.weights(prior_weights, df.snp.to_numpy(), "prior_weights")
    prior = p1 * np.exp(log_weights(w, n))
    result = df.reset_index(drop=True).reindex(range(n + 1))
    result.loc[n, ["snp", "lABF"]] = ["null", 0.0]
    result["is_null"] = result.index == n
    result["prior"] = np.r_[prior, 1 - n * p1]
    with np.errstate(divide="ignore"):
        result["SNP.PP"] = softmax(result.lABF.to_numpy() + np.log(result.prior.to_numpy()))
    result.attrs["p1"] = p1
    return result


def abf(dataset, p1=1e-4, prior_weights=None, *, effect_priors=None):
    """Posterior for each single causal SNP and an explicit no-association row."""
    df = process_dataset(dataset, effect_priors=effect_priors)
    return _with_null(df, p1, prior_weights)


def credible_sets(dataset, credible_size=0.95):
    """Return the smallest descending posterior prefix reaching credible_size.

    As in coloc 6, include the null if it contributes to the selected set.
    """
    size = val.scalar(credible_size, "credible_size")
    if size > 1:
        raise ValueError("credible_size must lie in (0, 1]")
    if not {"snp", "SNP.PP"} <= set(dataset):
        raise ValueError("use finemap_abf output with snp and SNP.PP columns")
    pp = val.vector(dataset["SNP.PP"], len(dataset), "SNP.PP")
    if np.any(pp < 0) or not np.isclose(pp.sum(), 1, rtol=1e-10):
        raise ValueError("SNP.PP must be nonnegative and sum to one")
    order = np.argsort(-pp, kind="stable")
    count = np.searchsorted(np.cumsum(pp[order]), size) + 1
    return dataset.iloc[order[:count]][["snp", "SNP.PP"]].reset_index(drop=True)


def bf(bf1, p1=1e-4, *, snps=None, null_index=None):
    """Normalize each log-BF row over biological variants, conditional on association."""
    a, ids = _matrix(bf1, snps, null_index, "bf1")
    p1 = val.scalar(p1, "p1")
    if p1 > 1:
        raise ValueError("p1 must lie in (0, 1]")
    post = softmax(a[:, : len(ids)], axis=1)
    columns = ["SNP.PP.abf"] if len(a) == 1 else [f"SNP.PP.row{i + 1}" for i in range(len(a))]
    summary = pd.DataFrame({"nsnps": len(ids), "hit": ids[post.argmax(axis=1)]})
    results = pd.DataFrame(post.T, columns=columns)
    results.insert(0, "snp", ids)
    return FineMapResult(summary, results, {"p1": p1})


def signals(
    dataset, LD=None, method="single", r2thr=0.01, pthr=1e-6, maxhits=3, return_pp=False, *, p1=1e-4
):
    """Select significant signals, optionally returning sequential fine-mapping tables.

    The default returns a Series of signed hit Z scores indexed by SNP ID.
    For return_pp=True, attrs['hits'] and attrs['conditioned'] describe the
    selected hits and the SNPs conditioned on for each posterior column.
    """
    single = method == "single"
    selection = "mask" if single else method
    pthr, r2thr = _selection_options(selection, "iterative", maxhits, pthr, r2thr)
    df, meta = _process(dataset)
    d = dict(dataset, snp=df.snp.to_numpy())
    R = None
    if not single:
        matrix = d.get("LD") if LD is None else LD
        if matrix is None:
            raise ValueError("mask and cond require LD")
        R = val.correlation(matrix, len(df), d["snp"])
    selected, weak = _fine_map(
        d,
        df,
        meta,
        R,
        selection,
        "iterative",
        1 if single else maxhits,
        r2thr,
        -ndtri_exp(np.log(pthr) - np.log(2)),
    )
    hits = {} if weak else {s.hit: float(s.hit_z) for s in selected}
    if not return_pp:
        return pd.Series(hits, dtype=float, name="z").rename_axis("snp")
    # R est_all_cond includes the marginal and final residual fits for
    # multiple hits. The selection method does not change this refitting step.
    conditioned = [()]
    if len(hits) > 1:
        conditioned += [tuple(hits)[:k] for k in range(1, len(hits) + 1)]
    model = _linear_model(d, df, meta["sdY"]) if len(hits) > 1 or method == "cond" else None
    result = _with_null(df, p1)
    if model is not None:
        positions = pd.Index(d["snp"])
        for k, previous in enumerate(conditioned, 1):
            z, variance = _condition(model, R, positions.get_indexer(previous).tolist())
            shrink, logbf = wakefield(z, variance, meta["effect_prior_sd"])
            frame = _with_null(df.assign(z=z, V=variance, r=shrink, lABF=logbf), p1)
            if k == 1:
                result = frame
            else:
                result[f"lABF.{k}"] = frame.lABF
                result[f"SNP.PP.{k}"] = frame["SNP.PP"]
    result.attrs.update(hits=hits, conditioned=conditioned)
    return result
