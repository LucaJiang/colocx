"""Multiple-signal comparisons following coloc 5.2.3, R/split.R (Chris Wallace).

The signals calculation has its own H3 and masking conventions. See
docs/method.md for the differences from coloc.abf and coloc.block.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp, ndtri_exp

from . import _validation as val
from ._abf import wakefield
from ._single import process_dataset
from .result import HYPOTHESES, ColocResult


@dataclass
class _Signal:
    hit: str
    hit_z: float
    z: np.ndarray
    logbf: np.ndarray
    masked: np.ndarray


def _genotype_variance(maf, beta, s):
    # An additive log odds ratio shifts the control allele logit in cases.
    case_maf = expit(logit(maf) + beta)
    mean = (1 - s) * maf + s * case_maf
    variance = 2 * mean * (1 - mean) + 2 * s * (1 - s) * (case_maf - maf) ** 2
    return variance, 2 * s * (1 - s) * (case_maf - maf)


def _linear_model(d, df, sd_y):
    """Reconstruct the cross-product scales used by est_cond, without a full X'X."""
    if not {"N", "MAF", "beta", "varbeta"} <= d.keys():
        raise ValueError("method='cond' requires beta, varbeta, MAF and N")
    n = float(d["N"])
    if n <= 1:
        raise ValueError("conditioning requires N > 1")
    beta = np.asarray(d["beta"], float)
    V, maf = df.V.to_numpy(), df.MAF.to_numpy()
    if d["type"] == "quant":
        vx = 2 * maf * (1 - maf)
        vy = sd_y**2
    else:
        if "s" not in d:
            raise ValueError("case-control conditioning requires case fraction s")
        s = float(d["s"])
        vy = s * (1 - s)
        vx, cov = _genotype_variance(maf, beta, s)
        beta = cov / vx
        V = (vy / vx - beta**2) / (n - 1)
        z = df.z.to_numpy()
        if np.any(z):
            slope = np.dot(z, beta / np.sqrt(V)) / np.dot(z, z)
            if not 0.9 <= slope <= 1.1:
                warnings.warn("poor case-control linear approximation", UserWarning, stacklevel=4)
        # As in R's VMAF.cc, est_cond uses the converted beta for this step.
        vx = _genotype_variance(maf, beta, s)[0] * n / (n - 1)
    return beta, V, np.sqrt(n * vx), n * vy, n


def _condition(model, R, selected):
    beta, V, scale, yy, n = model
    if not selected:
        return beta / np.sqrt(V), V
    if n <= len(selected) + 1:
        raise ValueError("not enough residual degrees of freedom for conditioning")
    cross = R[:, selected]
    keep = np.max(cross**2, axis=1) <= 0.8
    # Scale each column of X to unit norm. Only the small lead matrix is solved.
    try:
        projection = np.linalg.solve(cross[selected], cross.T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular LD among selected signals") from exc
    xy = beta * scale
    fitted = projection @ xy[selected]
    residual = xy - fitted
    rss = yy - xy[selected] @ np.linalg.solve(cross[selected], xy[selected])
    variance = (rss - residual * xy) / (n - len(selected) - 1)
    variance *= 1 - np.sum(cross * projection, axis=1)
    Vc = np.where(keep, np.abs(variance) / scale**2, V)
    if not np.all(np.isfinite(Vc) & (Vc > 0)):
        raise ValueError("conditional variance is zero or nonfinite; check LD and sample size")
    return np.where(keep, residual / scale / np.sqrt(Vc), 0.0), Vc


def _fine_map(d, df, meta, R, method, mode, maxhits, r2thr, zthr):
    """Select hits on full trait support, then evaluate only reported comparisons."""
    model = _linear_model(d, df, meta["sdY"]) if method == "cond" else None
    z = df.z.to_numpy()
    hits, scores, steps = [], [], []
    while len(hits) < maxhits:
        if model is None:
            if hits:
                cross = R[:, hits]
                # R map_mask compares |r| with sqrt(r2thr), while coloc.process
                # compares r² with r2thr. At r=0.1 these can differ by one ULP.
                excluded = np.any(np.abs(cross) > np.sqrt(r2thr), axis=1)
                if excluded.all():
                    break
                rank = np.abs(z) - np.abs(cross @ np.abs(z[hits]))
                best = np.argmax(np.where(excluded, -np.inf, rank))
                masked = np.any(cross**2 > r2thr, axis=1)
            else:
                masked = np.zeros(len(z), bool)
                best = np.argmax(np.abs(z))
            current = z
        else:
            current, V = _condition(model, R, hits)
            best = np.argmax(np.abs(current))
            if best in hits:
                break
        # R uses the strongest marginal SNP if no hit passes pthr.
        weak = abs(current[best]) < zthr
        if hits and weak:
            break
        hits.append(int(best))
        scores.append(current[best])
        if model is None:
            steps.append((np.where(masked, 0.0, z), df.lABF.to_numpy(), masked))
        elif mode == "iterative":
            steps.append((current, wakefield(current, V, meta["effect_prior_sd"])[1], None))
        if weak:
            break
    if model is not None and mode == "allbutone":
        for hit in hits:
            current, V = _condition(model, R, [k for k in hits if k != hit])
            steps.append((current, wakefield(current, V, meta["effect_prior_sd"])[1], None))
    signals = [
        _Signal(d["snp"][hit], score, zi, bf, np.zeros(len(z), bool) if mask is None else mask)
        for hit, score, (zi, bf, mask) in zip(hits, scores, steps)
    ]
    return signals, bool(abs(scores[0]) < zthr)


def _compare(a, b, i, j, pri):
    """Factor the R signals H3 grid into two sums plus the masked cells."""
    x, y = a.logbf[i], b.logbf[j]
    mx, my = a.masked[i], b.masked[j]
    shared = np.where(mx | my, -1.1, x + y)
    # coloc.detail includes diagonal pairs in the H3 grid. coloc.process
    # assigns log BF 0 to every cell masked on either axis of that grid.
    log_grid = logsumexp(x[~mx]) + logsumexp(y[~my])
    n_masked = len(x) ** 2 - int((~mx).sum()) * int((~my).sum())
    if n_masked:
        log_grid = np.logaddexp(log_grid, np.log(n_masked))
    x, y = np.where(mx, -1.1, x), np.where(my, -1.1, y)
    p1, p2, p12 = np.log([pri["p1"], pri["p2"], pri["p12"]])
    norm = logsumexp(shared)
    mass = np.array([0, p1 + logsumexp(x), p2 + logsumexp(y), p1 + p2 + log_grid, p12 + norm])
    return np.exp(mass - logsumexp(mass)), np.exp(shared - norm), (x, y, shared)


def _selection_options(method, mode, maxhits, pthr, r2thr):
    if method not in ("mask", "cond"):
        raise ValueError("method must be 'mask' or 'cond'")
    if mode not in ("iterative", "allbutone") or (method == "mask" and mode != "iterative"):
        raise ValueError("mode must be 'iterative' or, for cond only, 'allbutone'")
    if isinstance(maxhits, bool) or not isinstance(maxhits, (int, np.integer)) or maxhits < 1:
        raise ValueError("maxhits must be a positive integer")
    pthr = val.scalar(pthr, "pthr")
    r2thr = val.scalar(r2thr, "r2thr", positive=False)
    if pthr > 1 or not 0 <= r2thr < 1:
        raise ValueError("pthr must be in (0, 1] and r2thr in [0, 1)")
    return pthr, r2thr


def signals(
    dataset1,
    dataset2,
    *,
    method="mask",
    LD=None,
    MAF=None,
    mode="iterative",
    p1=1e-4,
    p2=1e-4,
    p12=1e-5,
    maxhits=3,
    r2thr=0.01,
    pthr=1e-6,
) -> ColocResult:
    """Compare pairs of signals by LD masking or summary-statistic conditioning.

    Supply coloc.abf datasets and signed correlation matrices in each dataset's
    ``LD`` field, or one shared ``LD`` in identical SNP order. ``method="mask"``
    masks variants with r² > r2thr to earlier hits. ``method="cond"`` requires
    signed beta, varbeta, MAF and N, plus case fraction s for case-control
    traits. Conditioning supports ``mode="iterative"`` and ``"allbutone"``.

    Selection stops at maxhits or a two-sided P above pthr. If no SNP passes,
    the strongest SNP is retained and metadata records the fallback. The
    summary has one row per signal pair. Its snp_pp_column identifies the
    conditional shared-SNP probabilities in results. See docs/method.md for
    the R coloc.signals conventions and differences from coloc.abf.
    """
    pthr, r2thr = _selection_options(method, mode, maxhits, pthr, r2thr)
    pri = val.priors(p1, p2, p12)
    d1, d2 = val.datasets(dataset1, dataset2, MAF)
    same_order = np.array_equal(d1["snp"], d2["snp"])
    if LD is not None and not same_order:
        raise ValueError("shared LD requires identical SNP order; supply LD per dataset")
    frames, metas, matrices = [], [], []
    for d in (d1, d2):
        matrix = d.get("LD", LD)
        if matrix is None:
            raise ValueError("coloc.signals requires LD for each trait")
        if matrices and matrix is d1.get("LD", LD) and same_order:
            R = matrices[0]
        else:
            R = val.correlation(matrix, len(d["snp"]), d["snp"])
        df, meta = process_dataset(d)
        frames.append(df)
        metas.append(meta)
        matrices.append(R)
    common, i, j = np.intersect1d(d1["snp"], d2["snp"], return_indices=True)
    metadata = dict(method=method, mode=mode, dataset1=metas[0], dataset2=metas[1])
    columns = {"snp": common}
    if not len(common):
        return ColocResult(
            pd.DataFrame(columns=["nsnps", *HYPOTHESES]),
            pd.DataFrame(columns),
            pri,
            "coloc.signals",
            "no_overlap",
            metadata=metadata,
        )
    if "position" in frames[0] and "position" in frames[1]:
        pos = frames[0].position.to_numpy()[i]
        if not np.array_equal(pos, frames[1].position.to_numpy()[j]):
            raise ValueError("shared SNPs have conflicting positions")
        columns["position"] = pos
    zthr = -ndtri_exp(np.log(pthr) - np.log(2.0))
    (left, weak1), (right, weak2) = [
        _fine_map(d, df, meta, R, method, mode, maxhits, r2thr, zthr)
        for d, df, meta, R in zip((d1, d2), frames, metas, matrices)
    ]
    metadata["fallback"] = [weak1, weak2]
    rows, dropped = [], []
    for b in right:
        for a in left:
            if method == "mask" and len(left) * len(right) > 1:
                if np.count_nonzero(~(a.masked[i] | b.masked[j])) <= 1:
                    dropped.append((a.hit, b.hit))
                    continue
            pp, snp_pp, evidence = _compare(a, b, i, j, pri)
            k = len(rows) + 1
            column = f"SNP.PP.H4.row{k}"
            columns[column] = snp_pp
            columns[f"z.df1.row{k}"] = a.z[i]
            columns[f"z.df2.row{k}"] = b.z[j]
            rows.append(
                {
                    "hit1": a.hit,
                    "hit2": b.hit,
                    "nsnps": len(common),
                    **dict(zip(HYPOTHESES, pp)),
                    **{
                        name: common[np.argmax(x)]
                        for name, x in zip(("best1", "best2", "best4"), evidence)
                    },
                    "hit1.margz": a.hit_z,
                    "hit2.margz": b.hit_z,
                    "snp_pp_column": column,
                }
            )
    metadata["dropped_pairs"] = dropped
    status = "partially_trimmed" if dropped else "ok"
    summary = pd.DataFrame(rows)
    if not rows:
        status = "insufficient_overlap"
        summary = pd.DataFrame(columns=["nsnps", *HYPOTHESES, "hit1", "hit2"])
    return ColocResult(
        summary, pd.DataFrame(columns), pri, "coloc.signals", status, metadata=metadata
    )
