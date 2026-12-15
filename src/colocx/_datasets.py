"""Dataset diagnostics and trimming, adapted from coloc 5.2.3 helpers."""

import warnings
from collections.abc import Mapping
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import _validation as val

_VECTOR_KEYS = ("beta", "varbeta", "pvalues", "MAF", "snp", "position", "z")


def check_dataset(d, suffix="", req=("type", "snp"), warn_minp=1e-6):
    """Validate a coloc mapping, returning None and warning for weak association.

    LD arrays must already follow SNP order. Labeled LD must match both axes.
    ``req`` adds required fields but does not relax statistical requirements.
    """
    if not isinstance(d, Mapping):
        raise TypeError("dataset must be a mapping")
    prefix = f"dataset {suffix} " if suffix else "dataset "
    missing = set(req) - d.keys()
    if missing:
        raise ValueError(prefix + "missing required elements " + ", ".join(sorted(missing)))
    if d.get("type") not in ("quant", "cc"):
        raise ValueError(prefix + "type must be quant or cc")
    keys = [k for k in _VECTOR_KEYS if k in d]
    if not keys:
        raise ValueError(prefix + "requires variant data")
    first = np.asarray(d[keys[0]])
    if first.ndim != 1 or not len(first):
        raise ValueError(prefix + "variant data must be nonempty one-dimensional vectors")
    n = len(first)
    for key in keys:
        if key == "snp":
            if len(val.ids(d[key])) != n:
                raise ValueError(prefix + "lengths of inputs do not match")
        else:
            val.vector(d[key], n, key)
    for key in ("N", "sdY"):
        if key in d:
            val.scalar(d[key], key)
    if "s" in d and not 0 < val.scalar(d["s"], "s") < 1:
        raise ValueError("s must be between 0 and 1")
    if "MAF" in d and np.any((np.asarray(d["MAF"]) <= 0) | (np.asarray(d["MAF"]) >= 1)):
        raise ValueError("MAF must lie strictly between 0 and 1")
    if "pvalues" in d and np.any((np.asarray(d["pvalues"]) <= 0) | (np.asarray(d["pvalues"]) > 1)):
        raise ValueError("pvalues must lie in (0, 1]")
    if "varbeta" in d and np.any(np.asarray(d["varbeta"]) <= 0):
        raise ValueError("varbeta must be positive")
    if {"beta", "varbeta"} <= d.keys():
        p = 2 * ndtr(-np.abs(np.asarray(d["beta"]) / np.sqrt(d["varbeta"])))
    else:
        if not {"pvalues", "MAF", "N"} <= d.keys():
            raise ValueError("require pvalues, MAF and N when beta and varbeta are unavailable")
        if d["type"] == "cc" and "s" not in d:
            raise ValueError("case-control pvalues require case fraction s")
        p = np.asarray(d["pvalues"])
    if d["type"] == "quant" and "sdY" not in d and not {"MAF", "N"} <= d.keys():
        raise ValueError("quantitative data require sdY or MAF and N")
    if "LD" in d:
        val.correlation(d["LD"], n, d.get("snp"))
    threshold = val.scalar(warn_minp, "warn_minp", positive=False)
    if not 0 <= threshold <= 1:
        raise ValueError("warn_minp must lie in [0, 1]")
    if np.min(p) > threshold:
        warnings.warn(
            f"{prefix}minimum p value is {np.min(p):.3g}; check varbeta contains variances if unexpected",
            UserWarning,
            stacklevel=2,
        )


def check_alignment(d, thr=0.2, do_plot=True, *, ax=None, bins=30):
    """Return the positive fraction of zᵢzⱼ/LDᵢⱼ where |LDᵢⱼ| > thr.

    Includes diagonal and both triangles, as in R coloc. This is a diagnostic,
    not an allele harmonization procedure. Plot on ``ax`` or a new axes.
    """
    check_dataset(d)
    if not {"beta", "varbeta", "LD"} <= d.keys():
        raise ValueError("alignment requires beta, varbeta and LD")
    thr = val.scalar(thr, "thr", positive=False)
    if not 0 <= thr < 1:
        raise ValueError("thr must lie in [0, 1)")
    z = np.asarray(d["beta"]) / np.sqrt(d["varbeta"])
    ld = np.asarray(d["LD"])
    keep = np.abs(ld) > thr
    rows, cols = np.nonzero(keep)
    ratios = z[rows] * z[cols] / ld[rows, cols]
    fraction = float(np.mean(ratios > 0))
    if do_plot:
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        ax.hist(ratios, bins=bins, label=f"{100 * fraction:.1f}% positive")
        ax.axvline(0, color="red")
        ax.set(
            xlabel="Ratio of product of Z scores to LD",
            ylabel="SNP pair count",
            title="Alignment check",
        )
        ax.legend()
    return fraction


def subset_dataset(dataset, index):
    """Copy a dataset and retain zero-based integer indices or a boolean mask.

    Subsets every variant-length vector and square variant matrix. Scalars
    are preserved. Empty selections return empty variant arrays.
    """
    if not isinstance(dataset, Mapping) or "snp" not in dataset:
        raise ValueError("dataset requires snp IDs")
    n = len(val.ids(dataset["snp"]))
    index = np.asarray(index)
    if index.ndim != 1:
        raise ValueError("index must be a one-dimensional integer vector or boolean mask")
    if index.dtype.kind == "b":
        if len(index) != n:
            raise ValueError("boolean mask must match SNP count")
        index = np.flatnonzero(index)
    elif index.size == 0:
        index = np.array([], dtype=int)
    elif index.dtype.kind not in "iu":
        raise ValueError("index must contain integers")
    if np.any(index < 0) or np.any(index >= n):
        raise ValueError("index is outside the zero-based SNP range")
    if len(np.unique(index)) != len(index):
        raise ValueError("index must not duplicate SNPs")
    out = {}
    for key, value in dataset.items():
        if key in ("N", "type", "s", "sdY"):
            out[key] = deepcopy(value)
            continue
        a = np.asarray(value)
        if a.shape == (n, n):
            out[key] = (
                value.iloc[index, index].copy()
                if isinstance(value, pd.DataFrame)
                else a[np.ix_(index, index)]
            )
        elif a.shape == (n,):
            out[key] = value.iloc[index].copy() if isinstance(value, pd.Series) else a[index]
        else:
            out[key] = deepcopy(value)
    return out


def findends(d, maxz=4, maxr2=0.1, do_plot=False, *, ax=None):
    """Return a mask spanning strong z scores and their LD-linked boundaries.

    Uses explicit ``z`` or computes it from beta and varbeta. At each edge,
    preserves R's signed maximum LD before squaring. Set maxr2=0 to disable
    LD extension. Position order need not be sorted.
    """
    if "position" not in d:
        raise ValueError("need position")
    position = np.asarray(d["position"], dtype=float)
    if position.ndim != 1 or not len(position) or not np.isfinite(position).all():
        raise ValueError("position must be a nonempty finite vector")
    n = len(position)
    if "z" in d:
        z = val.vector(d["z"], n, "z")
    elif {"beta", "varbeta"} <= d.keys():
        v = val.vector(d["varbeta"], n, "varbeta")
        if np.any(v <= 0):
            raise ValueError("varbeta must be positive")
        z = val.vector(d["beta"], n, "beta") / np.sqrt(v)
    else:
        raise ValueError("need z or beta and varbeta")
    maxz = val.scalar(maxz, "maxz", positive=False)
    maxr2 = val.scalar(maxr2, "maxr2", positive=False)
    if maxz < 0 or not 0 <= maxr2 < 1:
        raise ValueError("require maxz >= 0 and 0 <= maxr2 < 1")
    strong = np.flatnonzero(np.abs(z) > maxz)
    if not len(strong):
        raise ValueError("no absolute z score exceeds maxz")
    left, right = np.min(position[strong]), np.max(position[strong])
    if maxr2 > 0:
        if "LD" not in d:
            raise ValueError("LD required for maxr2 > 0")
        ld = val.correlation(d["LD"], n, d.get("snp"))
        linked = np.max(ld[:, strong], axis=1) ** 2 > maxr2
        left_candidates = position[linked & (position <= left)]
        right_candidates = position[linked & (position >= right)]
        if len(left_candidates):
            left = np.min(left_candidates)
        if len(right_candidates):
            right = np.max(right_candidates)
    keep = (position >= left) & (position <= right)
    if do_plot:
        import matplotlib.pyplot as plt
        from scipy.special import log_ndtr

        if ax is None:
            _, ax = plt.subplots()
        ax.scatter(position, -(np.log(2) + log_ndtr(-np.abs(z))) / np.log(10))
        ax.axvline(left, color="red")
        ax.axvline(right, color="red")
        ax.set(xlabel="Position", ylabel="−log₁₀(p)")
    return keep
