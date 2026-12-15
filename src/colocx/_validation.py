# Adapted from Wenxin Jiang’s pycoloc 0.2.2 (GPL-3.0-or-later).
"""Shared input, scalar, array, and SNP-alignment validation helpers."""

import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd


def ids(values, name="snp") -> np.ndarray:
    # Fixed-width Unicode has no missing-value sentinel. Other inputs must be
    # checked before conversion so None, NaN and pd.NA cannot become IDs.
    unicode_array = isinstance(values, np.ndarray) and values.dtype.kind == "U"
    raw = np.asarray(values, dtype=None if unicode_array else object)
    if raw.ndim != 1 or not len(raw) or (not unicode_array and pd.isna(raw).any()):
        raise ValueError(f"{name} must be a nonempty one-dimensional sequence without missing IDs")
    out = raw.copy() if unicode_array else raw.astype(str)
    unique = set(out.tolist())
    if "" in unique or len(unique) != len(out):
        raise ValueError(f"{name} must contain unique nonempty IDs")
    return out


def vector(value, n: int, name: str) -> np.ndarray:
    out = np.asarray(value, dtype=np.float64)
    if out.shape != (n,) or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite vector of length {n}")
    return out


def scalar(value, name: str, *, positive=True) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric")
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 0 or not np.isfinite(a) or (positive and a <= 0):
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}scalar")
    return float(a)


def int_scalar(value, name: str, *, min_value: int = 1, max_value: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    v = int(value)
    if v < min_value or (max_value is not None and v > max_value):
        hi = f" and <= {max_value}" if max_value is not None else ""
        raise ValueError(f"{name} must be an integer >= {min_value}{hi}")
    return v


def prob(value, name: str, *, allow_zero: bool = False, strict_upper: bool = False) -> float:
    v = scalar(value, name, positive=not allow_zero)
    if (allow_zero and v < 0) or (strict_upper and v >= 1) or (not strict_upper and v > 1):
        lo = "[" if allow_zero else "("
        hi = ")" if strict_upper else "]"
        raise ValueError(f"{name} must lie in {lo}0, 1{hi}")
    return v


def signed_z(d: Mapping, n: int, *, prefer_z: bool = True) -> np.ndarray:
    """Extract signed z-scores from z or beta/varbeta."""
    has_bv = "beta" in d and "varbeta" in d
    if prefer_z and "z" in d:
        return vector(d["z"], n, "z")
    if has_bv:
        v = vector(d["varbeta"], n, "varbeta")
        if np.any(v <= 0):
            raise ValueError("varbeta must be positive")
        return vector(d["beta"], n, "beta") / np.sqrt(v)
    if "z" in d:
        return vector(d["z"], n, "z")
    raise ValueError("requires signed z or beta and varbeta")


def check_positions(snps1, pos1, snps2, pos2) -> None:
    """Raise if any shared SNP has conflicting genomic coordinates."""
    coords1 = dict(zip(snps1, pos1))
    for s, p in zip(snps2, pos2):
        if s in coords1 and coords1[s] != p:
            raise ValueError("shared SNPs have conflicting positions")


def dataset(data):
    """Copy a trait mapping and normalize its SNP IDs once, before alignment."""
    if not isinstance(data, Mapping):
        raise TypeError("dataset must be a mapping")
    if "snp" not in data:
        raise ValueError("dataset requires explicit snp IDs")
    return dict(data, snp=ids(data["snp"]))


def datasets(dataset1, dataset2, MAF=None):
    """Copy both mappings and bind any shared frequency vector by SNP ID."""
    d1, d2 = dataset(dataset1), dataset(dataset2)
    if MAF is not None:
        if isinstance(MAF, Mapping):
            for d in (d1, d2):
                if "MAF" not in d:
                    d["MAF"] = [MAF[s] for s in d["snp"]]
        else:
            if not np.array_equal(d1["snp"], d2["snp"]):
                raise ValueError("shared MAF array requires identical SNP order; use keyed MAF")
            for d in (d1, d2):
                d.setdefault("MAF", MAF)
    return d1, d2


def correlation(matrix, n, snp=None):
    """Validate signed LD. When labeled, both axes must follow the supplied IDs."""
    if isinstance(matrix, pd.DataFrame) and snp is not None:
        for axis in (matrix.index, matrix.columns):
            if not np.array_equal(axis.astype(str), np.asarray(snp, dtype=str)):
                raise ValueError("LD labels must match the dataset SNP order on both axes")
    R = np.asarray(matrix, dtype=float)
    if R.shape != (n, n) or not np.isfinite(R).all():
        raise ValueError(f"LD must be a finite {n} by {n} matrix in SNP order")
    if not np.allclose(R, R.T, atol=1e-8, rtol=0) or not np.allclose(np.diag(R), 1):
        raise ValueError("LD must be a symmetric correlation matrix with unit diagonal")
    if np.any(np.abs(R) > 1 + 1e-8):
        raise ValueError("LD correlations must lie in [-1, 1]")
    return R


def priors(p1, p2, p12) -> dict[str, float]:
    out = {k: scalar(v, k) for k, v in zip(("p1", "p2", "p12"), (p1, p2, p12))}
    if max(out.values()) > 1:
        raise ValueError("base priors must lie in (0, 1]; use weights for variant-specific priors")
    return out


def adjust_prior(p: float, n: int, name: str) -> float:
    if n * p >= 1:
        warnings.warn(
            f"{name} * nsnps >= 1; setting {name}=1/(nsnps+1)",
            UserWarning,
            stacklevel=3,
        )
        return 1.0 / (n + 1)
    return p


def weights(value, snps: np.ndarray, name: str) -> pd.Series | None:
    if value is None:
        return None
    if isinstance(value, (Mapping, pd.Series)):
        value = pd.Series(value, dtype=np.float64)
        value.index = value.index.astype(str)
        if not value.index.is_unique or set(value.index) != set(snps):
            raise ValueError(f"{name} keys must exactly match the biological SNP IDs")
        a = vector(value.reindex(snps).to_numpy(), len(snps), name)
    else:
        a = vector(value, len(snps), name)
    if np.any(a < 0) or not np.any(a > 0):
        raise ValueError(f"{name} must be nonnegative with positive total")
    return pd.Series(a, index=snps, name=name)


def subset_weights(w, snps):
    if w is None:
        return None
    out = w.reindex(snps)
    if not np.any(out.to_numpy() > 0):
        raise ValueError("weights have zero total on the common SNP support")
    return out
