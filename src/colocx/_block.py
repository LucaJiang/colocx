"""coloc.block: coloc.abf on lead-defined LD blocks, conditioned on the other leads.

See docs/method.md for the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import _validation as val
from ._abf import combine, estimate_sdY, wakefield
from ._single import _dataset_columns
from .result import HYPOTHESES


@dataclass
class BlockColocResult:
    """Locus-level coloc.block output.

    ``pp4_max`` is the largest block PP4, a locus screening score rather than
    a calibrated posterior; ``pp3_at_max`` is the PP3 of that block and
    ``pp4_any`` is ``1 - prod(1 - PP4_k)``. ``blocks`` has one row per tested
    lead pair. ``full`` holds the full-region coloc.abf posteriors, which are
    the result when ``fallback`` is ``"no_lead"`` or ``"no_overlap"``.
    """

    method = "coloc.block"

    pp4_max: float
    pp3_at_max: float
    pp4_any: float
    full: dict
    blocks: pd.DataFrame | None
    leads1: list
    leads2: list
    fallback: str
    sdY: tuple
    priors: dict
    nsnps: int

    @property
    def summary(self):
        """One row per tested block, or the full-region ABF row on fallback."""
        if self.blocks is None:
            return pd.DataFrame([dict(nsnps=self.nsnps, **self.full)])
        return self.blocks

    def plot(self, **kwargs):
        """Plot block PP4 or a selected block with two regional tracks."""
        from .plotting import plot

        return plot(self, **kwargs)


def block(*args, **kwargs) -> BlockColocResult:
    """Compare lead-defined LD blocks of two traits.

    ``block(dataset1, dataset2, LD=R, **options)`` takes coloc.abf datasets
    with beta and varbeta, in the same SNP order as each other and as the
    signed LD (which may instead be stored in either dataset). Each trait may
    have its own MAF and N for estimating sdY.

    ``block(beta1, se1, beta2, se2, R, **options)`` is ``block_coloc``, which
    documents the options.
    """
    if (args and isinstance(args[0], Mapping)) or "dataset1" in kwargs:
        return _block_datasets(*args, **kwargs)
    return block_coloc(*args, **kwargs)


def _block_datasets(dataset1, dataset2, LD=None, *, MAF=None, **options):
    d1, d2 = val.datasets(dataset1, dataset2, MAF)
    snp = d1["snp"]
    if not np.array_equal(snp, d2["snp"]):
        raise ValueError("coloc.block requires identical SNP order in both datasets and LD")
    if "position" in d1 and "position" in d2 and not np.array_equal(d1["position"], d2["position"]):
        raise ValueError("shared SNPs have conflicting positions")
    for d in (d1, d2):
        if not {"beta", "varbeta"} <= d.keys():
            raise ValueError("coloc.block requires signed beta and varbeta for both traits")
        matrix = d.get("LD")
        if matrix is not None and matrix is not LD:
            if LD is not None and not np.array_equal(LD, matrix):
                raise ValueError("coloc.block requires one common LD matrix")
            LD = matrix
    if LD is None:
        raise ValueError("coloc.block requires signed LD")
    cols1, meta1 = _dataset_columns(d1)
    cols2, meta2 = _dataset_columns(d2)
    return block_coloc(
        d1["beta"],
        np.sqrt(cols1["V"]),
        d2["beta"],
        np.sqrt(cols2["V"]),
        LD,
        snp=snp,
        type1=d1["type"],
        type2=d2["type"],
        sdY1=meta1["sdY"],
        sdY2=meta2["sdY"],
        n1=d1.get("N"),
        n2=d2.get("N"),
        **options,
    )


def block_coloc(
    beta1,
    se1,
    beta2,
    se2,
    R,
    *,
    snp=None,
    maf=None,
    n1=None,
    n2=None,
    type1="quant",
    type2="quant",
    sdY1=None,
    sdY2=None,
    n_ref=None,
    p_lead=1e-6,
    p_lead_next=1e-5,
    max_leads=5,
    r2_lead_max=0.5,
    r2_window=0.3,
    v_min=0.2,
    condition=True,
    block_mode="pair",
    p1=1e-4,
    p2=1e-4,
    p12=1e-5,
) -> BlockColocResult:
    """Run coloc.block on effect estimates and standard errors in the SNP order of ``R``.

    Each trait selects up to ``max_leads`` leads by forward stepwise
    conditioning: the first at two-sided P <= ``p_lead``, later ones at
    P <= ``p_lead_next`` (``None`` reuses ``p_lead``) and r² < ``r2_lead_max``
    with earlier leads. A lead's window is {j : r²(j, lead) >= ``r2_window``}.
    Every cross-trait lead pair with overlapping windows forms a block (the
    union of the two windows, or the whole region if ``block_mode="none"``),
    in which each trait is conditioned on its other leads (unless
    ``condition=False``) and SNPs with residual variance below ``v_min`` are
    dropped before coloc.abf. ``n_ref``, the LD reference panel size, adds
    first-order LD-error variance to conditional z-scores and needs ``n1``
    and ``n2``. Quantitative traits need ``sdY``, or ``maf`` and N to estimate
    it. Without leads in both traits or overlapping windows, the result is
    full-region coloc.abf.

    Only the LD columns of selected leads are read; each is checked for
    symmetry and range when its lead is selected.
    """
    m = np.size(beta1)
    beta1, se1 = val.vector(beta1, m, "beta1"), val.vector(se1, m, "se1")
    beta2, se2 = val.vector(beta2, m, "beta2"), val.vector(se2, m, "se2")
    if np.any(se1 <= 0) or np.any(se2 <= 0):
        raise ValueError("standard errors must be positive")
    snp = val.ids([f"snp{i}" for i in range(m)] if snp is None else snp)
    if len(snp) != m:
        raise ValueError("snp must have one ID per variant")
    R = val.ld_matrix(R, m, snp)
    if type1 not in ("quant", "cc") or type2 not in ("quant", "cc"):
        raise ValueError("trait types must be 'quant' or 'cc'")
    if block_mode not in ("pair", "none"):
        raise ValueError("block_mode must be 'pair' or 'none'")
    priors = val.priors(p1, p2, p12)
    z_first = -ndtri(val.prob(p_lead, "p_lead") / 2)
    z_next = z_first if p_lead_next is None else -ndtri(val.prob(p_lead_next, "p_lead_next") / 2)
    max_leads = val.int_scalar(max_leads, "max_leads")
    r2_lead_max = val.prob(r2_lead_max, "r2_lead_max")
    r2_window = val.prob(r2_window, "r2_window")
    v_min = val.prob(v_min, "v_min")

    V1, V2 = se1**2, se2**2
    z1, z2 = beta1 / se1, beta2 / se2
    sd_prior1, sdY1 = _prior_sd(type1, sdY1, V1, maf, n1)
    sd_prior2, sdY2 = _prior_sd(type2, sdY2, V2, maf, n2)
    if n_ref is None:
        noise1 = noise2 = 0.0
    elif n1 is None or n2 is None:
        raise ValueError("n_ref requires the sample sizes n1 and n2")
    else:
        n_ref = val.scalar(n_ref, "n_ref")
        noise1 = 1 / n_ref + 1 / val.scalar(n1, "n1")
        noise2 = 1 / n_ref + 1 / val.scalar(n2, "n2")

    def posterior(za, Va, zb, Vb):
        n = len(za)
        pri = {k: val.adjust_prior(p, n, k) for k, p in priors.items()}
        pp = combine(wakefield(za, Va, sd_prior1)[1], wakefield(zb, Vb, sd_prior2)[1], pri)[0]
        return dict(zip(HYPOTHESES, pp.tolist()))

    full = posterior(z1, V1, z2, V2)
    leads1 = _select_leads(z1, R, z_first, z_next, max_leads, r2_lead_max)
    leads2 = _select_leads(z2, R, z_first, z_next, max_leads, r2_lead_max)

    def result(pp4_max, pp3_at_max, pp4_any, blocks, fallback):
        return BlockColocResult(
            pp4_max=pp4_max,
            pp3_at_max=pp3_at_max,
            pp4_any=pp4_any,
            full=full,
            blocks=blocks,
            leads1=leads1,
            leads2=leads2,
            fallback=fallback,
            sdY=(sdY1, sdY2),
            priors=priors,
            nsnps=m,
        )

    if not leads1 or not leads2:
        return result(full["PP.H4.abf"], full["PP.H3.abf"], full["PP.H4.abf"], None, "no_lead")
    win1 = R[:, leads1] ** 2 >= r2_window
    win2 = R[:, leads2] ** 2 >= r2_window
    pairs = [
        (i, j)
        for i in range(len(leads1))
        for j in range(len(leads2))
        if np.any(win1[:, i] & win2[:, j])
    ]
    if not pairs:
        return result(full["PP.H4.abf"], full["PP.H3.abf"], full["PP.H4.abf"], None, "no_overlap")

    rows = []
    for i, j in pairs:
        snps = np.flatnonzero(win1[:, i] | win2[:, j]) if block_mode == "pair" else np.arange(m)
        cond1 = leads1[:i] + leads1[i + 1 :] if condition else []
        cond2 = leads2[:j] + leads2[j + 1 :] if condition else []
        zc1, v1, ve1 = _conditional_z(z1, R, snps, cond1, noise1)
        zc2, v2, ve2 = _conditional_z(z2, R, snps, cond2, noise2)
        keep = (v1 >= v_min) & (v2 >= v_min)
        s = snps[keep]
        if s.size:
            # The conditional effect u*SE/v keeps its value; its variance is SE²*v_eff/v².
            pp = posterior(
                zc1[keep],
                V1[s] * ve1[keep] / v1[keep] ** 2,
                zc2[keep],
                V2[s] * ve2[keep] / v2[keep] ** 2,
            )
        else:
            pp = dict(zip(HYPOTHESES, [1.0, 0.0, 0.0, 0.0, 0.0]))
        rows.append(
            dict(
                lead1=leads1[i],
                lead2=leads2[j],
                lead1_snp=str(snp[leads1[i]]),
                lead2_snp=str(snp[leads2[j]]),
                nsnps=int(s.size),
                n_cond1=len(cond1),
                n_cond2=len(cond2),
                **pp,
            )
        )
    blocks = pd.DataFrame(rows)
    pp4 = blocks["PP.H4.abf"].to_numpy()
    k = int(pp4.argmax())
    pp3 = float(blocks["PP.H3.abf"].iloc[k])
    return result(float(pp4[k]), pp3, float(1 - np.prod(1 - pp4)), blocks, "none")


def _prior_sd(kind, sdY, V, maf, n):
    """Wakefield prior SD of the effect, and the sdY used for a quantitative trait."""
    if kind == "cc":
        return 0.2, sdY
    sdY = estimate_sdY(V, maf, n) if sdY is None else val.scalar(sdY, "sdY")
    return 0.15 * sdY, sdY


def _conditional_z(z, R, target, cond, noise_var=0.0, ridge=1e-4):
    """Conditional z-scores of ``target`` SNPs (``None``: all) given the ``cond`` SNPs.

    Returns ``(z_cond, v, v_eff)``. With A = R_tC (R_CC + ridge I)^-1, the
    residual is ``u = z_t - A z_C`` with variance ``v = 1 - A R_Ct``.
    Reference-LD error adds ``noise_var * sum_l (1 - r_tl^2)^2 a_l^2`` with
    ``a = (R_CC + ridge I)^-1 z_C`` to give ``v_eff``, and
    ``z_cond = u / sqrt(v_eff)`` (zero where v vanishes).
    """
    z_t = z if target is None else z[target]
    if not cond:
        ones = np.ones(z_t.size)
        return z_t, ones, ones
    R_tc = R[:, cond] if target is None else R[np.ix_(target, cond)]
    R_cc_inv = np.linalg.inv(R[np.ix_(cond, cond)] + ridge * np.eye(len(cond)))
    A = R_tc @ R_cc_inv
    v = np.maximum(1.0 - np.sum(A * R_tc, axis=1), 0.0)
    z_res = z_t - A @ z[cond]
    v_eff = v
    if noise_var > 0:
        v_eff = v + noise_var * ((1.0 - R_tc**2) ** 2 @ (R_cc_inv @ z[cond]) ** 2)
    z_cond = np.zeros(z_t.size)
    ok = v > 1e-8
    z_cond[ok] = z_res[ok] / np.sqrt(v_eff[ok])
    return z_cond, v, v_eff


def _select_leads(z, R, z_first, z_next, max_leads, r2_lead_max):
    """Forward stepwise conditional lead selection for one trait."""
    leads: list[int] = []
    eligible = np.ones(z.size, dtype=bool)
    score = np.abs(z)
    while len(leads) < max_leads:
        best = int(np.argmax(np.where(eligible, score, -np.inf)))
        if not eligible[best] or score[best] < (z_next if leads else z_first):
            break
        val.check_ld_columns(R, [best])
        leads.append(best)
        eligible &= R[:, best] ** 2 < r2_lead_max
        eligible[best] = False
        score = np.abs(_conditional_z(z, R, None, leads)[0])
    return leads
