"""Lead-defined LD blocks and conditional approximate-Bayes-factor colocalization.

See docs/method.md for equations, assumptions, and interpretation of locus scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._abf import _is_real_scalar, estimate_sdY, hypothesis_posterior, wakefield
from ._validation import correlation
from .leads import conditional_z, lead_windows, overlapping_pairs, select_leads_stepwise
from .result import HYPOTHESES


@dataclass
class BlockColocResult:
    """Locus-level coloc.block output.

    ``pp4_max`` is the primary score (max block PP4); ``pp4_any`` is
    ``1 - prod(1 - PP4_k)``. ``full`` holds full-region coloc.abf posteriors.
    ``fallback`` is "none", "no_lead", or "no_overlap"; with a fallback, all
    scores equal full-region coloc.abf.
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
    sdY: tuple = field(default=(None, None))
    priors: dict = field(default_factory=lambda: dict(p1=1e-4, p2=1e-4, p12=1e-5))
    nsnps: int = 0

    @property
    def summary(self):
        """One row per tested block, or the full-region ABF row on fallback."""
        if self.blocks is None:
            return pd.DataFrame([dict(nsnps=self.nsnps, n_snps=self.nsnps, **self.full)])
        return self.blocks.assign(nsnps=self.blocks["n_snps"])

    def plot(self, **kwargs):
        """Plot block PP4 or a selected block with two regional tracks."""
        from .plotting import plot

        return plot(self, **kwargs)


def abf_posteriors(z1, V1, z2, V2, sd_prior1, sd_prior2, p1=1e-4, p2=1e-4, p12=1e-5):
    """coloc.abf H0..H4 on aligned arrays with an O(m) configuration sum.

    Applies coloc's large-region prior adjustment (p * nsnps >= 1).
    """
    pp = hypothesis_posterior(
        wakefield(z1, V1, sd_prior1)[1],
        wakefield(z2, V2, sd_prior2)[1],
        p1,
        p2,
        p12,
    )
    return dict(zip(HYPOTHESES, map(float, pp)))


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
    """Run coloc.block on aligned effect and standard error vectors.

    Parameters
    ----------
    beta1, se1, beta2, se2 : array_like
        Marginal effects (log-OR for "cc") and standard errors, same SNP order.
    R : ndarray
        Signed LD correlation matrix in the same SNP and effect-allele order.
    snp : sequence of str, optional
        SNP IDs (default "snp0", "snp1", ...), reported for block leads.
    maf, n1, n2 : optional
        Used to estimate sdY of quantitative traits when sdY is unknown
        (coloc's estimator, on the full region); n1 and n2 also enter the LD
        error variance when ``n_ref`` is given.
    type1, type2 : {"quant", "cc"}
    n_ref : int, optional
        Number of individuals the LD matrix was computed from. When given,
        each block's conditional posterior accounts for LD estimation error
        with variance 1/n_ref + 1/n_t (docs/method.md); recommended with a
        reference panel and a large GWAS. Without it, LD is taken as exact.
    p_lead, p_lead_next : float
        Two-sided p-value thresholds for the first and later (conditional) leads.
        Passing ``p_lead_next=None`` uses ``p_lead`` for all leads.
    max_leads, r2_lead_max : int, float
        At most ``max_leads`` leads per trait, pairwise r^2 below
        ``r2_lead_max``.
    r2_window : float
        SNPs with r^2 >= r2_window to a lead form its window; overlapping
        trait-1 / trait-2 windows form a block.
    v_min : float
        Drop SNPs whose residual genotype variance after conditioning is below
        ``v_min`` in either trait.
    condition : bool
        Condition each trait on all selected leads except the focal lead
        (ablation: False).
    block_mode : {"pair", "none"}
        "pair": coloc.abf on each block. "none" (ablation): the same lead
        pairs and conditioning, but coloc.abf on the full region.
    p1, p2, p12 : float
        coloc per-SNP priors.
    """
    beta1, se1 = np.asarray(beta1, float), np.asarray(se1, float)
    beta2, se2 = np.asarray(beta2, float), np.asarray(se2, float)
    m = beta1.size
    if not (
        beta1.ndim == se1.ndim == beta2.ndim == se2.ndim == 1
        and m > 0
        and se1.size == beta2.size == se2.size == m
    ):
        raise ValueError("summary statistics and R must share one SNP order")
    R = correlation(R, m, snp)
    if not all(np.isfinite(a).all() for a in (beta1, se1, beta2, se2)):
        raise ValueError("effects, standard errors, and LD must be finite")
    if np.any(se1 <= 0) or np.any(se2 <= 0):
        raise ValueError("standard errors must be positive")
    if type1 not in ("quant", "cc") or type2 not in ("quant", "cc"):
        raise ValueError("trait types must be 'quant' or 'cc'")
    for name, value in (
        ("n1", n1),
        ("n2", n2),
        ("n_ref", n_ref),
        ("sdY1", sdY1),
        ("sdY2", sdY2),
    ):
        if value is not None and (not _is_real_scalar(value) or value <= 0):
            raise ValueError(f"{name} must be a positive finite scalar")
    if p_lead_next is None:
        p_lead_next = p_lead
    for name, value in (
        ("p_lead", p_lead),
        ("p_lead_next", p_lead_next),
        ("r2_lead_max", r2_lead_max),
        ("r2_window", r2_window),
        ("v_min", v_min),
    ):
        if not _is_real_scalar(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be a finite scalar in (0, 1]")
    if (
        isinstance(max_leads, (bool, np.bool_))
        or not isinstance(max_leads, (int, np.integer))
        or max_leads < 1
    ):
        raise ValueError("max_leads must be a positive integer")
    if not isinstance(condition, (bool, np.bool_)):
        raise ValueError("condition must be a boolean")
    if maf is not None:
        maf = np.asarray(maf, float)
        if maf.shape != (m,) or not np.isfinite(maf).all() or np.any((maf <= 0) | (maf >= 1)):
            raise ValueError("maf must be a finite vector of length m in (0, 1)")
    if block_mode not in ("pair", "none"):
        raise ValueError("block_mode must be 'pair' or 'none'")
    snp = np.asarray(snp if snp is not None else [f"snp{i}" for i in range(m)], dtype=object)
    if snp.shape != (m,) or pd.isna(snp).any():
        raise ValueError("snp must have one nonmissing ID per variant")
    snp = snp.astype(str)
    if np.any(snp == "") or len(set(snp)) != m:
        raise ValueError("snp IDs must be unique and nonempty")
    priors = dict(p1=p1, p2=p2, p12=p12)

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        V1, V2 = se1**2, se2**2
        z1, z2 = beta1 / se1, beta2 / se2
    if not (np.isfinite(V1).all() and np.isfinite(V2).all() and np.all(V1 > 0) and np.all(V2 > 0)):
        raise ValueError("squared standard errors must be finite and positive in float64")
    if not (np.isfinite(z1).all() and np.isfinite(z2).all()):
        raise ValueError("z-scores (beta / se) must be finite in float64")

    if type1 == "quant" and sdY1 is None:
        sdY1 = estimate_sdY(V1, maf, n1)
    if type2 == "quant" and sdY2 is None:
        sdY2 = estimate_sdY(V2, maf, n2)
    sd_prior1 = 0.15 * sdY1 if type1 == "quant" else 0.2
    sd_prior2 = 0.15 * sdY2 if type2 == "quant" else 0.2

    if n_ref is not None:
        if n1 is None or n2 is None:
            raise ValueError("n_ref requires the sample sizes n1 and n2")
        noise1, noise2 = 1 / n_ref + 1 / n1, 1 / n_ref + 1 / n2
    else:
        noise1 = noise2 = 0.0

    def run(za, Va, zb, Vb):
        return abf_posteriors(za, Va, zb, Vb, sd_prior1, sd_prior2, **priors)

    full = run(z1, V1, z2, V2)
    leads1 = select_leads_stepwise(z1, R, p_lead, max_leads, r2_lead_max, p_lead_next)
    leads2 = select_leads_stepwise(z2, R, p_lead, max_leads, r2_lead_max, p_lead_next)

    def fallback(reason):
        return BlockColocResult(
            full["PP.H4.abf"],
            full["PP.H3.abf"],
            full["PP.H4.abf"],
            full,
            None,
            leads1,
            leads2,
            reason,
            (sdY1, sdY2),
            priors,
            m,
        )

    if not leads1 or not leads2:
        return fallback("no_lead")
    win1, win2 = lead_windows(R, leads1, r2_window), lead_windows(R, leads2, r2_window)
    pairs = overlapping_pairs(win1, win2)
    if not pairs:
        return fallback("no_overlap")

    all_idx = np.arange(m)
    rows_out = []
    for i, j in pairs:
        snps = np.union1d(win1[i], win2[j]) if block_mode == "pair" else all_idx
        cond1 = [lead for k, lead in enumerate(leads1) if k != i] if condition else []
        cond2 = [lead for k, lead in enumerate(leads2) if k != j] if condition else []
        zc1, v1, ve1 = conditional_z(z1, R, snps, cond1, noise1)
        zc2, v2, ve2 = conditional_z(z2, R, snps, cond2, noise2)
        keep = (v1 >= v_min) & (v2 >= v_min)
        s = snps[keep]
        if s.size:
            # Joint-effect variance se^2 * v_eff / v^2 (se^2 / v without LD error).
            pp = run(
                zc1[keep],
                V1[s] * ve1[keep] / v1[keep] ** 2,
                zc2[keep],
                V2[s] * ve2[keep] / v2[keep] ** 2,
            )
        else:
            pp = dict(zip(HYPOTHESES, [1.0, 0.0, 0.0, 0.0, 0.0]))
        rows_out.append(
            dict(
                lead1=leads1[i],
                lead2=leads2[j],
                lead1_snp=str(snp[leads1[i]]),
                lead2_snp=str(snp[leads2[j]]),
                n_snps=int(s.size),
                n_cond1=len(cond1),
                n_cond2=len(cond2),
                **pp,
            )
        )
    blocks = pd.DataFrame(rows_out)
    k = int(blocks["PP.H4.abf"].to_numpy().argmax())
    return BlockColocResult(
        pp4_max=float(blocks["PP.H4.abf"].iloc[k]),
        pp3_at_max=float(blocks["PP.H3.abf"].iloc[k]),
        pp4_any=float(1 - np.prod(1 - blocks["PP.H4.abf"].to_numpy())),
        full=full,
        blocks=blocks,
        leads1=leads1,
        leads2=leads2,
        fallback="none",
        sdY=(sdY1, sdY2),
        priors=priors,
        nsnps=m,
    )
