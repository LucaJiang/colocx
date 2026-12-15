"""Lead SNP selection, summary-statistic conditioning, and LD windows.

See docs/method.md for the summary-statistic model.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def conditional_z(z, R, target, cond, noise_var=0.0, ridge=1e-4):
    """Conditional z-scores of ``target`` SNPs given ``cond`` SNPs.

    ``z_res = z_j - R_jC R_CC^-1 z_C`` and ``v_j = 1 - R_jC R_CC^-1 R_Cj``.
    Reference-LD error with per-entry variance ``noise_var * (1 - r_jL^2)^2``
    adds ``noise_var * sum_L (1 - r_jL^2)^2 zjoint_L^2`` to the variance of
    ``z_res`` (``v_eff``). Returns ``(z_cond, v, v_eff)`` with
    ``z_cond = z_res / sqrt(v_eff)``.
    """
    target = np.asarray(target, dtype=int)
    cond = np.asarray(cond, dtype=int)
    if cond.size == 0:
        ones = np.ones(target.size)
        return z[target].copy(), ones, ones.copy()
    R_tc = R[np.ix_(target, cond)]
    R_cc_inv = np.linalg.inv(R[np.ix_(cond, cond)] + ridge * np.eye(cond.size))
    A = R_tc @ R_cc_inv
    v = np.maximum(1.0 - np.sum(A * R_tc, axis=1), 0.0)
    z_res = z[target] - A @ z[cond]
    v_eff = v
    if noise_var > 0:
        z_joint = R_cc_inv @ z[cond]
        v_eff = v + noise_var * ((1.0 - R_tc**2) ** 2 @ z_joint**2)
    z_cond = np.zeros(target.size)
    ok = v > 1e-8
    z_cond[ok] = z_res[ok] / np.sqrt(v_eff[ok])
    return z_cond, v, v_eff


def select_leads_stepwise(z, R, p_lead=1e-6, max_leads=5, r2_lead_max=0.5, p_lead_next=None):
    """Forward stepwise conditional lead selection for one trait.

    Adds the SNP with the largest conditional |z| while its two-sided p-value
    is at or below ``p_lead`` (first lead) or ``p_lead_next`` (later leads,
    default ``p_lead``), its r^2 with every selected lead is below
    ``r2_lead_max``, and fewer than ``max_leads`` leads are selected.
    """
    z_first = norm.isf(p_lead / 2)
    z_next = norm.isf((p_lead if p_lead_next is None else p_lead_next) / 2)
    m = z.size
    leads: list[int] = []
    eligible = np.isfinite(z)
    z_cur = z
    all_idx = np.arange(m)
    while len(leads) < max_leads:
        score = np.where(eligible, np.abs(z_cur), -np.inf)
        best = int(np.argmax(score))
        z_thr = z_first if not leads else z_next
        if not np.isfinite(score[best]) or score[best] < z_thr:
            break
        leads.append(best)
        eligible &= R[:, best] ** 2 < r2_lead_max
        eligible[leads] = False
        z_cur = conditional_z(z, R, all_idx, leads)[0]
    return leads


def lead_windows(R, leads, r2_window=0.3):
    """SNPs with r^2 >= r2_window to each lead."""
    return [np.flatnonzero(R[:, lead] ** 2 >= r2_window) for lead in leads]


def overlapping_pairs(win1, win2):
    """(i, j) pairs of trait-1 and trait-2 leads whose windows share a SNP."""
    return [
        (i, j)
        for i, a in enumerate(win1)
        for j, b in enumerate(win2)
        if np.intersect1d(a, b, assume_unique=True).size
    ]
