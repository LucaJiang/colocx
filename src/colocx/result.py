# Adapted from Wenxin Jiang’s pycoloc 0.2.2 (GPL-3.0-or-later).
"""Tabular colocalisation results; component indices are zero based."""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

HYPOTHESES = [f"PP.H{i}.abf" for i in range(5)]


@dataclass
class ColocResult:
    """Colocalisation output.

    Attributes
    ----------
    summary : pandas.DataFrame
        One row per comparison with nsnps and PP.H0.abf–PP.H4.abf. Paired
        results add idx1/idx2 (zero-based component IDs), idx1_r/idx2_r,
        hit1/hit2, overlap1/overlap2 and status. ABF and SuSiE rows add
        logU3, logU4 and h4_status ('defined', 'zero_shared_evidence' or
        'posterior_underflow'); only zero shared evidence leaves the per-SNP
        H4 posterior undefined.
    results : pandas.DataFrame
        Per-SNP table with P(shared SNP | H4, data) in the SNP.PP.H4 columns
        (the .weighted columns are aliases).
    priors : dict
        Priors used, after any region-size adjustment.
    method : str
        coloc.abf, coloc.susie, coloc.susie_bf, coloc.signals or coloc.bf_bf.
    status : str
        ok, partially_trimmed, insufficient_overlap, no_overlap or no_cs. An
        empty summary does not mean H4 = 0.
    weights : dict
        Prior weights on the common SNPs, or None per unweighted trait.
    metadata : dict
        Diagnostics such as input sizes, overlap, convergence and credible sets.

    ``result['summary']`` is the same as ``result.summary``.
    """

    summary: pd.DataFrame
    results: pd.DataFrame
    priors: dict[str, float]
    method: str
    status: str = "ok"
    weights: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def nsnps(self) -> int:
        """Number of common SNPs analysed."""
        return int(self.summary.iloc[0]["nsnps"]) if len(self.summary) else 0

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def plot(self, **kwargs):
        """Plot this result; see coloc.plot."""
        from .plotting import plot

        return plot(self, **kwargs)

    def as_dict(self) -> dict[str, Any]:
        """Return the fields as a shallow dictionary."""
        return vars(self).copy()
