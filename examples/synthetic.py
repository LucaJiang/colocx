"""Compare all four methods on two independent, synthetic LD regions."""

import colocx as coloc
import numpy as np

idx = np.arange(40)
R = np.kron(np.eye(2), 0.85 ** np.abs(idx[:, None] - idx[None, :]))
snps = [f"v{i}" for i in range(len(R))]
z1 = 8 * R[:, 10] + 12 * R[:, 60]
z2 = 8 * R[:, 10]


def dataset(z):
    se = np.full(len(z), 0.05)
    return dict(
        snp=snps, beta=z * se, varbeta=se**2, type="quant", sdY=1, MAF=np.full(len(z), 0.25), N=1067
    )


d1, d2 = dataset(z1), dataset(z2)
single = coloc.abf(d1, d2)
print("coloc.abf", single.summary["PP.H4.abf"].item())
for n_ref in (None, 489):
    result = coloc.block(d1, d2, LD=R, n_ref=n_ref)
    print("coloc.block", n_ref, result.pp4_max, result.fallback)
    print(result.blocks[["lead1_snp", "lead2_snp", "n_snps", "PP.H4.abf"]].to_string(index=False))
    assert result.fallback == "none" and result.pp4_max > 0.8

for method in ("mask", "cond"):
    pairs = coloc.signals(d1, d2, LD=R, method=method)
    print("coloc.signals", method)
    print(pairs.summary[["hit1", "hit2", "PP.H4.abf"]].to_string(index=False))


# Small, constructed component log Bayes factors illustrate the SuSiE fit
# interface. For real analyses, supply both full fitted objects directly.
def example_fit(leads):
    return dict(
        variant_ids=snps,
        converged=True,
        lbf_variable=np.array([25 * R[:, lead] ** 2 for lead in leads]),
        sets=dict(cs=[[lead] for lead in leads], cs_index=list(range(len(leads)))),
    )


paired = coloc.susie(example_fit([60, 10]), example_fit([10]))
print("coloc.susie")
print(paired.summary[["hit1", "hit2", "PP.H4.abf"]].to_string(index=False))
