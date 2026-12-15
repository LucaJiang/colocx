# colocx

`colocx` is a Python package for Bayesian colocalization of two traits.
**coloc.block** looks for shared signals in overlapping linkage disequilibrium
(LD) windows and conditions on the other leads for each trait. Use it when a
strong, distinct association could obscure a weaker shared one.

The package builds on [pycoloc](https://github.com/LucaJiang/pycoloc) and
provides four colocalization methods, fine mapping, prior sensitivity and plotting.

```python
import colocx as coloc
```

| Function | Use it with | Output |
|---|---|---|
| `coloc.abf(d1, d2)` | Summary statistics, at most one causal variant per trait | Regional H0–H4 probabilities and SNP probabilities conditional on H4 |
| `coloc.susie(fit1, fit2)` | SuSiE fits or datasets with LD and N (optional prusie) | One comparison per retained component pair |
| `coloc.block(d1, d2, LD=R)` | Aligned signed effects and a common LD matrix | Block posteriors, leads, fallback status and a locus screening score |
| `coloc.signals(d1, d2, LD=R, method="mask")` | Summary statistics and LD, with `"mask"` or `"cond"` | Pairwise posteriors after masking or conditioning |

## Installation

Install the development version from GitHub with Python 3.10 or newer.

```sh
python -m pip install git+https://github.com/LucaJiang/colocx.git
```

From a local checkout, run `python -m pip install .`. The core dependencies are
NumPy, SciPy, pandas and Matplotlib. The package runs without R or a separate
pycoloc installation. Use `python -m pip install '.[susie]'` in the checkout
to fit SuSiE models with prusie. Precomputed fits work in the base package.

## A shared signal hidden by a stronger association

In this synthetic example both traits have a signal at v10. Trait 1 has a
stronger signal at v60 in a second, independent LD region.

```python
import numpy as np
import colocx as coloc

i = np.arange(40)
R = np.kron(np.eye(2), 0.85 ** np.abs(i[:, None] - i[None, :]))
se = np.full(80, 0.05)
common = dict(snp=[f"v{k}" for k in range(80)], type="quant", sdY=1,
              chromosome="1", position=12_000_000 + 1000 * np.arange(80),
              varbeta=se**2, N=1067, MAF=np.full(80, 0.25))
d1 = dict(common, beta=se * (8 * R[:, 10] + 12 * R[:, 60]))
d2 = dict(common, beta=se * (8 * R[:, 10]))

print(coloc.abf(d1, d2).summary["PP.H4.abf"].item())
result = coloc.block(d1, d2, LD=R)
print(result.blocks[["lead1_snp", "lead2_snp", "n_snps", "PP.H4.abf"]])
print(result.pp4_max, result.fallback)

for method in ("mask", "cond"):
    pairs = coloc.signals(d1, d2, LD=R, method=method)
    print(pairs.summary[["hit1", "hit2", "PP.H4.abf"]])
```

The full-region ABF gives PP4 ≈ 3.1 × 10⁻¹⁰. The block around v10 contains seven
variants and gives PP4 ≈ 0.999999. The maximum block PP4 is a **screening
score**. Overlapping windows and lead selection prevent its interpretation as
a calibrated posterior probability for the entire locus.

If you installed the optional SuSiE fitter, you can fit each trait once and
reuse the results. Existing compatible fits can go directly into the last call.

```python
fit1 = coloc.runsusie(dict(d1, LD=R), L=3)
fit2 = coloc.runsusie(dict(d2, LD=R), L=3)
paired = coloc.susie(fit1, fit2)
if paired.status == "ok":
    print(paired.summary[["hit1", "hit2", "PP.H4.abf"]])
```

Run [the complete example](examples/synthetic.py) with
`python examples/synthetic.py` to exercise all four methods without downloads.

## Plotting and prior sensitivity

Use the same two dictionaries as above. This example plots the full region,
then checks the first block over a range of shared-variant priors.

```python
regional = coloc.abf(d1, d2)
fig, axes = regional.plot()
fig.savefig("association.pdf", bbox_inches="tight")

scan = coloc.sensitivity(result, "H4 > 0.8 & H4/H3 > 3", row=0)
print(scan.pass_initial)
print(scan.loc[scan["pass"], "p12"].agg(["min", "max"]))
scan.figure.savefig("sensitivity.pdf", bbox_inches="tight")
```

For a multi-row result, choose a **zero-based row**. Sensitivity reweights
that comparison while holding the selected variants and leads fixed.
Use `doplot=False` to return only the table.

[The gallery script](examples/plots.py) generates the following plot for a
second synthetic example, including LD, a local gene track and an ABF summary.
Run `python examples/plots.py --out figures` to reproduce it and its
[prior sensitivity plot](docs/sensitivity.md).

![Two synthetic association tracks with LD, gene intervals, signed Z comparison and H0–H4](docs/images/region.png)

## Working with study data

Use signed LD correlations, with both axes aligned to variant IDs and effect
alleles. In dataset dictionaries, `varbeta` means **SE squared**. For quantitative
traits supply `sdY` or give `MAF` and `N` to estimate it. Case-control effects
are log odds ratios. Conditional `coloc.signals` also needs the case fraction
`s` for a case-control trait.

For `coloc.block`, passing `n_ref` and both study sample sizes enables the
reference-LD variance approximation. It affects block posteriors only.
Always inspect selected leads and the fallback field alongside `pp4_max`.

- [R coloc to Python function guide](docs/r-api.md)
- [Plotting and annotated regions](docs/plotting.md)
- [Prior sensitivity and decision rules](docs/sensitivity.md)
- [Fine mapping, credible sets and SuSiE fitting](docs/finemapping.md)
- [Dataset checks, alignment and trimming](docs/datasets.md)
- [API and return values](docs/api.md)
- [Variant and allele alignment](docs/inputs.md)
- [Method, assumptions and signals conventions](docs/method.md)
- [Numerical validation and limitations](docs/validation.md)
- [Tests and builds](docs/releasing.md)
- [Source attribution and licenses](THIRD_PARTY_NOTICES.md)

## Scientific references

- Wakefield (2009), [doi:10.1002/gepi.20359](https://doi.org/10.1002/gepi.20359)
- Giambartolomei et al. (2014), [doi:10.1371/journal.pgen.1004383](https://doi.org/10.1371/journal.pgen.1004383)
- Wallace (2020), [doi:10.1371/journal.pgen.1008720](https://doi.org/10.1371/journal.pgen.1008720)
- Wallace (2021), [doi:10.1371/journal.pgen.1009440](https://doi.org/10.1371/journal.pgen.1009440)
- Wallace (2026 correction), [doi:10.1371/journal.pgen.1012155](https://doi.org/10.1371/journal.pgen.1012155)
