# colocx

`colocx` is a standalone Python package for Bayesian genetic colocalization.
It introduces **coloc.block**—conditional colocalization on overlapping, lead-defined
linkage disequilibrium (LD) blocks—alongside Python implementations of the full
R `coloc` workflow (`coloc.abf`, `coloc.susie`, `coloc.signals`, single-trait
fine-mapping, prior sensitivity, dataset diagnostics, and plotting).

```python
import colocx as coloc
```

| Function | Purpose |
|---|---|
| `coloc.block(d1, d2, LD=R)` | Conditional colocalization on lead-defined LD blocks (with optional `n_ref` LD-error adjustment) |
| `coloc.abf(d1, d2)` | Single-causal-variant approximate Bayes factor colocalization |
| `coloc.susie(fit1, fit2)` | Multi-signal colocalization from SuSiE fits (or raw datasets via `prusie`) |
| `coloc.signals(d1, d2, LD=R)` | Multi-signal colocalization via LD masking (`"mask"`) or conditioning (`"cond"`, with optional `n_ref` LD-error adjustment) |

## Installation

Requires Python 3.10+. Core dependencies are NumPy, SciPy, pandas, and Matplotlib (no R required).

```sh
python -m pip install colocx            # core package
python -m pip install 'colocx[susie]'   # add prusie for raw-dataset SuSiE fitting
```

## Quickstart

In the synthetic locus below, both traits share a causal signal at `v10`, while
Trait 1 also carries a stronger unshared signal at `v60` in an independent LD block:

```python
import numpy as np
import colocx as coloc

i = np.arange(40)
R = np.kron(np.eye(2), 0.85 ** np.abs(i[:, None] - i[None, :]))
se = np.full(80, 0.05)
common = dict(
    snp=[f"v{k}" for k in range(80)],
    type="quant",
    sdY=1.0,
    chromosome="1",
    position=12_000_000 + 1000 * np.arange(80),
    varbeta=se**2,
    N=1067,
    MAF=np.full(80, 0.25),
)
d1 = dict(common, beta=se * (8 * R[:, 10] + 12 * R[:, 60]))
d2 = dict(common, beta=se * (8 * R[:, 10]))

# Full-region ABF misses the shared signal (PP4 ≈ 3.1e-10)
abf_res = coloc.abf(d1, d2)
print("coloc.abf PP4:", abf_res.summary["PP.H4.abf"].item())

# coloc.block isolates the overlapping block around v10 (PP4 ≈ 1.0)
blk = coloc.block(d1, d2, LD=R)
print(blk.blocks[["lead1_snp", "lead2_snp", "nsnps", "PP.H4.abf"]])
print("Screening score (max block PP4):", blk.pp4_max)

# Optional reference-LD variance adjustment (recommended for strong GWAS + external LD)
blk_adj = coloc.block(d1, d2, LD=R, n_ref=489)

# Multi-signal masking / conditioning and prior sensitivity
sig = coloc.signals(d1, d2, LD=R, method="cond")
scan = coloc.sensitivity(blk, "H4 > 0.8 & H4/H3 > 3", row=0, doplot=False)
```

See [examples/synthetic.py](https://github.com/LucaJiang/colocx/blob/master/examples/synthetic.py) for all four methods and
[examples/plots.py](https://github.com/LucaJiang/colocx/blob/master/examples/plots.py) to generate the regional and prior-sensitivity figures below.

![Regional association tracks with LD, gene annotations, signed Z comparison, and H0–H4 summary](https://raw.githubusercontent.com/LucaJiang/colocx/master/docs/images/region.png)

![Prior sensitivity scan across p12 with Manhattan tracks](https://raw.githubusercontent.com/LucaJiang/colocx/master/docs/images/sensitivity.png)

## Documentation

Full documentation: <https://lucajiang.github.io/colocx/>

- [User Guide](https://lucajiang.github.io/colocx/guide.html) — R `coloc` mapping, datasets, colocalization methods, fine-mapping, sensitivity, and plotting
- [API Reference](https://lucajiang.github.io/colocx/api.html) — every public function and result class
- [Statistical Method & Input Harmonization](https://lucajiang.github.io/colocx/method.html) — equations for `coloc.block` and `coloc.signals`, LD alignment, and caveats
- [Numerical Validation & Development](https://lucajiang.github.io/colocx/validation.html) — benchmark parity against R `coloc`, test suite, and build commands
- [License](https://github.com/LucaJiang/colocx/blob/master/LICENSE) and [source acknowledgments](https://github.com/LucaJiang/colocx/blob/master/THIRD_PARTY_NOTICES.md)

## References

- Wakefield (2009), *Genet Epidemiol*, [doi:10.1002/gepi.20359](https://doi.org/10.1002/gepi.20359)
- Giambartolomei et al. (2014), *PLoS Genet*, [doi:10.1371/journal.pgen.1004383](https://doi.org/10.1371/journal.pgen.1004383)
- Wallace (2020), *PLoS Genet*, [doi:10.1371/journal.pgen.1008720](https://doi.org/10.1371/journal.pgen.1008720) (and [2026 correction](https://doi.org/10.1371/journal.pgen.1012155))
- Wallace (2021), *PLoS Genet*, [doi:10.1371/journal.pgen.1009440](https://doi.org/10.1371/journal.pgen.1009440)
