# Numerical Validation & Development

## Benchmark Parity

All four colocalization methods reproduce the archived outputs of the 2,700 loci (2,000 variants each) in the standard and strong-GWAS simulation benchmarks:

| Method | Reference | Max abs. difference |
|---|---|---|
| `coloc.abf` | Archived benchmark outputs | 0 (at archived precision) |
| `coloc.susie` (`prusie` 0.3.1 fits) | Archived benchmark outputs | 0 (at archived precision) |
| `coloc.block` (default) | Archived prototype (`bc_v3`) | $< 2.58 \times 10^{-13}$ |
| `coloc.block` (`n_ref=489`) | Archived prototype (`bc_v4`) | $< 2.58 \times 10^{-13}$ |
| `coloc.signals` (`method="mask"`) | R `coloc` 5.2.3 | $< 2.96 \times 10^{-14}$ |
| `coloc.signals` (`method="cond"`) | R `coloc` 5.2.3 | $< 2.82 \times 10^{-14}$ |
| `coloc.signals` (`method="cond"`, `n_ref`) | Research implementation, all evaluated simulated loci and real pairs (359,656 evaluations) | $< 2.8 \times 10^{-14}$ |

All fallback states, selected lead counts, pair counts, and `no_cs` statuses matched exactly. On 6,073 GTEx v8 whole blood × lymphocyte count gene–locus pairs, `coloc.abf` matched R `coloc` 6.0.3 with a maximum absolute PP4 difference of $1.1 \times 10^{-12}$.

## Test Suite

The unit test suite covers:
- **ABF kernel**: decimal enumeration of every configuration, extreme log-BF stability, `logsumexp` identity with SciPy, SNP-order invariance, partial overlaps, prior weights, and `sdY_est`.
- **coloc.block**: 12 archived regression cases, signed allele-recoding invariance, trait symmetry, fallback equal to `coloc.abf`, `n_ref` acting only on conditioned blocks, lead-column LD checks, and invalid-input checks.
- **coloc.signals & fine-mapping**: 7 synthetic reference cases generated with R `coloc` 5.2.3 (`tests/generate_signals_reference.R`) plus R `coloc` 6.0.3 fine-mapping and prior sensitivity checks.
- **Datasets & plotting**: `check_dataset`, `check_alignment`, `findends`, `subset_dataset`, headless rendering of all plot functions, and `sensitivity` intervals.

## Running Tests and Builds

```sh
python -m pip install '.[test]' build twine
python -m pytest
python examples/synthetic.py
python examples/plots.py --out /tmp/colocx-figures
python -m build
python -m twine check dist/*
```

To regenerate the R `coloc.signals` reference fixtures (requires R `coloc` 5.2.3 and `jsonlite`):

```sh
Rscript tests/generate_signals_reference.R
```

## Documentation Site

The site at <https://lucajiang.github.io/colocx/> is built with Sphinx and MyST from `docs/` and
deployed by `.github/workflows/docs.yml` on every push to `master`. To build it locally:

```sh
python -m pip install '.[docs]'
python -m sphinx -W -b html docs docs/_build/html
```
