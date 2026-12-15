# Fine mapping and Bayes-factor workflows

## Single-trait posteriors and credible sets

```python
import colocx as coloc

d = dict(snp=["a", "b", "c"], type="quant", sdY=1.0,
         beta=[0.02, 0.30, 0.10], varbeta=[0.0025] * 3)
stats = coloc.process_dataset(d)
fm = coloc.finemap_abf(d)
print(fm[["snp", "prior", "SNP.PP", "is_null"]])
print(coloc.credible_sets(fm, credible_size=0.95))
```

`process_dataset` accepts the [ABF inputs](api.md#colocabf) and returns
`snp`, sampling variance `V`, `z`, shrinkage `r`, natural log Bayes factor
`lABF`, and any supplied position, pvalues and MAF. Its `.attrs` records the
input branch, phenotype SD and prior SD. Supply `suffix="df1"` for names
such as `lABF.df1`. Empty suffixes leave names unchanged.

`finemap_abf(d, p1=1e-4, prior_weights=None)` assigns total prior probability
m × p1 to association at one of m SNPs. The last row represents no association,
has log BF 0 and receives the remaining prior mass. Use `is_null` to identify
it. When m × p1 ≥ 1, p1 is adjusted to 1/(m + 1). Nonnegative weights distribute
the association prior proportionally among variants; at least one must be
positive. Both functions accept `effect_priors` on the beta/varbeta path.

`credible_sets` sorts by decreasing SNP.PP, preserving the original order
of ties, and takes the shortest prefix reaching the target in (0, 1].
As in R coloc 6, the null can belong to the set. A set containing only the
null is evidence for no association under these priors. These probabilities
refer to one trait, distinct from the shared-variant posterior conditional
on H4 in a two-trait analysis.

## Signal selection

```python
import numpy as np

d = dict(d, N=1067, MAF=np.full(3, 0.25), LD=np.eye(3))
hits = coloc.finemap_signals(d, method="mask", maxhits=3)
conditioned = coloc.finemap_signals(d, method="cond", return_pp=True)
print(hits)
print(conditioned.attrs["conditioned"])
```

The default `method="single"` tests just the strongest marginal association.
`"mask"` and `"cond"` use the same lead-selection code as
[signals](api.md#colocsignals), with defaults `pthr=1e-6`, `r2thr=0.01` and
`maxhits=3`. The returned Series contains hit Z scores keyed by SNP ID.
If nothing passes, it is empty. Only the two-trait `coloc.signals` comparison
uses a strongest-SNP fallback.

With `return_pp=True` the table includes the marginal fine map and, for
multiple hits, each refit after conditioning on one additional lead, including
the final residual fit. Columns are `SNP.PP`, `SNP.PP.2`, …, each with its
own null probability. Inspect `.attrs["conditioned"]` and `.attrs["hits"]`.
If no SNP passes, the table contains the marginal fit alone. Sequential
refitting requires the conditional inputs (beta, varbeta, MAF, N, LD and
case fraction s for binary traits), including when masking selected the hits.
The short aliases `coloc.finemap.abf`, `coloc.finemap.bf` and
`coloc.finemap.signals` call the same functions.

## Log Bayes factors

```python
import pandas as pd

b1 = pd.DataFrame([[3., 8., 1.], [1., 0., 6.]], columns=["a", "b", "c"])
b2 = pd.Series({"c": 0., "b": 9., "a": 2.})
one = coloc.finemap_bf(b1)
both = coloc.bf_bf(b1, b2)
print(one.summary, one.results)
print(both.summary[["idx1", "idx2", "PP.H4.abf"]])
```

Each row is a component and each column a SNP. Supply natural log BFs;
−∞ represents zero BF. Arrays require explicit biological IDs via `snps`
or `snps1` and `snps2`. A null column must come last and must be declared
with `null_index=m` or `null_index1` / `null_index2`. A SNP named "null"
is otherwise treated as a biological variant.

`finemap_bf` returns a FineMapResult with `.summary`, `.results` and
`.priors`. Each posterior column sums to one over biological SNPs,
conditional on association. Uniform p1 cancels from this conditional
calculation. `bf_bf` compares every row pair. `coloc.susie_bf(fit1, b2)`
uses only the credible-set components of trait 1, preserving their original
indices. Both comparisons have the same prior and overlap options as
[SuSiE pairing](api.md#colocsusie).

## Fitting SuSiE

Install the optional dependency with `python -m pip install '.[susie]'`
from the package checkout. A fit needs `snp`, signed LD, scalar N and either
signed `z` or `beta` and `varbeta`. Explicit z takes precedence.

```python
fit = coloc.runsusie(d, L=2, max_iter=100)
print(fit["converged"], fit["credible_sets"])
paired = coloc.susie(fit, d, susie_args={"L": 2})
mixed = coloc.susie_bf(fit, b2)
```

`runsusie` calls `prusie.susie_rss`, using one numerical thread and 100
iterations by default. Options such as `L`, `coverage` and `max_iter` are
passed to the fitter. The limit is finite; inspect `converged` and increase
it if required. `susie_args` applies only to raw inputs. Passing two
already fitted objects does not import prusie.

`annotate_susie(fit, snp, LD)` returns a mapping with variant IDs, named
credible sets and `sld`, the lower triangle of maximum pairwise r² between
sets indexed by zero-based original components. The input fit must contain
`lbf_variable`, `sets` with zero-based `cs` and `cs_index`, and `converged`.
Its biological columns must already match the supplied IDs. An extra final
column is labelled as the null. The annotation step does not refit the model.
