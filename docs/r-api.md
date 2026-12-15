# Moving from R coloc to Python

Use `import colocx as coloc`. Datasets are Python dictionaries and summary
tables are pandas DataFrames. This guide covers the exported analysis and
plotting functions of R coloc 5.2.3 and 6.0.3. It maps workflows, not every R
argument or graphics setting. Python indices, including `row`, start at zero.

| R | Python | Guide |
|---|---|---|
| `coloc.abf(d1, d2)` | `coloc.abf(d1, d2)` | [ABF](api.md#colocabf) |
| `coloc.susie(f1, f2)` | `coloc.susie(f1, f2)` | [SuSiE](api.md#colocsusie) |
| `coloc.signals(d1, d2, method="mask")` | `coloc.signals(d1, d2, method="mask")` or `method="cond"` | [Multiple signals](api.md#colocsignals) |
| `coloc.bf_bf(b1, b2)` | `coloc.bf_bf(b1, b2)` | [Log Bayes factors](finemapping.md#log-bayes-factors) |
| `coloc.susie_bf(f1, b2)` | `coloc.susie_bf(f1, b2)` | [Log Bayes factors](finemapping.md#log-bayes-factors) |
| `runsusie(d)` | `coloc.runsusie(d)` | [Fitting SuSiE](finemapping.md#fitting-susie) |
| `annotate_susie(f, snp, LD)` | `coloc.annotate_susie(f, snp, LD)` | [Fitting SuSiE](finemapping.md#fitting-susie) |
| `process.dataset(d, suffix)` | `coloc.process_dataset(d, suffix)` | [SNP statistics](finemapping.md) |
| `finemap.abf(d)` | `coloc.finemap_abf(d)` | [Single-trait posteriors](finemapping.md) |
| `finemap.bf(b1)` | `coloc.finemap_bf(b1)` | [Log Bayes factors](finemapping.md#log-bayes-factors) |
| `finemap.signals(d)` | `coloc.finemap_signals(d)` | [Signal selection](finemapping.md#signal-selection) |
| `credible.sets(fm)` | `coloc.credible_sets(fm)` | [Credible sets](finemapping.md) |
| `check_dataset(d)`, `check.dataset(d)` | `coloc.check_dataset(d)` | [Dataset checks](datasets.md) |
| `check_alignment(d)`, `check.alignment(d)` | `coloc.check_alignment(d)` | [Dataset checks](datasets.md) |
| `findends(d)` | `coloc.findends(d)` | [Trimming](datasets.md) |
| `subset_dataset(d, keep)` | `coloc.subset_dataset(d, keep)` | [Trimming](datasets.md) |
| `sensitivity(x, rule)` | `coloc.sensitivity(x, rule)` | [Prior sensitivity](sensitivity.md) |
| `plot(x)` | `x.plot()` or `coloc.plot(x)` | [Result plots](plotting.md) |
| `plot_dataset(d)` | `coloc.plot_dataset(d)` | [Single track](plotting.md) |
| `plot_datasets(d1, d2)` | `coloc.plot_datasets(d1, d2)` | [Shared SNPs](plotting.md) |
| `plot_extended_datasets(d1, d2, x)` | `coloc.plot_extended_datasets(d1, d2, x)` | [Regional plots](plotting.md) |
| `print(x)`, `x$summary`, `x$results` | `print(x.summary)`, `x.summary`, `x.results` | [Result fields](api.md) |

[**coloc.block**](api.md#colocblock) is an additional Python method.
Use `coloc.block(d1, d2, LD=R)` with a common signed LD matrix. The output
includes `.blocks` and `.summary` plus a locus screening score `.pp4_max`.
There is no per-SNP `.results` table for blocks.

## Practical differences

- Use `varbeta=se**2` for datasets. Keep effect alleles and signed LD aligned.
  Supply a separate `LD` field in each dataset if the two SNP sets differ
  for signals or SuSiE. Only the aligned array form of block takes SE directly.
- A raw SuSiE fit uses optional prusie. Existing compatible fits need only
  the base installation. Supply component **log** Bayes factors, not PIPs.
- For a missing credible set, inspect `.status` before indexing `.summary`.
  A missing comparison does not mean PP4 is zero.
- Plotting functions return editable Matplotlib figures and axes.
  The extended plot takes a local gene table in place of an R EnsDb object.
  To draw a sensitivity plot, use the returned table's `.figure`.
- [Numerical validation](validation.md) distinguishes archived comparisons,
  frozen R examples and input checks. Matching an interface does not imply
  equivalence across every dataset, fitting option or R release.
