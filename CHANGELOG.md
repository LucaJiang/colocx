# Changelog

## 0.2.0 (2026-12-19)

- `coloc.signals(..., method="cond", n_ref=...)`: optional first-order reference-LD error variance for the conditional z-scores compared between traits, the same term as `coloc.block`'s `n_ref` (eta = 1/n_ref + 1/N per trait). Hit selection is unchanged and `n_ref=None` reproduces earlier results exactly. Not part of R `coloc`.

## 0.1.0.post1

- Package metadata: author is Wenxin Jiang. No code changes.

## 0.1.0

First public release.

- `coloc.block`: colocalization on lead-defined LD blocks, conditioned on each trait's other leads, with dataset and aligned-array (`block_coloc`) interfaces and optional reference-LD error propagation (`n_ref`). Only the LD columns of selected leads are read, so the cost grows linearly with the number of variants.
- Python implementations of the R `coloc` 5.2.3 / 6.0.3 workflows: `coloc.abf`, `coloc.susie`, `coloc.susie_bf`, `coloc.bf_bf`, `coloc.signals`, `runsusie`, `annotate_susie`, `process_dataset`, `finemap_abf`, `finemap_bf`, `finemap_signals`, `credible_sets`, `sdY_est`, `check_dataset`, `check_alignment`, `findends`, `subset_dataset`, `sensitivity`, and Matplotlib plotting.
- Numerical parity with R `coloc` 5.2.3 / 6.0.3 and with the archived 2,700-locus simulation benchmarks.
