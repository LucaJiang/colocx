# Changelog

## 0.1.0.post1

- Package metadata: author is Wenxin Jiang. No code changes.

## 0.1.0

First public release.

- `coloc.block`: colocalization on lead-defined LD blocks, conditioned on each trait's other leads, with dataset and aligned-array (`block_coloc`) interfaces and optional reference-LD error propagation (`n_ref`). Only the LD columns of selected leads are read, so the cost grows linearly with the number of variants.
- Python implementations of the R `coloc` 5.2.3 / 6.0.3 workflows: `coloc.abf`, `coloc.susie`, `coloc.susie_bf`, `coloc.bf_bf`, `coloc.signals`, `runsusie`, `annotate_susie`, `process_dataset`, `finemap_abf`, `finemap_bf`, `finemap_signals`, `credible_sets`, `sdY_est`, `check_dataset`, `check_alignment`, `findends`, `subset_dataset`, `sensitivity`, and Matplotlib plotting.
- Numerical parity with R `coloc` 5.2.3 / 6.0.3 and with the archived 2,700-locus simulation benchmarks.
