# Changelog

## 0.1.0.dev0

- Accelerated `coloc.abf` by validating SNP identifiers once per trait and building a single result table for inputs already in the same SNP order.
- Unified Python API under `import colocx as coloc` providing `coloc.block`, `coloc.abf`, `coloc.susie`, and `coloc.signals`.
- Implemented `coloc.block` (dictionary and aligned-array `block_coloc` interfaces) with optional block-level reference-LD variance propagation (`n_ref`).
- Implemented R `coloc` 5.2.3 / 6.0.3 parity workflows: `coloc.bf_bf`, `coloc.susie_bf`, `runsusie`, `annotate_susie`, `process_dataset`, `finemap_abf`, `finemap_bf`, `finemap_signals`, `credible_sets`, `sdY_est`, `check_dataset`, `check_alignment`, `findends`, `subset_dataset`, `sensitivity`, and Matplotlib plotting utilities.
- Verified numerical parity against R `coloc` 5.2.3/6.0.3, `pycoloc` 0.2.2, and archived 2,700-locus simulation benchmarks.
