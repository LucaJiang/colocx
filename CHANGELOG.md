# Changelog

## 0.1.0.dev0

- `coloc.block` reads and validates only the LD columns of selected leads, so it no longer scans the full m × m matrix (about 40× faster at 2,300 variants). Full-matrix LD checks elsewhere use cache-sized tiles.
- One stable H0–H4 kernel serves `coloc.abf`, `coloc.block` and the SuSiE pairing; an internal `logsumexp` equal to SciPy's avoids its per-call overhead. Removed the `engine`/Numba option, which was not faster.
- Block tables name the SNP count `nsnps`, as in the other results. Removed the no-op `preserve_par` argument of `sensitivity`.
- Accelerated `coloc.abf` by validating SNP identifiers once per trait and building a single result table for inputs already in the same SNP order.
- Unified Python API under `import colocx as coloc` providing `coloc.block`, `coloc.abf`, `coloc.susie`, and `coloc.signals`.
- Implemented `coloc.block` (dictionary and aligned-array `block_coloc` interfaces) with optional block-level reference-LD variance propagation (`n_ref`).
- Implemented R `coloc` 5.2.3 / 6.0.3 parity workflows: `coloc.bf_bf`, `coloc.susie_bf`, `runsusie`, `annotate_susie`, `process_dataset`, `finemap_abf`, `finemap_bf`, `finemap_signals`, `credible_sets`, `sdY_est`, `check_dataset`, `check_alignment`, `findends`, `subset_dataset`, `sensitivity`, and Matplotlib plotting utilities.
- Verified numerical parity against R `coloc` 5.2.3/6.0.3, `pycoloc` 0.2.2, and archived 2,700-locus simulation benchmarks.
