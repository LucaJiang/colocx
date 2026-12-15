# Changelog

## 0.1.0.dev0

- Use `import colocx as coloc` with `coloc.abf`, `coloc.susie`, `coloc.block`
  and `coloc.signals`.
- Adapt the ABF and SuSiE interfaces from pycoloc 0.2.2. Add multi-signal
  masking and conditioning with R coloc 5.2.3 numerical reference cases.
- Accept beta/varbeta dictionaries for coloc.block alongside the original
  aligned beta/SE array interface. Keep `block_coloc` for existing scripts.
- Add dataset diagnostics, single-trait fine mapping, credible sets, log-BF
  comparisons, optional fitting with prusie and a guide for R coloc users.
- Add Matplotlib result and regional plots, offline gene tracks, sensitivity
  tables and plots for fixed comparisons, and a runnable synthetic gallery.
- Retain the research default bc_v3 and optional bc_v4 via n_ref; include
  no-conditioning and no-block ablations.
- Replace the private pycoloc runtime coupling with local ABF configuration sums.
- Declare SciPy explicitly and provide standalone documentation, synthetic
  example, archived regression cases and a build/test workflow.
- Reject malformed input shapes, nonfinite effects/LD, nonpositive SEs,
  duplicate IDs and invalid trait types/parameters. Valid-input scientific
  defaults, thresholds and conditioning ridge are unchanged.
- Document overlapping-block score limitations and signal-selection assumptions.
