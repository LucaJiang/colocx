# User Guide

```python
import colocx as coloc
```

All Python indices (`row`, `idx1`, `idx2`, `leads1`, `leads2`, `cs_index`) are **zero-based**.
Datasets are Python dictionaries using `varbeta = SE**2`.

## R `coloc` to Python Mapping

`colocx` implements the complete exported API of R `coloc` (5.2.3 & 6.0.3) plus `coloc.block`:

| R `coloc` | Python (`import colocx as coloc`) | Notes |
|---|---|---|
| — | `coloc.block(d1, d2, LD=R)` | Conditional colocalization on lead-defined LD blocks |
| `coloc.abf(d1, d2)` | `coloc.abf(d1, d2)` | Single-causal-variant ABF |
| `coloc.susie(f1, f2)` | `coloc.susie(f1, f2)` | Accepts precomputed fits or raw datasets (via `prusie`) |
| `coloc.signals(d1, d2)` | `coloc.signals(d1, d2, LD=R)` | `method="mask"` or `"cond"`; `mode="iterative"` or `"allbutone"` |
| `coloc.bf_bf(b1, b2)` | `coloc.bf_bf(b1, b2)` | Pair log-BF matrices directly |
| `coloc.susie_bf(f1, b2)` | `coloc.susie_bf(f1, b2)` | Pair SuSiE credible sets against log-BF rows |
| `runsusie(d)` | `coloc.runsusie(d)` | Wraps `prusie.susie_rss` and annotates credible sets |
| `annotate_susie(f, snp, LD)` | `coloc.annotate_susie(f, snp, LD)` | Adds named CS members and between-CS `sld` |
| `process.dataset(d)` | `coloc.process_dataset(d, suffix="")` | Returns SNP stats and Wakefield `lABF` |
| `finemap.abf(d)` | `coloc.finemap_abf(d)` / `coloc.finemap.abf(d)` | Single-trait posterior table with explicit null row |
| `finemap.bf(b)` | `coloc.finemap_bf(b)` / `coloc.finemap.bf(b)` | Component log-BF posteriors |
| `finemap.signals(d)` | `coloc.finemap_signals(d)` / `coloc.finemap.signals(d)` | `"single"`, `"mask"`, or `"cond"` hit selection |
| `credible.sets(fm)` | `coloc.credible_sets(fm, credible_size=0.95)` | Credible set prefix from `finemap_abf` output |
| `sdY.est(vbeta, maf, n)` | `coloc.sdY_est(V, maf, n)` | Quantitative phenotype SD estimator |
| `check_dataset(d)` | `coloc.check_dataset(d)` | Validate dataset fields and ranges |
| `check_alignment(d)` | `coloc.check_alignment(d, thr=0.2)` | Signed `z_i z_j / LD_ij` alignment diagnostic |
| `findends(d)` | `coloc.findends(d, maxz=4, maxr2=0.1)` | Boolean mask spanning signal and LD boundaries |
| `subset_dataset(d, keep)` | `coloc.subset_dataset(d, keep)` | Subset all variant vectors and square LD matrices |
| `sensitivity(x, rule)` | `coloc.sensitivity(x, rule, row=0)` | Log-spaced `p12` sensitivity scan + Matplotlib figure |
| `plot(x)` | `x.plot()` / `coloc.plot(x)` | Result summary / association plot |
| `plot_dataset(d)` | `coloc.plot_dataset(d, susie_obj=...)` | Single-trait track with optional highlights or CS |
| `plot_datasets(d1, d2)` | `coloc.plot_datasets(d1, d2)` | Paired tracks highlighting shared SNPs |
| `plot_extended_datasets(...)` | `coloc.plot_extended_datasets(d1, d2, x)` | Regional tracks + LD + gene track + Z-scatter + H0–H4 table |

---

## Dataset Format & Diagnostics

A dataset mapping requires unique `snp` IDs, `type` (`"quant"` or `"cc"`), and either:
- Signed `beta` and positive `varbeta` (`SE**2`), or
- Positive two-sided `pvalues`, `MAF`, and scalar `N` (plus case fraction `s` for `"cc"`).

Quantitative `beta`/`varbeta` datasets require `sdY`, or both `MAF` and `N` so `sdY` is estimated automatically.
Signed `LD` matrices must follow the dataset's SNP order (and match both axes if passed as a labeled `DataFrame`).

```python
coloc.check_dataset(d)                              # validates fields; warns if min(p) > 1e-6
frac_pos = coloc.check_alignment(d, do_plot=False)  # fraction of z_i z_j / LD_ij > 0
keep = coloc.findends(d, maxz=4, maxr2=0.1)         # boolean mask for region trimming
d_trim = coloc.subset_dataset(d, keep)
```

---

## Colocalization Methods

### `coloc.block`

```python
res = coloc.block(d1, d2, LD=R, n_ref=None, p1=1e-4, p2=1e-4, p12=1e-5)
```

Also accepts aligned NumPy arrays directly via `coloc.block(beta1, se1, beta2, se2, R, ...)` (alias `coloc.block_coloc`), taking standard errors instead of `varbeta`.

| Option | Default | Meaning |
|---|---|---|
| `n_ref` | `None` | Reference LD panel size; enables block-level LD-error variance adjustment (requires `N` in both traits) |
| `p_lead`, `p_lead_next` | `1e-6`, `1e-5` | Two-sided $p$ thresholds for the first and subsequent conditional leads |
| `max_leads`, `r2_lead_max` | `5`, `0.5` | Max leads per trait; pairwise $r^2$ bound between selected leads |
| `r2_window`, `v_min` | `0.3`, `0.2` | Lead LD window threshold and minimum residual genotype variance |
| `condition`, `block_mode` | `True`, `"pair"` | Ablation switches (`False` skips conditioning; `"none"` runs full-region blocks) |
| `p1`, `p2`, `p12` | `1e-4`, `1e-4`, `1e-5` | Per-variant coloc priors |

`coloc.block` reads only the LD columns of the selected leads, so its cost grows with the number of
variants rather than its square; each lead's column is checked for range and symmetry when the lead is
selected. Use `coloc.check_dataset(d)` to validate a whole LD matrix.

**Return fields (`BlockColocResult`)**:
- `pp4_max`: maximum block PP4 (locus screening score; equals full-region PP4 on fallback)
- `pp3_at_max`: PP3 of the block achieving `pp4_max`
- `pp4_any`: descriptive $1 - \prod_k (1 - \mathrm{PP4}_k)$
- `blocks` / `summary`: per-block `DataFrame` (`lead1`, `lead2`, `lead1_snp`, `lead2_snp`, `nsnps`, `n_cond1`, `n_cond2`, `PP.H0.abf`..`PP.H4.abf`)
- `full`, `leads1`, `leads2`, `fallback` (`"none"`, `"no_lead"`, `"no_overlap"`), `sdY`, `priors`, `nsnps`

### `coloc.abf`

```python
res = coloc.abf(d1, d2, p1=1e-4, p2=1e-4, p12=1e-5, prior_weights1=None, prior_weights2=None)
```

Aligns by SNP ID automatically. Returns `ColocResult` with `.summary`, `.results` (containing `SNP.PP.H4` conditional on $H_4$), `.priors`, `.status`, and `.metadata`.

### `coloc.signals`

```python
res = coloc.signals(d1, d2, LD=R, method="mask", mode="iterative", maxhits=3, pthr=1e-6, r2thr=0.01)
```

- `method="mask"`: masks variants with $r^2 > \text{r2thr}$ to earlier hits.
- `method="cond"`: stepwise summary-statistic conditioning (requires `beta`, `varbeta`, `MAF`, `N`, plus `s` for `"cc"`); supports `mode="iterative"` and `"allbutone"`.
- If two traits have different SNP sets, pass each trait's own `LD` inside `d1["LD"]` and `d2["LD"]`.
- `n_ref` (cond only, default `None`): size of the LD reference panel. Adds the same first-order LD-error variance as `coloc.block` (with $\eta_t = n_{\text{ref}}^{-1} + N_t^{-1}$) to the conditional $z$-scores compared between traits; hit selection is unchanged. This option is not part of R `coloc`.

### `coloc.susie`, `coloc.bf_bf`, and `coloc.susie_bf`

```python
res = coloc.susie(fit1, fit2, p1=1e-4, p2=1e-4, p12=5e-6, overlap_min=0.5, trim_by_posterior=True)
```

Accepts `prusie.susie_rss` fits (mappings with `variant_ids`, `lbf_variable`, `sets`, `converged`), or raw datasets containing `LD` and `N` (calls `coloc.runsusie` using `susie_args`). Check `res.status` (`"ok"`, `"no_cs"`, `"partially_trimmed"`, `"insufficient_overlap"`, `"no_overlap"`). Use `coloc.bf_bf(b1, b2)` or `coloc.susie_bf(fit1, b2)` for raw log-BF matrices.

---

## Single-Trait Fine-Mapping & SuSiE

```python
stats = coloc.process_dataset(d)
fm = coloc.finemap_abf(d, p1=1e-4)
cs = coloc.credible_sets(fm, credible_size=0.95)

hits = coloc.finemap_signals(d, method="cond", maxhits=3)
cond_pp = coloc.finemap_signals(d, method="cond", return_pp=True)

fit = coloc.runsusie(d, L=10, max_iter=100)       # requires colocx[susie]
fit_ann = coloc.annotate_susie(fit, d["snp"], R)  # adds named credible_sets and sld
```

---

## Prior Sensitivity

```python
scan = coloc.sensitivity(res, "H4 > 0.8 & H4/H3 > 3", row=0, npoints=100, doplot=True)
scan.figure.savefig("sensitivity.pdf", bbox_inches="tight")
print(scan.loc[scan["pass"], "p12"].agg(["min", "max"]))
```

Reweights one fixed comparison row across a log-spaced `p12` grid from `p1*p2` to `min(p1, p2)`.
Rules support `H0`–`H4` (or `PP.H0.abf`–`PP.H4.abf`), arithmetic, comparisons, `&`/`|`/`!`, and `and`/`or`/`not`.
Returns a `SensitivityResult` (`DataFrame` with `.prior`, `.posterior`, `.pass_initial`, and `.figure`).
Pass `dataset1` and `dataset2` to add Manhattan tracks for results without stored $z$-scores (e.g., `coloc.susie` or `coloc.block`).

---

## Plotting

All plotting functions return editable `(fig, ax)` or `(fig, axes)` without calling `plt.show()`.

```python
fig, ax = coloc.plot_dataset(d1, susie_obj=fit)
fig, axes = coloc.plot_datasets(d1, d2)
fig, axes = coloc.plot(res, row=0)
fig, axes = coloc.plot_coloc(res, d1, d2, row=0, trait1="eQTL", trait2="GWAS")
fig, axes = coloc.plot_extended_datasets(
    d1, d2, res, row=0,
    first_trait="Expression", second_trait="Trait",
    show_ld=True, genes=genes_df,  # optional DataFrame with start, end, gene, strand
)
```
