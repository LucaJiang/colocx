# Plotting

All plotting functions return editable matplotlib figures and axes without displaying them. Matplotlib is installed with the package by default.

```python
import colocx as coloc

fig, ax = coloc.plot_dataset(dataset1)
fig, axes = coloc.plot_datasets(dataset1, dataset2)
fig, axes = coloc.plot(result)
fig.savefig("colocalisation.pdf", bbox_inches="tight")
```

`plot_dataset` requires unique SNP IDs and positions. It uses supplied P values, natural log P values, or two-sided Wald P values from beta/varbeta or Z. Wald conversion uses log probabilities to retain very strong associations. Zero P values are recovered from log P or Z when available, otherwise clipped at the smallest positive float. `alty` supplies an alternative finite Y vector and `ylab` labels it.

```python
fig, ax = coloc.plot_dataset(
    dataset1,
    highlight_list={"Candidates": ["rs1", "rs2"]},
    show_legend=True,
)
fig, ax = coloc.plot_dataset(dataset1, susie_obj=fit)
```

Highlight groups contain SNP IDs. SuSiE `sets['cs']` can contain SNP IDs or zero-based integer index arrays. Indices use the fit’s `variant_ids` when present; otherwise they must follow the plotted dataset order. Colours cycle through `color`. `plot_datasets` draws two association tracks on common position limits and highlights shared SNP IDs, following R coloc.

`plot(result)` shows paired absolute Z tracks for ABF and signals results. Colour and marker size represent the conditional probability P(SNP shared | H4, data), rather than the joint probability of H4 and a shared SNP. `row=0` selects the first comparison and `row=[0, 2]` selects multiple comparisons. The original result column names can retain R-style row numbers while public row selection is always zero based. Missing coordinates use zero-based SNP indices.

SuSiE Bayes factors alone do not determine Z. For SuSiE results, `plot(result)` displays conditional SNP posteriors. Supply both datasets to obtain marginal association tracks instead.

```python
fig, axes = coloc.plot(result, dataset1=dataset1, dataset2=dataset2, row=0)
fig, axes = coloc.plot_coloc(
    result, dataset1, dataset2, row=0,
    trait1="Expression", trait2="Disease",
)
```

`plot_coloc` requires chromosome and position in both datasets. Shared SNP coordinates must agree and the datasets must cover the analysed SNPs. Multiple result rows require an explicit zero-based `row`, or `signal_pair=(0, 2)` for original zero-based SuSiE component IDs. It annotates result-derived leads, the conditional H4 candidate, and available credible sets. Association tracks are marginal even when the selected comparison uses conditional evidence.

For `coloc.block`, `plot(result)` shows each block's PP4 and lead SNP pair. Fallback results show the full-region probability. These are screening scores and are never converted to invented per-SNP posteriors or aggregated across blocks. Regional tracks can also show a selected block with `row=0` and both datasets.

## Extended regional plot

`plot_extended_datasets` adds a side-by-side statistic comparison and H0–H4 table to the paired locus tracks. It runs offline and accepts an optional local `genes` DataFrame with `start`, `end`, and optional `gene`, `chromosome`, and `strand` columns. All gene coordinates are base pairs.

```python
fig, axes = coloc.plot_extended_datasets(
    dataset1, dataset2, result, row=0,
    first_trait="Expression", second_trait="Disease",
    show_ld=True, ld_label="r2", genes=genes,
)
```

With `ld_label="r2"`, each dataset supplies its own `r2` vector in its SNP order. Alternatively, pass a pair of vectors, or omit `ld_label` and supply a signed `LD` matrix in each dataset. The function squares correlations with each track's index SNP. Index SNPs default to the strongest association and can be supplied with `first_index_snp` and `second_index_snp`. `first_highlight_list` and `second_highlight_list` label selected SNP groups. The two default highlights are the index SNPs. `locus_plot_ylim` sets common Y limits. `snp_label` accepts an alternative SNP-ID field.

The comparison aligns by SNP ID and uses signed Z when available. P-only inputs use explicitly labelled unsigned −log₁₀(P), including when one trait has signed statistics and the other does not. Pearson correlation is undefined for fewer than two shared SNPs or a constant statistic. No effect direction is inferred from P values. Multiple result rows require a zero-based `row`. The returned axes dictionary has `trait1`, `trait2`, `comparison`, `summary`, and `genes` entries. No gene database or network connection is used.

Dashed reference lines in the comparison panel mark two-sided P = 5 × 10⁻⁸
where those cutoffs fall in view. The correlation describes the displayed
association statistics across common SNPs. It is not the H4 posterior.

![LD-colored association plots, signed Z comparison, local genes and ABF summary](images/region.png)

Reproduce the figure with
`python examples/plots.py --out figures` from the package checkout. The
[script](../examples/plots.py) generates all 240 variants and example gene
coordinates locally. See the [prior sensitivity plot](sensitivity.md) for
the same analysis.
