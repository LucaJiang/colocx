# Prior sensitivity

`coloc.sensitivity` checks one comparison over a grid of shared-variant priors. It supports results from `coloc.abf`, `coloc.susie`, `coloc.signals`, `coloc.bf_bf`, `coloc.susie_bf` and `coloc.block`, as well as mappings containing `summary` and `priors`, with optional SNP-level `results`.

```python
import colocx as coloc

fit = coloc.abf(dataset1, dataset2)
scan = coloc.sensitivity(fit, "H4 > 0.9 & H4/H3 > 3")
scan.figure.savefig("sensitivity.pdf", bbox_inches="tight")
print(scan[["p12", "PP.H4.abf", "pass"]])
```

The returned object is a pandas DataFrame with `PP.H0.abf` through `PP.H4.abf`, `p12` and boolean `pass` columns. It also provides `.prior` and `.posterior` DataFrames, `.pass_initial` for the original result, `.row`, `.rule` and `.figure`. The figure is `None` when `doplot=False`.

```python
scan = coloc.sensitivity(
    fit, "H4 > 0.9 & H4/H3 > 3",
    row=0, npoints=100, doplot=False,
)
```

`row` is a zero-based positional index into `fit.summary`. For multiple signals or blocks, the selected comparison remains fixed across the grid. In particular, a block result does not recompute the maximum across blocks at each prior. Inspect different blocks with separate calls. Block-specific SNP counts and any corresponding ABF prior adjustments are used.

`npoints` must be at least two. The grid is equally spaced on a logarithmic scale from `p1*p2` to `min(p1,p2)`. These are logical limits and do not establish scientific plausibility. Original `p12` must lie within those limits. Arithmetic, comparisons, parentheses, `&`, `|`, `!`, `and`, `or`, and `not` are supported in rules. Hypotheses can be named `H4` or `PP.H4.abf`. Arbitrary Python execution and function calls are rejected. Division by zero follows NumPy floating-point rules.

With `doplot=True`, the figure shows prior and posterior probabilities and the original `p12` as a dotted line. Each contiguous run of accepted grid points is shaded green separately, with boundaries halfway between neighboring points on the log scale. Unlike the R 5.2.3 plot, disconnected accepted intervals never shade across a failing run. Boundaries are approximate at the finite grid resolution. Inspect `pass` for exact decisions at sampled points.

`plot_manhattans=True` adds association plots when z scores are available, using conditional shared-SNP probabilities as colors when available. ABF and signal results usually contain the required z scores. SuSiE, BF and block results without z scores automatically show only the two probability panels. Supply `dataset1` and `dataset2` with `snp`, `beta`, `varbeta` and optional `position` to add association plots, or disable them with `plot_manhattans=False`. Dataset SNPs are matched by ID. For block results, supplied datasets show marginal associations across their common SNPs, not the selected block's conditional statistics. Block results do not retain SNP-level shared probabilities, so these association plots have uniform colors. `preserve_par` is accepted for compatibility and has no effect because each call creates a separate matplotlib figure.

The numerical reweighting follows local R coloc 5.2.3 `prior.snp2hyp` and `prior.adjust`. It recovers hypothesis likelihoods from the selected posterior and its original hypothesis priors, then reweights and normalizes at each grid value. This includes R's changing H0 prior mass rather than merely scaling the H4 posterior. For unequal p1 and p2, Python uses the documented upper bound `min(p1,p2)`, correcting the `min(p1,p1)` typo in that R release. For one SNP, the structurally impossible H3 hypothesis remains zero.

This sensitivity approximation requires nonnegative hypothesis priors at the original prior and throughout the grid. Large SNP counts or large p1/p2 can make the H0 mass negative even when the original ABF result was valid. Such inputs raise a clear error rather than return negative posterior probabilities. Sensitivity does not refit signals, rebuild blocks or recover hypothesis likelihoods lost to posterior underflow. A zero original hypothesis prior with nonzero posterior also raises an error.

## Worked example

![Two association tracks alongside H0–H4 prior and posterior curves](images/sensitivity.png)

Run `python examples/plots.py --out figures` to reproduce this synthetic
[240-SNP example](../examples/plots.py). The vertical dotted line marks
p12 = 10⁻⁵. Under that prior, PP4 is about 0.9955. The rule
`H4 > 0.8 & H4/H3 > 3` first passes at approximately 1.96 × 10⁻⁷ on
the 100-point grid and continues to pass through 10⁻⁴. This is a result
for the example data only. The prior panel uses a log scale when all five
priors are positive, so the H0 and H4 curves remain visible together.
The association points range from purple (low) to yellow (high) with
P(SNP shared | H4, data).
