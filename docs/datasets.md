# Dataset checks and trimming

Use the same dataset mapping accepted by the statistical functions.

```python
import colocx as coloc

coloc.check_dataset(dataset)
positive_fraction = coloc.check_alignment(dataset, thr=0.2)
keep = coloc.findends(dataset, maxz=4, maxr2=0.1)
trimmed = coloc.subset_dataset(dataset, keep)
```

`check_dataset` returns `None` on success and raises an error for invalid inputs. By default it requires `type` and unique `snp` IDs. Supply either `beta` and positive `varbeta`, or `pvalues`, `MAF`, and positive sample size `N`. Case-control p-value input also requires case fraction `s`. Quantitative input requires `sdY` or both `MAF` and `N`. Optional fields are checked even when another input path is used. A warning indicates that the minimum p value exceeds `warn_minp`, whose default is 10⁻⁶. Set it to 1 to suppress this warning.

LD arrays must follow the dataset SNP order. A labeled pandas LD matrix must have matching labels on both axes in that order. LD must be finite and symmetric with unit diagonal. These checks are stricter than R coloc's basic shape checks. The helpers do not harmonize alleles.

`check_alignment` returns the fraction of positive ratios of the product of two z scores to their signed LD, considering pairs with absolute LD greater than `thr`. It includes both matrix triangles and diagonal elements, matching the R diagnostic convention. Unlike the upstream implementation, the supplied threshold is honored. The default draws a histogram. Pass `do_plot=False` for a numerical result alone, or pass a Matplotlib `ax` to choose the destination. A symmetric histogram can indicate poor alignment, but this diagnostic cannot establish correct harmonization.

`subset_dataset` accepts zero-based integer indices or a boolean mask. It returns an independent copy and subsets variant-length vectors and square variant matrices, including custom fields. Dataset scalars remain unchanged. Labeled pandas matrices retain their labels. Empty selections produce empty variant arrays. Duplicate, negative and out-of-range indices are rejected. This follows Python indexing conventions and fixes the upstream helper's erroneous input-type guard. An empty selection differs from R's unchanged-dataset behavior.

`findends` returns a boolean mask in the original SNP order. It finds the leftmost and rightmost positions with absolute z score greater than `maxz`, then optionally extends both boundaries using LD. Supply `z` directly or `beta` and `varbeta`. Positions need not be sorted. Set `maxr2=0` to disable LD extension. No qualifying z score raises an error. The extension follows upstream's maximum signed LD across strong variants before squaring, which differs from taking the maximum squared LD. `do_plot=True` draws the association plot and boundary lines, with optional `ax` support.

Plotting requires Matplotlib. None of these helpers calls `show`, so applications retain control over display and file export.
