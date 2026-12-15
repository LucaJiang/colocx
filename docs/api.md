# Python API

```python
import colocx as coloc
```

See the [R API guide](r-api.md) for all exported workflows, including
[dataset checks](datasets.md), [fine mapping](finemapping.md),
[plotting](plotting.md) and [prior sensitivity](sensitivity.md).

## Dataset dictionaries

Each dataset supplies unique `snp` IDs and `type="quant"` or `type="cc"`.
Use signed `beta` and positive `varbeta` (SE²) vectors. Quantitative traits
need `sdY` or `MAF` and scalar sample size `N`. Case-control studies use log
odds ratios. If supplied, shared variant positions must agree.

`coloc.abf`, `coloc.susie` and `coloc.signals` return a `ColocResult`. Its
`.summary` holds H0–H4 probabilities per comparison, `.results` holds
variant-level information, and `.priors`, `.status`, `.method` and `.metadata`
describe the analysis. For these three functions, no shared SNP IDs gives
`status="no_overlap"` and an empty summary. A shared-SNP probability in
`.results` is conditional on H4.

## coloc.abf

`coloc.abf(d1, d2, p1=1e-4, p2=1e-4, p12=1e-5)` aligns both datasets by SNP
ID and reports one row. It can also use positive two-sided `pvalues`, `MAF`
and `N` with a unit-variance quantitative trait or case fraction `s` for a
case-control trait. A complete beta/varbeta pair takes precedence. Use
`effect_priors={"quant": 0.15, "cc": 0.2}` to set prior SDs for the estimate
path. The quantitative prior is multiplied by sdY.

ABF and SuSiE accept `prior_weights1` and `prior_weights2` as SNP-keyed mappings
or vectors following their own input order. Weights must be nonnegative with
positive mass on the common SNPs. Each side is normalized after intersection.
Both methods default to `engine="numpy"`. Install the optional `jit` extra to
use `engine="numba"` for the H3 sum.

## coloc.susie

`coloc.susie(fit1, fit2, p1=1e-4, p2=1e-4, p12=5e-6)` accepts existing fits
from `prusie.susie_rss` or equivalent mappings. Each fit needs `variant_ids`,
a component-by-variant matrix `lbf_variable` of natural log Bayes factors,
a boolean `converged`, and `sets` with `cs` and zero-based `cs_index`.
Use all variant columns. For a final null column specify `null_index` equal
to the number of biological variants. Component IDs in `idx1` and `idx2` are
zero-based. The suffix `_r` identifies one-based indices.

```python
import prusie

def fit(d, R):
    return prusie.susie_rss(
        z=d["beta"] / d["varbeta"]**0.5, R=R, n=d["N"],
        variant_ids=list(d["snp"]), L=10, max_iter=100,
        refine=False, estimate_residual_variance=False,
    )

paired = coloc.susie(fit(d1, R), fit(d2, R))
```

Alternatively, pass raw datasets containing LD and N as either argument,
for example `coloc.susie(d1, d2, susie_args={"L": 10})`. This requires
[the optional prusie fitter](finemapping.md#fitting-susie).

With `trim_by_posterior=True`, a pair needs at least `overlap_min=0.5` of each
component's posterior support on common variants. Inspect `status` for
`no_cs`, `partially_trimmed` or `insufficient_overlap`. When no credible set
is available, the summary is empty. For computed pairs, `snp_pp_column`
identifies the corresponding column in `.results`.

## coloc.signals

`coloc.signals(d1, d2, LD=R, method="mask")` selects and compares signals on
each trait. Supply one shared LD matrix in identical SNP order or separate
`LD` fields in each dataset's order. The latter permits different SNP sets.
Labeled LD matrices must match their dataset on both axes. The optional
shared `MAF` vector needs identical order, or supply a mapping by SNP ID.

| Argument | Default | Meaning |
|---|---|---|
| method | "mask" | Mask earlier signals or use "cond" for conditional estimates |
| mode | "iterative" | Account for preceding hits, or use "allbutone" with "cond" |
| maxhits | 3 | Maximum selected signals per trait |
| pthr | 1e-6 | Two-sided threshold for signal selection |
| r2thr | 0.01 | LD masking threshold, ignored for conditioning |
| p1, p2, p12 | 1e-4, 1e-4, 1e-5 | Per-variant priors used in each comparison |

Masking accepts ABF inputs. Conditioning needs signed beta, varbeta, MAF and N.
For case-control conditioning use MAF in controls and supply the case fraction
`s`. This path approximates a linear model for the binary outcome.

The strongest SNP is retained when a trait has no significant hit. The two
booleans in `metadata["fallback"]` flag this behavior. Each summary row lists
`hit1`, `hit2`, the best SNPs for H1, H2 and H4, and `snp_pp_column`. In
`.results`, columns `SNP.PP.H4.rowK`, `z.df1.rowK` and `z.df2.rowK` correspond
to the Kth reported pair, starting at 1. See the [signals conventions](method.md#colocsignals).

## coloc.block

`coloc.block(d1, d2, LD=R, **options)` uses signed beta/varbeta datasets and
one common LD matrix. The SNP sets and order must be identical. LD can also
be supplied in the datasets. Each dataset can have its own MAF and N.

`coloc.block(beta1, se1, beta2, se2, R, **options)` uses aligned arrays
and takes **standard errors**. The existing `block_coloc` name remains
available for this array interface. All variant vectors have length m and
R has shape (m, m). In the table below, `snp`, `maf`, `n1`, `n2`, `type1`,
`type2`, `sdY1` and `sdY2` apply to the array interface. With dictionaries
put this information in the datasets.

| Keyword | Default | Meaning |
|---|---|---|
| snp | snp0, snp1, … | Unique variant IDs for reporting, not automatic alignment |
| maf | None | Length-m frequency vector for SD estimation |
| n1, n2 | None | Scalar sample sizes; required for SD estimation or n_ref |
| type1, type2 | quant | quant or cc |
| sdY1, sdY2 | None | Quantitative phenotype standard deviations |
| n_ref | None | Reference individuals; enables block-only LD-error approximation |
| p_lead | 1e-6 | First lead, two-sided p threshold |
| p_lead_next | 1e-5 | Subsequent conditional leads (`None` defaults to `p_lead`) |
| max_leads | 5 | Maximum per trait |
| r2_lead_max | 0.5 | A new lead must have r² below this with each selected lead |
| r2_window | 0.3 | Window includes variants with r² at least this to the lead |
| v_min | 0.2 | Minimum residual genotype variance in both traits |
| condition | True | False is the no-conditioning ablation |
| block_mode | pair | pair or none (full-region ablation for overlapping lead pairs) |
| p1, p2, p12 | 1e-4, 1e-4, 1e-5 | Per-variant coloc priors |

`n_ref` changes block calculations only, leaving lead selection and full-region
coloc unchanged. No-overlap fallback also applies when `block_mode="none"`.
For n_variants × prior ≥ 1, that prior is replaced by 1/(n_variants + 1), with
a warning. This adjustment is made separately within each evaluated block.

The result has these fields:

| Field | Meaning |
|---|---|
| pp4_max | Maximum block PP4; full PP4 on fallback |
| pp3_at_max | PP3 in the first block attaining the maximum PP4 |
| pp4_any | Product summary, not generally a locus posterior |
| full | Full-region H0–H4 dictionary with keys PP.H0.abf through PP.H4.abf |
| blocks | pandas DataFrame, or None on fallback |
| summary | Block rows with nsnps, or one full-region ABF row on fallback |
| nsnps | Total number of input variants in the full region |
| priors | Requested p1, p2, p12 before any block-specific adjustment |
| leads1, leads2 | Zero-based indices in the supplied order |
| fallback | none, no_lead, or no_overlap |
| sdY | Estimated/supplied SDs; entries can be None for cc |

`blocks` contains lead1/lead2 indices, lead1_snp/lead2_snp strings, n_snps after
filtering, n_cond1/n_cond2, and five posterior columns. A candidate with no
retained variants has H0 = 1 and other probabilities zero. Conditioning uses
**all other leads of that trait**, even if another lead lies within the focal
window. Report block rows alongside locus scores when interpreting a result.

H0: neither trait associated; H1/H2: only trait 1/2 associated; H3: both
associated with distinct causal variants; H4: a shared causal variant under the
single-causal-variant-per-trait model on the retained block. Internal helpers
in core, leads, and _abf are not a versioned public interface.
