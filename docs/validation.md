# Numerical validation and limitations

## Comparison with archived simulation results

We checked all 2,700 loci from the standard and strong-GWAS benchmarks
(2,000 variants per locus). The table reports the largest absolute difference
in the recorded PP4 score and its accompanying PP3. The block check also
included the full-region PP4 and product score. The same study inputs,
priors and archived method settings were used.

| Method | Comparison | Maximum absolute difference |
|---|---|---|
| coloc.abf | pycoloc 0.2.2 | 0 at archived precision |
| coloc.susie | prusie 0.3.1 with pycoloc 0.2.2 | 0 at archived precision |
| coloc.block | Archived default block analysis | < 2.58 × 10⁻¹³ |
| coloc.block with n_ref=489 | Archived reference-LD adjustment | < 2.58 × 10⁻¹³ |
| coloc.signals with mask | R coloc 5.2.3 | < 2.96 × 10⁻¹⁴ |
| coloc.signals with cond | R coloc 5.2.3 | < 2.82 × 10⁻¹⁴ |

All block fallback states, lead counts and pair counts agreed. The SuSiE
comparison matched no-credible-set status as well as the number of compared
pairs. The benchmark assigns a score of zero to no-credible-set cases for
evaluation. The package itself returns an empty summary with `status="no_cs"`.
These comparisons check numerical agreement on the specified data and settings.

## Tests in this repository

- Seven synthetic pairs generated with R coloc 5.2.3 exercise both signals
  methods. Tests compare hits, H0–H4, per-SNP probabilities and z scores.
  Cases include adjacent and separated signals, weak signals, case-control
  data, estimated sdY and an LD value exactly on the masking boundary.
- ABF and SuSiE tests cover changing SNP order, partial intersections, prior
  weights, credible-set indexing, zero shared support and extreme log evidence.
- Twelve small synthetic block cases retain earlier scores and selected leads.
  Test cases also cover independent configuration enumeration, allele recoding,
  trait exchange, fallback and invalid inputs.
- Single-trait ABF and conditional fine-mapping checks use R coloc 6.0.3
  posterior values. Signal-selection tests also compare signed hit scores
  before the two-trait fallback. Prior sensitivity checks use a frozen R
  coloc 5.2.3 grid, including its pass/fail decisions.
- Headless plots exercise association statistics, LD and SNP alignment,
  credible sets, selected result rows, block fallback and sensitivity intervals.
- Additional comparisons with pycoloc 0.2.2 and the optional Numba engine
  run when the respective dependencies are present.

## Scientific limitations

- Forward selection can miss marginally masked, correlated signals. In set 9,
  default power for the correlated-signal scenario was 69/200, versus 79/200
  for coloc.susie. n_ref reduced it to 59/200.
- n_ref is a first-order variance approximation within blocks, not a full
  finite-panel model or a guarantee against false positives. Lead selection
  still treats LD as exact.
- Locus scores are maxima over selected, often overlapping windows. Block
  probabilities ignore selection; the product summary assumes independence.
- For coloc.block, a common LD matrix, independent trait studies, and appropriate effect
  scales are assumed. The function does not model sample overlap, ancestry
  mismatch, non-normal outcomes, missing causal variants, or imputation error.
- Conclusions depend on prior and signal-selection choices. Multiple rounds of
  development used the same simulation framework and chromosome; these are
  not independent external validation datasets.
- Real-data agreement with another method is not accuracy, and skin tanning
  versus blood expression is only a soft comparator, not a proven null.

No speed or memory superiority is claimed by this package documentation.
