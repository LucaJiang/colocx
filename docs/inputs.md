# Preparing aligned inputs for coloc.block

1. Choose a genome assembly, locus, and common variant set. Resolve duplicate
   identifiers and multi-allelic records before analysis. Use the intersection
   of variants available in both traits and LD, preserving one shared order.
2. Match chromosome, position, and allele pair, not position alone. Normalize
   indels and account for strand complements. Exclude ambiguous A/T and C/G
   variants unless strand and frequency evidence resolve them reliably.
3. Orient each beta to the allele counted in the LD genotypes. Swap beta's
   sign when swapping effect and other alleles; standard errors do not change.
   Change the allele frequency to 1 − f if its counted allele changes.
4. If recoding the LD matrix itself by a sign vector d (entries ±1), use
   R_new = diag(d) R_old diag(d). Recode both traits to that same convention.
   A row-only sign flip is incorrect. Squaring LD discards essential signs.
5. Sort both trait tables into LD order and verify every variant ID and allele.
   Use a reference population appropriate to both studies and inspect LD versus
   z-score consistency. The function cannot infer alignment from arrays.

Pass finite one-dimensional effect/SE arrays, positive SEs (with positive finite
squared variances and finite `beta / se` in float64), and a finite symmetric
unit-diagonal correlation matrix. No automatic imputation, zeroing of invalid
z-scores, sign correction, or spectral repair is performed for public inputs. A
positive-semidefinite LD matrix remains the caller's responsibility; the routine
uses a fixed 1e-4 ridge in small conditioning matrices.

`maf` accepts a minor or counted allele frequency in (0, 1), because the SD
estimator uses f(1 − f). With trait-specific frequencies, use the dictionary interface with each
trait’s own `MAF` and `N`, or supply both phenotype SDs to the array interface.
`n1` and `n2` are scalar study sample sizes, not per-variant vectors. Varying N,
sample overlap, admixed populations, and distinct LD matrices for the two traits
are not explicitly modeled. Provide well-matched subsets and assess sensitivity.

For quantitative traits, effects, SE, and SD must use the same phenotype units.
For a case-control trait use logistic log odds ratios, not odds ratios. The
case-control prior SD is 0.2; no case fraction is needed with beta/SE inputs.
