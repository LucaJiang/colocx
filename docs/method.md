# coloc.block method and assumptions

For trait t, consider z_t ≈ R λ_t + ε_t with ε_t ∼ N(0, R). This model assumes
aligned signed LD and independent studies. A single causal variant's marginal
z gives its likelihood ratio in this idealized model. With externally fixed,
independent blocks and at most one causal variant per trait per block, coloc
can therefore be applied separately to each block. Real lead-selected,
overlapping windows do not meet that exact factorization in general.

## Selection and conditioning

Forward selection uses the largest absolute marginal z for the first lead
(p ≤ 1e-6) and conditional z for subsequent leads (p ≤ 1e-5), stopping at five.
Candidate leads must have r² < 0.5 with every selected lead. Lead selection uses
no LD-error variance, including when n_ref is supplied.

For a target j and other selected leads C, define A = (R_CC + 1e-4 I)⁻¹,
u_j = z_j − R_jC A z_C, and v_j = max(1 − R_jC A R_Cj, 0).
Without LD error, z_cond = u/√v and V_cond = SE²/v.

For n_ref supplied, use η_t = 1/n_ref + 1/n_t and a = A z_C. The approximation
is e_j = η_t ∑ℓ∈C (1 − R_jℓ²)² a_ℓ², v_eff = v + e,
z_cond = u/√v_eff, V_cond = SE² v_eff/v². The resulting conditional beta is
u SE/v. This first-order variance approximation treats correlation errors as
independent and ignores uncertainty from lead selection; it is not a joint
reference-panel likelihood. With C empty it adds no variance.

Each lead window is {j: R_j,lead² ≥ 0.3}. Every cross-trait pair with intersecting
windows defines a candidate block as their union. Condition each trait on its
selected leads except the focal lead. Keep only variants with v ≥ 0.2 in both
traits. If either trait has no lead or no windows intersect, return unmodified
full-region coloc. The optional no-block ablation still requires window overlap.

## Approximate Bayes factors

For sampling variance V and prior variance W, let r = W/(W + V).
The log Bayes factor is [log(1 − r) + r z²]/2. W = (0.15 sdY)² for a quantitative
trait and 0.2² for a case-control log odds ratio. Unknown sdY is estimated once
on the full region by no-intercept regression of 2 N f(1 − f) on 1/V.

Given per-variant BFs B1j and B2j, unnormalized hypothesis masses are
U0 = 1, U1 = p1 ∑j B1j, U2 = p2 ∑j B2j,
U3 = p1 p2 ∑j≠k B1j B2k, U4 = p12 ∑j B1j B2j.
Divide by their sum. The implementation evaluates log masses in float64;
H3 uses prefix accumulation of distinct-index terms in linear time, avoiding
cancellation between total and shared mass. Large-region prior adjustment follows coloc.

The reported maximum over PP4 values is a screening score. The block PP4 is
conditional on chosen windows, leads, LD, and priors; it ignores the selection
process and multiple blocks. The product summary assumes independent blocks
and should be treated as descriptive. No FDR control is implied by PP4 ≥ 0.8.

## coloc.signals

The two modes follow the analysis in R coloc 5.2.3, including the conventions
of `finemap.signals`, `coloc.detail` and `coloc.process`. The default shared
prior is 1e-5, as used in the simulation benchmark. The Python API honors
explicit p1 and p2 in the final comparison. The R wrapper in this version
forwards only p12 to the final step.

* **Masking** excludes neighbors of earlier hits when selecting the next
  signal. It ranks eligible variants by absolute z minus the magnitude of
  the LD prediction from earlier absolute z scores. Selection compares
  |r| with √r2thr. The posterior calculation compares r² with r2thr. These
  tests can differ at the floating-point boundary. In each affected trait
  and for H4, the masked log Bayes factors are set to −1.1.
* **Conditioning** reconstructs genotype cross-products from LD, allele
  frequencies and N. It estimates residual effects and variances after
  accounting for earlier hits. Variants with r² > 0.8 to a conditioning
  variant receive zero effect and retain their original sampling variance.
  In all-but-one mode each selected lead is evaluated conditional on all
  other selected leads.

The R signals H3 calculation includes the full grid of SNP pairs, **including
its diagonal**. A pair masked on either side contributes a log Bayes factor
of zero. The Python implementation sums this grid by multiplying unmasked
totals and adding the count of masked pairs, in log space. It avoids building
a second m × m matrix. Because ordinary ABF and block H3 exclude the diagonal,
a single signals comparison can differ from a regional ABF comparison.

For multi-hit masking, if at most one common SNP survives a pair's combined
mask, Python records that pair in `metadata["dropped_pairs"]` and retains
the computable pairs. R 5.2.3 can instead abandon the entire comparison.
Python reports only the SNP columns associated with returned hit pairs and
keeps them in selection order. R may include extra residual-only columns.
