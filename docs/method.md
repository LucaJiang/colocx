# Statistical Method & Input Harmonization

## `coloc.block` Model

For trait $t \in \{1, 2\}$, marginal summary statistics across $m$ aligned variants follow

$$z_t \approx R \lambda_t + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, R),$$

where $R \in [-1, 1]^{m \times m}$ is the signed LD correlation matrix oriented to the same counted effect alleles across both traits.

### 1. Lead Selection and Candidate Windows

Forward stepwise selection runs independently per trait:
- Select the strongest marginal variant if two-sided $p \le p_{\text{lead}}$ (default $10^{-6}$).
- Iteratively add the strongest conditional variant with $p \le p_{\text{lead,next}}$ (default $10^{-5}$), subject to pairwise $r^2 < 0.5$ with all previously selected leads and at most 5 leads per trait.
- Optional `n_ref` does not alter lead selection.

Each lead $\ell$ defines a local window $W(\ell) = \{j : R_{j\ell}^2 \ge 0.3\}$. Every cross-trait pair $(\ell_1, \ell_2)$ with $W(\ell_1) \cap W(\ell_2) \neq \emptyset$ forms a candidate block $S = W(\ell_1) \cup W(\ell_2)$. If either trait has no lead or no windows intersect, `coloc.block` falls back to unmodified full-region `coloc.abf`.

### 2. Block Conditioning and Reference-LD Variance Propagation

Within each candidate block, trait $t$ is conditioned on all of its other selected leads $C_t = \mathcal{L}_t \setminus \{\ell_t\}$. Suppressing subscript $t$, let

$$A = (R_{CC} + 10^{-4} I)^{-1}, \qquad u_j = z_j - R_{jC} A z_C, \qquad v_j = \max(1 - R_{jC} A R_{Cj},\, 0).$$

Variants with $v_j < 0.2$ in either trait are dropped. Under the default exact-LD mode:

$$z_j^c = \frac{u_j}{\sqrt{v_j}}, \qquad V_j^c = \frac{\mathrm{SE}_j^2}{v_j}.$$

When `n_ref` is supplied (requiring study sample sizes $n_1, n_2$), first-order reference-LD correlation error is propagated via $\eta_t = n_{\text{ref}}^{-1} + n_t^{-1}$ and $a = A z_C$:

$$e_j = \eta_t \sum_{\ell \in C} (1 - R_{j\ell}^2)^2 a_\ell^2, \qquad v_j^{\text{eff}} = v_j + e_j, \qquad z_j^c = \frac{u_j}{\sqrt{v_j^{\text{eff}}}}, \qquad V_j^c = \frac{\mathrm{SE}_j^2\, v_j^{\text{eff}}}{v_j^2}.$$

This leaves the implied conditional effect estimate $\hat\beta_j^c = u_j \mathrm{SE}_j / v_j$ unchanged and adds zero variance when $C = \emptyset$.

`coloc.signals(..., method="cond", n_ref=...)` applies the same term to each conditional comparison dataset, with $C$ the hits conditioned on (the earlier hits in iterative mode, all other hits in all-but-one mode) and $a = R_{CC}^{-1} z_C$; variants that R `coloc` excludes from conditioning ($r^2 > 0.8$ to a hit, whose conditional $z$-score is set to 0 with the marginal variance) are not changed.

### 3. Approximate Bayes Factors and Locus Scores

For sampling variance $V$ and prior variance $W$ ($W = (0.15\,\mathrm{sdY})^2$ for quantitative traits; $W = 0.2^2$ for case-control log-OR), the Wakefield log ABF is

$$\log \mathrm{ABF} = \frac{1}{2}\left[\log(1 - r) + r z^2\right], \qquad r = \frac{W}{W + V}.$$

Unnormalized hypothesis masses are

$$U_0 = 1, \quad U_1 = p_1 \sum_j B_{1j}, \quad U_2 = p_2 \sum_j B_{2j},$$

$$U_3 = p_1 p_2 \sum_{j \neq k} B_{1j} B_{2k}, \quad U_4 = p_{12} \sum_j B_{1j} B_{2j},$$

evaluated in log space using $O(m)$ prefix accumulation for $U_3$ to prevent floating-point cancellation. Standard large-region prior adjustment replaces any prior $p$ with $1/(m+1)$ when $mp \ge 1$.

Because lead windows are data-selected and can overlap, `pp4_max` ($\max_k \mathrm{PP4}_k$) is a **locus screening score** rather than a calibrated locus-wide posterior probability; inspect the per-block `.blocks` table alongside `pp4_max`.

---

## `coloc.signals` Conventions

`coloc.signals` follows R `coloc` 5.2.3 (`finemap.signals`, `coloc.detail`, `coloc.process`):
- **Masking** excludes variants with $|r| > \sqrt{\text{r2thr}}$ during hit selection and sets masked log-BF entries to $-1.1$ in the posterior step (comparing $r^2 > \text{r2thr}$).
- **Conditioning** reconstructs genotype cross-products from `LD`, `MAF`, and `N` (plus case fraction `s` for binary traits) and zeroes out variants with $r^2 > 0.8$ to conditioning leads.
- Following R `coloc.detail`, the signals $H_3$ grid includes diagonal pairs and assigns log-BF $0$ to masked cells; this is evaluated in $O(m)$ log space without forming an $m \times m$ matrix.

---

## Input Harmonization Checklist

1. Restrict both traits and `LD` to a common set of unique, non-ambiguous variants (exclude palindromic A/T and C/G SNPs unless strand and frequency are unambiguously resolved).
2. Match on chromosome, position, and allele pair; orient all $\hat\beta$ signs (and `MAF` if counted-allele frequency) to the allele counted in `LD`.
3. Never square `LD` before passing it—signed correlations are essential for conditioning. If recoding LD alleles by signs $d \in \{\pm 1\}^m$, transform $R \mapsto \mathrm{diag}(d)\, R\, \mathrm{diag}(d)$ and flip both trait $\hat\beta$ vectors by $d$.
4. Use consistent trait units (`beta`, `SE`, `sdY`) for quantitative traits, and log odds ratios for case-control traits.
5. Check alignment with `coloc.check_alignment(d)` before running multi-signal analyses, and supply `n_ref` when pairing strong GWAS associations with a finite external LD reference panel.

## Key Limitations

- Forward stepwise selection can miss strongly correlated within-trait causal variants whose marginal effects partially cancel; joint fine-mapping (`coloc.susie`) with accurate LD is preferable in that regime.
- `n_ref` is a first-order approximation assuming independent pairwise correlation errors and does not model ancestry mismatch, sample overlap, or lead-selection uncertainty.
