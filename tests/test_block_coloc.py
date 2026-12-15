"""Behavioural tests for coloc.block on small synthetic loci."""

import colocx as coloc
import numpy as np
import pytest
from colocx.core import abf_posteriors


def ar1_ld(m, rho=0.9):
    idx = np.arange(m)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def simulate(R, causal1, causal2, effect=8.0, se=0.05, seed=0):
    """Summary statistics z ~ N(R lambda, R) for two traits."""
    rng = np.random.default_rng(seed)
    m = R.shape[0]
    L = np.linalg.cholesky(R + 1e-10 * np.eye(m))
    out = []
    for causal in (causal1, causal2):
        lam = np.zeros(m)
        lam[list(causal)] = effect
        z = R @ lam + L @ rng.standard_normal(m)
        out += [z * se, np.full(m, se)]
    return out


def run(R, b1, s1, b2, s2, **kw):
    return coloc.block(b1, s1, b2, s2, R, sdY1=1.0, sdY2=1.0, **kw)


def test_no_leads_falls_back_to_coloc_abf():
    R = ar1_ld(60)
    rng = np.random.default_rng(1)
    b1, b2 = rng.normal(0, 0.05, 60), rng.normal(0, 0.05, 60)
    s = np.full(60, 0.05)
    res = run(R, b1, s, b2, s)
    ref = abf_posteriors(b1 / s, s**2, b2 / s, s**2, 0.15, 0.15)
    assert res.fallback == "no_lead"
    assert res.pp4_max == pytest.approx(float(ref["PP.H4.abf"]), abs=1e-12)


def test_two_blocks_one_shared_signal():
    # Two independent LD blocks; trait 1 has signals in both, trait 2 shares
    # only the first. coloc.abf on the full region compares the two strongest
    # signals; coloc.block should find the shared one.
    R = np.zeros((80, 80))
    R[:40, :40] = ar1_ld(40)
    R[40:, 40:] = ar1_ld(40)
    b1, s1, b2, s2 = simulate(R, causal1=[10, 60], causal2=[10], seed=3)
    b1[60] *= 1.5  # make trait 1's unshared signal the strongest
    res = run(R, b1, s1, b2, s2)
    assert res.fallback == "none"
    assert res.pp4_max > 0.8


def test_trait_swap_symmetry():
    R = ar1_ld(80, 0.85)
    b1, s1, b2, s2 = simulate(R, causal1=[15, 55], causal2=[15, 70], seed=5)
    a = run(R, b1, s1, b2, s2)
    b = run(R, b2, s2, b1, s1)
    assert a.pp4_max == pytest.approx(b.pp4_max, abs=1e-10)


def test_independent_signals_low_pp4():
    R = np.zeros((80, 80))
    R[:40, :40] = ar1_ld(40)
    R[40:, 40:] = ar1_ld(40)
    b1, s1, b2, s2 = simulate(R, causal1=[10], causal2=[60], seed=7)
    assert run(R, b1, s1, b2, s2).pp4_max < 0.05


def test_case_control_and_validation():
    R = ar1_ld(50)
    b1, s1, b2, s2 = simulate(R, causal1=[20], causal2=[20], seed=9)
    res = coloc.block(b1, s1, b2, s2, R, type1="cc", sdY2=1.0)
    assert res.pp4_max > 0.8
    with pytest.raises(ValueError):
        coloc.block(b1, s1, b2, s2, R[:10, :10], sdY1=1.0, sdY2=1.0)
    with pytest.raises(ValueError):
        run(R, b1, s1, b2, s2, block_mode="bogus")
    with pytest.raises(ValueError):
        run(R, b1, s1, b2, s2, n_ref=500)  # n_ref needs n1 and n2


def test_n_ref_ld_error_model():
    R = ar1_ld(80, 0.85)
    b1, s1, b2, s2 = simulate(R, causal1=[15, 55], causal2=[15, 70], effect=12.0, seed=11)
    base = run(R, b1, s1, b2, s2)
    huge = run(R, b1, s1, b2, s2, n1=1e12, n2=1e12, n_ref=1e12)
    small = run(R, b1, s1, b2, s2, n1=1000, n2=1000, n_ref=100)
    # The LD error model changes only the block posteriors, never the leads.
    assert small.leads1 == base.leads1 and small.leads2 == base.leads2
    # A negligible error variance reproduces the exact-LD result.
    assert huge.pp4_max == pytest.approx(base.pp4_max, abs=1e-6)
    assert small.pp4_max >= 0.0


def test_signed_allele_recoding_invariance():
    R = ar1_ld(80, 0.85)
    b1, s1, b2, s2 = simulate(R, [15, 55], [15, 70], effect=12.0, seed=11)
    signs = np.where(np.arange(80) % 3 == 0, -1.0, 1.0)
    for ref in [None, 489]:
        kw = dict(n1=20000, n2=670, n_ref=ref)
        a = run(R, b1, s1, b2, s2, **kw)
        b = run(R * np.outer(signs, signs), signs * b1, s1, signs * b2, s2, **kw)
        assert a.pp4_max == pytest.approx(b.pp4_max, abs=1e-12)
        assert a.leads1 == b.leads1 and a.leads2 == b.leads2


def test_no_overlap_fallback_unchanged_by_nref():
    R = np.eye(20)
    s = np.full(20, 0.05)
    b1 = np.zeros(20)
    b2 = b1.copy()
    b1[3] = 0.5
    b2[16] = 0.5
    a = run(R, b1, s, b2, s)
    b = run(R, b1, s, b2, s, n1=20000, n2=670, n_ref=489)
    assert a.fallback == b.fallback == "no_overlap"
    assert a.blocks is None and b.blocks is None
    assert a.pp4_max == b.pp4_max == a.full["PP.H4.abf"]


def test_block_dataset_interface_matches_arrays_with_trait_specific_maf():
    R = ar1_ld(60, 0.7)
    b1, s1, b2, s2 = simulate(R, [12, 49], [12], seed=19)
    snp = [f"v{i}" for i in range(60)]
    d1 = dict(snp=snp, beta=b1, varbeta=s1**2, MAF=np.linspace(0.2, 0.4, 60), N=1200, type="quant")
    d2 = dict(snp=snp, beta=b2, varbeta=s2**2, MAF=np.linspace(0.1, 0.3, 60), N=900, type="quant")
    with pytest.warns(UserWarning, match="estimating sdY"):
        out = coloc.block(d1, d2, LD=R, n_ref=489)
        abf = coloc.abf(d1, d2)
    assert out.method == "coloc.block"
    assert out.sdY[0] != out.sdY[1]
    for h, pp in out.full.items():
        assert pp == pytest.approx(abf.summary[h].item(), abs=1e-12)
    expected = coloc.block_coloc(
        b1, s1, b2, s2, R, snp=snp, sdY1=out.sdY[0], sdY2=out.sdY[1], n1=1200, n2=900, n_ref=489
    )
    assert out.pp4_max == expected.pp4_max and out.leads1 == expected.leads1
    assert out.blocks.equals(expected.blocks)


def test_block_requires_shared_order_and_ld(datasets):
    d1, d2 = datasets
    R = np.eye(4)
    with pytest.raises(ValueError, match="SNP order"):
        coloc.block(d1, dict(d2, snp=d2["snp"][::-1]), LD=R)
    with pytest.raises(ValueError, match="one common LD"):
        coloc.block(dict(d1, LD=R), dict(d2, LD=ar1_ld(4, 0.2)))
    with pytest.raises(ValueError, match="signed LD"):
        coloc.block(d1, d2)
    with pytest.raises(ValueError, match="beta and varbeta"):
        coloc.block({k: v for k, v in d1.items() if k != "beta"}, d2, LD=R)
    result = coloc.block(dataset1=dict(d1, LD=R), dataset2=d2)
    assert result.fallback == "no_lead"
