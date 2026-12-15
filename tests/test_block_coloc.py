"""coloc.block on small synthetic loci, archived outputs and input validation."""

import json
from pathlib import Path

import colocx as coloc
import numpy as np
import pandas as pd
import pytest
from colocx._block import _conditional_z
from colocx.result import HYPOTHESES


def ar1_ld(m, rho=0.9):
    idx = np.arange(m)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def two_blocks(m=40):
    R = np.zeros((2 * m, 2 * m))
    R[:m, :m] = R[m:, m:] = ar1_ld(m)
    return R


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
    snp = [f"snp{i}" for i in range(60)]
    d1, d2 = (dict(snp=snp, beta=b, varbeta=s**2, sdY=1.0, type="quant") for b in (b1, b2))
    ref = coloc.abf(d1, d2).summary
    assert res.fallback == "no_lead" and res.blocks is None
    for h in HYPOTHESES:
        assert res.full[h] == pytest.approx(ref[h].item(), abs=1e-12)
    assert res.pp4_max == res.full["PP.H4.abf"]
    assert res.summary[HYPOTHESES].iloc[0].tolist() == list(res.full.values())


def test_two_blocks_one_shared_signal():
    # Trait 1 has signals in both LD blocks, trait 2 shares only the first.
    # coloc.abf compares the two strongest signals; coloc.block finds the shared one.
    R = two_blocks()
    b1, s1, b2, s2 = simulate(R, causal1=[10, 60], causal2=[10], seed=3)
    b1[60] *= 1.5
    res = run(R, b1, s1, b2, s2)
    assert res.fallback == "none"
    assert sorted(res.leads1) == [10, 60] and res.leads2 == [10]
    assert res.full["PP.H4.abf"] < 1e-3
    assert res.pp4_max > 0.8
    assert res.blocks.set_index("lead1").loc[10, "PP.H4.abf"] == res.pp4_max


def test_independent_signals_low_pp4():
    R = two_blocks()
    b1, s1, b2, s2 = simulate(R, causal1=[10], causal2=[60], seed=7)
    res = run(R, b1, s1, b2, s2)
    assert res.fallback == "no_overlap"
    assert res.pp4_max < 0.05


def test_trait_swap_symmetry():
    R = ar1_ld(80, 0.85)
    b1, s1, b2, s2 = simulate(R, causal1=[15, 55], causal2=[15, 70], seed=5)
    a = run(R, b1, s1, b2, s2)
    b = run(R, b2, s2, b1, s1)
    assert a.pp4_max == pytest.approx(b.pp4_max, abs=1e-10)
    assert (a.leads1, a.leads2) == (b.leads2, b.leads1)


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


def test_case_control_trait():
    R = ar1_ld(50)
    b1, s1, b2, s2 = simulate(R, causal1=[20], causal2=[20], seed=9)
    res = coloc.block(b1, s1, b2, s2, R, type1="cc", sdY2=1.0)
    assert res.pp4_max > 0.8
    assert res.sdY == (None, 1.0)


def test_n_ref_inflates_only_conditional_variances():
    R = ar1_ld(80, 0.85)
    target, cond = np.arange(10, 30), [55, 70]
    z = simulate(R, [15, 55], [70], effect=12.0, seed=11)[0] / 0.05
    zc0, v0, ve0 = _conditional_z(z, R, target, cond)
    zc, v, ve = _conditional_z(z, R, target, cond, noise_var=0.01)
    np.testing.assert_array_equal(v, v0)
    np.testing.assert_array_equal(ve0, v0)
    assert np.all(ve > v)
    # The residual u = z_cond * sqrt(v_eff) is unchanged; only its variance grows.
    np.testing.assert_allclose(zc * np.sqrt(ve), zc0 * np.sqrt(ve0), rtol=1e-12)
    assert _conditional_z(z, R, target, [], noise_var=0.01)[2].tolist() == [1.0] * 20


def test_n_ref_changes_only_conditioned_blocks():
    R = ar1_ld(80, 0.85)
    sizes = dict(n1=1000, n2=1000)
    b1, s1, b2, s2 = simulate(R, [15, 55], [15, 70], effect=12.0, seed=11)
    base = run(R, b1, s1, b2, s2)
    small = run(R, b1, s1, b2, s2, n_ref=100, **sizes)
    huge = run(R, b1, s1, b2, s2, n_ref=1e12, n1=1e12, n2=1e12)
    assert small.leads1 == base.leads1 and small.leads2 == base.leads2
    assert (base.blocks[["n_cond1", "n_cond2"]] > 0).all().all()
    assert small.pp3_at_max > 100 * base.pp3_at_max
    assert huge.pp4_max == pytest.approx(base.pp4_max, abs=1e-6)
    # With one lead per trait nothing is conditioned, so n_ref has no effect.
    b1, s1, b2, s2 = simulate(R, [15], [15], seed=3)
    one = run(R, b1, s1, b2, s2)
    assert one.leads1 == one.leads2 == [15]
    pd.testing.assert_frame_equal(run(R, b1, s1, b2, s2, n_ref=100, **sizes).blocks, one.blocks)


def test_no_overlap_fallback_unchanged_by_nref():
    R = np.eye(20)
    s = np.full(20, 0.05)
    b1, b2 = np.zeros(20), np.zeros(20)
    b1[3] = b2[16] = 0.5
    a = run(R, b1, s, b2, s)
    b = run(R, b1, s, b2, s, n1=20000, n2=670, n_ref=489)
    assert a.fallback == b.fallback == "no_overlap"
    assert a.blocks is None and b.blocks is None
    assert a.pp4_max == b.pp4_max == a.full["PP.H4.abf"]


def test_p_lead_next_none_reuses_p_lead():
    R = ar1_ld(80, 0.85)
    b1, s1, b2, s2 = simulate(R, [15, 55], [15, 70], effect=5.2, seed=2)
    a = run(R, b1, s1, b2, s2, p_lead_next=None)
    b = run(R, b1, s1, b2, s2, p_lead_next=1e-6)
    assert a.leads1 == b.leads1 and a.leads2 == b.leads2
    assert a.pp4_max == b.pp4_max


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


def test_only_lead_columns_of_ld_are_used_and_checked():
    R = two_blocks()
    b1, s1, b2, s2 = simulate(R, causal1=[10, 60], causal2=[10], seed=3)
    expected = run(R, b1, s1, b2, s2)
    unused = R.copy()
    unused[30, 35] = np.nan  # never read: neither SNP is a lead
    pd.testing.assert_frame_equal(run(unused, b1, s1, b2, s2).blocks, expected.blocks)
    for i, j, value in [(10, 3, 0.2), (60, 75, np.nan), (12, 10, 1.5)]:
        bad = R.copy()
        bad[i, j] = value
        with pytest.raises(ValueError, match="symmetric"):
            run(bad, b1, s1, b2, s2)


def test_archived_outputs():
    records = json.loads((Path(__file__).parent / "data" / "regression.json").read_text())
    for record in records["cases"]:
        r = coloc.block(**record["inputs"])
        for name in ("pp4_max", "pp3_at_max", "pp4_any"):
            assert getattr(r, name) == pytest.approx(record["expected"][name], abs=1e-12)
        assert r.fallback == record["expected"]["fallback"]
        assert r.leads1 == record["expected"]["leads1"]
        assert r.leads2 == record["expected"]["leads2"]


@pytest.mark.parametrize(
    "change",
    [
        dict(se1=[0.0, 0.1]),
        dict(se1=[1e-200, 0.1]),
        dict(beta1=[1e300, 0.0], se1=[1e-100, 0.1]),
        dict(beta1=[float("nan"), 0.0]),
        dict(beta1=[0.0, 0.0, 0.0]),
        dict(R=np.eye(3)),
        dict(R=np.full((2, 2), 0.5)),
        dict(type1="binary"),
        dict(block_mode="bogus"),
        dict(n_ref=500),
        dict(n_ref=0, n1=100, n2=100),
        dict(max_leads=2.0),
        dict(p_lead=[1e-6]),
        dict(p12=0.0),
        dict(snp=["x", "x"]),
        dict(sdY1=None),
    ],
)
@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning")
def test_invalid_inputs(change):
    args = dict(
        beta1=[0.0, 0.0],
        se1=[0.1, 0.1],
        beta2=[0.0, 0.0],
        se2=[0.1, 0.1],
        R=np.eye(2),
        sdY1=1.0,
        sdY2=1.0,
    )
    args.update(change)
    with pytest.raises(ValueError):
        coloc.block(**args)
