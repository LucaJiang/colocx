"""Optional parity with pycoloc 0.2.2 (skipped unless that version is installed)."""

import warnings

import colocx as coloc
import numpy as np
import pytest
from colocx.result import HYPOTHESES

reference = pytest.importorskip("pycoloc")
if getattr(reference, "__version__", None) != "0.2.2":
    pytest.skip("parity checks require pycoloc 0.2.2", allow_module_level=True)
pytestmark = pytest.mark.reference


@pytest.mark.parametrize("types", [("quant", "quant"), ("cc", "quant")])
@pytest.mark.parametrize("m", [1, 2, 37, 2000])
def test_abf_matches_pycoloc(types, m):
    rng = np.random.default_rng(m)
    snp = np.array([f"rs{i}" for i in range(m)])
    se1, se2 = rng.uniform(0.02, 0.1, m), rng.uniform(0.02, 0.1, m)
    z1, z2 = rng.normal(0, 2, m), rng.normal(0, 2, m)
    z1[m // 2] += 8
    z2[m // 2] += 6
    d1 = dict(snp=snp, beta=z1 * se1, varbeta=se1**2, type=types[0], sdY=1.3)
    d2 = dict(snp=snp, beta=z2 * se2, varbeta=se2**2, type=types[1], sdY=0.8)
    ref = reference.coloc_abf(d1, d2)
    got = coloc.abf(d1, d2)
    for h in HYPOTHESES:
        assert got.summary[h].item() == pytest.approx(float(ref.summary[h].iloc[0]), abs=1e-12)
    np.testing.assert_allclose(got.results["SNP.PP.H4"], ref.results["SNP.PP.H4"], atol=1e-12)


def test_sdY_matches_pycoloc_estimator():
    from pycoloc.abf import process_dataset

    rng = np.random.default_rng(7)
    m = 500
    maf = rng.uniform(0.05, 0.5, m)
    V = 1 / (2 * 1000 * maf * (1 - maf)) * rng.uniform(0.9, 1.1, m)
    d = dict(snp=[f"s{i}" for i in range(m)], beta=np.zeros(m), varbeta=V, MAF=maf, N=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _, meta = process_dataset(dict(d, type="quant"))
    assert coloc.sdY_est(V, maf, 1000) == pytest.approx(meta["sdY"], rel=1e-14)
