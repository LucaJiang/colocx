"""The vectorised block ABF equals pycoloc.coloc_abf on the same SNPs."""

import numpy as np
import pytest
from colocx.core import HYPOTHESES, abf_posteriors

reference = pytest.importorskip("pycoloc")
if getattr(reference, "__version__", None) != "0.2.2":
    pytest.skip("optional parity checks require pycoloc 0.2.2", allow_module_level=True)
coloc_abf = reference.coloc_abf


@pytest.mark.parametrize("types", [("quant", "quant"), ("cc", "quant")])
@pytest.mark.parametrize("m", [1, 2, 37, 2000])
def test_kernel_matches_coloc_abf(types, m):
    rng = np.random.default_rng(m)
    snp = np.array([f"rs{i}" for i in range(m)], dtype=object)
    se1, se2 = rng.uniform(0.02, 0.1, m), rng.uniform(0.02, 0.1, m)
    z1, z2 = rng.normal(0, 2, m), rng.normal(0, 2, m)
    z1[m // 2] += 8
    z2[m // 2] += 6
    sdY = (1.3, 0.8)
    d1 = dict(snp=snp, beta=z1 * se1, varbeta=se1**2, type=types[0])
    d2 = dict(snp=snp, beta=z2 * se2, varbeta=se2**2, type=types[1])
    sd_prior = []
    for d, s in zip((d1, d2), sdY):
        if d["type"] == "quant":
            d["sdY"] = s
            sd_prior.append(0.15 * s)
        else:
            sd_prior.append(0.2)
    ref = coloc_abf(d1, d2).summary.iloc[0]
    got = abf_posteriors(z1, se1**2, z2, se2**2, *sd_prior)
    for h in HYPOTHESES:
        assert got[h] == pytest.approx(float(ref[h]), abs=1e-12, rel=1e-10)


def test_sdY_matches_pycoloc_estimator():
    import warnings

    from colocx.core import estimate_sdY
    from pycoloc.abf import process_dataset

    rng = np.random.default_rng(7)
    m = 500
    maf = rng.uniform(0.05, 0.5, m)
    V = 1 / (2 * 1000 * maf * (1 - maf)) * rng.uniform(0.9, 1.1, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _, meta = process_dataset(
            dict(
                snp=[f"s{i}" for i in range(m)],
                beta=np.zeros(m),
                varbeta=V,
                MAF=maf,
                N=1000,
                type="quant",
            )
        )
    assert estimate_sdY(V, maf, 1000) == pytest.approx(meta["sdY"], rel=1e-14)


def test_sdY_est_export():
    import colocx as coloc

    maf = np.array([0.2, 0.3, 0.4])
    n = 1000
    sd = 2.5
    v = sd**2 / (2 * n * maf * (1 - maf))
    assert np.isclose(coloc.sdY_est(v, maf, n), sd)
