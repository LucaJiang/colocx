"""Independent enumerations, archived regression outputs, and input validation."""

import json
from pathlib import Path

import colocx as coloc
import numpy as np
import pytest
from colocx._abf import hypothesis_posterior
from scipy.special import logsumexp


@pytest.mark.parametrize("m", [1, 2, 37])
def test_explicit_configuration_sum(m):
    rng = np.random.default_rng(m)
    a, b = rng.normal(0, 100, (2, m))
    distinct = [a[j] + b[k] for j in range(m) for k in range(m) if j != k]
    masses = np.array(
        [
            0.0,
            np.log(1e-4) + logsumexp(a),
            np.log(1e-4) + logsumexp(b),
            np.log(1e-8) + logsumexp(distinct),
            np.log(1e-5) + logsumexp(a + b),
        ]
    )
    np.testing.assert_allclose(
        hypothesis_posterior(a, b, 1e-4, 1e-4, 1e-5),
        np.exp(masses - logsumexp(masses)),
        atol=1e-13,
    )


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
        dict(type1="binary"),
        dict(n_ref=0),
        dict(n_ref=True, n1=100, n2=100),
        dict(max_leads=True),
        dict(condition=1),
        dict(p_lead=[1e-6]),
        dict(p1=True),
        dict(p12=0.0),
        dict(snp=["x", "x"]),
    ],
)
def test_common_invalid_inputs(change):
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


def test_p_lead_next_none_matches_p_lead():
    args = dict(
        beta1=[0.5, 0.0],
        se1=[0.05, 0.05],
        beta2=[0.5, 0.0],
        se2=[0.05, 0.05],
        R=np.eye(2),
        sdY1=1.0,
        sdY2=1.0,
    )
    a = coloc.block(**args, p_lead=1e-6, p_lead_next=None)
    b = coloc.block(**args, p_lead=1e-6, p_lead_next=1e-6)
    assert a.pp4_max == pytest.approx(b.pp4_max, abs=1e-12)
    assert a.leads1 == b.leads1 and a.leads2 == b.leads2
