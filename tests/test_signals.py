"""Compare both multi-signal methods to frozen R coloc 5.2.3 calculations."""

import json
from pathlib import Path

import colocx as coloc
import numpy as np
import pandas as pd
import pytest
from colocx.result import HYPOTHESES

REFERENCE = json.loads((Path(__file__).parent / "data" / "signals_reference.json").read_text())
CASES = {c["name"]: c for c in REFERENCE["cases"]}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("method", ["mask", "cond"])
@pytest.mark.filterwarnings("ignore:estimating sdY")
def test_r_signals(name, method):
    case = CASES[name]
    ref = case["expected"][method]
    result = coloc.signals(case["dataset1"], case["dataset2"], method=method)
    assert result.method == "coloc.signals" and result.status == "ok"
    assert result.priors == ref["priors"]
    assert result.metadata["fallback"] == [f["snp"] is None for f in ref["finemap"]]
    keys = ["hit1", "hit2"]
    expected = pd.DataFrame(ref["summary"]).set_index(keys).sort_index()
    actual = result.summary.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(
        actual[expected.columns], expected, check_dtype=False, rtol=1e-11, atol=1e-13
    )
    np.testing.assert_allclose(actual[HYPOTHESES].sum(axis=1), 1, atol=1e-13)
    # R includes extra residual-only columns after conditioning on all hits.
    # Compare each reported pair by its hit IDs and original R grid position.
    values = pd.DataFrame(ref["results"]).set_index("snp").loc[result.results.snp]
    hits = [list(dict.fromkeys(result.summary[k])) for k in keys]
    stride = len(hits[0]) + int(method == "cond" and len(hits[0]) > 1)
    for (hit1, hit2), row in actual.iterrows():
        k = 1 + hits[0].index(hit1) + stride * hits[1].index(hit2)
        suffix = "" if "SNP.PP.H4" in values else f".row{k}"
        np.testing.assert_allclose(
            result.results[row.snp_pp_column],
            values["SNP.PP.H4" + suffix],
            atol=1e-13,
            rtol=1e-11,
        )
        for trait in (1, 2):
            z = f"z.df{trait}"
            np.testing.assert_allclose(
                result.results[z + row.snp_pp_column.removeprefix("SNP.PP.H4")],
                values[z + suffix],
                atol=1e-12,
                rtol=1e-11,
            )


@pytest.mark.parametrize("method", ["mask", "cond"])
def test_independent_ld_and_snp_order(method):
    c = CASES["shared_secondary"]
    d1, d2 = c["dataset1"], c["dataset2"]
    rev = {k: v[::-1] if isinstance(v, list) else v for k, v in d2.items()}
    rev["LD"] = np.array(d2["LD"])[::-1, ::-1]
    base = coloc.signals(d1, d2, method=method)
    permuted = coloc.signals(d1, rev, method=method)
    pd.testing.assert_frame_equal(permuted.summary, base.summary)
    pd.testing.assert_frame_equal(permuted.results, base.results)
    with pytest.raises(ValueError, match="identical SNP order"):
        coloc.signals(d1, rev, LD=d1["LD"], method=method)
    other = dict(d2, snp=["other_" + s for s in d2["snp"]])
    empty = coloc.signals(d1, other, method=method)
    assert empty.status == "no_overlap" and empty.summary.empty


def test_allbutone_and_priors():
    c = CASES["shared_secondary"]
    d1, d2 = c["dataset1"], c["dataset2"]
    iterative = coloc.signals(d1, d2, method="cond")
    allbutone = coloc.signals(d1, d2, method="cond", mode="allbutone")
    np.testing.assert_allclose(
        iterative.summary.iloc[-1][HYPOTHESES].to_numpy(float),
        allbutone.summary.iloc[-1][HYPOTHESES].to_numpy(float),
    )
    assert allbutone.results.loc[allbutone.results.snp == "rs11", "z.df1.row1"].item() == 0
    changed = coloc.signals(d1, d2, method="cond", p1=2e-4, maxhits=1)
    assert len(changed.summary) == 1
    base, new = iterative.summary.iloc[0], changed.summary.iloc[0]
    for h in [1, 3]:
        assert new[HYPOTHESES[h]] / new[HYPOTHESES[0]] == pytest.approx(
            2 * base[HYPOTHESES[h]] / base[HYPOTHESES[0]]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(method="other"),
        dict(method="mask", mode="allbutone"),
        dict(pthr=0),
        dict(r2thr=1),
        dict(maxhits=True),
        dict(maxhits=0),
        dict(p12=-1),
    ],
)
def test_invalid_options(kwargs):
    c = CASES["asymmetric"]
    with pytest.raises(ValueError):
        coloc.signals(c["dataset1"], c["dataset2"], **kwargs)


def test_data_requirements_and_ld_labels():
    c = CASES["asymmetric"]
    d1, d2 = dict(c["dataset1"]), c["dataset2"]
    LD = d1.pop("LD")
    with pytest.raises(ValueError, match="requires LD"):
        coloc.signals(d1, d2)
    del d1["MAF"]
    with pytest.raises(ValueError, match="MAF"):
        coloc.signals(d1, d2, LD=LD, method="cond")
    bad = pd.DataFrame(LD, index=d1["snp"], columns=d1["snp"][::-1])
    with pytest.raises(ValueError, match="labels"):
        coloc.signals(d1, d2, LD=bad)
