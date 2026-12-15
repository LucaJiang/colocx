"""R coloc 6.0.3 fine-mapping values and 5.2.3 signal-selection fixtures."""

import json
from pathlib import Path

import colocx as coloc
import numpy as np
import pandas as pd
import pytest
from colocx.result import HYPOTHESES

CASES = json.loads((Path(__file__).parent / "data" / "signals_reference.json").read_text())["cases"]


def test_finemap_abf_r603(datasets):
    d, _ = datasets
    stats = coloc.process_dataset(d, suffix="a")
    assert stats.attrs["branch"] == "beta/varbeta"
    result = coloc.finemap.abf(d)
    np.testing.assert_allclose(stats["lABF.a"], result.lABF.iloc[:-1])
    # R coloc 6.0.3 finemap.abf on the beta/varbeta, type, snp, s, N and MAF fields of d.
    np.testing.assert_allclose(
        result["SNP.PP"],
        [
            6.804124390081222e-05,
            2.519712063989485e-03,
            1.238015569684087e-04,
            1.012209242380595e-04,
            9.971872242109032e-01,
        ],
        rtol=1e-12,
    )
    assert coloc.credible_sets(result).snp.tolist() == ["null"]
    assert coloc.credible_sets(result, 0.998).snp.tolist() == ["null", "b"]
    assert len(coloc.credible_sets(result, 1)) == 5
    with pytest.raises(ValueError):
        coloc.credible_sets(stats)


def test_prior_weights_and_null(datasets):
    d = datasets[0]
    result = coloc.finemap_abf(d, prior_weights=dict(d=0, a=1, c=3, b=0))
    np.testing.assert_allclose(result.prior, [1e-4, 0, 3e-4, 0, 0.9996])
    assert result["SNP.PP"][1] == 0
    with pytest.warns(UserWarning, match="nsnps"):
        out = coloc.finemap_abf(d, p1=0.5)
    np.testing.assert_allclose(out.prior, 0.2)
    assert out.is_null.tolist() == [False] * 4 + [True]


def test_finemap_bf_explicit_null_and_named_inputs():
    bf = pd.DataFrame([[1000, 999, 2], [-np.inf, 3, 6]], columns=["a", "b", "null"])
    out = coloc.finemap.bf(bf, null_index=2)
    assert out.summary.hit.tolist() == ["a", "b"]
    np.testing.assert_allclose(out.results["SNP.PP.row1"], [0.7310585786300049, 0.2689414213699951])
    np.testing.assert_allclose(out.results["SNP.PP.row2"], [0, 1])
    a, b = {"a": 1, "b": 2}, pd.Series({"b": 3, "a": 0})
    expected = coloc.bf_bf([1, 2], [0, 3], snps1=["a", "b"], snps2=["a", "b"])
    pd.testing.assert_frame_equal(coloc.bf_bf(a, b).summary, expected.summary)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
@pytest.mark.parametrize("method", ["cond", "mask"])
@pytest.mark.filterwarnings("ignore:estimating sdY")
def test_selected_hits_before_coloc_fallback(case, method):
    for i, ref in enumerate(case["expected"][method]["finemap"], 1):
        hits = coloc.finemap_signals(case[f"dataset{i}"], method=method)
        if ref["snp"] is None:
            assert hits.empty
        else:
            np.testing.assert_array_equal(hits.index, np.atleast_1d(ref["snp"]))
            np.testing.assert_allclose(hits, np.atleast_1d(ref["z"]), rtol=1e-11)


def test_r603_sequential_posterior():
    d = next(case for case in CASES if case["name"] == "mask_boundary")["dataset1"]
    assert coloc.finemap.signals(d).index.tolist() == ["rs03"]
    result = coloc.finemap_signals(d, method="cond", return_pp=True).set_index("snp")
    assert result.attrs["conditioned"] == [(), ("rs03",), ("rs03", "rs11")]
    # R coloc 6.0.3 finemap.signals(D, method="cond", return.pp=TRUE), selected rows.
    np.testing.assert_allclose(
        result.filter(like="SNP.PP").loc[["rs11", "null"]],
        [
            [1.956795343255481e-4, 0.9936269130183181, 8.84231213768141e-6],
            [1.400516563955037e-6, 0.006371980548008033, 0.9998666057075771],
        ],
        rtol=1e-11,
    )


def test_annotate_susie_and_pair_one_fit(fits):
    f, g = fits
    ids = f.pop("variant_ids")
    ld = np.eye(4)
    ld[1, 2] = ld[2, 1] = -0.6
    annotated = coloc.annotate_susie(f, ids, ld)
    assert "variant_ids" not in f
    assert annotated["credible_sets"] == {0: ["b"], 2: ["c"]}
    assert annotated["sld"].loc[2, 0] == pytest.approx(0.36)
    observed = coloc.susie_bf(annotated, pd.DataFrame(g["lbf_variable"], columns=ids))
    expected = coloc.susie(annotated, g)
    pd.testing.assert_frame_equal(observed.summary, expected.summary)
    assert observed.method == "coloc.susie_bf"
    assert observed.metadata["credible_sets2"] == {}


def test_runsusie_raw_and_precomputed():
    pytest.importorskip("prusie")
    d = dict(snp=list("abcde"), z=[10, 0, 0, 9, 0], LD=np.eye(5), N=500)
    fit = coloc.runsusie(d, L=2)
    assert fit["converged"]
    assert sorted(fit["credible_sets"].values()) == [["a"], ["d"]]
    raw = coloc.susie(d, fit, susie_args={"L": 2})
    expected = coloc.susie(fit, fit)
    np.testing.assert_allclose(raw.summary[HYPOTHESES], expected.summary[HYPOTHESES])
    assert raw.summary["PP.H4.abf"].max() > 0.99
