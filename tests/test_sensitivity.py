"""Numerical parity with the local R coloc 5.2.3 sensitivity implementation."""

import colocx as coloc
import numpy as np
import pandas as pd
import pytest
from colocx._sensitivity import sensitivity


def example():
    return dict(
        summary=dict(
            nsnps=100, **dict(zip([f"PP.H{i}.abf" for i in range(5)], [0.05, 0.1, 0.1, 0.25, 0.5]))
        ),
        priors=dict(p1=1e-4, p2=1e-4, p12=1e-5),
        results=pd.DataFrame(),
    )


def test_r_523_oracle():
    # Frozen from R coloc 5.2.3. Regenerate in R with
    # library(coloc)
    # x <- list(summary=c(nsnps=100, PP.H0.abf=.05, PP.H1.abf=.1,
    #   PP.H2.abf=.1, PP.H3.abf=.25, PP.H4.abf=.5),
    #   priors=c(p1=1e-4,p2=1e-4,p12=1e-5))
    # dput(as.matrix(sensitivity(x, "H4 > 0.3 & H4/H3 > 1",
    #   npoints=5, doplot=FALSE)))
    expected = np.array(
        [
            [
                0.0999918568729765,
                0.199779831992680,
                0.199779831992680,
                0.499449579981700,
                0.0009988991599634,
                1e-8,
            ],
            [
                0.0991001103460889,
                0.197999975748112,
                0.197999975748112,
                0.494999939370281,
                0.00989999878740561,
                1e-7,
            ],
            [
                0.0909850678965394,
                0.181802986420692,
                0.181802986420692,
                0.454507466051730,
                0.0909014932103461,
                1e-6,
            ],
            [0.05, 0.1, 0.1, 0.25, 0.5, 1e-5],
            [
                0.00900808032981484,
                0.0181833379755997,
                0.0181833379755997,
                0.0454583449389993,
                0.909166898779986,
                1e-4,
            ],
        ]
    )
    actual = coloc.sensitivity(example(), "H4 > 0.3 & H4/H3 > 1", npoints=5, doplot=False)
    np.testing.assert_allclose(actual.iloc[:, :6], expected, rtol=2e-13, atol=1e-15)
    np.testing.assert_array_equal(actual["pass"], [False, False, False, True, True])


def test_identity_and_rule_safety():
    result = sensitivity(example(), "H4 >= 0.5 & (H3 < H4 | H0 > 0.8)", npoints=5, doplot=False)
    # This grid contains the original prior exactly.
    np.testing.assert_allclose(
        result.iloc[3, :5].to_numpy(dtype=float), [0.05, 0.1, 0.1, 0.25, 0.5]
    )
    assert result.pass_initial
    assert result.figure is None
    for rule in ["__import__('os').getcwd()", "H4.__class__", "unknown > 0", "H4", ""]:
        with pytest.raises(ValueError):
            sensitivity(example(), rule, doplot=False)


def test_rows_and_unequal_prior_bounds():
    obj = example()
    obj["summary"] = pd.DataFrame(
        [obj["summary"], dict(obj["summary"], **{"PP.H3.abf": 0.5, "PP.H4.abf": 0.25})]
    )
    obj["priors"]["p2"] = 5e-5
    result = sensitivity(obj, "PP.H4.abf > 0.2", row=1, doplot=False)
    assert result.row == 1
    np.testing.assert_allclose(result.p12.iloc[[0, -1]], [5e-9, 5e-5])
    np.testing.assert_allclose(result.posterior.sum(axis=1), 1)
    for row in [-1, 2, True]:
        with pytest.raises(ValueError, match="row"):
            sensitivity(obj, "H4 > 0", row=row, doplot=False)


def test_abf_and_plots(datasets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obj = coloc.abf(*datasets)
    result = sensitivity(obj, "H4 > 0.5", npoints=9)
    assert len(result.figure.axes) == 4
    plt.close(result.figure)
    result = sensitivity(obj, "H4 > 0.5", plot_manhattans=False)
    assert len(result.figure.axes) == 2
    plt.close(result.figure)


def test_susie_rows(fits, datasets):
    obj = coloc.susie(*fits)
    result = sensitivity(obj, "H4 / (H3 + H4) > 0.8", row=1, doplot=False)
    assert len(result) == 100
    result = sensitivity(obj, "H4 > 0.1", row=1, dataset1=datasets[0], dataset2=datasets[1])
    import matplotlib.pyplot as plt

    assert len(result.figure.axes) == 4
    plt.close(result.figure)


def test_signals_fixed_row_and_single_snp(datasets):
    obj = coloc.signals(*datasets, LD=np.eye(4), pthr=1, maxhits=2)
    selected = obj.summary.iloc[1]
    scan = sensitivity(obj, "H4 > 0.1", row=1, npoints=5, doplot=False)
    np.testing.assert_allclose(
        scan.iloc[3, :5].to_numpy(dtype=float),
        selected[[f"PP.H{i}.abf" for i in range(5)]].to_numpy(dtype=float),
        rtol=1e-12,
    )
    single = example()
    single["summary"].update(nsnps=1, **{"PP.H3.abf": 0, "PP.H4.abf": 0.75})
    scan = sensitivity(single, "H4 > 0.5", doplot=False)
    assert (scan["PP.H3.abf"] == 0).all()
    np.testing.assert_allclose(scan.posterior.sum(axis=1), 1)


def test_block_default_and_datasets(datasets):
    import matplotlib.pyplot as plt

    # Independent SNPs give two one-SNP blocks and exercise H3=0.
    beta, se = np.array([0.5, 0.4, 0.0, 0.0]), np.full(4, 0.05)
    obj = coloc.block(beta, se, beta, se, np.eye(4), type1="cc", type2="cc", snp=datasets[0]["snp"])
    assert obj.fallback == "none"
    assert len(obj.summary) == 2
    for row in range(2):
        result = coloc.sensitivity(obj, "H4 > 0.8", row=row, npoints=5)
        assert len(result.figure.axes) == 2
        assert (result["PP.H3.abf"] == 0).all()
        np.testing.assert_allclose(
            result.iloc[3, :5].to_numpy(float),
            obj.summary.iloc[row][[f"PP.H{i}.abf" for i in range(5)]].to_numpy(float),
        )
        plt.close(result.figure)
    result = coloc.sensitivity(obj, "H4 > 0.8", dataset1=datasets[0], dataset2=datasets[1])
    assert len(result.figure.axes) == 4
    assert len(result.figure.axes[0].collections[0].get_offsets()) == 4
    plt.close(result.figure)
    fallback = coloc.block(np.zeros(4), se, np.zeros(4), se, np.eye(4), type1="cc", type2="cc")
    assert fallback.fallback == "no_lead"
    result = coloc.sensitivity(fallback, "H4 > 0.8", npoints=5)
    np.testing.assert_allclose(result.iloc[3, :5].to_numpy(float), list(fallback.full.values()))
    plt.close(result.figure)


def test_missing_z_scores_and_disconnected_shading(fits):
    import matplotlib.pyplot as plt

    result = coloc.sensitivity(coloc.susie(*fits), "H4 > 0.8")
    assert len(result.figure.axes) == 2
    plt.close(result.figure)
    bf = coloc.bf_bf([0.0, 4.0, 1.0], [0.0, 3.0, 1.0], snps1=["a", "b", "c"], snps2=["a", "b", "c"])
    result = coloc.sensitivity(bf, "H4 > 0.8")
    assert len(result.figure.axes) == 2
    plt.close(result.figure)
    rule = "H4 < 0.01 | H4 > 0.8"
    result = coloc.sensitivity(example(), rule, npoints=9)
    accepted = result["pass"].to_numpy()
    assert accepted[0] and accepted[-1] and not accepted[4]
    for ax in result.figure.axes:
        assert len(ax.patches) == 2
        # Neither accepted interval covers the middle failing grid point.
        xmid = result.p12.iloc[4]
        for patch in ax.patches:
            assert not patch.get_x() < xmid < patch.get_x() + patch.get_width()
    plt.close(result.figure)


def test_negative_hypothesis_prior_rejected():
    obj = example()
    obj["summary"]["nsnps"] = 7000
    with pytest.raises(ValueError, match="negative hypothesis prior"):
        coloc.sensitivity(obj, "H4 > 0.8", doplot=False)
