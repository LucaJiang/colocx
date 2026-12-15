import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from colocx.plotting import plot, plot_coloc, plot_dataset, plot_datasets
from colocx.result import HYPOTHESES, ColocResult


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def dataset():
    return dict(
        snp=["a", "b", "c"],
        position=[100, 200, 300],
        chromosome="1",
        beta=[0.1, 0.2, 4.0],
        varbeta=[0.01] * 3,
    )


def result(signals=False):
    frame = pd.DataFrame(
        dict(
            snp=["a", "b", "c"],
            position=[100, 200, 300],
            **{"z.df1": [1, 2, 40], "z.df2": [2, 1, 30], "SNP.PP.H4": [0.1, 0.2, 0.7]},
        )
    )
    summary = pd.DataFrame([dict(nsnps=3, **dict(zip(HYPOTHESES, [0.01, 0.01, 0.01, 0.07, 0.9])))])
    if signals:
        frame = frame.rename(columns={k: k + ".row1" for k in ["z.df1", "z.df2", "SNP.PP.H4"]})
        summary["snp_pp_column"] = "SNP.PP.H4.row1"
    return ColocResult(
        summary,
        frame,
        dict(p1=1e-4, p2=1e-4, p12=1e-5),
        "coloc.signals" if signals else "coloc.abf",
    )


def test_dataset_extreme_z_groups_and_alternative():
    fig, ax = plot_dataset(dataset(), highlight_list={"group": ["c"]})
    assert np.isfinite(ax.collections[0].get_offsets()).all()
    assert ax.collections[0].get_offsets()[-1, 1] > 300
    assert ax.get_legend().get_texts()[0].get_text() == "group"
    _, ax = plot_dataset(
        dataset(), alty=[1, 2, 3], ylab="Score", susie_obj={"sets": {"cs": {"CS1": [0, 2]}}}
    )
    assert len(ax.collections[1].get_offsets()) == 2
    assert ax.get_ylabel() == "Score"


def test_highlights_follow_fit_ids_after_reordering():
    fit = {"variant_ids": ["c", "a", "b"], "sets": {"cs": [[0]]}}
    _, ax = plot_dataset(dataset(), susie_obj=fit)
    assert ax.collections[1].get_offsets()[0, 0] == 300


def test_datasets_common_snps():
    d2 = dataset()
    d2["snp"] = ["a", "b", "d"]
    _, axes = plot_datasets(dataset(), d2)
    assert all(len(ax.collections[1].get_offsets()) == 2 for ax in axes)
    assert axes[0].get_xlim() == axes[1].get_xlim()


@pytest.mark.parametrize("signals", [False, True])
def test_result_tracks(signals):
    _, axes = plot(result(signals), row=0)
    assert axes.shape == (2, 1)
    np.testing.assert_allclose(axes[0, 0].collections[1].get_array(), [0.1, 0.2, 0.7])
    with pytest.raises(ValueError, match="zero-based"):
        plot(result(signals), row=-1)


def test_susie_posterior_and_empty():
    r = result()
    r.results = r.results.drop(columns=["z.df1", "z.df2"])
    _, axes = plot(r)
    assert axes.shape == (1, 1)
    r.summary = r.summary.iloc[:0]
    _, ax = plot(r)
    assert "No comparable" in ax.texts[0].get_text()


def test_regional_coordinate_validation():
    fig, axes = plot_coloc(result(), dataset(), dataset())
    assert len(axes) == 2
    assert fig.coloc_metadata["shared_candidate"] == "c"
    d2 = dataset()
    d2["position"] = [100, 200, 301]
    with pytest.raises(ValueError, match="conflicting"):
        plot_coloc(result(), dataset(), d2)


def test_block_views():
    from types import SimpleNamespace

    summary = pd.DataFrame(
        [
            dict(
                nsnps=3,
                lead1_snp="a",
                lead2_snp="b",
                **dict(zip(HYPOTHESES, [0.01, 0.01, 0.01, 0.07, 0.9])),
            )
        ]
    )
    r = SimpleNamespace(
        summary=summary,
        method="coloc.block",
        fallback="none",
        priors=dict(p1=1e-4, p2=1e-4, p12=1e-5),
        nsnps=3,
    )
    _, ax = plot(r)
    assert ax.patches[0].get_height() == 0.9
    fig, _ = plot_coloc(r, dataset(), dataset())
    assert fig.coloc_metadata["shared_candidate"] is None
    assert fig.coloc_metadata["leads"] == ["a", "b"]


def test_extended_ld_genes_and_id_alignment():
    from colocx.plotting import plot_extended_datasets

    d1 = dataset()
    d1["LD"] = np.eye(3)
    d2 = dataset()
    for key in ("snp", "position", "beta", "varbeta"):
        d2[key] = np.asarray(d2[key])[[2, 0, 1]]
    d2["LD"] = np.eye(3)
    genes = pd.DataFrame(dict(start=[120], end=[240], gene=["GENE"], strand=["-"]))
    fig, axes = plot_extended_datasets(d1, d2, result(), show_ld=True, genes=genes)
    assert set(axes) == {"trait1", "trait2", "genes", "comparison", "summary"}
    assert fig.coloc_extended_metadata["pearson"] == pytest.approx(1)
    assert fig.coloc_extended_metadata["shared_snps"] == ["a", "b", "c"]
    np.testing.assert_allclose(axes["trait1"].collections[0].get_array(), [0, 0, 1])
    assert "GENE" in axes["genes"].texts[0].get_text()
    assert len(axes["summary"].tables) == 1


def test_extended_unsigned_and_ld_validation():
    from colocx.plotting import plot_extended_datasets

    d1, d2 = dataset(), dataset()
    for d in (d1, d2):
        del d["beta"], d["varbeta"]
        d["pvalues"] = [0.5, 0.2, 0.01]
        d["r2"] = [0.1, 0.3, 1]
    fig, axes = plot_extended_datasets(d1, d2, result(), ld_label="r2", show_ld=True)
    assert "unsigned" in axes["comparison"].get_xlabel()
    assert fig.coloc_extended_metadata["pearson"] == pytest.approx(1)
    with pytest.raises(ValueError, match="show_ld"):
        plot_extended_datasets(d1, d2, result(), show_ld=True)
    r = result()
    r.summary = pd.concat([r.summary] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="one comparison"):
        plot_extended_datasets(d1, d2, r)
    fig, _ = plot_extended_datasets(d1, d2, r, row=1)
    assert fig.coloc_extended_metadata["row"] == 1
