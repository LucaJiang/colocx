import numpy as np
import pandas as pd
import pytest
from colocx._datasets import check_alignment, check_dataset, findends, subset_dataset
from colocx._validation import LD_TILE, correlation


def dataset():
    return dict(
        snp=["a", "b", "c"],
        type="quant",
        sdY=1,
        beta=[6.0, 5.0, -2.0],
        varbeta=[1.0, 1.0, 1.0],
        position=[10, 20, 30],
        LD=np.array([[1, 0.8, -0.4], [0.8, 1, -0.1], [-0.4, -0.1, 1]]),
    )


def test_check_dataset_paths():
    assert check_dataset(dataset()) is None
    assert (
        check_dataset(dict(snp=["a"], type="cc", pvalues=[1e-10], MAF=[0.2], N=100, s=0.4)) is None
    )
    with pytest.warns(UserWarning, match="minimum p value"):
        check_dataset(dict(snp=["a"], type="quant", beta=[0], varbeta=[1], sdY=1))


@pytest.mark.parametrize(
    "change,match",
    [
        ({"snp": ["a", "a", "c"]}, "unique"),
        ({"varbeta": [1, 0, 1]}, "positive"),
        ({"MAF": [0.1, 0.2]}, "length"),
        ({"pvalues": [1, 2, 0.5]}, "pvalues"),
        ({"N": -1}, "positive"),
        ({"beta": [np.nan, 2, 3]}, "finite"),
    ],
)
def test_invalid(change, match):
    d = dataset()
    d.update(change)
    with pytest.raises(ValueError, match=match):
        check_dataset(d)


@pytest.mark.parametrize(
    "i,j,value",
    [(5, 2 * LD_TILE + 30, 0.3), (2 * LD_TILE + 30, 5, 0.3), (LD_TILE, LD_TILE - 1, 0.3),
     (550, 560, np.nan), (599, 0, np.inf), (3, 400, 1.2), (7, 7, 0.5)],
)
def test_full_ld_check_covers_every_tile(i, j, value):
    idx = np.arange(600)
    R = 0.95 ** np.abs(idx[:, None] - idx[None, :])
    assert correlation(R, 600) is not None
    R[i, j] = value
    with pytest.raises(ValueError, match="correlation matrix"):
        correlation(R, 600)


def test_ld_labels_rejected():
    d = dataset()
    d["LD"] = pd.DataFrame(d["LD"], index=["b", "a", "c"], columns=["b", "a", "c"])
    with pytest.raises(ValueError, match="labels"):
        check_dataset(d)


def test_alignment_honors_threshold_and_plots():
    import matplotlib.pyplot as plt

    d = dataset()
    d["beta"] = [6, -5, -2]
    fig, ax = plt.subplots()
    assert check_alignment(d, thr=0.5, ax=ax) == pytest.approx(3 / 5)
    assert check_alignment(d, thr=0.9, do_plot=False) == 1
    assert ax.patches and ax.lines
    plt.close(fig)


def test_subset_is_copy_preserves_labels_and_scalars():
    d = dataset()
    d["LD"] = pd.DataFrame(d["LD"], index=d["snp"], columns=d["snp"])
    d["N"] = 100
    out = subset_dataset(d, [2, 0])
    assert list(out["snp"]) == ["c", "a"]
    assert out["N"] == 100
    assert list(out["LD"].index) == ["c", "a"]
    np.testing.assert_array_equal(out["LD"], [[1, -0.4], [-0.4, 1]])
    out["beta"][0] = 99
    assert d["beta"][2] == -2
    assert len(subset_dataset(d, [])["snp"]) == 0
    assert list(subset_dataset(d, [False, True, False])["snp"]) == ["b"]
    for bad in ([3], [-1], [1, 1], [1.5], [True]):
        with pytest.raises(ValueError):
            subset_dataset(d, bad)


def test_findends_unsorted_signed_ld_and_no_extension():
    d = dict(
        position=[30, 10, 20, 40],
        z=[1, 1, 6, 1],
        snp=["c", "a", "b", "d"],
        LD=np.array([[1, 0, 0.6, 0], [0, 1, -0.8, 0], [0.6, -0.8, 1, 0], [0, 0, 0, 1]]),
    )
    np.testing.assert_array_equal(findends(d), [True, True, True, False])
    np.testing.assert_array_equal(findends(d, maxr2=0), [False, False, True, False])
    with pytest.raises(ValueError, match="no absolute"):
        findends(d, maxz=10)
