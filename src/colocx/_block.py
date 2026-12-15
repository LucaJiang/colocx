"""Dataset interface to the aligned-array coloc.block implementation."""

from collections.abc import Mapping

import numpy as np

from . import _validation as val
from ._single import process_dataset
from .core import BlockColocResult, block_coloc


def block(*args, **kwargs) -> BlockColocResult:
    """Compare lead-defined LD blocks of two aligned traits.

    Use ``block(dataset1, dataset2, LD=R, **options)`` with the same beta/varbeta
    mappings as ``abf``. Supply signed LD once or in the datasets. Both traits
    and the two LD axes must have identical, harmonized SNP order. Each trait
    can have its own MAF and N for estimating sdY.

    Alternatively, ``block(beta1, se1, beta2, se2, R, **options)`` accepts
    aligned arrays. See ``block_coloc`` for selection thresholds, ``n_ref``,
    priors and the other block options. The maximum PP4 is a screening score.
    """
    if "dataset1" in kwargs or "dataset2" in kwargs or (args and isinstance(args[0], Mapping)):
        return _block_datasets(*args, **kwargs)
    return block_coloc(*args, **kwargs)


def _block_datasets(dataset1, dataset2, LD=None, *, MAF=None, **options):
    d1, d2 = val.datasets(dataset1, dataset2, MAF)
    snp = d1["snp"]
    if not np.array_equal(snp, d2["snp"]):
        raise ValueError("coloc.block requires identical SNP order in both datasets and LD")
    if "position" in d1 and "position" in d2 and not np.array_equal(d1["position"], d2["position"]):
        raise ValueError("shared SNPs have conflicting positions")
    for d in (d1, d2):
        if not {"beta", "varbeta"} <= d.keys():
            raise ValueError("coloc.block requires signed beta and varbeta for both traits")
        matrix = d.get("LD")
        if matrix is not None and matrix is not LD:
            if LD is None:
                LD = matrix
            else:
                other = val.correlation(matrix, len(snp), snp)
                if not np.array_equal(LD, other):
                    raise ValueError("coloc.block requires one common LD matrix")
    if LD is None:
        raise ValueError("coloc.block requires signed LD")
    df1, meta1 = process_dataset(d1)
    df2, meta2 = process_dataset(d2)
    return block_coloc(
        d1["beta"],
        np.sqrt(df1.V.to_numpy()),
        d2["beta"],
        np.sqrt(df2.V.to_numpy()),
        LD,
        snp=snp,
        type1=d1["type"],
        type2=d2["type"],
        sdY1=meta1["sdY"],
        sdY2=meta2["sdY"],
        n1=d1.get("N"),
        n2=d2.get("N"),
        **options,
    )
