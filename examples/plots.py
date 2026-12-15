"""Render the documentation figures from deterministic synthetic data.

Run: python examples/plots.py --out figures
"""

import argparse
from pathlib import Path

import colocx as coloc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def synthetic_traits():
    rng = np.random.default_rng(1841)
    i = np.arange(240)
    ld = 0.94 ** np.abs(i[:, None] - i)
    noise1, noise2 = rng.standard_normal((2, len(i)))
    z1 = 6.7 * ld[:, 90] + 0.48 * noise1 + 3.5 * ld[:, 175]
    z2 = 5.8 * ld[:, 90] + 0.48 * noise2
    common = dict(
        snp=[f"v{k}" for k in i],
        chromosome="1",
        position=12_000_000 + 1000 * i,
        type="quant",
        sdY=1.0,
        varbeta=np.full(len(i), 0.04**2),
        LD=ld,
    )
    return dict(common, beta=0.04 * z1), dict(common, beta=0.04 * z2)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    d1, d2 = synthetic_traits()
    fit = coloc.abf(d1, d2)
    genes = pd.DataFrame(
        {
            "gene": ["Gene A", "Gene B", "Gene C"],
            "start": [12_012_000, 12_072_000, 12_145_000],
            "end": [12_060_000, 12_129_000, 12_223_000],
            "strand": ["+", "-", "+"],
        }
    )
    region, _ = coloc.plot_extended_datasets(
        d1,
        d2,
        fit,
        first_trait="Expression",
        second_trait="Trait",
        show_ld=True,
        genes=genes,
    )
    scan = coloc.sensitivity(fit, "H4 > 0.8 & H4/H3 > 3")
    for name, fig in [("region", region), ("sensitivity", scan.figure)]:
        fig.savefig(out / f"{name}.png", dpi=135, bbox_inches="tight")
        plt.close(fig)
    print(scan.loc[scan["pass"], "p12"].agg(["min", "max"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    main(parser.parse_args().out)
