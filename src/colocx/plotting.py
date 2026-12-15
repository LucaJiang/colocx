# Adapted from Wenxin Jiang’s pycoloc 0.2.2 (GPL-3.0-or-later).
"""Editable association and colocalisation plots with lazy matplotlib imports."""

from collections.abc import Mapping

import numpy as np
from scipy.special import log_ndtr, ndtri

from . import _validation as val
from .result import HYPOTHESES, ColocResult


def _track(dataset: Mapping):
    if "snp" not in dataset or "position" not in dataset or "chromosome" not in dataset:
        raise ValueError("plot datasets require snp, position and chromosome")
    snps = val.ids(dataset["snp"])
    n = len(snps)
    pos = val.vector(dataset["position"], n, "position")
    if np.any(pos <= 0):
        raise ValueError("positions must be positive base-pair coordinates")
    chrom = np.asarray(dataset["chromosome"])
    if chrom.ndim == 0:
        chrom = np.repeat(str(chrom), n)
    if chrom.shape != (n,) or len(set(chrom.astype(str))) != 1:
        raise ValueError("one chromosome is required per regional plot")
    source = ""
    z = None
    if "beta" in dataset and "varbeta" in dataset:
        v = val.vector(dataset["varbeta"], n, "varbeta")
        if np.any(v <= 0):
            raise ValueError("varbeta must be positive")
        z = val.vector(dataset["beta"], n, "beta") / np.sqrt(v)
    elif "z" in dataset:
        z = val.vector(dataset["z"], n, "z")
    logp = None
    if "logp" in dataset:
        logp = val.vector(dataset["logp"], n, "logp")
        if np.any(logp > 0):
            raise ValueError("logp must be natural logarithm of P, at most zero")
    if "pvalues" in dataset:
        p = val.vector(dataset["pvalues"], n, "pvalues")
        if np.any((p < 0) | (p > 1)):
            raise ValueError("plot P values must lie in [0,1]")
        positive = p > 0
        y = np.empty(n)
        y[positive] = -np.log10(p[positive])
        source = "original summary P"
        zero = ~positive
        if zero.any():
            if logp is not None:
                y[zero] = -logp[zero] / np.log(10)
                source += "; P=0 recovered from logP"
            elif z is not None:
                y[zero] = -(np.log(2) + log_ndtr(-np.abs(z[zero]))) / np.log(10)
                source += "; P=0 recovered from beta/SE or Z"
            else:
                y[zero] = -np.log10(np.nextafter(0.0, 1.0))
                source += "; P=0 clipped at smallest float64 (unrecoverable)"
    elif logp is not None:
        y = -logp / np.log(10)
        source = "supplied natural logP"
    elif z is not None:
        y = -(np.log(2) + log_ndtr(-np.abs(z))) / np.log(10)
        source = "two-sided Wald P from beta/SE or Z"
    else:
        raise ValueError("plot requires original pvalues, natural logp, or beta/varbeta or z")
    if not np.isfinite(y).all():
        raise ValueError("plot -log10(P) exceeds float64 range")
    return snps, pos, str(chrom[0]), y, source


def plot_coloc(
    result: ColocResult,
    dataset1: Mapping,
    dataset2: Mapping,
    *,
    signal_pair: tuple[int, int] | None = None,
    row: int | None = None,
    trait1: str = "Trait 1",
    trait2: str = "Trait 2",
    figsize: tuple[float, float] = (10, 7),
    fontsize: float = 10,
    point_size: float = 14,
    annotate_leads: bool = True,
    highlight_cs: bool = True,
):
    """Plot two regional marginal-association tracks and exact result summaries.

    Parameters
    ----------
    result : ColocResult
        Output of any coloc interface. Empty/ineligible states show no invented
        probabilities. Multiple valid pairs require explicit signal_pair.
    dataset1, dataset2 : mapping
        snp, position (bp), chromosome (scalar or constant vector), and pvalues,
        natural logp, beta/varbeta or z. Valid original P values take precedence.
        P=0 is recovered from logp or Wald statistics if available, otherwise
        explicitly clipped for display. Inputs are never changed.
    row : int, optional
        Zero-based summary row, also applicable to block results.
    signal_pair : tuple of int, optional
        Original zero-based component IDs, not credible-set ordinals.
    trait1, trait2 : str
        Trait/gene names printed above the tracks.
    figsize : tuple of float
        Figure dimensions in inches.
    fontsize, point_size : float
        Local font size and marker area; no global matplotlib settings change.
    annotate_leads, highlight_cs : bool
        Mark actual result lead variants, the shared candidate selected from
        the main conditional SNP posterior, and selected component CS members.

    Returns
    -------
    figure, axes
        Editable matplotlib figure and two axes; never calls show().

    Raises
    ------
    ValueError
        Missing coordinates/statistics, chromosome conflicts, unknown signal
        pair, or plotted datasets missing analyzed SNPs.

    Notes
    -----
    These are marginal tracks, not conditional or residual associations. H0–H4
    come directly from a single result row and are never aggregated over pairs.
    Save with figure.savefig('region.svg') or figure.savefig('region.png').

    References
    ----------
    The statistical rows use the coloc 6.0.3 conventions documented by pycoloc.

    Examples
    --------
    >>> # fig, axes = plot_coloc(result, d1, d2, signal_pair=(0, 2))
    """
    import matplotlib.pyplot as plt

    tracks = [_track(dataset1), _track(dataset2)]
    if tracks[0][2] != tracks[1][2]:
        raise ValueError("both plot datasets must use the same chromosome")
    coordinates = [dict(zip(t[0], t[1])) for t in tracks]
    for snp in set(coordinates[0]) & set(coordinates[1]):
        if coordinates[0][snp] != coordinates[1][snp]:
            raise ValueError("shared SNPs have conflicting plot positions")
    result_table = getattr(result, "results", {})
    analyzed = set(result_table.get("snp", []))
    for track in tracks:
        if not analyzed <= set(track[0]):
            raise ValueError("plot dataset is missing analyzed SNP IDs")
    if "position" in result_table:
        for snp, position in zip(result.results.snp, result.results.position):
            if coordinates[0][snp] != position:
                raise ValueError("plot positions disagree with analyzed positions")
    selected_row = row
    row = None
    summary = result.summary
    if selected_row is not None:
        if np.ndim(selected_row) != 0:
            raise ValueError("regional tracks require one zero-based row")
        if signal_pair is not None:
            raise ValueError("supply row or signal_pair, not both")
        row = summary.iloc[_rows(summary, selected_row)[0]]
    elif signal_pair is not None:
        if "idx1" not in summary or "idx2" not in summary:
            raise ValueError("signal_pair only applies to BF/SuSiE pair results")
        selected = summary[(summary.idx1 == signal_pair[0]) & (summary.idx2 == signal_pair[1])]
        if len(selected) != 1:
            raise ValueError("signal_pair does not identify exactly one retained comparison")
        row = selected.iloc[0]
    elif len(summary) == 1:
        row = summary.iloc[0]
    elif len(summary) > 1:
        raise ValueError(
            "multiple comparisons require row or original component IDs with signal_pair"
        )
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize)
    fig.subplots_adjust(top=0.71, bottom=0.11, left=0.10, right=0.97, hspace=0.35)
    coords = np.concatenate([t[1] for t in tracks])
    region = f"chr{tracks[0][2]}:{coords.min():.0f}–{coords.max():.0f}"
    nsnps = int(row["nsnps"]) if row is not None else result.nsnps
    pair_text = ""
    if row is not None and "idx1" in row:
        pair_text = f" | components ({int(row.idx1)}, {int(row.idx2)}) [0-based]"
    title = f"{trait1} / {trait2} | {region}\n{result.method}{pair_text} | {nsnps} analysed SNPs"
    fig.text(0.5, 0.965, title, ha="center", va="top", fontsize=fontsize + 1)
    eligible = row is not None and all(np.isfinite(row[h]) for h in HYPOTHESES)
    probabilities = (
        "   ".join(f"PP.H{i} = {row[h]:.6g}" for i, h in enumerate(HYPOTHESES))
        if eligible
        else f"Status {getattr(result, 'status', 'empty')}; no comparable H0–H4 posterior"
    )
    fig.text(0.5, 0.868, probabilities, ha="center", va="top", fontsize=fontsize)
    weighted = any(w is not None for w in getattr(result, "weights", {}).values())
    prior_text = ", ".join(f"{k}={v:.6g}" for k, v in result.priors.items())
    converged = getattr(result, "metadata", {}).get("converged", [True, True])
    if not all(converged):
        prior_text += " | WARNING: fit not converged"
    fig.text(
        0.5,
        0.817,
        prior_text + f" | variant-specific priors: {'yes' if weighted else 'no'}",
        ha="center",
        va="top",
        fontsize=fontsize - 1,
    )
    shared_candidate = None
    shared_column = None if row is None else row.get("snp_pp_column", "SNP.PP.H4")
    if eligible and shared_column in result_table:
        posterior = result.results[shared_column]
        if np.isfinite(posterior).any():
            shared_candidate = str(result.results.loc[posterior.idxmax(), "snp"])
    lead_ids = []
    for k, (ax, track, name) in enumerate(zip(axes, tracks, (trait1, trait2)), start=1):
        snps, pos, chrom, y, source = track
        x = pos / 1e6
        ax.scatter(
            x,
            y,
            s=point_size,
            color=("#3568a8" if k == 1 else "#b55c32"),
            linewidths=0,
            label="Marginal association",
        )
        lead = row.get(f"hit{k}", row.get(f"lead{k}_snp")) if row is not None else None
        if lead is None and result.method == "coloc.abf" and len(result.results):
            col = f"lABF.df{k}"
            if col in result.results:
                lead = result.results.loc[result.results[col].idxmax(), "snp"]
        if highlight_cs and row is not None and f"idx{k}" in row:
            members = (
                getattr(result, "metadata", {})
                .get(f"credible_sets{k}", {})
                .get(int(row[f"idx{k}"]), [])
            )
            mask = np.isin(snps, members)
            if mask.any():
                ax.scatter(
                    x[mask],
                    y[mask],
                    s=point_size * 2,
                    facecolors="none",
                    edgecolors="#222222",
                    label="Selected CS",
                )
        if lead in set(snps):
            j = int(np.flatnonzero(snps == lead)[0])
            ax.scatter(
                [x[j]],
                [y[j]],
                marker="*",
                s=point_size * 7,
                c="#8b1b56",
                label="Component lead",
            )
            if annotate_leads:
                ax.annotate(
                    str(lead),
                    (x[j], y[j]),
                    xytext=(4, 6),
                    textcoords="offset points",
                    fontsize=fontsize - 2,
                )
            lead_ids.append(str(lead))
        if shared_candidate in set(snps):
            j = int(np.flatnonzero(snps == shared_candidate)[0])
            ax.scatter(
                [x[j]],
                [y[j]],
                marker="D",
                s=point_size * 3,
                facecolors="none",
                edgecolors="#26734d",
                label="Shared candidate | H4",
            )
        ax.set_title(
            f"{name} — marginal association\n{source}",
            loc="left",
            fontsize=fontsize - 1,
        )
        ax.set_ylabel("−log₁₀(P)", fontsize=fontsize)
        ax.tick_params(labelsize=fontsize - 1)
        ax.margins(x=0.03, y=0.20)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=fontsize - 2, loc="upper right")
    axes[-1].set_xlabel(f"Chromosome {tracks[0][2]} position (Mb)", fontsize=fontsize)
    fig.coloc_metadata = {
        "method": result.method,
        "region": region,
        "probabilities": probabilities,
        "signal_pair": None if row is None or "idx1" not in row else (int(row.idx1), int(row.idx2)),
        "leads": lead_ids,
        "shared_candidate": shared_candidate,
        "shared_posterior_column": shared_column,
        "h4_status": None if row is None else row.get("h4_status"),
        "p_sources": [t[4] for t in tracks],
    }
    return fig, axes


def _rows(summary, row):
    if row is None:
        return list(range(len(summary)))
    values = [row] if np.ndim(row) == 0 else list(row)
    if not values or any(
        isinstance(i, (bool, np.bool_))
        or not isinstance(i, (int, np.integer))
        or i < 0
        or i >= len(summary)
        for i in values
    ):
        raise ValueError("row must contain valid zero-based summary row indices")
    return values


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out")
    ax.margins(x=0.03, y=0.15)


def plot_dataset(
    d,
    susie_obj=None,
    highlight_list=None,
    alty=None,
    ylab="−log₁₀(P)",
    show_legend=True,
    color=None,
    *,
    ax=None,
    figsize=(8, 4),
    point_size=18,
    **kwargs,
):
    """Plot one dataset, optionally highlighting SNP groups or SuSiE sets.

    ``susie_obj`` accepts ``sets['cs']`` as a mapping or sequence of
    zero-based SNP-index arrays, or SNP-ID groups. Highlight mappings use
    their keys as legend labels. ``alty`` replaces the association statistic.
    Additional keyword arguments are passed to matplotlib ``scatter``.
    """
    import matplotlib.pyplot as plt

    if "position" not in d:
        raise ValueError("plot dataset requires position")
    snps = val.ids(d["snp"])
    pos = val.vector(d["position"], len(snps), "position")
    if alty is None:
        track = dict(d)
        track.setdefault("chromosome", "unspecified")
        y = _track(track)[3]
    else:
        y = val.vector(alty, len(snps), "alty")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig = ax.figure
    options = dict(s=point_size, color="0.65", linewidths=0)
    options.update(kwargs)
    ax.scatter(pos, y, **options)
    fit_snps = snps
    if susie_obj is not None:
        ids = (
            susie_obj.get("variant_ids")
            if isinstance(susie_obj, Mapping)
            else getattr(susie_obj, "variant_ids", None)
        )
        if ids is not None:
            fit_snps = val.ids(ids, "variant_ids")
        sets = susie_obj.get("sets", {}) if isinstance(susie_obj, Mapping) else susie_obj.sets
        highlight_list = sets.get("cs", {}) if isinstance(sets, Mapping) else sets.cs
    groups = highlight_list
    if groups is not None:
        entries = groups.items() if isinstance(groups, Mapping) else enumerate(groups, 1)
        palette = color if color is not None else plt.get_cmap("tab20").colors
        if isinstance(palette, str):
            palette = [palette]
        if len(palette) == 0:
            raise ValueError("color must contain at least one colour")
        for j, (label, members) in enumerate(entries):
            members = np.asarray(members)
            if susie_obj is not None and np.issubdtype(members.dtype, np.integer):
                if np.any((members < 0) | (members >= len(fit_snps))):
                    raise ValueError("credible-set indices must be zero based and within the fit")
                members = fit_snps[members]
            mask = np.isin(snps, members.astype(str))
            ax.scatter(
                pos[mask],
                y[mask],
                s=point_size * 2,
                color=palette[j % len(palette)],
                linewidths=0,
                label=str(label),
            )
        if show_legend:
            ax.legend(frameon=False, title="Credible set" if susie_obj is not None else "Group")
    ax.set(xlabel="Position", ylabel=ylab)
    _style(ax)
    return fig, ax


def plot(
    result,
    *,
    row=None,
    dataset1=None,
    dataset2=None,
    trait1="Trait 1",
    trait2="Trait 2",
    figsize=None,
):
    """Plot an ABF/signals/SuSiE or block result without calling show.

    ABF and signals show paired absolute Z tracks coloured by P(SNP shared
    | H4, data). ``row`` selects zero-based summary rows. SuSiE results need
    both datasets for marginal association tracks, since Bayes factors alone
    do not determine Z. Without datasets, a conditional SNP-posterior view is
    used. Block results show block PP4 and lead IDs, never SNP posteriors.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    if (dataset1 is None) != (dataset2 is None):
        raise ValueError("supply both dataset1 and dataset2")
    if dataset1 is not None:
        if row is not None and np.ndim(row) != 0:
            raise ValueError("regional tracks require one row")
        return plot_coloc(
            result,
            dataset1,
            dataset2,
            row=row,
            trait1=trait1,
            trait2=trait2,
            figsize=figsize or (10, 7),
        )
    summary = result.summary
    rows = _rows(summary, row)
    if result.method == "coloc.block":
        fig, ax = plt.subplots(figsize=figsize or (8, 4), layout="constrained")
        scores = summary.iloc[rows]["PP.H4.abf"].to_numpy()
        labels = []
        for i in rows:
            entry = summary.iloc[i]
            labels.append(
                f"{entry.get('lead1_snp', 'Full region')} / {entry.get('lead2_snp', 'Full region')}"
            )
        ax.bar(np.arange(len(rows)), scores, color="#3568a8")
        ax.set(
            xticks=np.arange(len(rows)),
            xticklabels=labels,
            ylim=(0, 1),
            ylabel="Block PP4",
            xlabel="Lead pair",
            title=f"coloc.block · fallback {result.fallback}",
        )
        ax.tick_params(axis="x", labelrotation=25)
        _style(ax)
        return fig, ax
    if not rows or getattr(result, "status", None) == "insufficient_overlap":
        fig, ax = plt.subplots(figsize=figsize or (8, 4), layout="constrained")
        ax.text(
            0.5,
            0.5,
            f"No comparable signals · {result.status}",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        return fig, ax
    table = result.results
    has_z = all(f"z.df{k}" in table or f"z.df{k}.row1" in table for k in (1, 2))
    ntracks = 2 if has_z else 1
    fig, axes = plt.subplots(
        ntracks,
        len(rows),
        squeeze=False,
        figsize=figsize or (max(7, 4 * len(rows)), 3 * ntracks),
        layout="constrained",
        sharex="col",
    )
    x = table["position"].to_numpy() if "position" in table else np.arange(len(table))
    norm = Normalize(0, 1)
    for col, i in enumerate(rows):
        entry = summary.iloc[i]
        ppcol = entry.get("snp_pp_column", "SNP.PP.H4")
        if ppcol not in table:
            raise ValueError(f"result lacks conditional SNP posterior column {ppcol}")
        posterior = table[ppcol].to_numpy(dtype=float)
        for k in range(ntracks):
            ax = axes[k, col]
            if has_z:
                zcol = f"z.df{k + 1}.row{i + 1}"
                if zcol not in table:
                    zcol = f"z.df{k + 1}"
                y = np.abs(table[zcol].to_numpy())
            else:
                y = posterior
            # Keep undefined conditional posteriors visible as grey points.
            ax.scatter(x, y, s=14, color="0.7", linewidths=0)
            finite = np.isfinite(posterior)
            points = ax.scatter(
                x[finite],
                y[finite],
                c=posterior[finite],
                cmap="viridis",
                norm=norm,
                s=14 + 45 * posterior[finite],
                linewidths=0,
            )
            ax.set_ylabel(f"|Z| · {(trait1, trait2)[k]}" if has_z else "P(SNP shared | H4, data)")
            ax.set_xlabel("Position" if "position" in table else "SNP index (0 based)")
            if k == 0:
                ax.set_title(f"Row {i} · PP4 = {entry['PP.H4.abf']:.3g}")
            if not finite.any():
                ax.text(
                    0.5,
                    0.9,
                    "Conditional H4 posterior undefined",
                    ha="center",
                    transform=ax.transAxes,
                )
            _style(ax)
    fig.colorbar(points, ax=axes.ravel().tolist(), label="P(SNP shared | H4, data)", shrink=0.8)
    return fig, axes


def plot_datasets(d1, d2, color="#1c86ee", *, figsize=(8, 7)):
    """Plot two datasets on shared position limits, highlighting common SNPs."""
    import matplotlib.pyplot as plt

    common = np.intersect1d(val.ids(d1["snp"]), val.ids(d2["snp"]))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize, layout="constrained")
    for i, (ax, dataset) in enumerate(zip(axes, (d1, d2)), 1):
        plot_dataset(dataset, highlight_list={"Shared SNPs": common}, color=color, ax=ax)
        ax.set_title(f"Dataset {i}", loc="left")
    return fig, axes


def plot_extended_datasets(
    d1,
    d2,
    x,
    first_highlight_list=None,
    second_highlight_list=None,
    first_index_snp=None,
    second_index_snp=None,
    first_trait="Trait 1",
    second_trait="Trait 2",
    snp_label="snp",
    ld_label=None,
    show_ld=False,
    locus_plot_ylim=None,
    *,
    row=None,
    genes=None,
    figsize=(13, 9),
):
    """Draw regional tracks, paired statistics, posterior table and local genes.

    ``ld_label`` is a dataset key containing r², a common r² vector when
    SNP order is identical, or a pair of per-dataset vectors. With
    ``show_ld=True`` and no ``ld_label``, each dataset must supply an LD
    correlation matrix, squared relative to its index SNP. ``genes`` is an
    optional DataFrame with start/end and optional gene/chromosome/strand.
    Nothing is fetched from the network. Returns a figure and named axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    datasets = [dict(d1), dict(d2)]
    if snp_label != "snp":
        for dataset in datasets:
            dataset["snp"] = dataset[snp_label]
    tracks = [_track(d) for d in datasets]
    if tracks[0][2] != tracks[1][2]:
        raise ValueError("both datasets must use the same chromosome")
    coordinates = [dict(zip(t[0], t[1])) for t in tracks]
    for snp in set(coordinates[0]) & set(coordinates[1]):
        if coordinates[0][snp] != coordinates[1][snp]:
            raise ValueError("shared SNPs have conflicting positions")
    selected = _rows(x.summary, row)
    if len(selected) != 1:
        raise ValueError("extended plots require one comparison selected with zero-based row")
    entry = x.summary.iloc[selected[0]]
    indices = [first_index_snp, second_index_snp]
    for k, track in enumerate(tracks):
        if indices[k] is None:
            indices[k] = track[0][np.argmax(track[3])]
        indices[k] = str(indices[k])
        if indices[k] not in set(track[0]):
            raise ValueError("index SNP must occur in its dataset")
    ld_values = []
    if show_ld:
        for k, (dataset, track) in enumerate(zip(datasets, tracks)):
            if isinstance(ld_label, str):
                values = dataset[ld_label]
            elif ld_label is not None:
                # A tuple of vectors can represent different SNP supports.
                if len(ld_label) == 2 and all(np.ndim(v) == 1 for v in ld_label):
                    values = ld_label[k]
                else:
                    if not np.array_equal(tracks[0][0], tracks[1][0]):
                        raise ValueError("a shared LD vector requires identical SNP order")
                    values = ld_label
            else:
                if "LD" not in dataset:
                    raise ValueError("show_ld requires ld_label r² values or dataset LD matrices")
                matrix = val.correlation(dataset["LD"], len(track[0]), track[0])
                index = np.flatnonzero(track[0] == indices[k])[0]
                values = matrix[:, index] ** 2
            values = val.vector(values, len(track[0]), "LD r²")
            if np.any((values < 0) | (values > 1)):
                raise ValueError("LD r² values must lie in [0, 1]")
            ld_values.append(values)
    gene_rows = []
    if genes is not None:
        if not {"start", "end"} <= set(genes.columns):
            raise ValueError("genes requires start and end columns")
        for _, gene in genes.iterrows():
            if "chromosome" in genes and str(gene.chromosome) != tracks[0][2]:
                continue
            start, end = float(gene.start), float(gene.end)
            if not np.isfinite([start, end]).all() or start > end:
                raise ValueError("gene coordinates must be finite with start <= end")
            gene_rows.append(
                (start, end, str(gene.get("gene", gene.get("name", ""))), gene.get("strand", "+"))
            )
    fig = plt.figure(figsize=figsize, layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.7, 1], height_ratios=[1, 1, 0.7])
    axes = {
        "trait1": fig.add_subplot(grid[0, 0]),
        "trait2": fig.add_subplot(grid[1, 0]),
        "genes": fig.add_subplot(grid[2, 0]),
        "comparison": fig.add_subplot(grid[:2, 1]),
        "summary": fig.add_subplot(grid[2, 1]),
    }
    default_highlights = list(dict.fromkeys(indices))
    highlights = [first_highlight_list, second_highlight_list]
    for k, (track, name) in enumerate(zip(tracks, (first_trait, second_trait))):
        ax = axes[f"trait{k + 1}"]
        snps, positions, _, y, _ = track
        if show_ld:
            points = ax.scatter(
                positions / 1e6,
                y,
                c=ld_values[k],
                norm=Normalize(0, 1),
                cmap="viridis",
                s=20,
                linewidths=0,
            )
            fig.colorbar(points, ax=ax, label=f"r² with {indices[k]}", shrink=0.7)
        else:
            ax.scatter(positions / 1e6, y, color=("#3568a8", "#b55c32")[k], s=20, linewidths=0)
        labels = default_highlights if highlights[k] is None else highlights[k]
        if isinstance(labels, Mapping):
            labels = [s for group in labels.values() for s in group]
        else:
            labels = [s for group in labels for s in ([group] if isinstance(group, str) else group)]
        for number, label in enumerate(labels):
            matches = np.flatnonzero(snps == str(label))
            if len(matches):
                j = matches[0]
                dx = 14 if number % 2 else -14
                ax.annotate(
                    str(label),
                    (positions[j] / 1e6, y[j]),
                    xytext=(dx, 9),
                    ha="left" if dx > 0 else "right",
                    textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color="0.35", lw=0.7),
                    fontsize=9,
                )
                ax.scatter(
                    [positions[j] / 1e6], [y[j]], facecolors="none", edgecolors="black", s=50
                )
        ax.set(title=name, ylabel="−log₁₀(P)")
        if locus_plot_ylim is not None:
            ax.set_ylim(locus_plot_ylim)
        else:
            ax.set_ylim(0, max(1, float(np.max(y)) * 1.2))
        _style(ax)
    all_positions = np.concatenate([t[1] for t in tracks]) / 1e6
    margin = max(float(np.ptp(all_positions)) * 0.03, 1e-6)
    for key in ("trait1", "trait2", "genes"):
        axes[key].set_xlim(all_positions.min() - margin, all_positions.max() + margin)
    gene_ax = axes["genes"]
    gene_rows = [
        g
        for g in gene_rows
        if g[0] / 1e6 <= all_positions.max() and g[1] / 1e6 >= all_positions.min()
    ]
    for j, (start, end, label, strand) in enumerate(gene_rows):
        gene_ax.plot([start / 1e6, end / 1e6], [j, j], color="#444444", linewidth=3)
        gene_ax.text(
            (start + end) / 2e6,
            j + 0.12,
            label + (" ←" if strand == "-" else " →"),
            ha="center",
            fontsize=8,
            clip_on=True,
        )
    if not gene_rows:
        gene_ax.text(
            0.5, 0.5, "No local gene annotations supplied", ha="center", transform=gene_ax.transAxes
        )
    gene_ax.set(
        ylim=(-0.5, max(1, len(gene_rows))),
        yticks=[],
        xlabel=f"Chromosome {tracks[0][2]} position (Mb)",
    )
    _style(gene_ax)
    values, labels = [], []
    for dataset, track in zip(datasets, tracks):
        if "beta" in dataset and "varbeta" in dataset:
            v = val.vector(dataset["varbeta"], len(track[0]), "varbeta")
            if np.any(v <= 0):
                raise ValueError("varbeta must be positive")
            values.append(val.vector(dataset["beta"], len(track[0]), "beta") / np.sqrt(v))
            labels.append("Z (signed)")
        elif "z" in dataset:
            values.append(val.vector(dataset["z"], len(track[0]), "z"))
            labels.append("Z (signed)")
        else:
            values.append(track[3])
            labels.append("−log₁₀(P), unsigned")
    common = np.intersect1d(tracks[0][0], tracks[1][0])
    lookups = [dict(zip(track[0], value)) for track, value in zip(tracks, values)]
    paired = [np.array([lookup[s] for s in common]) for lookup in lookups]
    correlation = (
        float(np.corrcoef(*paired)[0, 1])
        if len(common) >= 2 and all(np.ptp(v) > 0 for v in paired)
        else np.nan
    )
    ax = axes["comparison"]
    ax.scatter(*paired, s=20, color="#3568a8", linewidths=0, alpha=0.8)
    for label, limits, line in zip(
        labels, (ax.get_xlim(), ax.get_ylim()), (ax.axvline, ax.axhline)
    ):
        thresholds = (
            (-ndtri(2.5e-8), ndtri(2.5e-8)) if label == "Z (signed)" else (-np.log10(5e-8),)
        )
        for threshold in thresholds:
            if limits[0] < threshold < limits[1]:
                line(threshold, color="#64758a", ls="--", lw=0.9)
    ax.set(
        xlabel=f"{first_trait} · {labels[0]}",
        ylabel=f"{second_trait} · {labels[1]}",
        title=f"Pearson r = {correlation:.3f} · {len(common)} shared SNPs",
    )
    _style(ax)
    table_ax = axes["summary"]
    table_ax.set_axis_off()
    table = table_ax.table(
        cellText=[[f"H{k}", f"{entry[h]:.4g}"] for k, h in enumerate(HYPOTHESES)],
        colLabels=[f"{int(entry['nsnps']):,} SNPs · row {selected[0]}", "Posterior"],
        loc="center",
        cellLoc="center",
        bbox=(0, 0.04, 1, 0.92),
    )
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#254969" if i == 0 else ("#ecf2f7" if i % 2 else "#f7f9fb"))
        if i == 0:
            cell.set_text_props(color="white", weight="bold")
    fig.coloc_extended_metadata = dict(
        row=selected[0],
        shared_snps=common.tolist(),
        pearson=correlation,
        comparison_statistics=labels,
        index_snps=indices,
        show_ld=show_ld,
    )
    return fig, axes
