"""Prior sensitivity using coloc 5.2.3 hypothesis-prior reweighting."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.special import log_ndtr

from .core import BlockColocResult
from .result import HYPOTHESES


class SensitivityResult(pd.DataFrame):
    """Sensitivity table with plotting and numerical outputs attached."""

    _metadata = ["figure", "prior", "posterior", "pass_initial", "row", "rule"]

    @property
    def _constructor(self):
        return SensitivityResult


def _rule(rule, probabilities):
    if not isinstance(rule, str) or not rule.strip():
        raise ValueError("please supply a rule such as 'H4 > 0.9'")
    expression = re.sub(r"PP\.(H[0-4])\.abf", r"\1", rule)
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = expression.replace("&", " and ").replace("|", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression).replace("^", "**").strip()
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    comparisons = {
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
    }

    def visit(node):
        if isinstance(node, ast.Name) and node.id in {f"H{i}" for i in range(5)}:
            return probabilities[..., int(node.id[1])]
        if isinstance(node, ast.Constant) and type(node.value) in (float, int, bool):
            return np.asarray(node.value, dtype=bool if isinstance(node.value, bool) else float)
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            if isinstance(node.op, ast.Not):
                return np.logical_not(value)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value
        if isinstance(node, ast.BoolOp):
            values = [visit(v) for v in node.values]
            op = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            result = values[0]
            for value in values[1:]:
                result = op(result, value)
            return result
        if isinstance(node, ast.Compare):
            left, result = visit(node.left), True
            for op, right_node in zip(node.ops, node.comparators):
                if type(op) not in comparisons:
                    raise ValueError("unsupported comparison in rule")
                right = visit(right_node)
                result = np.logical_and(result, comparisons[type(op)](left, right))
                left = right
            return result
        raise ValueError("rule allows H0 through H4, numbers, arithmetic and comparisons only")

    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            value = np.asarray(visit(ast.parse(expression, mode="eval").body))
    except (SyntaxError, TypeError, OverflowError) as error:
        raise ValueError("invalid sensitivity rule") from error
    if value.dtype.kind != "b":
        raise ValueError("rule must evaluate to a boolean comparison")
    return np.broadcast_to(value, probabilities.shape[:-1]).copy()


def _hypothesis_prior(n, p1, p2, p12):
    p12 = np.atleast_1d(p12)
    other = np.column_stack(
        (
            np.full(len(p12), n * p1),
            np.full(len(p12), n * p2),
            np.full(len(p12), n * (n - 1) * p1 * p2),
            n * p12,
        )
    )
    return np.column_stack((1 - other.sum(axis=1), other))


def _get(obj, key):
    return obj[key] if isinstance(obj, Mapping) else getattr(obj, key)


def sensitivity(
    obj,
    rule="",
    dataset1=None,
    dataset2=None,
    npoints=100,
    doplot=True,
    plot_manhattans=True,
    preserve_par=False,
    row=0,
):
    """Reweight one fixed summary row across a log-spaced p12 grid.

    Returns a DataFrame with PP.H0.abf through PP.H4.abf, p12 and pass.
    Attributes ``prior``, ``posterior``, ``pass_initial`` and ``figure`` expose
    the numerical matrices, initial decision and optional matplotlib Figure.
    Rows use zero-based positional indexing. ``preserve_par`` is accepted for
    R callers but has no effect because each call creates its own figure.
    """
    summary = _get(obj, "summary")
    if isinstance(summary, pd.Series):
        summary = summary.to_frame().T
    elif not isinstance(summary, pd.DataFrame):
        summary = pd.DataFrame([summary])
    if (
        isinstance(row, (bool, np.bool_))
        or not isinstance(row, (int, np.integer))
        or not 0 <= row < len(summary)
    ):
        raise ValueError("row must be a valid zero-based summary row")
    if (
        isinstance(npoints, (bool, np.bool_))
        or not isinstance(npoints, (int, np.integer))
        or npoints < 2
    ):
        raise ValueError("npoints must be an integer of at least two")
    selected = summary.iloc[row]
    n = float(selected["nsnps"])
    pp = selected[HYPOTHESES].to_numpy(dtype=float)
    if (
        not np.isfinite(n)
        or n < 1
        or not np.isfinite(pp).all()
        or np.any(pp < 0)
        or not np.isclose(pp.sum(), 1)
    ):
        raise ValueError(
            "selected summary must contain finite normalized posterior probabilities and nsnps"
        )
    priors = _get(obj, "priors")
    p1, p2, p12 = (float(priors[k]) for k in ("p1", "p2", "p12"))
    # Block results retain requested priors; their individual ABF calls adjust
    # oversized priors using the selected block's SNP count.
    if isinstance(obj, BlockColocResult):
        p1, p2, p12 = (1 / (n + 1) if n * p >= 1 else p for p in (p1, p2, p12))
    if not all(np.isfinite(p) and 0 < p <= 1 for p in (p1, p2, p12)):
        raise ValueError("priors must be finite probabilities in (0, 1]")
    if not p1 * p2 <= p12 <= min(p1, p2):
        raise ValueError("p12 must lie between p1*p2 and min(p1,p2)")
    initial = bool(_rule(rule, pp))
    grid = np.geomspace(p1 * p2, min(p1, p2), npoints)
    prior = _hypothesis_prior(n, p1, p2, grid)
    baseline = _hypothesis_prior(n, p1, p2, p12)[0]
    if np.any(prior < 0) or np.any(baseline < 0):
        raise ValueError(
            "negative hypothesis prior probabilities for this SNP count and p1/p2; "
            "the coloc 5.2.3 sensitivity approximation is invalid for this region"
        )
    # H3 is structurally impossible for a single SNP and contributes zero.
    ratio = np.divide(prior, baseline, out=np.zeros_like(prior), where=baseline != 0)
    if np.any((baseline == 0) & (pp != 0)):
        raise ValueError("cannot recover likelihoods from a zero hypothesis prior")
    posterior = pp * ratio
    posterior /= posterior.sum(axis=1, keepdims=True)
    result = SensitivityResult(posterior, columns=HYPOTHESES)
    result["p12"] = grid
    result["pass"] = _rule(rule, posterior)
    result.prior = pd.DataFrame(prior, columns=[f"H{i}" for i in range(5)])
    result.posterior = pd.DataFrame(posterior, columns=HYPOTHESES)
    result.pass_initial, result.row, result.rule, result.figure = initial, row, rule, None
    if doplot:
        result.figure = _plot(obj, selected, result, p12, dataset1, dataset2, plot_manhattans)
    return result


def _plot(obj, selected, result, p12, dataset1, dataset2, manhattans):
    import matplotlib.pyplot as plt

    data = obj.get("results") if isinstance(obj, Mapping) else getattr(obj, "results", None)
    data = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame()
    if manhattans:
        if (dataset1 is None) != (dataset2 is None):
            raise ValueError("supply both dataset1 and dataset2 for Manhattan plots")
        suffix = f".row{result.row + 1}"
        for name in ("z.df1", "z.df2", "SNP.PP.H4"):
            if name + suffix in data:
                data[name] = data[name + suffix]
        column = selected.get("snp_pp_column")
        if isinstance(column, str) and column in data:
            data["SNP.PP.H4"] = data[column]
        if dataset1 is not None and dataset2 is not None:
            if "snp" not in data:
                data = pd.DataFrame({"snp": dataset1["snp"]})
            for i, dataset in enumerate((dataset1, dataset2), 1):
                frame = pd.DataFrame(
                    {
                        "snp": dataset["snp"],
                        f"z.df{i}": np.asarray(dataset["beta"]) / np.sqrt(dataset["varbeta"]),
                    }
                )
                if "position" in dataset and "position" not in data:
                    frame["position"] = dataset["position"]
                data = data.drop(columns=[f"z.df{i}"], errors="ignore").merge(
                    frame, on="snp", how="inner", validate="one_to_one"
                )
        manhattans = {"z.df1", "z.df2"} <= set(data) and len(data) > 0
        if dataset1 is not None and not manhattans:
            raise ValueError("datasets have no common SNPs for Manhattan plots")
    if manhattans:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), gridspec_kw={"width_ratios": [2, 3]})
        for i, ax in enumerate(axes[:, 0], 1):
            x = data["position"] / 1e6 if "position" in data else np.arange(len(data))
            y = -(log_ndtr(-np.abs(data[f"z.df{i}"].to_numpy())) + np.log(2)) / np.log(10)
            ax.scatter(x, y, s=18, color="#a5b5bf", linewidths=0)
            if "SNP.PP.H4" in data:
                pp = data["SNP.PP.H4"].to_numpy()
                mask = np.isfinite(pp)
                ax.scatter(
                    np.asarray(x)[mask],
                    y[mask],
                    c=pp[mask],
                    s=18 + 52 * pp[mask],
                    cmap="viridis",
                    vmin=0,
                    vmax=1,
                    linewidths=0,
                )
            ax.set(
                xlabel="Position (Mb)" if "position" in data else "SNP index (0 based)",
                ylabel="−log₁₀(P)",
                title=f"Trait {i}",
                ylim=(0, max(1, 1.1 * y.max())),
            )
            ax.spines[["top", "right"]].set_visible(False)
        probability_axes = axes[:, 1]
    else:
        fig, probability_axes = plt.subplots(1, 2, figsize=(10, 4))
    grid = result["p12"].to_numpy()
    accepted = result["pass"].to_numpy()
    colors = ["#686d77", "#7968ad", "#079878", "#d55e00", "#0069a8"]
    for ax, values, title in zip(
        probability_axes,
        (result.prior, result.posterior),
        ("Prior probabilities", "Posterior probabilities"),
    ):
        for i in range(5):
            ax.plot(
                grid,
                values.iloc[:, i],
                lw=2 if i in (3, 4) else 1.5,
                ls="--" if i == 2 else "-",
                color=colors[i],
                label=f"H{i}",
            )
        ax.set(xscale="log", xlabel="Shared-variant prior (p12)", ylabel="Probability", title=title)
        if title.startswith("Prior") and (values.to_numpy() > 0).all():
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.015, 1.025)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(p12, linestyle=":", color="#435463", lw=1.6)
        if accepted.any():
            # Each accepted run has its own region. Log-midpoint boundaries
            # express the finite grid resolution without bridging failed runs.
            edges = np.concatenate(([grid[0]], np.sqrt(grid[:-1] * grid[1:]), [grid[-1]]))
            transitions = np.diff(np.r_[False, accepted, False].astype(int))
            for start, end in zip(
                np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
            ):
                ax.axvspan(edges[start], edges[end], color="green", alpha=0.1)
        ax.grid(axis="y", alpha=0.3)
    probability_axes[0].legend(loc="lower right", framealpha=0.95, ncol=3, fontsize=8)
    fig.text(
        0.5,
        0.012,
        f"Shading: {result.rule}     ·     Dotted line: original p12 = {p12:.3g}",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
