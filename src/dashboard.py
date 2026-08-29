"""
dashboard.py
------------
Pure plotting logic for the results dashboard: discover which metrics
are available in an image-level dataset, build a matplotlib figure for
a chosen metric/grouping/plot type, and export that figure as
high-resolution PNG, SVG, or PDF.

Nothing here performs statistical tests -- only descriptive
visualization. Individual data points (one per row of the input
dataset, i.e. one per biological replicate/image) are always kept
visible, including as a jittered overlay on box and violin plots.
"""

from __future__ import annotations

import io
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless rendering backend; no display server needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLOT_TYPES = ["Scatter", "Box", "Violin", "Histogram"]


def available_metrics(df: pd.DataFrame) -> dict:
    """Discover which dashboard metrics an image-level dataset supports.

    Args:
        df: Image-level dataset, one row per replicate/image, as
            produced by ``measurements.build_group_summary``.

    Returns:
        Dict mapping a human-readable metric label to its column name
        in ``df``, covering (whichever are present): cell count, cell
        density, mean cell area, marker intensity (one entry per
        ``ImageMean_*`` column), percentage marker-positive (one entry
        per ``Percent_{marker}+`` column), phenotype proportion (one
        entry per other ``Percent_*`` column), and nearest-neighbor
        distance (one entry per ``Mean_NN_*``/``Median_NN_*`` column).
    """
    metrics: dict = {}

    if "N_cells" in df.columns:
        metrics["Cell count"] = "N_cells"

    if "Cell_Density_per_mm2" in df.columns:
        metrics["Cell density (cells/mm\u00b2)"] = "Cell_Density_per_mm2"
    elif "Cell_Density_per_1000px2" in df.columns:
        metrics["Cell density (cells/1000px\u00b2)"] = "Cell_Density_per_1000px2"

    if "Mean_area_um2" in df.columns:
        metrics["Mean cell area (\u00b5m\u00b2)"] = "Mean_area_um2"
    elif "Mean_area_px" in df.columns:
        metrics["Mean cell area (px\u00b2)"] = "Mean_area_px"

    for col in df.columns:
        if col.startswith("ImageMean_"):
            marker = col[len("ImageMean_"):]
            metrics[f"Marker intensity: {marker}"] = col

    for col in df.columns:
        if col.startswith("Percent_"):
            label = col[len("Percent_"):]
            # A single-marker percentage column has no space (e.g.
            # "IBA1+"); a multi-marker phenotype label always does
            # (e.g. "IBA1+ RAMP1+"), even though both may end in +/-.
            if " " not in label and label.endswith(("+", "-")):
                metrics[f"% {label} positive"] = col
            else:
                metrics[f"Phenotype proportion: {label}"] = col

    for col in df.columns:
        if col.startswith("Mean_NN_"):
            label = col[len("Mean_NN_"):]
            metrics[f"Mean NN distance: {label}"] = col
        elif col.startswith("Median_NN_"):
            label = col[len("Median_NN_"):]
            metrics[f"Median NN distance: {label}"] = col

    return metrics


def render_plot(
    df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    group_col: Optional[str],
    plot_type: str,
    seed: int = 0,
) -> plt.Figure:
    """Build a matplotlib figure for a chosen metric/grouping/plot type.

    Individual data points -- one per row of ``df``, i.e. one per
    biological replicate/image -- are always visible: plotted directly
    for scatter, overlaid (jittered) on box/violin plots, and reflected
    in the binned counts for histograms. No statistical test is
    computed or displayed.

    Args:
        df: Image-level dataset, one row per replicate/image.
        metric_col: Column name of the metric to plot.
        metric_label: Human-readable label used for axis text.
        group_col: Metadata column name to group by, or ``None``/an
            absent column for no grouping.
        plot_type: One of ``"Scatter"``, ``"Box"``, ``"Violin"``,
            ``"Histogram"``.
        seed: Random seed for point-jitter, for reproducible layout.

    Returns:
        A matplotlib ``Figure``. If there is no numeric data to plot,
        the figure contains an explanatory message instead of axes.
    """
    data = df.copy()
    data[metric_col] = pd.to_numeric(data[metric_col], errors="coerce")
    data = data.dropna(subset=[metric_col])

    fig, ax = plt.subplots(figsize=(7, 4.5))

    if data.empty:
        ax.text(0.5, 0.5, "No data to plot", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig

    use_group = bool(group_col) and group_col in data.columns
    if use_group:
        data[group_col] = data[group_col].fillna("(blank)").replace("", "(blank)")
        groups = sorted(data[group_col].astype(str).unique())
    else:
        groups = None

    rng = np.random.default_rng(seed)

    if plot_type == "Histogram":
        if groups:
            for g in groups:
                ax.hist(
                    data.loc[data[group_col].astype(str) == g, metric_col],
                    bins=15,
                    alpha=0.5,
                    label=g,
                )
            ax.legend(title=group_col)
        else:
            ax.hist(data[metric_col], bins=15, color="#4C72B0", edgecolor="white")
        ax.set_xlabel(metric_label)
        ax.set_ylabel("Number of images")

    elif plot_type == "Scatter":
        if groups:
            for i, g in enumerate(groups):
                sub = data.loc[data[group_col].astype(str) == g, metric_col]
                x = np.full(len(sub), i) + rng.uniform(-0.15, 0.15, size=len(sub))
                ax.scatter(x, sub, alpha=0.8, label=g, s=40)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(groups, rotation=30, ha="right")
            ax.set_xlabel(group_col)
            ax.legend(title=group_col)
        else:
            x = rng.uniform(-0.15, 0.15, size=len(data))
            ax.scatter(x, data[metric_col], alpha=0.8, s=40)
            ax.set_xticks([])
        ax.set_ylabel(metric_label)

    elif plot_type in ("Box", "Violin"):
        if groups:
            values_by_group = [
                data.loc[data[group_col].astype(str) == g, metric_col].to_numpy() for g in groups
            ]
            positions = list(range(1, len(groups) + 1))
            labels = groups
        else:
            values_by_group = [data[metric_col].to_numpy()]
            positions = [1]
            labels = [metric_label]

        if plot_type == "Box":
            ax.boxplot(values_by_group, positions=positions, showfliers=False, widths=0.5)
        else:
            non_empty = [v for v in values_by_group if len(v) > 0]
            non_empty_positions = [p for p, v in zip(positions, values_by_group) if len(v) > 0]
            if non_empty:
                parts = ax.violinplot(non_empty, positions=non_empty_positions, showextrema=False)
                for body in parts["bodies"]:
                    body.set_alpha(0.5)

        # Overlay individual points (jittered) so every replicate stays
        # visible, regardless of the summary shape drawn above.
        for pos, values in zip(positions, values_by_group):
            if len(values) == 0:
                continue
            jitter = rng.uniform(-0.08, 0.08, size=len(values))
            ax.scatter(
                np.full(len(values), pos) + jitter,
                values,
                color="black",
                alpha=0.6,
                zorder=3,
                s=25,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        if group_col:
            ax.set_xlabel(group_col)
        ax.set_ylabel(metric_label)

    else:
        raise ValueError(f"Unknown plot_type: {plot_type!r}")

    fig.tight_layout()
    return fig


def export_figure(fig: plt.Figure, fmt: str) -> bytes:
    """Export a matplotlib figure to bytes for download.

    Args:
        fig: A matplotlib ``Figure``.
        fmt: One of ``"png"``, ``"svg"``, ``"pdf"`` (case-insensitive).

    Returns:
        Raw file bytes. PNG is rendered at 300 DPI; SVG and PDF are
        vector formats (inherently high-resolution / scale-independent).
    """
    fmt = fmt.lower()
    buf = io.BytesIO()
    save_kwargs = {"format": fmt, "bbox_inches": "tight"}
    if fmt == "png":
        save_kwargs["dpi"] = 300
    fig.savefig(buf, **save_kwargs)
    return buf.getvalue()
