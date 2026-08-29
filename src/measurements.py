"""
measurements.py
----------------
Quantitative measurements derived from a segmentation mask, using
scikit-image's ``regionprops_table`` and returned as a tidy pandas
DataFrame that is convenient to display and export.

Every measurement is computed directly from the label mask (and, for
intensity statistics, the original unmodified intensity image) so that
each row corresponds exactly to one connected component ("cell") in
the Cellpose label mask -- the same integer label used in the mask
itself is reported as ``cell_id``.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from skimage.measure import regionprops_table

# Morphological properties computed for every cell, regardless of
# whether an intensity image is available. scikit-image property names
# on the left; final, user-facing column names are applied afterward.
_BASE_PROPERTIES = (
    "label",
    "area",
    "perimeter",
    "equivalent_diameter_area",
    "eccentricity",
    "major_axis_length",
    "minor_axis_length",
    "centroid",
)

# Intensity properties, only computed when an intensity image is
# supplied. "median_intensity" is not a built-in regionprops property,
# so it is added via the ``extra_properties`` mechanism below.
_INTENSITY_PROPERTIES = (
    "mean_intensity",
    "max_intensity",
)


def median_intensity(region_mask: np.ndarray, intensity_image: np.ndarray) -> float:
    """Extra regionprops property: median pixel intensity within a cell.

    Note: this function's name becomes the resulting column name when
    passed to ``regionprops_table(..., extra_properties=[...])``, so it
    is deliberately *not* prefixed with an underscore.
    """
    return float(np.median(intensity_image[region_mask]))


def integrated_intensity(region_mask: np.ndarray, intensity_image: np.ndarray) -> float:
    """Extra regionprops property: sum of raw pixel intensities in a cell.

    This is the "integrated fluorescence intensity" (equivalent to
    ImageJ's "Raw Integrated Density"): the total signal within the
    cell's footprint, as opposed to its average (mean_intensity).
    """
    return float(np.sum(intensity_image[region_mask]))


def sanitize_channel_name(name: str) -> str:
    """Sanitize a user-provided channel name for use in column names.

    Strips everything except letters and digits so names are always
    safe, readable column-name fragments, e.g. ``"HuC/D"`` ->
    ``"HuCD"``, ``"PGP9.5"`` -> ``"PGP95"``.
    """
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "", str(name))
    return cleaned or "Channel"


def _unique_safe_names(display_names) -> list:
    """Sanitize a list of channel names, disambiguating collisions.

    If two channel names sanitize to the same string (e.g. a user names
    two channels identically), later ones get a numeric suffix so
    resulting columns never silently collide/overwrite each other.
    """
    counts: Dict[str, int] = {}
    result = []
    for name in display_names:
        base = sanitize_channel_name(name)
        counts[base] = counts.get(base, 0) + 1
        result.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return result


# Properties computed for each *additional* fluorescence channel: mean,
# max (built-in), plus median and integrated intensity (custom).
_CHANNEL_STAT_PROPERTIES = ("label", "mean_intensity", "max_intensity")
_CHANNEL_STAT_EXTRA = (median_intensity, integrated_intensity)


def _compute_channel_stats(
    mask: np.ndarray, channel_image: np.ndarray, safe_name: str
) -> pd.DataFrame:
    """Compute Mean/Median/Max/Integrated intensity for one extra channel.

    Args:
        mask: Integer label image.
        channel_image: Raw (unmodified) 2D intensity image for this
            channel, same (Y, X) shape as ``mask``.
        safe_name: Sanitized channel name used to build column names,
            e.g. ``Mean_{safe_name}``.

    Returns:
        DataFrame with columns ``cell_id``, ``Mean_{safe_name}``,
        ``Median_{safe_name}``, ``Max_{safe_name}``,
        ``Integrated_{safe_name}``.
    """
    table = regionprops_table(
        mask,
        intensity_image=channel_image,
        properties=list(_CHANNEL_STAT_PROPERTIES),
        extra_properties=list(_CHANNEL_STAT_EXTRA),
    )
    df = pd.DataFrame(table)
    return df.rename(
        columns={
            "label": "cell_id",
            "mean_intensity": f"Mean_{safe_name}",
            "median_intensity": f"Median_{safe_name}",
            "max_intensity": f"Max_{safe_name}",
            "integrated_intensity": f"Integrated_{safe_name}",
        }
    )


# Final, user-facing column order and names, in the order requested by
# the app: Cell ID, Area, Perimeter, Equivalent diameter, Circularity,
# Eccentricity, Major/Minor axis length, Centroid X/Y, then intensity
# statistics.
_MORPHOLOGY_COLUMNS = [
    "cell_id",
    "area_pixels",
    "perimeter",
    "equivalent_diameter",
    "circularity",
    "eccentricity",
    "major_axis_length",
    "minor_axis_length",
    "centroid_x",
    "centroid_y",
]
_INTENSITY_COLUMNS = ["mean_intensity", "median_intensity", "max_intensity"]

# Spatial-calibration column pairs: (pixel-based column, calibrated
# column, power of ``microns_per_pixel`` to apply -- 1 for lengths,
# 2 for areas). The calibrated column is inserted immediately after
# its pixel-based counterpart so the two are always shown side by side,
# clearly distinguishing raw pixel measurements from physical-unit ones.
_CALIBRATION_PAIRS = [
    ("area_pixels", "area_um2", 2),
    ("perimeter", "perimeter_um", 1),
    ("equivalent_diameter", "equivalent_diameter_um", 1),
    ("major_axis_length", "major_axis_length_um", 1),
    ("minor_axis_length", "minor_axis_length_um", 1),
]


def _build_column_order(has_intensity: bool, is_calibrated: bool) -> list:
    """Build the final, user-facing column order for a given configuration."""
    calibrated_lookup = dict((p, c) for p, c, _ in _CALIBRATION_PAIRS)
    columns = []
    for col in _MORPHOLOGY_COLUMNS:
        columns.append(col)
        if is_calibrated and col in calibrated_lookup:
            columns.append(calibrated_lookup[col])
    if has_intensity:
        columns += _INTENSITY_COLUMNS
    return columns


def compute_measurements(
    mask: np.ndarray,
    intensity_image: Optional[np.ndarray] = None,
    microns_per_pixel: Optional[float] = None,
    extra_channel_images: Optional[Dict[str, np.ndarray]] = None,
) -> pd.DataFrame:
    """Compute per-cell quantitative measurements from a label mask.

    Each row corresponds to exactly one nonzero label in ``mask``
    (i.e. one Cellpose-segmented cell); ``cell_id`` is that same label
    value, so results can always be traced back to the mask.

    Args:
        mask: Integer label image (0 = background) from segmentation.
        intensity_image: Optional grayscale image, same (Y, X) shape as
            ``mask``, holding the *original, unmodified* pixel
            intensities of the channel used for segmentation (not a
            display-rescaled or overlay image) used to compute
            ``mean_intensity``/``median_intensity``/``max_intensity``.
        microns_per_pixel: Optional spatial calibration factor. When
            provided, calibrated (physical-unit) columns are added
            alongside the pixel-based ones: ``area_um2``,
            ``perimeter_um``, ``equivalent_diameter_um``,
            ``major_axis_length_um``, ``minor_axis_length_um``. Pixel
            columns are always present and unaffected, so pixel-based
            and calibrated measurements are clearly distinguishable by
            column name/suffix.
        extra_channel_images: Optional mapping of biological channel
            name (e.g. ``"DAPI"``, ``"HuC/D"``) to that channel's raw,
            unmodified 2D intensity image (same shape as ``mask``).
            For every entry, four columns are added:
            ``Mean_{Name}``, ``Median_{Name}``, ``Max_{Name}``,
            ``Integrated_{Name}``, where ``{Name}`` is the sanitized
            channel name (e.g. ``Mean_HuCD``). This lets fluorescence
            intensity be measured, within each already-segmented cell,
            from any number of channels other than (or in addition to)
            the one used for segmentation.

    Returns:
        A pandas DataFrame with one row per segmented cell. Empty (but
        correctly-columned) DataFrame if no cells were found.
    """
    extra_channel_images = extra_channel_images or {}
    display_names = list(extra_channel_images.keys())
    safe_names = _unique_safe_names(display_names)

    is_calibrated = microns_per_pixel is not None and microns_per_pixel > 0
    columns = _build_column_order(
        has_intensity=intensity_image is not None, is_calibrated=is_calibrated
    )
    for safe_name in safe_names:
        columns += [
            f"Mean_{safe_name}",
            f"Median_{safe_name}",
            f"Max_{safe_name}",
            f"Integrated_{safe_name}",
        ]

    if mask is None or np.count_nonzero(mask) == 0:
        return pd.DataFrame(columns=columns)

    properties = list(_BASE_PROPERTIES)
    kwargs = {}
    extra_properties = []
    if intensity_image is not None:
        properties.extend(_INTENSITY_PROPERTIES)
        kwargs["intensity_image"] = intensity_image
        extra_properties.append(median_intensity)

    table = regionprops_table(
        mask,
        properties=properties,
        extra_properties=extra_properties or None,
        **kwargs,
    )
    df = pd.DataFrame(table)

    rename_map = {
        "label": "cell_id",
        "area": "area_pixels",
        "equivalent_diameter_area": "equivalent_diameter",
        "centroid-0": "centroid_y",
        "centroid-1": "centroid_x",
    }
    df = df.rename(columns=rename_map)

    # Circularity = 4*pi*Area / Perimeter^2 (1.0 = a perfect circle).
    # Guard against division by zero for degenerate (near-zero
    # perimeter) objects, e.g. single-pixel specks.
    with np.errstate(divide="ignore", invalid="ignore"):
        circularity = np.where(
            df["perimeter"] > 0,
            (4 * np.pi * df["area_pixels"]) / (df["perimeter"] ** 2),
            np.nan,
        )
    df["circularity"] = circularity

    if is_calibrated:
        for pixel_col, calibrated_col, power in _CALIBRATION_PAIRS:
            df[calibrated_col] = df[pixel_col] * (microns_per_pixel**power)

    # Merge in per-channel fluorescence stats for every additional
    # channel requested, each computed from its own raw intensity array
    # so measurements always reflect unaltered pixel values.
    for display_name, safe_name in zip(display_names, safe_names):
        channel_df = _compute_channel_stats(
            mask, extra_channel_images[display_name], safe_name
        )
        df = df.merge(channel_df, on="cell_id", how="left")

    df = df.sort_values("cell_id").reset_index(drop=True)

    # Reorder columns to the requested, user-facing order.
    ordered_columns = [c for c in columns if c in df.columns]
    return df[ordered_columns]


def summary_statistics(df: pd.DataFrame) -> dict:
    """Compute headline summary statistics across all segmented cells.

    Args:
        df: DataFrame as returned by :func:`compute_measurements`.

    Returns:
        Dictionary with ``n_cells``, ``mean_area``, ``median_area``,
        ``mean_intensity``, ``median_intensity`` (pixel-based /
        intensity, always present), plus ``mean_area_um2`` and
        ``median_area_um2`` (calibrated, only non-``None`` when the
        input DataFrame includes an ``area_um2`` column). All fields
        are safely ``None``/``0`` when there are no segmented cells.
    """
    n_cells = len(df)
    summary = {
        "n_cells": n_cells,
        "mean_area": None,
        "median_area": None,
        "mean_intensity": None,
        "median_intensity": None,
        "mean_area_um2": None,
        "median_area_um2": None,
    }
    if n_cells == 0:
        return summary

    if "area_pixels" in df.columns:
        summary["mean_area"] = float(df["area_pixels"].mean())
        summary["median_area"] = float(df["area_pixels"].median())

    if "area_um2" in df.columns:
        summary["mean_area_um2"] = float(df["area_um2"].mean())
        summary["median_area_um2"] = float(df["area_um2"].median())

    if "mean_intensity" in df.columns:
        # Aggregate across cells' per-cell mean intensities.
        summary["mean_intensity"] = float(df["mean_intensity"].mean())
        summary["median_intensity"] = float(df["mean_intensity"].median())

    return summary


def compute_marker_classification(values: np.ndarray, threshold: float) -> tuple:
    """Classify cells as marker-positive/negative against an intensity threshold.

    A cell is "positive" if its intensity value is greater than or equal
    to ``threshold``. Classification is a pure function of the per-cell
    values already present in the measurements table (typically a
    ``Mean_{Marker}`` column) -- it does not touch pixel data.

    Args:
        values: 1D array of per-cell intensity values (e.g.
            ``df["Mean_HuCD"].to_numpy()``), one entry per cell.
        threshold: Positivity cutoff; cells with ``value >= threshold``
            are classified "Positive".

    Returns:
        ``(status, summary)`` where ``status`` is a numpy array of
        ``"Positive"``/``"Negative"`` strings (same length/order as
        ``values``), and ``summary`` is a dict with ``n_positive``,
        ``n_negative``, and ``percent_positive`` (0-100, ``0.0`` if
        ``values`` is empty).
    """
    values = np.asarray(values, dtype=float)
    n_total = values.shape[0]
    positive_mask = values >= threshold
    n_positive = int(np.count_nonzero(positive_mask))
    n_negative = n_total - n_positive
    percent_positive = (100.0 * n_positive / n_total) if n_total > 0 else 0.0

    status = np.where(positive_mask, "Positive", "Negative")
    summary = {
        "n_positive": n_positive,
        "n_negative": n_negative,
        "percent_positive": percent_positive,
    }
    return status, summary


# ---------------------------------------------------------------------------
# Multi-marker phenotype classification
# ---------------------------------------------------------------------------
#
# A "phenotype" is a named, generic combination of marker positivity/
# negativity constraints, e.g. "IBA1+ RAMP1+" or "HuCD+ NOS1-". It is
# expressed as an ordered list of (marker_name, is_positive) tuples,
# built from markers the user has already classified (i.e. that have a
# ``{marker}_Status`` column, from :func:`compute_marker_classification`).
#
# By convention the FIRST constraint in the list defines the "parent"
# population that percentages are reported against -- e.g. for
# "IBA1+ RAMP1+", the parent is "IBA1+ cells", so the percentage
# reported is (IBA1+ AND RAMP1+ cells) / (IBA1+ cells) * 100. This
# mirrors standard hierarchical-gating conventions used in
# immunophenotyping/flow cytometry.


def phenotype_label(constraints) -> str:
    """Build a human-readable phenotype label, e.g. ``"IBA1+ RAMP1+"``.

    Args:
        constraints: Ordered list of ``(marker_name, is_positive)``
            tuples.
    """
    return " ".join(
        f"{marker}{'+' if positive else '-'}" for marker, positive in constraints
    )


def phenotype_column_name(constraints) -> str:
    """Build a safe, unique per-cell column name for a phenotype.

    e.g. ``[("IBA1", True), ("RAMP1", True)]`` -> ``"Phenotype_IBA1+RAMP1+"``.
    """
    compact = "".join(
        f"{sanitize_channel_name(marker)}{'+' if positive else '-'}"
        for marker, positive in constraints
    )
    return f"Phenotype_{compact}"


def compute_phenotype(df: pd.DataFrame, constraints) -> dict:
    """Compute a multi-marker phenotype as the AND of marker constraints.

    Args:
        df: Measurements DataFrame containing a ``{marker}_Status``
            column (values ``"Positive"``/``"Negative"``) for every
            marker referenced in ``constraints`` -- see
            :func:`compute_marker_classification`.
        constraints: Ordered, non-empty list of ``(marker_name,
            is_positive)`` tuples defining the phenotype, e.g.
            ``[("IBA1", True), ("RAMP1", True)]`` for "IBA1+ RAMP1+".
            The first tuple defines the "parent" population.

    Returns:
        Dict with:
            - ``mask``: boolean numpy array, one entry per row of
              ``df``, True for cells matching every constraint (AND).
            - ``parent_mask``: boolean numpy array, True for cells
              matching only the first constraint.
            - ``n_cells``: number of cells matching the full phenotype.
            - ``n_parent``: number of cells in the parent population.
            - ``percent_of_parent``: ``n_cells / n_parent * 100`` (0.0
              if the parent population is empty).
            - ``mean_area``: mean ``area_pixels`` among matching cells
              (``None`` if no cells match or no area column exists).
            - ``mean_area_um2``: mean ``area_um2`` among matching cells
              if spatial calibration is active, else ``None``.
            - ``mean_intensity``: dict of ``{marker_name: mean value}``
              for every ``Mean_*`` column in ``df``, restricted to
              matching cells (``None`` per marker if no cells match).

    Raises:
        ValueError: if ``constraints`` is empty, or references a marker
            with no corresponding ``{marker}_Status`` column in ``df``.
    """
    if not constraints:
        raise ValueError("A phenotype needs at least one marker constraint.")

    n_rows = len(df)
    mask = np.ones(n_rows, dtype=bool)
    parent_mask = None
    for i, (marker, positive) in enumerate(constraints):
        status_col = f"{marker}_Status"
        if status_col not in df.columns:
            raise ValueError(
                f"Marker '{marker}' has not been classified yet "
                f"(missing column '{status_col}')."
            )
        wanted = "Positive" if positive else "Negative"
        this_mask = (df[status_col] == wanted).to_numpy()
        if i == 0:
            parent_mask = this_mask.copy()
        mask = mask & this_mask

    n_cells = int(np.count_nonzero(mask))
    n_parent = int(np.count_nonzero(parent_mask)) if parent_mask is not None else n_rows
    percent_of_parent = (100.0 * n_cells / n_parent) if n_parent > 0 else 0.0

    subset = df.loc[mask]
    mean_area = float(subset["area_pixels"].mean()) if "area_pixels" in df.columns and n_cells > 0 else None
    mean_area_um2 = float(subset["area_um2"].mean()) if "area_um2" in df.columns and n_cells > 0 else None

    mean_intensity = {}
    for col in df.columns:
        if col.startswith("Mean_"):
            marker_name = col[len("Mean_"):]
            mean_intensity[marker_name] = float(subset[col].mean()) if n_cells > 0 else None

    return {
        "mask": mask,
        "parent_mask": parent_mask,
        "n_cells": n_cells,
        "n_parent": n_parent,
        "percent_of_parent": percent_of_parent,
        "mean_area": mean_area,
        "mean_area_um2": mean_area_um2,
        "mean_intensity": mean_intensity,
    }


# ---------------------------------------------------------------------------
# Spatial cell-cell analysis
# ---------------------------------------------------------------------------
#
# Nearest-neighbor distance analysis between two user-designated cell
# populations ("phenotype A" and "phenotype B"), using centroid
# coordinates. Populations are drawn generically from whatever markers
# have been classified (``{marker}_Status`` columns) and/or phenotypes
# defined (``Phenotype_*`` columns) -- there is nothing macrophage- or
# neuron-specific in the implementation; "IBA1+ macrophage" and
# "HuCD+ neuron" are just example population labels.

DEFAULT_DISTANCE_THRESHOLDS = [10.0, 20.0, 50.0, 100.0]


def list_available_populations(df: pd.DataFrame, phenotype_defs: Optional[list] = None) -> Dict[str, tuple]:
    """List every binary cell population available for spatial analysis.

    Includes both states of every classified marker (from
    ``{marker}_Status`` columns, e.g. "IBA1+"/"IBA1-") and every defined
    multi-marker phenotype's positive state (from ``Phenotype_*``
    columns, e.g. "IBA1+ RAMP1+"), so a user can pick either a single
    marker or a compound phenotype as "phenotype A"/"phenotype B".

    Args:
        df: Measurements DataFrame, potentially containing
            ``{marker}_Status`` and/or ``Phenotype_*`` columns.
        phenotype_defs: Optional list of phenotype dicts (as produced by
            the phenotype builder) used to recover each phenotype's
            original, nicely-spaced display label (e.g. "IBA1+ RAMP1+"
            instead of the compact column-derived "IBA1+RAMP1+").

    Returns:
        Dict mapping a human-readable population label to
        ``(column_name, wanted_value)``, e.g.
        ``{"IBA1+": ("IBA1_Status", "Positive"), ...}``. Use this to
        build a boolean membership mask:
        ``df[column_name] == wanted_value``.
    """
    populations: Dict[str, tuple] = {}

    for col in df.columns:
        if col.endswith("_Status"):
            marker = col[: -len("_Status")]
            populations[f"{marker}+"] = (col, "Positive")
            populations[f"{marker}-"] = (col, "Negative")

    label_by_column = {
        phenotype_column_name(pdef["constraints"]): pdef["label"]
        for pdef in (phenotype_defs or [])
    }
    for col in df.columns:
        if col.startswith("Phenotype_"):
            label = label_by_column.get(col, col[len("Phenotype_"):])
            populations[label] = (col, "Yes")

    return populations


def compact_population_label(label: str) -> str:
    """Turn a population label into a safe, compact column-name fragment.

    e.g. ``"IBA1+ RAMP1+"`` -> ``"IBA1+RAMP1+"``. Only whitespace is
    stripped -- ``+``/``-`` are preserved since they are meaningful and
    already safe in CSV column headers.
    """
    return re.sub(r"\s+", "", str(label))


def compute_nearest_neighbor_distances(
    source_coords: np.ndarray, target_coords: np.ndarray
) -> np.ndarray:
    """For each source point, compute the Euclidean distance to the nearest target point.

    Args:
        source_coords: (N, 2) array of (x, y) coordinates.
        target_coords: (M, 2) array of (x, y) coordinates to search for
            nearest neighbors within.

    Returns:
        1D array of length N with each source point's distance to its
        nearest target point. If ``target_coords`` or ``source_coords``
        is empty, returns an array of ``np.nan`` of length N (there is
        no meaningful nearest-neighbor distance with nothing to measure
        to/from).
    """
    source_coords = np.asarray(source_coords, dtype=float)
    target_coords = np.asarray(target_coords, dtype=float)
    n_source = source_coords.shape[0]

    if n_source == 0 or target_coords.shape[0] == 0:
        return np.full(n_source, np.nan)

    tree = cKDTree(target_coords)
    distances, _ = tree.query(source_coords, k=1)
    return distances


def _distance_summary(distances: np.ndarray) -> tuple:
    """Mean and median of the non-NaN entries of a distance array."""
    valid = distances[~np.isnan(distances)]
    if valid.size == 0:
        return None, None
    return float(np.mean(valid)), float(np.median(valid))


def _threshold_counts(distances: np.ndarray, thresholds: list) -> dict:
    """For each threshold, count/percentage of points within that distance.

    Percentage is relative to the total number of points in
    ``distances`` (including any with no valid nearest-neighbor
    distance, which never count as "within" any threshold).
    """
    n_total = distances.shape[0]
    valid = distances[~np.isnan(distances)]
    result = {}
    for t in thresholds:
        n_within = int(np.sum(valid <= t))
        percent = (100.0 * n_within / n_total) if n_total > 0 else 0.0
        result[t] = {"count": n_within, "percent": percent}
    return result


def compute_spatial_analysis(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    thresholds: Optional[list] = None,
    microns_per_pixel: Optional[float] = None,
) -> dict:
    """Compute nearest-neighbor spatial statistics between two cell populations.

    Args:
        coords_a: (N, 2) array of (x, y) pixel centroids for phenotype A
            cells (e.g. IBA1+ macrophages).
        coords_b: (M, 2) array of (x, y) pixel centroids for phenotype B
            cells (e.g. HuCD+ neurons).
        thresholds: Distance thresholds to report counts/percentages at.
            Defaults to :data:`DEFAULT_DISTANCE_THRESHOLDS` (10, 20, 50,
            100), interpreted in the active unit (see ``unit`` in the
            return value).
        microns_per_pixel: Optional spatial calibration factor. When
            provided, all distances are converted to microns; otherwise
            distances remain in pixels.

    Returns:
        Dict with:
            - ``unit``: ``"\u00b5m"`` if calibrated, else ``"px"``.
            - ``a_to_b_distances`` / ``b_to_a_distances``: 1D arrays
              (length N / M) of each cell's distance to its nearest
              cell in the other population, in the active unit.
            - ``mean_a_to_b`` / ``median_a_to_b`` / ``mean_b_to_a`` /
              ``median_b_to_a``: summary statistics (``None`` if the
              relevant population is empty).
            - ``n_a`` / ``n_b``: population sizes.
            - ``threshold_counts_a``: dict ``{threshold: {"count":
              int, "percent": float}}`` -- how many/what percent of A
              cells are within each threshold distance of the nearest
              B cell.
            - ``threshold_counts_b``: same, for B cells relative to A.
    """
    thresholds = thresholds if thresholds is not None else DEFAULT_DISTANCE_THRESHOLDS
    scale = microns_per_pixel if microns_per_pixel and microns_per_pixel > 0 else 1.0
    unit = "\u00b5m" if microns_per_pixel and microns_per_pixel > 0 else "px"

    a_to_b = compute_nearest_neighbor_distances(coords_a, coords_b) * scale
    b_to_a = compute_nearest_neighbor_distances(coords_b, coords_a) * scale

    mean_a_to_b, median_a_to_b = _distance_summary(a_to_b)
    mean_b_to_a, median_b_to_a = _distance_summary(b_to_a)

    return {
        "unit": unit,
        "a_to_b_distances": a_to_b,
        "b_to_a_distances": b_to_a,
        "mean_a_to_b": mean_a_to_b,
        "median_a_to_b": median_a_to_b,
        "mean_b_to_a": mean_b_to_a,
        "median_b_to_a": median_b_to_a,
        "n_a": int(coords_a.shape[0]),
        "n_b": int(coords_b.shape[0]),
        "threshold_counts_a": _threshold_counts(a_to_b, thresholds),
        "threshold_counts_b": _threshold_counts(b_to_a, thresholds),
    }


def summarize_distances(distances: np.ndarray, thresholds: Optional[list] = None) -> dict:
    """Summarize an arbitrary array of nearest-neighbor distances.

    Generalizes the per-direction summary used inside
    :func:`compute_spatial_analysis` so it can also be applied to a
    distance array assembled some other way -- for example, batch
    processing concatenates each image's *already correctly computed*
    per-image nearest-neighbor distances into one array to report an
    experiment-wide distribution, without ever comparing coordinates
    across different images.

    Args:
        distances: 1D array of nearest-neighbor distances (may contain
            NaN for cells with no valid target).
        thresholds: Distance thresholds to report counts/percentages
            at. Defaults to :data:`DEFAULT_DISTANCE_THRESHOLDS`.

    Returns:
        Dict with ``mean``, ``median``, ``n`` (total count including
        any NaN entries), and ``threshold_counts`` (dict ``{threshold:
        {"count": int, "percent": float}}``).
    """
    thresholds = thresholds if thresholds is not None else DEFAULT_DISTANCE_THRESHOLDS
    distances = np.asarray(distances, dtype=float)
    mean_d, median_d = _distance_summary(distances)
    return {
        "mean": mean_d,
        "median": median_d,
        "n": int(distances.shape[0]),
        "threshold_counts": _threshold_counts(distances, thresholds),
    }


# ---------------------------------------------------------------------------
# Batch processing: cross-image group summaries
# ---------------------------------------------------------------------------


def build_group_summary(
    df: pd.DataFrame,
    label: str,
    phenotype_defs: Optional[list] = None,
    image_area_pixels: Optional[int] = None,
    microns_per_pixel: Optional[float] = None,
) -> dict:
    """Build one flat summary row for a group of cells.

    Used for both per-image summary rows (``df`` = one image's cells)
    and a single combined experiment-level row (``df`` = every cell
    from every image), so the two summary tables share identical
    columns and computation logic. This is also the row format
    consumed by the results dashboard (see ``dashboard.py``).

    Args:
        df: Measurements DataFrame for this group. May include
            ``{marker}_Status``, ``Phenotype_*``, and/or ``Mean_*``
            (per-channel fluorescence) columns.
        label: Identifier for this row (e.g. an image filename, or
            ``"ALL IMAGES (combined)"``).
        phenotype_defs: Optional list of phenotype dicts (as produced
            by the phenotype builder), used to recover each
            phenotype's original, nicely-spaced display label.
        image_area_pixels: Optional total pixel area of the source
            image (e.g. ``height * width``). When provided (together
            with ``microns_per_pixel`` if calibrated), a cell-density
            column is added.
        microns_per_pixel: Optional spatial calibration factor, used
            with ``image_area_pixels`` to report density in cells per
            mm² instead of cells per 1000 px².

    Returns:
        A flat dict with ``Group``, ``N_cells``, area/intensity
        summary stats, ``N_{marker}+``/``Percent_{marker}+`` for every
        classified marker, ``N_{phenotype}``/``Percent_{phenotype}``
        for every defined phenotype, ``ImageMean_{marker}`` (the
        average of that marker's per-cell mean intensity across this
        group -- i.e. this group's overall marker intensity) for every
        measured channel, and (if ``image_area_pixels`` was given) a
        cell-density column.
    """
    base = summary_statistics(df)
    row = {
        "Group": label,
        "N_cells": base["n_cells"],
        "Mean_area_px": base["mean_area"],
        "Median_area_px": base["median_area"],
    }
    if base.get("mean_area_um2") is not None:
        row["Mean_area_um2"] = base["mean_area_um2"]
        row["Median_area_um2"] = base["median_area_um2"]
    if base.get("mean_intensity") is not None:
        row["Mean_intensity"] = base["mean_intensity"]
        row["Median_intensity"] = base["median_intensity"]

    n_total = len(df)

    # This group's overall intensity for every measured fluorescence
    # channel: the average of each cell's own mean intensity for that
    # channel (distinct from the per-cell "Mean_{marker}" column, hence
    # the "ImageMean_" prefix at this group/image level).
    for col in df.columns:
        if col.startswith("Mean_") and n_total > 0:
            marker = col[len("Mean_"):]
            row[f"ImageMean_{marker}"] = float(df[col].mean())

    for col in df.columns:
        if col.endswith("_Status") and n_total > 0:
            marker = col[: -len("_Status")]
            n_pos = int((df[col] == "Positive").sum())
            row[f"N_{marker}+"] = n_pos
            row[f"Percent_{marker}+"] = round(100.0 * n_pos / n_total, 1)

    label_by_column = {
        phenotype_column_name(p["constraints"]): p["label"] for p in (phenotype_defs or [])
    }
    for col in df.columns:
        if col.startswith("Phenotype_") and n_total > 0:
            pretty = label_by_column.get(col, col[len("Phenotype_"):])
            n_yes = int((df[col] == "Yes").sum())
            row[f"N_{pretty}"] = n_yes
            row[f"Percent_{pretty}"] = round(100.0 * n_yes / n_total, 1)

    if image_area_pixels and image_area_pixels > 0:
        if microns_per_pixel and microns_per_pixel > 0:
            area_mm2 = (image_area_pixels * microns_per_pixel**2) / 1e6
            if area_mm2 > 0:
                row["Cell_Density_per_mm2"] = round(base["n_cells"] / area_mm2, 2)
        else:
            area_kpx2 = image_area_pixels / 1000.0
            if area_kpx2 > 0:
                row["Cell_Density_per_1000px2"] = round(base["n_cells"] / area_kpx2, 2)

    return row
