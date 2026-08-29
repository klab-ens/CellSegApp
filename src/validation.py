"""
validation.py
--------------
Scientific validation harness for the measurement pipeline.

Generates synthetic microscopy images with fully known ground truth
(object count, size, location, fluorescence intensity), runs the
application's *actual* measurement functions on them, and reports
quantitative error against that ground truth for every metric the app
computes: cell count, area, centroid, fluorescence intensity, and
nearest-neighbor distance.

This exists so the app's numbers can be trusted, not just its code
reviewed. See also tests/test_validation.py, which runs this
automatically as part of the test suite.

Two validation tiers, since Cellpose-SAM's pretrained weights require
network access that may not be available in every environment:

1. Measurement-pipeline validation (:func:`validate_measurement_pipeline`,
   :func:`validate_spatial_measurements`) -- always runs, no network or
   GPU required. A synthetic image is built together with its *exact*
   ground-truth label mask (both derived from the same synthetic-cell
   parameters, so they correspond perfectly by construction, with zero
   segmentation uncertainty). The application's own ``measurements.py``
   functions run directly on this known mask. This isolates and
   validates the measurement math itself -- regionprops usage,
   calibration conversion, per-channel intensity extraction, spatial
   distance computation -- independent of whether Cellpose can
   perfectly segment the image. Nearest-neighbor ground truth is
   computed independently (via ``scipy.spatial.distance.cdist``, a
   different code path than the app's ``cKDTree``-based search), not
   just re-derived from the function under test.

2. Full-pipeline validation (:func:`validate_full_pipeline`) --
   best-effort. If Cellpose-SAM is available, it is additionally run
   on the same synthetic image, and the *detected* cell count is
   compared to ground truth. Skipped, with a clear reason, when
   Cellpose-SAM is unavailable (e.g. no network access to download
   pretrained weights) -- this is an environment limitation, not a
   failure of the app.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from skimage.draw import disk

from src import measurements, segmentation, vitaminp_backend

# Default error tolerances for the noise-free (exact) validation case.
# Area/centroid/intensity should match ground truth essentially exactly
# when there is no pixel noise, since both are derived from the same
# rasterized disk; small tolerances here only accommodate floating
# point rounding, not real discrepancies.
DEFAULT_TOLERANCES = {
    "cell_count": 0,  # exact match required
    "area_pixels": 1e-6,
    "centroid_px": 0.01,
    "intensity": 1e-6,
    "nn_distance": 1e-6,
}


@dataclasses.dataclass
class SyntheticCell:
    """One synthetic cell's exact, known ground-truth properties.

    Attributes:
        cell_id: Label value used for this cell in the ground-truth
            mask (matches the label ``measurements.compute_measurements``
            will report as ``cell_id`` for the same object).
        intended_center_x, intended_center_y: The (x, y) pixel
            coordinate the cell was placed at when generating the
            image, before rasterization.
        true_centroid_x, true_centroid_y: The *exact* centroid of the
            rasterized disk (the mean coordinate of its actual pixels)
            -- this, not the intended center, is the correct ground
            truth to compare a centroid measurement against, since
            discretizing a circle onto a pixel grid can shift its
            centroid by a small sub-pixel amount.
        radius: Intended radius in pixels.
        area_pixels: Exact pixel count of the rasterized disk.
        intensities: ``{channel_name: fill_value}`` -- "segmentation"
            is always present (the channel used for segmentation); any
            other keys are additional fluorescence channels.
        group: Optional group label (e.g. ``"A"``/``"B"``) used for
            nearest-neighbor spatial validation.
    """

    cell_id: int
    intended_center_x: float
    intended_center_y: float
    true_centroid_x: float
    true_centroid_y: float
    radius: float
    area_pixels: int
    intensities: dict
    group: Optional[str] = None


@dataclasses.dataclass
class SyntheticDataset:
    """A generated synthetic image together with its exact ground truth."""

    image: np.ndarray  # 2D segmentation-channel image
    mask: np.ndarray  # 2D ground-truth integer label mask (0 = background)
    cells: list  # list[SyntheticCell]
    extra_channels: dict  # {channel_name: 2D array}
    microns_per_pixel: Optional[float] = None


def generate_synthetic_dataset(
    n_cells: int = 15,
    image_shape: tuple = (512, 512),
    radius_range: tuple = (8.0, 16.0),
    intensity_range: tuple = (2000.0, 8000.0),
    background_level: float = 200.0,
    noise_std: float = 0.0,
    microns_per_pixel: Optional[float] = None,
    extra_channel_names: Optional[list] = None,
    min_separation_margin: float = 4.0,
    groups: Optional[list] = None,
    seed: Optional[int] = 0,
    max_attempts_per_cell: int = 20000,
) -> SyntheticDataset:
    """Generate a synthetic microscopy image with fully known ground truth.

    Cells are placed as non-overlapping filled disks via rejection
    sampling, so no two cells ever touch or overlap -- this keeps
    "known number of cells" unambiguous, since touching objects would
    merge into a single connected component in the ground-truth mask
    (which would corrupt the very ground truth this function exists to
    provide). Each cell gets an independently drawn radius and, for the
    segmentation channel and every requested extra channel, an
    independently drawn but exactly known constant fill intensity, plus
    optional Gaussian pixel noise for realism.

    Args:
        n_cells: Number of synthetic cells to place.
        image_shape: (height, width) in pixels.
        radius_range: (min, max) cell radius in pixels, drawn uniformly
            per cell. Use a fixed value (e.g. ``(6.0, 6.0)``) for cells
            of identical, exactly known size.
        intensity_range: (min, max) per-cell, per-channel fill
            intensity, drawn uniformly (before adding noise).
        background_level: Constant background pixel value outside cells.
        noise_std: Standard deviation of independent Gaussian noise
            added to every pixel. ``0`` (the default) gives a perfectly
            uniform fill within each cell, letting validation assert
            essentially exact matches -- the strongest, cleanest check
            of the measurement code itself. A modest positive value
            (e.g. 50-200 for a 2000-8000 intensity range) is more
            realistic but requires a statistically-aware tolerance
            (see :func:`validate_measurement_pipeline`).
        microns_per_pixel: Optional spatial calibration to attach to
            the dataset, for validating calibrated (µm) measurements.
        extra_channel_names: Names of additional fluorescence channels
            to generate (each with independently drawn intensities per
            cell), besides the main segmentation-channel image.
        min_separation_margin: Minimum gap (pixels) enforced between
            any two cells' edges, on top of their radii, so they never
            touch even after rasterization.
        groups: Optional list of length ``n_cells`` assigning each
            cell a group label (e.g. ``["A", "A", "B", "B"]``), used
            for nearest-neighbor spatial validation.
        seed: Random seed for reproducible generation.
        max_attempts_per_cell: Maximum rejection-sampling attempts
            before giving up on placing one more non-overlapping cell.

    Returns:
        A populated :class:`SyntheticDataset`.

    Raises:
        ValueError: if ``n_cells`` non-overlapping disks could not be
            placed within ``image_shape`` (too many/too large cells
            requested for the available space), or if ``groups`` is
            given with the wrong length.
    """
    if groups is not None and len(groups) != n_cells:
        raise ValueError(
            f"groups must have length n_cells ({n_cells}), got {len(groups)}"
        )

    rng = np.random.default_rng(seed)
    height, width = image_shape

    placed_centers = []  # (y, x, radius)
    radii = []
    for _ in range(n_cells):
        radius = float(rng.uniform(*radius_range))
        placed = False
        for _ in range(max_attempts_per_cell):
            y = rng.uniform(radius, height - radius)
            x = rng.uniform(radius, width - radius)
            ok = True
            for (py, px, pr) in placed_centers:
                min_dist = radius + pr + min_separation_margin
                if (y - py) ** 2 + (x - px) ** 2 < min_dist**2:
                    ok = False
                    break
            if ok:
                placed_centers.append((y, x, radius))
                radii.append(radius)
                placed = True
                break
        if not placed:
            raise ValueError(
                f"Could not place {n_cells} non-overlapping cells in a "
                f"{image_shape} image with radius_range={radius_range}. "
                "Try a larger image, fewer cells, or smaller radii."
            )

    mask = np.zeros(image_shape, dtype=np.int32)
    image = np.full(image_shape, background_level, dtype=np.float64)
    extra_channel_names = extra_channel_names or []
    extra_channels = {
        name: np.full(image_shape, background_level, dtype=np.float64)
        for name in extra_channel_names
    }

    cells = []
    for i, (y, x, radius) in enumerate(placed_centers, start=1):
        rr, cc = disk((y, x), radius, shape=image_shape)
        mask[rr, cc] = i

        # Round to the nearest integer at draw time (rather than after
        # the final uint16 cast below) so the recorded ground-truth
        # intensity exactly matches what ends up in the quantized
        # image -- otherwise the unavoidable float->uint16 truncation
        # would silently introduce a spurious "measurement error" of up
        # to 1.0 intensity unit that has nothing to do with the
        # measurement code being validated.
        seg_intensity = float(round(rng.uniform(*intensity_range)))
        image[rr, cc] = seg_intensity
        intensities = {"segmentation": seg_intensity}
        for name in extra_channel_names:
            value = float(round(rng.uniform(*intensity_range)))
            extra_channels[name][rr, cc] = value
            intensities[name] = value

        cells.append(
            SyntheticCell(
                cell_id=i,
                intended_center_x=x,
                intended_center_y=y,
                true_centroid_x=float(np.mean(cc)),
                true_centroid_y=float(np.mean(rr)),
                radius=radius,
                area_pixels=int(rr.shape[0]),
                intensities=intensities,
                group=groups[i - 1] if groups is not None else None,
            )
        )

    if noise_std > 0:
        image = image + rng.normal(0, noise_std, size=image_shape)
        for name in extra_channels:
            extra_channels[name] = extra_channels[name] + rng.normal(
                0, noise_std, size=image_shape
            )

    image = np.clip(image, 0, 65535).astype(np.uint16)
    extra_channels = {
        name: np.clip(arr, 0, 65535).astype(np.uint16)
        for name, arr in extra_channels.items()
    }

    return SyntheticDataset(
        image=image,
        mask=mask,
        cells=cells,
        extra_channels=extra_channels,
        microns_per_pixel=microns_per_pixel,
    )


@dataclasses.dataclass
class MetricValidation:
    """Ground-truth-vs-measured comparison for one metric, across all cells."""

    metric_name: str
    unit: str
    n: int
    ground_truth: np.ndarray
    measured: np.ndarray
    absolute_error: np.ndarray
    mean_absolute_error: float
    max_absolute_error: float
    tolerance: float
    passed: bool


def _make_metric(
    metric_name: str, unit: str, ground_truth: np.ndarray, measured: np.ndarray, tolerance: float
) -> MetricValidation:
    ground_truth = np.asarray(ground_truth, dtype=float)
    measured = np.asarray(measured, dtype=float)
    absolute_error = np.abs(ground_truth - measured)
    max_err = float(np.max(absolute_error)) if absolute_error.size else 0.0
    mean_err = float(np.mean(absolute_error)) if absolute_error.size else 0.0
    return MetricValidation(
        metric_name=metric_name,
        unit=unit,
        n=int(ground_truth.size),
        ground_truth=ground_truth,
        measured=measured,
        absolute_error=absolute_error,
        mean_absolute_error=mean_err,
        max_absolute_error=max_err,
        tolerance=tolerance,
        passed=bool(max_err <= tolerance),
    )


@dataclasses.dataclass
class ValidationReport:
    """A complete validation run: one :class:`MetricValidation` per
    checked metric, plus an overall pass/fail verdict."""

    metrics: dict  # {metric_key: MetricValidation}
    passed: bool
    warnings: list
    n_cells_ground_truth: int
    n_cells_measured: int


def validate_measurement_pipeline(
    dataset: SyntheticDataset,
    tolerances: Optional[dict] = None,
) -> ValidationReport:
    """Validate cell count, area, centroid, and intensity measurements.

    Runs the application's real ``measurements.compute_measurements``
    on ``dataset``'s exact ground-truth mask and intensity image(s),
    then compares every measured value to the corresponding known
    ground truth, per cell (cells are matched by ``cell_id``, which is
    identical between the ground-truth mask's labels and the
    synthetic cell list by construction).

    Args:
        dataset: A :class:`SyntheticDataset` from
            :func:`generate_synthetic_dataset`.
        tolerances: Optional overrides for entries in
            :data:`DEFAULT_TOLERANCES` (e.g. a looser ``"intensity"``
            tolerance when the dataset includes pixel noise).

    Returns:
        A :class:`ValidationReport` covering cell count, area,
        centroid (reported as Euclidean pixel error), the segmentation
        channel's mean intensity, and every extra channel's mean
        intensity.
    """
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    warnings: list = []

    df = measurements.compute_measurements(
        dataset.mask,
        intensity_image=dataset.image,
        microns_per_pixel=dataset.microns_per_pixel,
        extra_channel_images=dataset.extra_channels,
    )

    n_gt = len(dataset.cells)
    n_measured = len(df)

    metrics = {
        "cell_count": _make_metric(
            "Cell count", "cells", [n_gt], [n_measured], tol["cell_count"]
        )
    }

    if n_measured != n_gt:
        warnings.append(
            f"Ground truth has {n_gt} cell(s) but {n_measured} were measured -- "
            "per-cell metrics (area, centroid, intensity) cannot be safely "
            "aligned and were skipped."
        )
        return ValidationReport(
            metrics=metrics,
            passed=False,
            warnings=warnings,
            n_cells_ground_truth=n_gt,
            n_cells_measured=n_measured,
        )

    if n_measured == 0:
        # n_gt == n_measured == 0: a trivial but genuine match (an empty
        # image correctly produced no measurements) -- there is nothing
        # further to compare, but this is not a failure.
        return ValidationReport(
            metrics=metrics,
            passed=metrics["cell_count"].passed,
            warnings=warnings,
            n_cells_ground_truth=n_gt,
            n_cells_measured=n_measured,
        )

    df = df.set_index("cell_id")
    gt_by_id = {c.cell_id: c for c in dataset.cells}
    ordered_ids = sorted(gt_by_id.keys())
    missing = [i for i in ordered_ids if i not in df.index]
    if missing:
        warnings.append(
            f"Cell id(s) {missing} present in ground truth but missing from "
            "measurements -- per-cell metrics were skipped."
        )
        return ValidationReport(
            metrics=metrics,
            passed=False,
            warnings=warnings,
            n_cells_ground_truth=n_gt,
            n_cells_measured=n_measured,
        )

    df = df.loc[ordered_ids]

    gt_area = [gt_by_id[i].area_pixels for i in ordered_ids]
    metrics["area"] = _make_metric(
        "Area", "px\u00b2", gt_area, df["area_pixels"].to_numpy(), tol["area_pixels"]
    )

    gt_cx = np.array([gt_by_id[i].true_centroid_x for i in ordered_ids])
    gt_cy = np.array([gt_by_id[i].true_centroid_y for i in ordered_ids])
    measured_cx = df["centroid_x"].to_numpy()
    measured_cy = df["centroid_y"].to_numpy()
    centroid_error = np.sqrt((gt_cx - measured_cx) ** 2 + (gt_cy - measured_cy) ** 2)
    metrics["centroid"] = _make_metric(
        "Centroid", "px", np.zeros_like(centroid_error), centroid_error, tol["centroid_px"]
    )

    gt_intensity = [gt_by_id[i].intensities["segmentation"] for i in ordered_ids]
    metrics["intensity"] = _make_metric(
        "Mean intensity (segmentation channel)",
        "a.u.",
        gt_intensity,
        df["mean_intensity"].to_numpy(),
        tol["intensity"],
    )

    for name in dataset.extra_channels:
        safe_name = measurements.sanitize_channel_name(name)
        col = f"Mean_{safe_name}"
        if col not in df.columns:
            warnings.append(f"Expected column '{col}' for channel '{name}' not found.")
            continue
        gt_vals = [gt_by_id[i].intensities[name] for i in ordered_ids]
        metrics[f"intensity_{name}"] = _make_metric(
            f"Mean intensity ({name})", "a.u.", gt_vals, df[col].to_numpy(), tol["intensity"]
        )

    overall_passed = all(m.passed for m in metrics.values())
    return ValidationReport(
        metrics=metrics,
        passed=overall_passed,
        warnings=warnings,
        n_cells_ground_truth=n_gt,
        n_cells_measured=n_measured,
    )


def validate_spatial_measurements(
    n_a: int = 8,
    n_b: int = 8,
    image_shape: tuple = (512, 512),
    radius: float = 6.0,
    microns_per_pixel: Optional[float] = None,
    seed: Optional[int] = 1,
    tolerance: Optional[float] = None,
) -> ValidationReport:
    """Validate nearest-neighbor spatial distance measurements.

    Places two groups ("A"/"B") of non-overlapping synthetic cells at
    known positions, computes an *independent* ground-truth nearest-
    neighbor distance for every cell via ``scipy.spatial.distance.cdist``
    (a different code path than the application's ``cKDTree``-based
    ``measurements.compute_nearest_neighbor_distances``), and compares
    that ground truth to the actual
    ``measurements.compute_spatial_analysis`` output.

    Args:
        n_a, n_b: Number of cells in each group.
        image_shape: (height, width) in pixels.
        radius: Fixed cell radius in pixels (identical for all cells,
            since size isn't what this check validates).
        microns_per_pixel: Optional calibration, to also validate that
            distances are correctly converted to microns.
        seed: Random seed for reproducible generation.
        tolerance: Maximum allowed absolute distance error (same unit
            as the output -- µm if calibrated, else px). Defaults to
            :data:`DEFAULT_TOLERANCES`\\ ``["nn_distance"]``.

    Returns:
        A :class:`ValidationReport` with two metrics: ``a_to_b`` and
        ``b_to_a`` nearest-neighbor distance error.
    """
    tolerance = DEFAULT_TOLERANCES["nn_distance"] if tolerance is None else tolerance
    groups = ["A"] * n_a + ["B"] * n_b
    dataset = generate_synthetic_dataset(
        n_cells=n_a + n_b,
        image_shape=image_shape,
        radius_range=(radius, radius),
        noise_std=0.0,
        microns_per_pixel=microns_per_pixel,
        groups=groups,
        seed=seed,
    )

    coords_a = np.array(
        [[c.true_centroid_x, c.true_centroid_y] for c in dataset.cells if c.group == "A"]
    )
    coords_b = np.array(
        [[c.true_centroid_x, c.true_centroid_y] for c in dataset.cells if c.group == "B"]
    )

    scale = microns_per_pixel if microns_per_pixel else 1.0
    dmat = cdist(coords_a, coords_b) * scale
    gt_a_to_b = dmat.min(axis=1) if dmat.size else np.array([])
    gt_b_to_a = dmat.min(axis=0) if dmat.size else np.array([])

    result = measurements.compute_spatial_analysis(
        coords_a, coords_b, microns_per_pixel=microns_per_pixel
    )

    unit = result["unit"]
    metrics = {
        "a_to_b": _make_metric(
            "Nearest-neighbor distance (A\u2192B)",
            unit,
            gt_a_to_b,
            result["a_to_b_distances"],
            tolerance,
        ),
        "b_to_a": _make_metric(
            "Nearest-neighbor distance (B\u2192A)",
            unit,
            gt_b_to_a,
            result["b_to_a_distances"],
            tolerance,
        ),
    }
    overall_passed = all(m.passed for m in metrics.values())
    return ValidationReport(
        metrics=metrics,
        passed=overall_passed,
        warnings=[],
        n_cells_ground_truth=n_a + n_b,
        n_cells_measured=n_a + n_b,
    )


def validate_full_pipeline(
    dataset: SyntheticDataset,
    model_name: str = "cpsam",
    use_gpu: bool = False,
    count_tolerance: int = 1,
) -> dict:
    """Best-effort: run real Cellpose-SAM segmentation and compare
    the *detected* cell count to ground truth.

    This is a secondary check on top of
    :func:`validate_measurement_pipeline`: it tests whether Cellpose-SAM
    can actually recover the known object count from the synthetic
    image, rather than assuming a perfect mask. It requires network
    access (to fetch pretrained weights on first use) and is skipped
    gracefully -- not treated as a failure -- when Cellpose-SAM is
    unavailable in the current environment.

    Args:
        dataset: A :class:`SyntheticDataset` from
            :func:`generate_synthetic_dataset`.
        model_name: Which pretrained Cellpose model to use.
        use_gpu: Whether to run on GPU if available.
        count_tolerance: Maximum allowed difference between detected
            and ground-truth cell count to still count as "passed".

    Returns:
        ``{"available": False, "reason": str}`` if Cellpose-SAM could
        not be loaded/run; otherwise ``{"available": True,
        "detected_count": int, "ground_truth_count": int,
        "count_error": int, "passed": bool}``.
    """
    available, reason = segmentation.is_cellpose_available()
    if not available:
        return {"available": False, "reason": reason}

    try:
        model = segmentation.load_model(use_gpu=use_gpu, model_name=model_name)
        result = segmentation.run_segmentation(model, dataset.image)
    except segmentation.SegmentationUnavailableError as exc:
        return {"available": False, "reason": str(exc)}

    gt_count = len(dataset.cells)
    detected_count = result.n_cells
    count_error = abs(detected_count - gt_count)
    return {
        "available": True,
        "detected_count": detected_count,
        "ground_truth_count": gt_count,
        "count_error": count_error,
        "passed": count_error <= count_tolerance,
    }


def validate_vitaminp_mif_pipeline(
    dataset: SyntheticDataset,
    membrane_channel_name: str,
    model_type: str = "flex",
    branch: str = "mif_cell",
    device: str = "cpu",
    count_tolerance: int = 1,
) -> dict:
    """Best-effort: run real VitaminP MIF segmentation and compare the
    *detected* cell count to ground truth.

    Mirrors :func:`validate_full_pipeline`, but for the VitaminP MIF
    backend instead of Cellpose-SAM: it tests whether VitaminP can
    actually recover the known object count from the synthetic image's
    nuclear + membrane channels, rather than assuming a perfect mask.
    Requires network access (to fetch pretrained weights on first use)
    and is skipped gracefully -- not treated as a failure -- when
    VitaminP is unavailable in the current environment.

    VitaminP's H&E mode is intentionally not covered here: it needs a
    realistic brightfield histology image, not a synthetic fluorescence
    blob image, so validating it would require a fundamentally
    different synthetic-image generator than the one this module
    provides.

    Args:
        dataset: A :class:`SyntheticDataset` from
            :func:`generate_synthetic_dataset`, generated with at least
            one entry in ``extra_channel_names`` to serve as the
            membrane channel (the dataset's main ``image`` is used as
            the nuclear channel).
        membrane_channel_name: Which of ``dataset.extra_channels`` to
            use as the membrane channel.
        model_type: Which VitaminP model to use (only ``"flex"`` is
            supported for single-modality MIF input).
        branch: ``"mif_nuclei"`` or ``"mif_cell"``.
        device: ``"cuda"`` or ``"cpu"``.
        count_tolerance: Maximum allowed difference between detected
            and ground-truth cell count to still count as "passed".

    Returns:
        ``{"available": False, "reason": str}`` if VitaminP could not
        be loaded/run; otherwise ``{"available": True,
        "detected_count": int, "ground_truth_count": int,
        "count_error": int, "passed": bool}``.

    Raises:
        KeyError: if ``membrane_channel_name`` isn't in
            ``dataset.extra_channels`` (i.e. the dataset wasn't
            generated with a suitable extra channel).
    """
    if membrane_channel_name not in dataset.extra_channels:
        raise KeyError(
            f"'{membrane_channel_name}' not found in dataset.extra_channels "
            f"({list(dataset.extra_channels.keys())}). Generate the dataset "
            f"with extra_channel_names=['{membrane_channel_name}'] first."
        )

    available, reason = vitaminp_backend.is_vitaminp_available()
    if not available:
        return {"available": False, "reason": reason}

    try:
        model = vitaminp_backend.load_vitaminp_model(model_type, device=device)
        result = vitaminp_backend.run_mif_segmentation(
            model,
            nuclear_image=dataset.image,
            membrane_images=[dataset.extra_channels[membrane_channel_name]],
            branch=branch,
            device=device,
            target_mpp=dataset.microns_per_pixel,
        )
    except vitaminp_backend.VitaminPUnavailableError as exc:
        return {"available": False, "reason": str(exc)}

    gt_count = len(dataset.cells)
    detected_count = result.n_cells
    count_error = abs(detected_count - gt_count)
    return {
        "available": True,
        "detected_count": detected_count,
        "ground_truth_count": gt_count,
        "count_error": count_error,
        "passed": count_error <= count_tolerance,
    }


def report_to_dataframe(report: ValidationReport) -> pd.DataFrame:
    """Flatten a :class:`ValidationReport` into a summary table.

    Returns:
        DataFrame with one row per validated metric: ``Metric``,
        ``Unit``, ``N``, ``Mean_Ground_Truth``, ``Mean_Measured``,
        ``Mean_Abs_Error``, ``Max_Abs_Error``, ``Tolerance``, ``Passed``.
    """
    rows = []
    for m in report.metrics.values():
        rows.append(
            {
                "Metric": m.metric_name,
                "Unit": m.unit,
                "N": m.n,
                "Mean_Ground_Truth": round(float(np.mean(m.ground_truth)), 4) if m.n else None,
                "Mean_Measured": round(float(np.mean(m.measured)), 4) if m.n else None,
                "Mean_Abs_Error": round(m.mean_absolute_error, 6),
                "Max_Abs_Error": round(m.max_absolute_error, 6),
                "Tolerance": m.tolerance,
                "Passed": m.passed,
            }
        )
    return pd.DataFrame(rows)
