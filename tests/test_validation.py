"""
tests/test_validation.py
-------------------------
Automated scientific validation tests: generates synthetic microscopy
images with fully known ground truth and asserts that the application's
real measurement pipeline reproduces that ground truth within
tolerance, for every quantity the app reports -- cell count, area,
centroid, fluorescence intensity, and nearest-neighbor distance.

Run with:  pytest tests/test_validation.py -v

These tests are the project's primary defense against silent
regressions in the measurement math (e.g. a wrong calibration exponent,
an accidentally normalized intensity image, or a channel mix-up) --
the kind of bug that produces plausible-looking but scientifically
wrong numbers without ever raising an exception. Several tests below
deliberately inject a known error and assert that validation correctly
*fails* -- a validation suite that cannot detect a real problem is not
trustworthy, so that capability is tested directly, not assumed.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src import measurements, segmentation, validation, vitaminp_backend


# ---------------------------------------------------------------------------
# Synthetic data generation itself
# ---------------------------------------------------------------------------


class TestSyntheticDataGeneration:
    def test_produces_exact_requested_cell_count(self):
        dataset = validation.generate_synthetic_dataset(n_cells=12, image_shape=(256, 256), seed=0)
        assert len(dataset.cells) == 12
        unique_labels = set(np.unique(dataset.mask)) - {0}
        assert unique_labels == set(range(1, 13))

    def test_cells_never_overlap_or_touch(self):
        # If any two synthetic cells touched, they would merge into one
        # connected component, silently corrupting "known number of
        # cells" -- assert the mask has exactly as many components as
        # requested, using a fully independent connectivity check.
        from scipy import ndimage as ndi

        dataset = validation.generate_synthetic_dataset(
            n_cells=25, image_shape=(400, 400), radius_range=(6, 14), seed=1
        )
        _, n_components = ndi.label(dataset.mask > 0)
        assert n_components == 25

    def test_reproducible_with_fixed_seed(self):
        d1 = validation.generate_synthetic_dataset(n_cells=10, image_shape=(200, 200), seed=42)
        d2 = validation.generate_synthetic_dataset(n_cells=10, image_shape=(200, 200), seed=42)
        assert np.array_equal(d1.mask, d2.mask)
        assert np.array_equal(d1.image, d2.image)

    def test_different_seeds_produce_different_data(self):
        d1 = validation.generate_synthetic_dataset(n_cells=10, image_shape=(200, 200), seed=1)
        d2 = validation.generate_synthetic_dataset(n_cells=10, image_shape=(200, 200), seed=2)
        assert not np.array_equal(d1.mask, d2.mask)

    def test_ground_truth_area_matches_actual_mask_pixel_count(self):
        dataset = validation.generate_synthetic_dataset(n_cells=15, image_shape=(300, 300), seed=3)
        for cell in dataset.cells:
            assert cell.area_pixels == int(np.sum(dataset.mask == cell.cell_id))

    def test_ground_truth_centroid_matches_actual_mask_pixel_mean(self):
        dataset = validation.generate_synthetic_dataset(n_cells=15, image_shape=(300, 300), seed=3)
        for cell in dataset.cells:
            rr, cc = np.where(dataset.mask == cell.cell_id)
            assert cell.true_centroid_y == pytest.approx(rr.mean())
            assert cell.true_centroid_x == pytest.approx(cc.mean())

    def test_raises_clear_error_when_cells_cannot_be_placed(self):
        with pytest.raises(ValueError, match="Could not place"):
            validation.generate_synthetic_dataset(
                n_cells=200, image_shape=(50, 50), radius_range=(15, 20), seed=0
            )

    def test_raises_on_mismatched_groups_length(self):
        with pytest.raises(ValueError, match="groups must have length"):
            validation.generate_synthetic_dataset(n_cells=5, groups=["A", "B"], seed=0)

    def test_zero_cells_produces_empty_but_valid_dataset(self):
        dataset = validation.generate_synthetic_dataset(n_cells=0, image_shape=(100, 100), seed=0)
        assert dataset.cells == []
        assert np.all(dataset.mask == 0)


# ---------------------------------------------------------------------------
# Measurement pipeline validation: the exact (noise-free) case
# ---------------------------------------------------------------------------


class TestMeasurementPipelineExact:
    """With zero pixel noise, every metric should match ground truth
    essentially exactly -- these are the strongest, cleanest checks of
    the measurement code, isolated from any segmentation uncertainty."""

    @pytest.fixture
    def dataset(self):
        return validation.generate_synthetic_dataset(
            n_cells=20,
            image_shape=(512, 512),
            radius_range=(8, 16),
            intensity_range=(2000, 8000),
            noise_std=0.0,
            seed=1,
        )

    def test_overall_validation_passes(self, dataset):
        report = validation.validate_measurement_pipeline(dataset)
        assert report.passed, f"Validation failed: {validation.report_to_dataframe(report)}"

    def test_cell_count_exact(self, dataset):
        report = validation.validate_measurement_pipeline(dataset)
        assert report.metrics["cell_count"].max_absolute_error == 0

    def test_area_exact(self, dataset):
        report = validation.validate_measurement_pipeline(dataset)
        assert report.metrics["area"].max_absolute_error == 0

    def test_centroid_within_subpixel_tolerance(self, dataset):
        report = validation.validate_measurement_pipeline(dataset)
        assert report.metrics["centroid"].max_absolute_error < 0.01

    def test_intensity_exact(self, dataset):
        report = validation.validate_measurement_pipeline(dataset)
        assert report.metrics["intensity"].max_absolute_error < 1e-9

    def test_multiple_extra_channels_and_calibration_together(self):
        dataset = validation.generate_synthetic_dataset(
            n_cells=15,
            image_shape=(400, 400),
            radius_range=(6, 12),
            intensity_range=(1000, 5000),
            noise_std=0.0,
            seed=7,
            microns_per_pixel=0.325,
            extra_channel_names=["IBA1", "HuCD"],
        )
        report = validation.validate_measurement_pipeline(dataset)
        assert report.passed
        assert "intensity_IBA1" in report.metrics
        assert "intensity_HuCD" in report.metrics
        assert report.metrics["intensity_IBA1"].max_absolute_error < 1e-9
        assert report.metrics["intensity_HuCD"].max_absolute_error < 1e-9


# ---------------------------------------------------------------------------
# Measurement pipeline validation: a realistic, noisy case
# ---------------------------------------------------------------------------


class TestMeasurementPipelineWithNoise:
    def test_passes_with_statistically_justified_tolerance(self):
        noise_std = 100.0
        min_radius = 10
        dataset = validation.generate_synthetic_dataset(
            n_cells=15,
            image_shape=(512, 512),
            radius_range=(min_radius, 14),
            intensity_range=(2000, 8000),
            noise_std=noise_std,
            seed=11,
        )
        # Standard error of a region's mean intensity ~ noise_std / sqrt(n_pixels);
        # use the smallest plausible region and a generous (6-sigma) safety factor.
        min_area = np.pi * min_radius**2
        tolerance = 6 * (noise_std / np.sqrt(min_area))
        report = validation.validate_measurement_pipeline(
            dataset, tolerances={"intensity": tolerance}
        )
        assert report.passed, f"Validation failed: {validation.report_to_dataframe(report)}"


# ---------------------------------------------------------------------------
# The validation framework must be able to detect real problems --
# these tests deliberately inject a known error and confirm it's caught.
# ---------------------------------------------------------------------------


class TestValidationDetectsInjectedErrors:
    def test_detects_corrupted_intensity_image(self):
        dataset = validation.generate_synthetic_dataset(n_cells=10, image_shape=(300, 300), seed=3)
        corrupted = copy.deepcopy(dataset)
        corrupted.image = np.clip(
            dataset.image.astype(np.int32) + 500, 0, 65535
        ).astype(np.uint16)

        report = validation.validate_measurement_pipeline(corrupted)
        assert report.passed is False
        assert report.metrics["intensity"].passed is False
        assert report.metrics["intensity"].mean_absolute_error == pytest.approx(500.0, abs=1e-6)

    def test_detects_missing_cell(self):
        dataset = validation.generate_synthetic_dataset(n_cells=10, image_shape=(300, 300), seed=3)
        corrupted = copy.deepcopy(dataset)
        corrupted.mask[corrupted.mask == dataset.cells[0].cell_id] = 0

        report = validation.validate_measurement_pipeline(corrupted)
        assert report.passed is False
        assert report.warnings

    def test_detects_wrong_calibration_exponent(self):
        # Simulate a hypothetical bug: area calibrated with power=1
        # (a length-scaling factor) instead of the correct power=2
        # (an area-scaling factor).
        dataset = validation.generate_synthetic_dataset(
            n_cells=10, image_shape=(300, 300), seed=3, microns_per_pixel=0.5
        )
        original_pairs = measurements._CALIBRATION_PAIRS
        measurements._CALIBRATION_PAIRS = [("area_pixels", "area_um2", 1)] + list(
            original_pairs[1:]
        )
        try:
            df = measurements.compute_measurements(
                dataset.mask, intensity_image=dataset.image, microns_per_pixel=0.5
            )
            correct_area_um2 = dataset.cells[0].area_pixels * (0.5**2)
            buggy_area_um2 = df.iloc[0]["area_um2"]
            assert abs(correct_area_um2 - buggy_area_um2) > 1.0
        finally:
            measurements._CALIBRATION_PAIRS = original_pairs

    def test_detects_nearest_neighbor_scaling_bug(self):
        original_fn = measurements.compute_nearest_neighbor_distances

        def buggy_nn(source_coords, target_coords):
            return original_fn(source_coords, target_coords) * 2.0

        measurements.compute_nearest_neighbor_distances = buggy_nn
        try:
            report = validation.validate_spatial_measurements(n_a=8, n_b=8, seed=5)
            assert report.passed is False
            assert report.metrics["a_to_b"].mean_absolute_error > 0
        finally:
            measurements.compute_nearest_neighbor_distances = original_fn


# ---------------------------------------------------------------------------
# Spatial / nearest-neighbor distance validation
# ---------------------------------------------------------------------------


class TestSpatialValidation:
    def test_uncalibrated_nearest_neighbor_matches_independent_reference(self):
        report = validation.validate_spatial_measurements(
            n_a=10, n_b=10, image_shape=(512, 512), radius=6.0, seed=5
        )
        assert report.passed
        assert report.metrics["a_to_b"].unit == "px"
        assert report.metrics["a_to_b"].max_absolute_error < 1e-6
        assert report.metrics["b_to_a"].max_absolute_error < 1e-6

    def test_calibrated_nearest_neighbor_matches_independent_reference(self):
        report = validation.validate_spatial_measurements(
            n_a=8, n_b=8, image_shape=(512, 512), radius=6.0, seed=6, microns_per_pixel=0.325
        )
        assert report.passed
        assert report.metrics["a_to_b"].unit == "\u00b5m"


# ---------------------------------------------------------------------------
# Full-pipeline (Cellpose-SAM) validation: best-effort, environment-dependent
# ---------------------------------------------------------------------------


class TestFullPipelineValidation:
    def test_gracefully_reports_unavailable_without_crashing(self):
        dataset = validation.generate_synthetic_dataset(n_cells=5, image_shape=(150, 150), seed=0)
        original_check = segmentation.is_cellpose_available
        segmentation.is_cellpose_available = lambda: (False, "no network access")
        try:
            result = validation.validate_full_pipeline(dataset)
            assert result["available"] is False
            assert "reason" in result
        finally:
            segmentation.is_cellpose_available = original_check

    def test_computes_count_error_when_available(self):
        dataset = validation.generate_synthetic_dataset(n_cells=10, image_shape=(200, 200), seed=1)

        class StubModel:
            def eval(self, image_2d, diameter=None, flow_threshold=0.4, cellprob_threshold=0.0):
                mask = np.zeros(image_2d.shape, dtype=np.int32)
                mask[5:15, 5:15] = 1
                mask[20:30, 20:30] = 2
                return mask, None, None

        original_check = segmentation.is_cellpose_available
        original_load = segmentation.load_model
        segmentation.is_cellpose_available = lambda: (True, "")
        segmentation.load_model = lambda use_gpu, model_name: StubModel()
        try:
            result = validation.validate_full_pipeline(dataset, count_tolerance=1)
            assert result["available"] is True
            assert result["detected_count"] == 2
            assert result["ground_truth_count"] == 10
            assert result["count_error"] == 8
            assert result["passed"] is False
        finally:
            segmentation.is_cellpose_available = original_check
            segmentation.load_model = original_load

    def test_real_cellpose_recovers_approximate_cell_count(self):
        """Best-effort: only meaningfully runs when Cellpose-SAM's actual
        pretrained weights can be fetched (needs network access on first
        use). ``is_cellpose_available()`` only confirms the packages are
        *importable*, not that the weights are reachable, so this test
        attempts the real run and skips gracefully -- rather than
        failing -- if weights turn out to be unavailable at runtime
        (e.g. an offline CI environment)."""
        dataset = validation.generate_synthetic_dataset(
            n_cells=8, image_shape=(512, 512), radius_range=(15, 25), seed=2
        )
        result = validation.validate_full_pipeline(dataset, count_tolerance=2)
        if not result["available"]:
            pytest.skip(f"Cellpose-SAM could not be run in this environment: {result['reason']}")
        assert result["passed"], (
            f"Cellpose-SAM detected {result['detected_count']} cells, "
            f"expected approximately {result['ground_truth_count']}"
        )


class TestVitaminPMifFullPipelineValidation:
    """Same coverage as TestFullPipelineValidation, for the VitaminP MIF
    backend -- VitaminP's H&E mode is intentionally not covered here,
    since it needs a realistic brightfield histology image rather than
    a synthetic fluorescence blob image (see
    validate_vitaminp_mif_pipeline's docstring)."""

    def test_raises_on_missing_membrane_channel(self):
        dataset = validation.generate_synthetic_dataset(n_cells=5, image_shape=(150, 150), seed=0)
        with pytest.raises(KeyError, match="not found in dataset.extra_channels"):
            validation.validate_vitaminp_mif_pipeline(dataset, membrane_channel_name="Membrane")

    def test_gracefully_reports_unavailable_without_crashing(self):
        dataset = validation.generate_synthetic_dataset(
            n_cells=5, image_shape=(150, 150), extra_channel_names=["Membrane"], seed=0
        )
        original_check = vitaminp_backend.is_vitaminp_available
        vitaminp_backend.is_vitaminp_available = lambda: (False, "no network access")
        try:
            result = validation.validate_vitaminp_mif_pipeline(dataset, membrane_channel_name="Membrane")
            assert result["available"] is False
            assert "reason" in result
        finally:
            vitaminp_backend.is_vitaminp_available = original_check

    def test_computes_count_error_when_available(self):
        dataset = validation.generate_synthetic_dataset(
            n_cells=10, image_shape=(200, 200), extra_channel_names=["Membrane"], seed=1
        )

        def fake_run_mif(model, nuclear_image, membrane_images, branch, device, target_mpp, **kwargs):
            mask = np.zeros(nuclear_image.shape, dtype=np.int32)
            mask[5:15, 5:15] = 1
            mask[20:30, 20:30] = 2
            return vitaminp_backend.VitaminPSegmentationResult(masks=mask, n_cells=2, branch_results={})

        original_avail = vitaminp_backend.is_vitaminp_available
        original_load = vitaminp_backend.load_vitaminp_model
        original_run = vitaminp_backend.run_mif_segmentation
        vitaminp_backend.is_vitaminp_available = lambda: (True, "")
        vitaminp_backend.load_vitaminp_model = lambda model_type, device="cpu": object()
        vitaminp_backend.run_mif_segmentation = fake_run_mif
        try:
            result = validation.validate_vitaminp_mif_pipeline(
                dataset, membrane_channel_name="Membrane", count_tolerance=1
            )
            assert result["available"] is True
            assert result["detected_count"] == 2
            assert result["ground_truth_count"] == 10
            assert result["count_error"] == 8
            assert result["passed"] is False
        finally:
            vitaminp_backend.is_vitaminp_available = original_avail
            vitaminp_backend.load_vitaminp_model = original_load
            vitaminp_backend.run_mif_segmentation = original_run

    def test_real_vitaminp_recovers_approximate_cell_count(self):
        """Best-effort: only meaningfully runs when VitaminP's actual
        pretrained weights can be fetched (needs network access on
        first use). Skips gracefully -- rather than failing -- if
        weights turn out to be unavailable at runtime (e.g. an offline
        CI environment)."""
        dataset = validation.generate_synthetic_dataset(
            n_cells=8,
            image_shape=(512, 512),
            radius_range=(15, 25),
            extra_channel_names=["Membrane"],
            seed=2,
        )
        result = validation.validate_vitaminp_mif_pipeline(
            dataset, membrane_channel_name="Membrane", count_tolerance=2
        )
        if not result["available"]:
            pytest.skip(f"VitaminP could not be run in this environment: {result['reason']}")
        assert result["passed"], (
            f"VitaminP detected {result['detected_count']} cells, "
            f"expected approximately {result['ground_truth_count']}"
        )


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------


class TestReportFormatting:
    def test_report_to_dataframe_has_expected_columns(self):
        dataset = validation.generate_synthetic_dataset(n_cells=10, image_shape=(300, 300), seed=1)
        report = validation.validate_measurement_pipeline(dataset)
        df = validation.report_to_dataframe(report)
        assert set(df.columns) == {
            "Metric",
            "Unit",
            "N",
            "Mean_Ground_Truth",
            "Mean_Measured",
            "Mean_Abs_Error",
            "Max_Abs_Error",
            "Tolerance",
            "Passed",
        }
        assert len(df) == len(report.metrics)
